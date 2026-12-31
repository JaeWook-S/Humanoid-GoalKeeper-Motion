"""goalkeeper 랜덤화, 외란, 지형 검사."""

import re
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.terrains import TerrainGenerator

from goalkeeper_mjlab.robots.k1.goalkeeper import (
    WALK_JOINT_ORDER,
    WalkingPdActuator,
    get_goalkeeper_robot_cfg,
    get_goalkeeper_spec,
    randomize_walking_torque_loss,
)
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.event_cfgs import walk_event_cfgs
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.terrain_cfgs import (
    LEVELS,
    rough_terrain_generator_cfg,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp import events_push, events_reset, events_robot
from goalkeeper_mjlab.tasks.goalkeeper.mdp.curriculum import (
    TrainingScheduleCfg,
    terrain_levels,
    training_stage,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.state import terrain_height
from goalkeeper_mjlab.tasks.goalkeeper.mdp.terminations import robot_left_terrain

MANY = 4000


# --- 로봇 랜덤화 ----------------------------------------------------------------------------


def _commands(joint_error_scale: float = 1.0) -> SimpleNamespace:
    """지금 단계의 관절 오차 배율만 정해 둔 가짜 command manager. 명령의 이름은 ``motion``이다.

    배율은 1(학습 500번 뒤의 v3 값)이 기본이고, ``stage``를 바꿔 넣으면 다른 시점이 된다.
    """
    stage = training_stage(0, TrainingScheduleCfg())._replace(joint_error_scale=joint_error_scale)
    term = SimpleNamespace(stage=stage)
    return SimpleNamespace(get_term=lambda name: {"motion": term}[name])


def _set_scale(env, joint_error_scale: float) -> None:
    """가짜 환경의 지금 단계를 다른 관절 오차 배율로 바꾼다."""
    term = env.command_manager.get_term("motion")
    term.stage = term.stage._replace(joint_error_scale=joint_error_scale)


def _gain_env(num_envs: int, joint_error_scale: float = 1.0):
    """게인만 갖는 모터 묶음들로 환경을 흉내 낸다."""
    actuators = []
    for cfg in get_goalkeeper_robot_cfg().articulation.actuators:
        names = [n for n in WALK_JOINT_ORDER if any(re.fullmatch(p, n) for p in cfg.target_names_expr)]
        shape = (num_envs, len(names))
        actuator = SimpleNamespace(
            target_names=names,
            default_stiffness=torch.full(shape, cfg.stiffness),
            default_damping=torch.full(shape, cfg.damping),
        )
        actuator.set_gains = lambda ids, kp, kd, a=actuator: a.__dict__.update(kp=kp, kd=kd)
        actuators.append(actuator)
    return SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene={"robot": SimpleNamespace(actuators=actuators)},
        command_manager=_commands(joint_error_scale),
    )


def _gain_widths(name: str) -> tuple[float, float]:
    """관절 이름에 맞는 kp, kd 배율의 폭(v3 값)."""
    if "Ankle" in name:
        return 0.3, 0.2
    if "Hip_Roll" in name:
        return 0.2, 0.2
    return 0.05, 0.05


@pytest.mark.parametrize("scale", (1.0, 0.5))
def test_gain_ranges_match_b_human_for_each_joint_group(scale) -> None:
    """발목 kp ±30% kd ±20%, hip roll ±20%, 나머지 ±5%. 관절 오차 배율이 0.5면 폭도 절반이다."""
    term = walk_event_cfgs(play=False)["actuator_gains"]
    env = _gain_env(MANY, joint_error_scale=scale)
    term.func(env, None, **term.params)
    for actuator in env.scene["robot"].actuators:
        name = actuator.target_names[0]
        kp = actuator.kp / actuator.default_stiffness - 1.0
        kd = actuator.kd / actuator.default_damping - 1.0
        for ratio, width in zip((kp, kd), _gain_widths(name), strict=True):
            assert ratio.abs().max() <= scale * width + 1e-6, name
            assert ratio.abs().max() > 0.9 * scale * width, name


def test_gains_stay_at_their_defaults_while_the_joint_error_scale_is_zero() -> None:
    """학습을 시작할 때(배율 0)는 게인이 기본값 그대로이다. 29999가 학습된 게인이다."""
    term = walk_event_cfgs(play=False)["actuator_gains"]
    env = _gain_env(50, joint_error_scale=0.0)
    term.func(env, None, **term.params)
    for actuator in env.scene["robot"].actuators:
        assert torch.equal(actuator.kp, actuator.default_stiffness), actuator.target_names
        assert torch.equal(actuator.kd, actuator.default_damping), actuator.target_names


def _calibration_env(num_envs: int, joint_error_scale: float = 1.0):
    """관절 영점만 갖는 가짜 환경과 그 영점 값을 만든다. 원래 자세는 모두 0이다."""
    data = SimpleNamespace(default_joint_pos=torch.zeros((num_envs, 20)))
    robot = SimpleNamespace(data=data, num_joints=20)
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene={"robot": robot},
        command_manager=_commands(joint_error_scale),
    )
    return env, data


def _calibrate(env, env_ids: torch.Tensor | None = None) -> None:
    """두 영점 오차 event(다리 pitch, 나머지)를 설정 그대로 한 번씩 부른다."""
    terms = walk_event_cfgs(play=False)
    for name in ("leg_pitch_calibration", "other_joint_calibration"):
        term = terms[name]
        assert term.mode == "reset"
        cfg = term.params["asset_cfg"]
        cfg.joint_ids = [WALK_JOINT_ORDER.index(joint) for joint in cfg.joint_names]
        term.func(env, env_ids, **term.params)


@pytest.mark.parametrize("scale", (1.0, 0.5))
def test_joint_calibration_error_is_larger_for_leg_pitch_joints(scale) -> None:
    """관절 영점 오차: 다리 pitch σ 0.05 rad, 나머지 σ 0.025 rad. episode마다 다시 뽑는다.

    관절 오차 배율이 0.5면 σ도 절반이다.
    """
    env, data = _calibration_env(MANY, joint_error_scale=scale)
    torch.manual_seed(0)
    for _ in range(3):  # 여러 번 reset해도 오차가 쌓이지 않아야 한다.
        _calibrate(env)
    for index, name in enumerate(WALK_JOINT_ORDER):
        leg_pitch = name.endswith("_Pitch") and not any(k in name for k in ("Shoulder", "Elbow"))
        expected = scale * (0.05 if leg_pitch else 0.025)
        assert data.default_joint_pos[:, index].std().item() == pytest.approx(expected, rel=0.1), name


def test_joint_calibration_returns_to_the_home_pose_when_the_scale_is_zero() -> None:
    """배율 0에서 reset된 로봇의 영점은 원래 자세 그대로이다. 다른 로봇의 영점은 바뀌지 않는다."""
    env, data = _calibration_env(6)
    _calibrate(env)
    before = data.default_joint_pos.clone()
    assert torch.count_nonzero(before) == before.numel()
    _set_scale(env, 0.0)
    _calibrate(env, torch.tensor([1, 4]))
    assert torch.count_nonzero(data.default_joint_pos[[1, 4]]) == 0
    assert torch.equal(data.default_joint_pos[[0, 2, 3, 5]], before[[0, 2, 3, 5]])


def _loss_actuator(names: list[str]) -> WalkingPdActuator:
    """시뮬레이터 없이 토크 손실 값만 갖는 진짜 모터 묶음을 만든다. ``names``는 한 종류의 관절이다."""
    actuator = object.__new__(WalkingPdActuator)
    actuator.cfg = next(
        cfg
        for cfg in get_goalkeeper_robot_cfg().articulation.actuators
        if any(re.fullmatch(pattern, names[0]) for pattern in cfg.target_names_expr)
    )
    actuator._target_names = names
    return actuator


def _loss_env(num_envs: int, joint_error_scale: float = 1.0):
    """무릎 모터 둘과 팔 모터 하나를 가진 가짜 환경. 시작할 때의 토크 손실 0~2 Nm을 뽑아 둔다."""
    legs = _loss_actuator(["Left_Knee_Pitch", "Right_Knee_Pitch"])
    arms = _loss_actuator(["Left_Elbow_Yaw"])
    env = SimpleNamespace(
        num_envs=num_envs,
        device="cpu",
        scene={"robot": SimpleNamespace(actuators=[legs, arms])},
        command_manager=_commands(joint_error_scale),
    )
    startup = walk_event_cfgs(play=False)["joint_torque_loss"]
    assert startup.mode == "startup" and startup.func is randomize_walking_torque_loss
    startup.func(env, None, **startup.params)
    return env, legs, arms


def test_torque_loss_is_the_startup_draw_times_the_scale() -> None:
    """reset마다 토크 손실 = 시작할 때 뽑은 값 x 배율이다. 뽑은 값은 0~2 Nm 그대로 남는다."""
    torch.manual_seed(0)
    env, legs, arms = _loss_env(500, joint_error_scale=0.0)
    term = walk_event_cfgs(play=False)["scale_torque_loss"]
    assert term.mode == "reset"
    drawn = legs.torque_loss_drawn.clone()
    assert drawn.min() >= 0.0 and 1.9 < drawn.max() <= 2.0
    assert torch.equal(legs.torque_loss, drawn), "뽑은 직후에는 뽑은 값 그대로이다"

    term.func(env, None, **term.params)
    assert torch.count_nonzero(legs.torque_loss) == 0, "배율 0이면 손실이 없다"
    for scale in (0.5, 0.5, 1.0, 0.25):  # 같은 배율로 다시 불러도, 줄였다 늘려도 쌓이지 않는다.
        _set_scale(env, scale)
        term.func(env, None, **term.params)
        torch.testing.assert_close(legs.torque_loss, scale * drawn)
    assert torch.equal(legs.torque_loss_drawn, drawn), "뽑은 값은 바뀌지 않는다"
    assert arms.torque_loss is None and arms.torque_loss_drawn is None, "팔은 손실이 없다"


def test_torque_loss_scale_changes_only_the_robots_that_reset() -> None:
    """일부 로봇만 reset하면 그 로봇의 손실만 새 배율을 따르고 나머지는 그대로이다."""
    torch.manual_seed(0)
    env, legs, _ = _loss_env(6, joint_error_scale=1.0)
    term = walk_event_cfgs(play=False)["scale_torque_loss"]
    term.func(env, None, **term.params)
    drawn = legs.torque_loss_drawn.clone()
    _set_scale(env, 0.5)
    term.func(env, torch.tensor([1, 4]), **term.params)
    torch.testing.assert_close(legs.torque_loss[[1, 4]], 0.5 * drawn[[1, 4]])
    assert torch.equal(legs.torque_loss[[0, 2, 3, 5]], drawn[[0, 2, 3, 5]])


def test_torque_loss_is_scaled_after_the_gains_on_every_reset() -> None:
    """reset에서 영점 오차 → 게인 → 토크 손실 배율의 순서로 부른다. 토크 손실을 뽑는 것은 시작할 때 한 번이다."""
    terms = walk_event_cfgs(play=False)
    order = [name for name, term in terms.items() if term.mode == "reset"]
    assert order.index("actuator_gains") + 1 == order.index("scale_torque_loss")
    assert order.index("other_joint_calibration") < order.index("actuator_gains")
    assert order.index("other_joint_calibration") < order.index("reset_joints")
    assert terms["joint_torque_loss"].mode == "startup"
    assert terms["joint_torque_loss"].params == {"loss_range": (0.0, 2.0)}


def _body_env(num_envs: int):
    """실제 K1 모델의 질량 값으로 질량 랜덤화에 필요한 환경을 만든다."""
    model = get_goalkeeper_spec().compile()
    names = [model.body(i).name for i in range(1, model.nbody)]
    ids = torch.arange(1, model.nbody)
    defaults = {
        field: torch.tensor(getattr(model, field), dtype=torch.float32)
        for field in ("body_mass", "body_ipos", "body_inertia")
    }
    live = {k: v.unsqueeze(0).repeat(num_envs, *[1] * v.ndim).clone() for k, v in defaults.items()}
    sim = SimpleNamespace(model=SimpleNamespace(**live), get_default_field=lambda f: defaults[f])
    robot = SimpleNamespace(indexing=SimpleNamespace(body_ids=ids), body_names=names)
    env = SimpleNamespace(num_envs=num_envs, device="cpu", sim=sim, scene={"robot": robot})
    return env, defaults, names


def test_mass_and_center_of_mass_ranges() -> None:
    """몸통은 크게, 다른 부위는 조금만 바뀌고 critic이 볼 값이 저장된다."""
    term = walk_event_cfgs(play=False)["body_mass_com"]
    env, defaults, names = _body_env(MANY)
    term.func(env, None, **term.params)
    trunk = names.index("Trunk") + 1
    mass = env.sim.model.body_mass / defaults["body_mass"].clamp_min(1e-9)
    com = env.sim.model.body_ipos - defaults["body_ipos"]
    assert mass[:, trunk].min() >= 0.8 and mass[:, trunk].max() <= 1.2
    assert com[:, trunk, 0].min() >= -0.15 and com[:, trunk, 0].max() <= 0.1
    assert com[:, trunk, 0].mean().item() == pytest.approx(-0.025, abs=0.01)
    assert com[:, trunk, 1:].abs().max() <= 0.1 and com[:, trunk, 1:].abs().max() > 0.09
    others = [i for i in range(1, len(names) + 1) if i != trunk]
    assert (mass[:, others] - 1.0).abs().max() <= 0.02 + 1e-5
    assert com[:, others].abs().max() <= 0.005 + 1e-6
    inertia = env.sim.model.body_inertia[:, trunk] / defaults["body_inertia"][trunk]
    torch.testing.assert_close(inertia, mass[:, trunk, None].expand(-1, 3))
    torch.testing.assert_close(env.base_mass_scaled[:, 3], mass[:, trunk])
    torch.testing.assert_close(env.base_mass_scaled[:, :3], com[:, trunk], atol=1e-6, rtol=0)


# --- 시작 상태 ------------------------------------------------------------------------------


class _ResetRobot:
    """reset에서 쓰는 값을 기록만 하는 로봇."""

    num_joints = 20

    def __init__(self, num_envs: int) -> None:
        """기본 자세와 관절 한계를 준비한다."""
        root = torch.zeros((num_envs, 13))
        root[:, 2], root[:, 3] = 0.58, 1.0
        self.data = SimpleNamespace(
            default_root_state=root,
            default_joint_pos=torch.zeros((num_envs, 20)),
            joint_pos_limits=torch.tensor((-0.2, 1.0)).repeat(num_envs, 20, 1),
        )

    def write_root_link_pose_to_sim(self, pose, env_ids):
        """시작 위치와 방향을 기록한다."""
        self.pose = pose

    def write_root_com_velocity_to_sim(self, velocity, env_ids):
        """시작 속도를 기록한다."""
        self.velocity = velocity

    def write_joint_state_to_sim(self, position, velocity, joint_ids, env_ids):
        """시작 관절 상태를 기록한다."""
        self.joint_pos, self.joint_vel = position, velocity


def test_start_state_is_already_moving_and_tilting_like_b_human() -> None:
    """시작 속도 σ 0.3/0.1 m/s, 세 축 회전 σ 1.0 rad/s, 관절 각도 σ 0.1 rad."""
    torch.manual_seed(0)
    robot = _ResetRobot(MANY)

    class Scene(dict):
        env_origins = torch.tensor([[10.0, 20.0, 0.1]]).repeat(MANY, 1)

    env = SimpleNamespace(num_envs=MANY, device="cpu", scene=Scene(robot=robot))
    terms = walk_event_cfgs(play=False)
    for name in ("reset_base", "reset_joints"):
        term = terms[name]
        if "asset_cfg" in term.params:
            term.params["asset_cfg"].joint_ids = list(range(20))
        term.func(env, None, **term.params)
    std = robot.velocity.std(dim=0)
    torch.testing.assert_close(std, torch.tensor([0.3, 0.3, 0.1, 1.0, 1.0, 1.0]), rtol=0.1, atol=0)
    assert (robot.pose[:, :2] - torch.tensor([10.0, 20.0])).abs().max() <= 0.2
    torch.testing.assert_close(robot.pose[:, 2], torch.full((MANY,), 0.68))
    assert robot.joint_pos.min() >= -0.2  # 관절 한계를 넘지 않는다.
    assert robot.joint_pos[robot.joint_pos > -0.2].max() > 0.2
    assert robot.joint_vel.abs().max() <= 0.1


# --- 외란 -----------------------------------------------------------------------------------


def test_velocity_shove_is_horizontal_and_barely_vertical() -> None:
    """순간 충격: 수평 σ 0.5, 수직 σ 0.1 m/s, 회전 σ 0.1 rad/s를 지금 속도에 더한다."""
    torch.manual_seed(0)
    robot = _ResetRobot(MANY)
    robot.data.root_com_vel_w = torch.full((MANY, 6), 1.0)
    env = SimpleNamespace(num_envs=MANY, device="cpu", scene={"robot": robot})
    term = walk_event_cfgs(play=False)["velocity_shove"]
    assert term.mode == "interval" and term.interval_range_s == (4.0, 4.0)
    term.func(env, None, **term.params)
    change = robot.velocity - 1.0
    expected = torch.tensor([0.5, 0.5, 0.1, 0.1, 0.1, 0.1])
    torch.testing.assert_close(change.std(dim=0), expected, rtol=0.1, atol=0)


class _WrenchRobot:
    """몸통에 가한 힘을 기록하는 로봇."""

    num_bodies = 1

    def __init__(self, num_envs: int) -> None:
        """회전이 없는 몸통 하나를 만든다."""
        quaternion = torch.zeros((num_envs, 1, 4))
        quaternion[..., 0] = 1.0
        self.data = SimpleNamespace(body_link_quat_w=quaternion)

    def write_external_wrench_to_sim(self, force, torque, env_ids, body_ids):
        """가한 힘과 토크를 기록한다."""
        self.force, self.torque = force.clone(), torque.clone()


def test_long_push_lasts_two_seconds_every_five_seconds() -> None:
    """지속해서 미는 힘: σ 10 N, 비트는 힘 σ 2 Nm, 5초마다 2초."""
    torch.manual_seed(0)
    term = walk_event_cfgs(play=False)["long_push"]
    term.params["asset_cfg"].body_ids = [0]
    robot = _WrenchRobot(MANY)
    env = SimpleNamespace(
        scene={"robot": robot}, num_envs=MANY, device="cpu", step_dt=0.02, common_step_counter=0
    )
    push = term.func(term, env)
    active = []
    for step in range(250):
        env.common_step_counter = step
        push(env, None, **term.params)
        active.append(bool(env.pushing_forces.any()))
        if step == 0:
            assert env.pushing_forces.std().item() == pytest.approx(10.0, rel=0.1)
            assert env.pushing_torques.std().item() == pytest.approx(2.0, rel=0.1)
    assert sum(active) == 100 and active[:100] == [True] * 100


def test_play_has_no_randomization_or_pushes() -> None:
    """Play는 배포와 같은 로봇이어야 하므로 시작 상태와 공을 치우는 것만 남는다."""
    assert set(walk_event_cfgs(play=True)) == {"reset_base", "reset_joints", "park_ball"}


# --- 지형 -----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def terrain():
    """학습에 쓰는 지형을 한 번 만들어 높이를 잰다."""
    generator = TerrainGenerator(rough_terrain_generator_cfg(seed=0))
    spec = mujoco.MjSpec()
    generator.compile(spec)
    model = spec.compile()
    return generator, model, mujoco.MjData(model)


def _heights(terrain, row: int, column: int, half_size: float, count: int = 41) -> np.ndarray:
    """지형 칸 중심 주변의 높이를 위에서 아래로 쏘아 잰다.

    1 mm 비켜 쏜다. 두 삼각형이 만나는 대각선을 정확히 쏘면 틈으로 빠져 바닥판 높이가 나온다.
    """
    generator, model, data = terrain
    mujoco.mj_forward(model, data)
    center = generator.terrain_origins[row, column]
    grid, hit = np.linspace(-half_size, half_size, count), np.zeros(1, np.int32)
    return np.array(
        [
            5.0 - mujoco.mj_ray(
                model, data, np.array([center[0] + x, center[1] + y + 1e-3, 5.0]),
                np.array([0.0, 0.0, -1.0]), None, 1, -1, hit, None,
            )
            for x in grid
            for y in grid
        ]
    )  # fmt: skip


FLAT, ROUGH = range(2)  # 지형 종류의 열 순서


def test_terrain_has_a_flat_and_a_rough_column_and_no_blocks(terrain) -> None:
    """지형 종류는 평지와 요철 둘뿐이다(DESIGN.md 12.2절). 종류마다 열 하나, 단계마다 행 하나이다."""
    names = list(rough_terrain_generator_cfg().sub_terrains)
    assert names == ["flat", "rough"]
    assert (names.index("flat"), names.index("rough")) == (FLAT, ROUGH)
    assert terrain[0].terrain_origins.shape[:2] == (LEVELS, 2)


def test_rough_levels_grow_from_one_to_two_centimetres(terrain) -> None:
    """요철은 단계마다 ±1, 2 cm이고 평균 높이는 0이다."""
    assert LEVELS == 2 and terrain[0].terrain_origins.shape[0] == 2
    for row in range(LEVELS):
        heights = _heights(terrain, row, ROUGH, 9.5, 120)
        limit = 0.01 * (row + 1)
        assert np.abs(heights).max() <= limit + 1e-4, row
        assert np.abs(heights).max() > 0.8 * limit, row
        assert abs(heights.mean()) < 0.1 * limit, row


def test_flat_patches_are_really_flat(terrain) -> None:
    """평지에서는 공이 저절로 구르지 않아야 한다."""
    for row in (0, LEVELS - 1):
        assert np.abs(_heights(terrain, row, FLAT, 9.5, 60)).max() < 1e-6


def test_robots_start_on_flat_ground_at_the_spawn_height(terrain) -> None:
    """시작 자리가 평평하고 기준 높이와 같아야 로봇이 땅에 묻히지 않는다."""
    generator = terrain[0]
    for row in range(LEVELS):
        for column in (FLAT, ROUGH):
            heights = _heights(terrain, row, column, 0.45, 15)
            origin = generator.terrain_origins[row, column, 2]
            np.testing.assert_allclose(heights, origin, atol=1e-4)


def test_terrain_level_follows_falls_and_survival() -> None:
    """30초를 버티면 한 단계 위로, 넘어지면 한 단계 아래로 간다. 첫 reset은 바꾸지 않는다."""
    moves = []
    terrain = SimpleNamespace(
        update_env_origins=lambda ids, up, down: moves.append((up.tolist(), down.tolist())),
        terrain_levels=torch.tensor([0, 2, 4]),
        terrain_types=torch.tensor([0, 0, 1]),
        cfg=SimpleNamespace(
            terrain_generator=SimpleNamespace(sub_terrains={"flat": None, "rough": None})
        ),
    )

    class Scene(dict):
        pass

    scene = Scene()
    scene.terrain = terrain
    env = SimpleNamespace(
        scene=scene,
        common_step_counter=10,
        termination_manager=SimpleNamespace(
            time_outs=torch.tensor([True, False, True]),
            terminated=torch.tensor([False, True, True]),
        ),
    )
    log = terrain_levels(env, torch.arange(3))
    assert moves[-1] == ([True, False, False], [False, True, True])
    assert {name: value.item() for name, value in log.items()} == {"flat": 1.0, "rough": 4.0}
    env.common_step_counter = 0
    terrain_levels(env, torch.arange(3))
    assert moves[-1] == ([False] * 3, [False] * 3)


def test_event_modules_are_split_by_role() -> None:
    """랜덤화, 시작 상태, 외란 함수가 파일 이름과 맞는 곳에 있는지 확인한다."""
    terms = walk_event_cfgs(play=False)
    homes = {
        "body_mass_com": events_robot, "actuator_gains": events_robot,
        "leg_pitch_calibration": events_robot, "other_joint_calibration": events_robot,
        "scale_torque_loss": events_robot,
        "ball": events_robot, "reset_base": events_reset, "reset_joints": events_reset,
        "park_ball": events_reset,
        "velocity_shove": events_push, "long_push": events_push,
    }  # fmt: skip
    for name, module in homes.items():
        assert terms[name].func.__module__ == module.__name__, name


def test_missing_ground_is_reported_instead_of_stopping_the_training() -> None:
    """발밑에 땅이 없는 로봇은 표시만 하고, 높이는 시작한 칸의 높이를 쓴다. 나머지 로봇은 그대로이다."""
    hits = torch.zeros((3, 4, 3))
    hits[0, :, 2], hits[1, :, 2], hits[2, :, 2] = 0.02, 7.0, 0.04
    distances = torch.ones((3, 4))
    distances[1] = -1.0  # 광선이 아무것에도 맞지 않았다.
    distances[2, :2] = -1.0  # 절반만 맞았다.
    hits[2, :2, 2] = 99.0

    class Scene(dict):
        env_origins = torch.tensor([[0.0, 0.0, 0.0], [5.0, 5.0, 0.3], [0.0, 0.0, 0.0]])
        sensors = {
            "height_scanner": SimpleNamespace(
                data=SimpleNamespace(hit_pos_w=hits, distances=distances)
            )
        }

    env = SimpleNamespace(scene=Scene(), num_envs=3, device="cpu")
    sensor = SceneEntityCfg("height_scanner")
    torch.testing.assert_close(terrain_height(env, sensor), torch.tensor([[0.02], [0.3], [0.04]]))
    assert robot_left_terrain(env, sensor).tolist() == [False, True, False]
