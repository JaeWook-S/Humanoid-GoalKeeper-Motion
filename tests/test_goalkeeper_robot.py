"""골키퍼 로봇 파일 검사: 시작 정책의 게인, 명령 지연, 관절 토크 손실, 공."""

from types import SimpleNamespace

import pytest
import torch
from mjlab.actuator.actuator import ActuatorCmd

from goalkeeper_mjlab.robots.k1.goalkeeper import (
    WALK_HOME_JOINT_REFERENCE_BY_JOINT,
    WALK_JOINT_ORDER,
    WALK_LEG_JOINTS,
    WALK_MAX_DELAY,
    WALK_MIN_DELAY,
    WalkingPdActuator,
    get_goalkeeper_ball_spec,
    get_goalkeeper_robot_cfg,
    get_goalkeeper_spec,
    get_goalkeeper_terrain_collisions,
    randomize_walking_torque_loss,
    reduce_torque,
)


def _actuator_cfgs(play: bool = False):
    """로봇 설정에서 모터 묶음 설정을 꺼낸다."""
    return get_goalkeeper_robot_cfg(play=play).articulation.actuators


def test_gains_match_the_start_policy_29999() -> None:
    """29999가 학습된 게인과 같은지 확인한다. 다르면 시작부터 걷지 못한다."""
    for cfg in _actuator_cfgs():
        names = " ".join(cfg.target_names_expr)
        if "Ankle" in names:
            expected = (50.0, 2.0)
        elif "Hip" in names or "Knee" in names:
            expected = (80.0, 4.0)
        else:
            expected = (10.0, 1.0)
        assert (cfg.stiffness, cfg.damping) == expected, names


def test_training_delay_covers_the_undelayed_play_robot() -> None:
    """학습 지연은 0~36 ms이고, Play와 배포 MuJoCo의 0 ms를 포함해야 한다.

    8~12 ms로만 학습한 400번 정책은 지연이 없는 Play에서 매 step 출력을 뒤집으며 떨었다.
    """
    assert (WALK_MIN_DELAY * 2, WALK_MAX_DELAY * 2) == (0, 36)  # 단위는 2 ms이다.
    for cfg in _actuator_cfgs():
        assert (cfg.delay_min_lag, cfg.delay_max_lag) == (WALK_MIN_DELAY, WALK_MAX_DELAY)
    for cfg in _actuator_cfgs(play=True):
        assert cfg.delay_min_lag == cfg.delay_max_lag == 0
        assert WALK_MIN_DELAY <= cfg.delay_min_lag <= WALK_MAX_DELAY


def test_model_keeps_twenty_policy_joints() -> None:
    """목 두 관절만 고정되고 정책이 쓰는 20관절은 그대로인지 확인한다."""
    model = get_goalkeeper_spec().compile()
    assert model.nu == 0 and model.nv == 26
    assert len(WALK_JOINT_ORDER) == 20 and len(WALK_LEG_JOINTS) == 12


def test_torque_loss_shrinks_the_torque_but_never_reverses_it() -> None:
    """손실은 토크 크기만 줄인다. 손실보다 작은 토크는 0이 된다."""
    torque = torch.tensor([[10.0, -10.0, 1.0, -1.0, 0.0]])
    torch.testing.assert_close(
        reduce_torque(torque, torch.full_like(torque, 2.0)),
        torch.tensor([[8.0, -8.0, 0.0, 0.0, 0.0]]),
    )


def _actuator(names: list[str], envs: int) -> WalkingPdActuator:
    """시뮬레이터 없이 토크 계산만 하는 모터 묶음을 만든다."""
    cfg = next(c for c in _actuator_cfgs() if "Knee" in " ".join(c.target_names_expr))
    actuator = object.__new__(WalkingPdActuator)
    actuator.cfg = cfg
    actuator._target_names = names
    shape = (envs, len(names))
    actuator.stiffness = torch.full(shape, cfg.stiffness)
    actuator.damping = torch.full(shape, cfg.damping)
    actuator.force_limit = torch.full(shape, cfg.effort_limit)
    return actuator


def test_motor_applies_the_loss_before_the_torque_limit() -> None:
    """B-Human과 같이 손실을 먼저 빼고 모터 한계로 자르는지 확인한다."""
    actuator = _actuator(["Left_Knee_Pitch"], envs=2)
    zeros = torch.zeros((2, 1))
    cmd = ActuatorCmd(torch.tensor([[0.1], [10.0]]), zeros, zeros, zeros, zeros)
    torch.testing.assert_close(actuator.compute(cmd), torch.tensor([[8.0], [56.0]]))
    actuator.torque_loss = torch.full((2, 1), 2.0)
    torch.testing.assert_close(actuator.compute(cmd), torch.tensor([[6.0], [56.0]]))


def test_torque_loss_is_drawn_per_leg_joint_and_never_for_arms() -> None:
    """손실은 다리 관절마다 따로 뽑고, 팔과 선택하지 않은 환경은 바꾸지 않는다.

    뽑은 값은 ``torque_loss_drawn``에도 남는다. reset마다 거기에 지금 단계의 배율을 곱해 쓴다.
    """
    legs = _actuator(["Left_Knee_Pitch", "Right_Knee_Pitch"], envs=500)
    arms = _actuator(["Left_Elbow_Yaw"], envs=500)
    env = SimpleNamespace(
        num_envs=500, device="cpu", scene={"robot": SimpleNamespace(actuators=[legs, arms])}
    )
    randomize_walking_torque_loss(env, None, loss_range=(0.0, 2.0))
    assert legs.torque_loss.min() >= 0.0 and legs.torque_loss.max() <= 2.0
    assert legs.torque_loss.mean() == pytest.approx(1.0, abs=0.1)
    assert not torch.equal(legs.torque_loss[:, 0], legs.torque_loss[:, 1])
    assert arms.torque_loss is None or not arms.torque_loss.any()
    assert torch.equal(legs.torque_loss_drawn, legs.torque_loss)
    assert legs.torque_loss_drawn is not legs.torque_loss and arms.torque_loss_drawn is None

    before = legs.torque_loss.clone()
    randomize_walking_torque_loss(env, torch.tensor([3]), loss_range=(5.0, 5.0))
    assert torch.equal(legs.torque_loss[3], torch.tensor([5.0, 5.0]))
    assert torch.equal(legs.torque_loss[:3], before[:3])
    assert torch.equal(legs.torque_loss_drawn, legs.torque_loss)


# --- 접촉 설정, 시작 자세 --------------------------------------------------------------------
# 시작 정책(29999)에서 이어서 학습하므로 walk_kick_v3의 값을 숫자로 적어 그대로인지 본다.


@pytest.mark.parametrize(
    ("play", "solref", "solimp", "solmix", "friction"),
    [
        (
            False,
            (0.01, 1.0),
            None,
            0.001,
            {r"^(left|right)_foot_collision$": (1.0,), ".*": (0.45,)},
        ),
        (True, (0.001, 1.0), (0.90, 0.95, 0.001, 0.5, 2.0), 1.0, (1.0, 0.005, 0.0001)),
    ],
    ids=["train", "play"],
)
def test_robot_collisions_match_v3(play, solref, solimp, solmix, friction) -> None:
    """로봇의 접촉 설정(학습과 Play)이 walk_kick_v3의 값과 같은지 확인한다."""
    (collision,) = get_goalkeeper_robot_cfg(play=play).collisions
    assert collision.geom_names_expr == (r".*_collision",)
    assert collision.contype == collision.conaffinity == 1
    assert collision.condim == 3 and collision.priority == 0
    assert collision.solref == solref
    assert collision.solimp == solimp
    assert collision.solmix == solmix
    assert collision.friction == friction


@pytest.mark.parametrize(
    ("play", "condim", "friction", "solref", "solimp"),
    [
        (False, 3, (0.0, 0.0, 0.0), None, None),
        (True, 1, (0.4, 0.005, 0.0001), (0.001, 1.0), (0.90, 0.95, 0.001, 0.5, 2.0)),
    ],
    ids=["train", "play"],
)
def test_terrain_collisions_match_v3(play, condim, friction, solref, solimp) -> None:
    """바닥의 접촉 설정(학습과 Play)이 walk_kick_v3의 값과 같은지 확인한다."""
    (collision,) = get_goalkeeper_terrain_collisions(play=play)
    assert collision.condim == condim
    assert collision.friction == friction
    assert collision.solref == solref
    assert collision.solimp == solimp
    assert collision.solmix == 1.0


@pytest.mark.parametrize("play", [False, True], ids=["train", "play"])
def test_start_pose_and_joint_limit_match_v3(play) -> None:
    """시작 높이, 시작 관절 자세, 관절 한계 비율이 walk_kick_v3의 값과 같은지 확인한다."""
    cfg = get_goalkeeper_robot_cfg(play=play)
    assert cfg.init_state.pos == (0.0, 0.0, 0.58)
    assert cfg.init_state.joint_pos == WALK_HOME_JOINT_REFERENCE_BY_JOINT
    assert cfg.articulation.soft_joint_pos_limit_factor == 0.9


# --- 공 --------------------------------------------------------------------------------------


def test_ball_is_a_size_four_football() -> None:
    """실제로 쓰는 4호 공(반지름 10.3 cm, 370 g)이고, 로봇과 바닥의 접촉 설정을 바꾸지 않는다."""
    model = get_goalkeeper_ball_spec().compile()
    assert model.ngeom == 1 and model.nv == 6
    assert model.geom_size[0, 0] == pytest.approx(0.103)
    assert model.body_mass[1] == pytest.approx(0.370)
    # 속이 빈 공의 관성은 2/3 m r^2이다.
    assert model.body_inertia[1] == pytest.approx([2 / 3 * 0.370 * 0.103**2] * 3, rel=1e-3)
    assert model.geom_priority[0] == 1
    assert model.geom_group[0] != 0, "발밑 높이 센서가 공을 땅으로 잰다"


# --- 지연 범위, 시작 checkpoint --------------------------------------------------------------


def test_delay_is_0_to_36_ms() -> None:
    """명령 지연 범위가 0~36 ms인지 확인한다."""
    from goalkeeper_mjlab.robots.k1 import goalkeeper as robot

    assert (robot.WALK_MIN_DELAY, robot.WALK_MAX_DELAY) == (0, 18)  # 2 ms 단위


def test_start_checkpoint_is_packaged() -> None:
    """이어서 학습할 시작 checkpoint가 패키지 안에 있고 입력 75개, 출력 20개인지 확인한다."""
    import torch

    from goalkeeper_mjlab import GOALKEEPER_MJLAB_SRC_PATH

    path = GOALKEEPER_MJLAB_SRC_PATH / "tasks/goalkeeper/checkpoints/model_29999.pt"
    actor = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    assert actor["obs_normalizer._mean"].shape == (1, 75)
    assert actor["mlp.6.weight"].shape[0] == 20
