"""goalkeeper 보상 검사: 정한 가중치, B-Human에서 가져온 식, 골키퍼 신호에 따른 전환."""

import ast
import inspect
import math
from types import SimpleNamespace

import pytest
import torch
from goalkeeper_world import fake_keeper
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.string import resolve_matching_names

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.reward_cfgs import walk_reward_cfgs
from goalkeeper_mjlab.tasks.goalkeeper.mdp import (
    rewards_body,
    rewards_feet,
    rewards_goal,
    rewards_keeper,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.shots import Crossing

# 도착해 서 있음, 천천히 걸음(0.1 m/s), 빠르게 걸음(1.5 m/s), 0 0 0을 받고 미끄러지는 중
STAND, SLOW, FAST, STOP = range(4)
LEFT_SWING, RIGHT_SWING = 0.25, 0.75
# 가짜 로봇의 부위: 왼발, 오른발, 몸통, 그리고 intercept_cover가 찾는 나머지 부위
BODY_NAMES = ("left_foot_link", "right_foot_link", "Trunk") + tuple(
    name
    for names in rewards_keeper.BLOCKERS.values()
    for name in names
    if name not in ("left_foot_link", "right_foot_link", "Trunk")
)


@pytest.fixture
def env(monkeypatch):
    """네 가지 상황의 로봇을 손으로 만든 환경. 골키퍼 신호는 모두 0이다."""
    count, joints, bodies = 4, 20, len(BODY_NAMES)
    quaternion = torch.zeros((count, bodies, 4))
    quaternion[..., 0] = 1.0
    feet = torch.zeros((count, bodies, 3))
    feet[:, 0, 1], feet[:, 1, 1] = 0.096, -0.096
    data = SimpleNamespace(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.52]]).repeat(count, 1),
        root_link_quat_w=quaternion[:, 0].clone(),
        root_com_lin_vel_b=torch.zeros((count, 3)),
        root_com_ang_vel_b=torch.zeros((count, 3)),
        root_com_lin_vel_w=torch.zeros((count, 3)),
        root_link_lin_vel_w=torch.zeros((count, 3)),
        body_link_pos_w=feet,
        body_link_quat_w=quaternion,
        body_com_lin_vel_w=torch.zeros((count, bodies, 3)),
        body_link_lin_vel_w=torch.zeros((count, bodies, 3)),
        qfrc_actuator=torch.ones((count, joints)),
        joint_vel=torch.full((count, joints), 0.2),
        joint_acc=torch.zeros((count, joints)),
        joint_pos=torch.zeros((count, joints)),
        default_joint_pos=torch.zeros((count, joints)),
        soft_joint_pos_limits=torch.tensor((-1.0, 1.0)).repeat(count, joints, 1),
        joint_pos_limits=torch.tensor((-1.2, 1.2)).repeat(count, joints, 1),
        projected_gravity_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(count, 1),
    )

    class Scene(dict):
        pass

    scene = Scene(
        robot=SimpleNamespace(
            data=data,
            num_joints=joints,
            find_joints=lambda names, preserve_order=False: resolve_matching_names(
                names, WALK_JOINT_ORDER, preserve_order
            ),
            find_bodies=lambda names, preserve_order=False: resolve_matching_names(
                names, BODY_NAMES, preserve_order
            ),
            actuators=[
                SimpleNamespace(
                    target_ids=torch.arange(joints), cfg=SimpleNamespace(effort_limit=10.0)
                )
            ],
        )
    )
    contact = torch.zeros((count, 2, 3, 3))
    contact[..., 2] = 50.0  # 두 발 모두 땅에 닿아 있다.
    scene.sensors = {
        "feet_ground": SimpleNamespace(
            data=SimpleNamespace(force_history=contact),
            primary_names=["robot/left_foot_link", "robot/right_foot_link"],
        ),
        "nonfoot_ground": SimpleNamespace(
            data=SimpleNamespace(force_history=torch.zeros((count, 2, 3, 3)))
        ),
        "ball_robot": SimpleNamespace(
            data=SimpleNamespace(force_history=torch.zeros((count, 1, 10, 3)))
        ),
        "height_scanner": SimpleNamespace(
            data=SimpleNamespace(
                hit_pos_w=torch.zeros((count, 16, 3)), distances=torch.ones((count, 16))
            )
        ),
    }
    command = torch.zeros((count, 4))
    command[SLOW], command[FAST] = torch.tensor([0.1, 0, 0, 1.5]), torch.tensor([1.5, 0, 0, 1.5])
    term = SimpleNamespace(
        command=command,
        gait_process=torch.full((count,), LEFT_SWING),
        gait_frequency=command[:, 3],
        arrived=torch.tensor([True, False, False, True]),
        stopping=torch.tensor([False, False, False, True]),
        stage=SimpleNamespace(max_turn=math.pi, swing_reduction=1.0),
        distance_at_command=torch.zeros(count),
        true_error=lambda: torch.zeros((count, 3)),
        robot_pose=lambda: torch.zeros((count, 3)),
        # 공을 돌아가는 거리는 네 로봇 모두 1 m/s로 줄어드는 중이다. 신호 1에서만 쓰인다.
        keeper=fake_keeper(count, approach_speed=[1.0] * count),
    )
    actions = {
        "joint_pos": SimpleNamespace(position_target=torch.zeros((count, joints))),
        "gait_frequency": SimpleNamespace(excess=torch.tensor([0.0, 0.0, 0.4, 0.0])),
    }
    environment = SimpleNamespace(
        scene=scene, num_envs=count, device="cpu", step_dt=0.02,
        command_manager=SimpleNamespace(get_term=lambda _: term, get_command=lambda _: command),
        action_manager=SimpleNamespace(
            action=torch.zeros((count, 21)), prev_action=torch.zeros((count, 21)),
            get_term=lambda name: actions[name],
        ),
        termination_manager=SimpleNamespace(terminated=torch.zeros(count, dtype=torch.bool)),
        sim=SimpleNamespace(
            mj_model=SimpleNamespace(opt=SimpleNamespace(gravity=(0.0, 0.0, -9.81)))
        ),
    )  # fmt: skip
    still = torch.tensor([[0.0, 0.0, 9.81]]).repeat(count, 1)
    monkeypatch.setattr(
        rewards_body.builtin_mdp,
        "builtin_sensor",
        lambda _, sensor_name: still if "lin_acc" in sensor_name else torch.zeros((count, 3)),
    )
    return environment


def _lift(env, foot: int) -> None:
    """한 발을 땅에서 뗀다. 0은 왼발, 1은 오른발이다."""
    env.scene.sensors["feet_ground"].data.force_history[:, foot] = 0.0


def _evaluate(env, name: str) -> torch.Tensor:
    """설정에 적힌 함수와 값으로 보상 하나를 계산한다. 가중치는 곱하지 않는다."""
    term = walk_reward_cfgs()[name]
    for value in term.params.values():
        if isinstance(value, SceneEntityCfg) and value.name == "robot":
            if value.joint_names is not None:
                value.joint_ids = resolve_matching_names(
                    value.joint_names, WALK_JOINT_ORDER, value.preserve_order
                )[0]
            if value.body_names is not None:
                value.body_ids = [0, 1] if "left_foot_link" in value.body_names else [2]
    func = term.func(cfg=term, env=env) if isinstance(term.func, type) else term.func
    return func(env, **term.params)


def test_weights_are_the_agreed_values() -> None:
    """합의한 가중치 표(DESIGN.md 8.2절, 8.3절)와 하나라도 다르면 실패한다."""
    assert {name: term.weight for name, term in walk_reward_cfgs().items()} == {
        # 목표 (29999가 배운 goal_progress 2.0, 정지 회전 벌점 추가)
        "goal_progress": 2.0, "goal_position_coarse": 1.0, "goal_position_fine": 2.0,
        "goal_heading": 1.0, "goal_hold": 3.0, "stop_slide": -1.0, "goal_yaw_rate": -0.5,
        "standing_yaw_hold": -50.0,
        # 골키퍼 신호 1
        "goal_conceded": -10.0, "ball_saved": 2.0, "intercept_cover": 2.0, "ball_trap": 1.0,
        "ball_direction": 10.0, "ball_speed": 4.0, "ball_strong": 5.0, "clear_time": -1.0,
        "far_ball_approach": -3.0, "wrong_touch": -1.0, "jump_landing": -5.0,
        # 몸과 관절
        "fall": -12.0, "base_height": -40.0, "orientation": -5.0, "lin_vel_z": -2.0,
        "ang_vel_xy": -0.2, "root_acc": -1e-4, "collision": -2.0, "torques": -2e-4,
        "torque_tiredness": -0.01, "power": -2e-4, "dof_vel": -1e-4, "dof_acc": -1e-7,
        "action_rate": -1.0, "dof_pos_limits": -1.0, "joint_target_limits": -1.0,
        "standing_hip_roll": -1.0, "arm_posture": -0.1, "angular_momentum": -0.005,
        "trunk_twist": -1.0,
        # 발과 걸음
        "feet_swing": 3.0, "feet_height": -2.0, "feet_landing_speed": -0.1, "feet_slip": -0.1,
        "feet_distance": -1.0, "feet_yaw_diff": -1.0, "feet_yaw_mean": -1.0, "feet_roll": -0.1,
        "feet_standing_x": -5.0, "feet_standing_y": -5.0, "gait_frequency_range": -0.1,
    }  # fmt: skip


def test_reward_settings_are_the_agreed_values() -> None:
    """가중치 말고도 정한 값(DESIGN.md 8.2절, 8.3절)이 설정에 그대로 들어 있다."""
    terms = walk_reward_cfgs()

    def given(name: str, *keys: str) -> tuple:
        """보상 ``name``의 설정값 가운데 ``keys``를 순서대로 꺼낸다."""
        return tuple(terms[name].params[key] for key in keys)

    assert given("goal_progress", "max_speed") == (1.5,)
    assert given("goal_yaw_rate", "tracking_sigma") == (1.0,)
    assert given("intercept_cover", "sigma", "arm_share") == (0.2, 0.5)
    assert given("jump_landing", "limit") == (2.0,)
    assert given("base_height", "target_height", "signal_share") == (0.52, 0.25)
    assert given("feet_height", "min_height", "max_height") == (0.03, 0.07)
    for name in ("feet_distance", "feet_yaw_diff", "feet_yaw_mean"):
        assert given(name, "kick_share") == (0.25,), name
    assert terms["standing_yaw_hold"].func is rewards_goal.StandingYawHold
    # 상태를 가진 보상은 가중치가 0이면 불리지 않아 기억한 값이 어긋난다.
    stateful = [name for name, term in terms.items() if isinstance(term.func, type)]
    assert sorted(stateful) == [
        "arm_posture", "feet_landing_speed", "jump_landing", "standing_yaw_hold", "trunk_twist",
    ]  # fmt: skip
    assert all(terms[name].weight != 0.0 for name in stateful)


def test_every_reward_is_finite_and_one_value_per_robot(env) -> None:
    """모든 보상이 로봇마다 유한한 값 하나를 돌려주는지 확인한다."""
    for name in walk_reward_cfgs():
        value = _evaluate(env, name)
        assert value.shape == (4,) and torch.isfinite(value).all(), name


def test_one_fall_costs_twelve_points_after_time_scaling(env) -> None:
    """환경이 모든 보상에 0.02초를 곱하므로, 넘어짐은 한 번에 정확히 12점이어야 한다."""
    env.termination_manager.terminated[FAST] = True
    points = _evaluate(env, "fall") * walk_reward_cfgs()["fall"].weight * env.step_dt
    torch.testing.assert_close(points, torch.tensor([0.0, 0.0, -12.0, 0.0]))


def test_stop_slide_adds_up_to_the_distance_slid_after_zero_goal(env) -> None:
    """0 0 0 뒤의 속도를 벌점으로 주면 합계가 밀린 거리와 같다. 걷는 로봇은 받지 않는다."""
    env.scene["robot"].data.root_com_lin_vel_w[:, :2] = torch.tensor([0.6, 0.8])
    torch.testing.assert_close(_evaluate(env, "stop_slide"), torch.tensor([0.0, 0.0, 0.0, 1.0]))


def test_swing_reward_is_reduced_only_when_walking_fast(env) -> None:
    """B-Human use_swing_reward_scaling: 0.2 m/s 이하는 그대로, 1.0 m/s 이상은 1/4."""
    _lift(env, 0)
    torch.testing.assert_close(_evaluate(env, "feet_swing"), torch.tensor([0.0, 1.0, 0.25, 0.0]))
    env.command_manager.get_term("motion").stage.swing_reduction = 0.0
    torch.testing.assert_close(_evaluate(env, "feet_swing"), torch.tensor([0.0, 1.0, 1.0, 0.0]))
    env.command_manager.get_term("motion").gait_process[:] = RIGHT_SWING  # 오른발 차례인데 왼발
    assert torch.count_nonzero(_evaluate(env, "feet_swing")) == 0


def test_lifting_a_foot_outside_three_to_seven_centimetres_costs_at_any_speed(env) -> None:
    """드는 발이 3 cm보다 낮거나 7 cm보다 높으면 빨리 걸을 때도 벌점을 받는다. 서 있을 때는 받지 않는다.

    느릴 때만 보던 때에는 로그가 -0.0004에 그쳤고, 5400번 정책의 발이 0.7 cm까지 낮아졌다.
    """
    _lift(env, 0)
    nothing_lifted = 1.0 - math.exp(-(0.03**2) / 0.0005)
    torch.testing.assert_close(
        _evaluate(env, "feet_height"), torch.tensor([0.0, nothing_lifted, nothing_lifted, 0.0])
    )
    env.scene["robot"].data.body_link_pos_w[:, 0, 2] = 0.02
    low = 1.0 - math.exp(-(0.01**2) / 0.0005)
    torch.testing.assert_close(_evaluate(env, "feet_height"), torch.tensor([0.0, low, low, 0.0]))
    env.scene["robot"].data.body_link_pos_w[:, 0, 2] = 0.045
    assert torch.count_nonzero(_evaluate(env, "feet_height")) == 0
    env.scene["robot"].data.body_link_pos_w[:, 0, 2] = 0.09
    high = 1.0 - math.exp(-(0.02**2) / 0.0005)
    torch.testing.assert_close(_evaluate(env, "feet_height"), torch.tensor([0.0, high, high, 0.0]))
    # 신호 1에서는 높이 드는 쪽을 보지 않는다(차거나 막을 때는 높이 들어도 된다).
    _signal_on(env)
    torch.testing.assert_close(_evaluate(env, "feet_height"), torch.tensor([0.0, high, 0.0, 0.0]))


def test_standing_feet_belong_side_by_side_at_hip_width(env) -> None:
    """서 있을 때 두 발은 앞뒤로 나란하고 19.2 cm 떨어져야 한다. 걸을 때는 보지 않는다.

    이 보상이 없던 5400번 정책은 늘 24 cm로 벌려 서서 몸이 초당 약 1.5도씩 돌아갔다.
    """
    feet = env.scene["robot"].data.body_link_pos_w
    for name in ("feet_standing_x", "feet_standing_y"):
        assert _evaluate(env, name).abs().max() < 1e-6, name
    feet[:, 0, 0], feet[:, 0, 1] = 0.03, 0.146  # 왼발이 3 cm 앞, 간격 24.2 cm
    torch.testing.assert_close(
        _evaluate(env, "feet_standing_x"), torch.tensor([0.03, 0.0, 0.0, 0.03])
    )
    torch.testing.assert_close(
        _evaluate(env, "feet_standing_y"), torch.tensor([0.05, 0.0, 0.0, 0.05])
    )
    feet[:, 0, 1] = 0.046  # 좁은 것도 같은 벌점
    torch.testing.assert_close(
        _evaluate(env, "feet_standing_y"), torch.tensor([0.05, 0.0, 0.0, 0.05])
    )
    feet[:, 0, :2] = 1.0  # 크게 벌어져도 10 cm까지만 센다.
    assert _evaluate(env, "feet_standing_x")[STAND] == pytest.approx(0.1)


def test_feet_distance_punishes_only_a_narrow_walk(env) -> None:
    """걸을 때 19.2 cm보다 좁으면 벌점. 넓은 것과 서 있을 때는 벌점이 없다."""
    assert _evaluate(env, "feet_distance").abs().max() < 1e-6
    env.scene["robot"].data.body_link_pos_w[:, 0, 1] = 0.046  # 간격 14.2 cm
    torch.testing.assert_close(_evaluate(env, "feet_distance"), torch.tensor([0.0, 0.05, 0.05, 0.0]))
    env.scene["robot"].data.body_link_pos_w[:, 0, 1] = 0.3
    assert _evaluate(env, "feet_distance").abs().max() < 1e-6


def test_feet_yaw_splits_into_difference_and_mean(env) -> None:
    """두 발이 같은 쪽을 보면 평균만, 서로 벌어지면 차이만 벌점을 받는다."""
    orientation = env.scene["robot"].data.body_link_quat_w

    def turn(foot: int, yaw: float) -> None:
        """한 발의 yaw를 정한다."""
        orientation[:, foot] = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])

    turn(0, 0.2), turn(1, 0.2)
    assert _evaluate(env, "feet_yaw_diff").abs().max() < 1e-9
    torch.testing.assert_close(_evaluate(env, "feet_yaw_mean"), torch.full((4,), 0.04))
    turn(0, 0.2), turn(1, -0.2)
    torch.testing.assert_close(_evaluate(env, "feet_yaw_diff"), torch.full((4,), 0.16))
    assert _evaluate(env, "feet_yaw_mean").abs().max() < 1e-9


def test_landing_speed_is_charged_once_at_touchdown(env) -> None:
    """발이 땅에 닿는 순간에만, 내려오던 속도만큼 벌점을 준다(B-Human ground_pressure)."""
    term = walk_reward_cfgs()["feet_landing_speed"]
    term.params["asset_cfg"].body_ids = [0, 1]
    penalty = term.func(cfg=term, env=env)
    velocity = env.scene["robot"].data.body_link_lin_vel_w
    _lift(env, 0)
    velocity[:, 0, 2] = -1.0
    for _ in range(20):
        assert torch.count_nonzero(penalty(env, **term.params)) == 0
    env.scene.sensors["feet_ground"].data.force_history[:, 0] = 50.0
    velocity[:, 0, 2] = 0.0
    torch.testing.assert_close(penalty(env, **term.params), torch.full((4,), 0.7), atol=1e-2, rtol=0)
    assert torch.count_nonzero(penalty(env, **term.params)) == 0
    penalty.reset(torch.tensor([1]))
    assert torch.count_nonzero(penalty(env, **term.params)) == 0, "reset 직후의 접촉은 착지가 아니다"


def test_joint_target_and_gait_range_and_standing_hip_roll(env) -> None:
    """관절 한계를 넘은 목표 개수, 박자 초과량, 서 있을 때의 hip roll 각도."""
    target = env.action_manager.get_term("joint_pos").position_target
    target[FAST, :3] = torch.tensor([1.5, -1.5, 1.1])
    torch.testing.assert_close(
        _evaluate(env, "joint_target_limits"), torch.tensor([0.0, 0.0, 3.0, 0.0])
    )
    torch.testing.assert_close(
        _evaluate(env, "gait_frequency_range"), torch.tensor([0.0, 0.0, 0.4, 0.0])
    )
    position = env.scene["robot"].data.joint_pos
    position[:, WALK_JOINT_ORDER.index("Left_Hip_Roll")] = 0.1
    position[:, WALK_JOINT_ORDER.index("Right_Hip_Roll")] = -0.2
    torch.testing.assert_close(
        _evaluate(env, "standing_hip_roll"), torch.tensor([0.3, 0.0, 0.0, 0.3])
    )


def test_whole_body_angular_momentum_costs_its_square(env, monkeypatch) -> None:
    """몸 전체 각운동량 센서 값의 제곱합이 벌점이다. 서 있을 때도, 신호 1에서도 똑같이 센다."""
    momentum = torch.tensor([[0.0, 0.0, 0.0], [0.3, 0.0, 0.4], [0.0, 0.0, 1.0], [2.0, 0.0, 0.0]])
    read = []

    def sensor(_, sensor_name):
        """읽은 센서 이름을 남기고 정해 둔 각운동량을 돌려준다."""
        read.append(sensor_name)
        return momentum

    monkeypatch.setattr(rewards_body.builtin_mdp, "builtin_sensor", sensor)
    torch.testing.assert_close(
        _evaluate(env, "angular_momentum"), torch.tensor([0.0, 0.25, 1.0, 4.0])
    )
    assert read == ["robot/root_angmom"]
    _signal_on(env)
    torch.testing.assert_close(
        _evaluate(env, "angular_momentum"), torch.tensor([0.0, 0.25, 1.0, 4.0])
    )


def _twist_penalty(env):
    """설정에 적힌 값으로 비틀림 벌점을 만들고, 몸통 회전 속도를 바꿔 가며 부를 함수를 돌려준다."""
    term = walk_reward_cfgs()["trunk_twist"]
    penalty = term.func(cfg=term, env=env)
    yaw_rate = env.scene["robot"].data.root_com_ang_vel_b

    def call(rate) -> torch.Tensor:
        """네 로봇의 몸통 회전 속도(rad/s)를 정하고 한 step의 벌점을 계산한다."""
        yaw_rate[:, 2] = torch.as_tensor(rate, dtype=torch.float32)
        return penalty(env, **term.params)

    return penalty, call


def test_steady_turning_is_free_but_twisting_back_and_forth_costs(env) -> None:
    """계속 같은 빠르기로 도는 것은 벌점이 없고, 0.5초 주기로 왔다 갔다 하는 회전은 그대로 벌점이다."""
    _, call = _twist_penalty(env)
    for _ in range(40):
        torch.testing.assert_close(call(1.0), torch.zeros(4))
    # 0.5초(25 step)에 한 번 왔다 갔다 하면 0.5초 평균은 0이므로 회전 속도가 모두 비틀림이다.
    for step in range(75):
        rate = 1.4 * math.sin(2 * math.pi * step / 25)
        value = call(rate)
    torch.testing.assert_close(value, torch.full((4,), 1 - math.exp(-(rate**2))), atol=1e-4, rtol=0)


def test_starting_a_turn_costs_only_a_moment(env) -> None:
    """서 있다가 1 rad/s로 돌기 시작하면 0.5초 동안만 벌점이 줄어들며 붙고, 그 뒤에는 0이다."""
    _, call = _twist_penalty(env)
    for _ in range(30):
        call(0.0)
    total = sum(call(1.0) * env.step_dt for _ in range(25))
    assert (total > 0.05).all() and (total < 0.15).all(), total  # 벌점 전체를 0.13초 받는 정도
    torch.testing.assert_close(call(1.0), torch.zeros(4))


def test_trunk_twist_is_off_under_the_signal_and_forgets_the_last_episode(env) -> None:
    """골키퍼 신호가 켜진 로봇은 받지 않는다. 새 episode의 첫 회전 속도는 비틀림으로 세지 않는다."""
    penalty, call = _twist_penalty(env)
    _signal_on(env, FAST)
    for _ in range(30):
        call(0.0)
    value = call(1.5)
    assert value[FAST] == 0.0 and (value[[STAND, SLOW, STOP]] > 0.0).all()
    for _ in range(30):
        call(1.5)
    penalty.reset(torch.tensor([SLOW]))
    value = call(torch.tensor([1.5, -1.5, 1.5, 1.5]))
    torch.testing.assert_close(value, torch.zeros(4))


def test_standing_at_the_goal_pays_more_than_marching_in_place(env) -> None:
    """목표 옆에서 제자리걸음하는 것이 서 있는 것보다 이득이면 안 된다."""
    cfg = walk_reward_cfgs()
    marching = cfg["feet_swing"].weight * 2 * cfg["feet_swing"].params["swing_period"]
    assert cfg["goal_hold"].weight >= 2 * marching


# --- 골키퍼 신호에 따른 전환 ----------------------------------------------------------------


def _signal_on(env, robot: int = FAST):
    """로봇 한 대의 골키퍼 신호를 1로 켜고 가짜 신호 객체를 돌려준다. 공은 오고 있지 않다."""
    keeper = env.command_manager.get_term("motion").keeper
    keeper.active[robot] = keeper.waiting[robot] = True
    return keeper


def _ball_coming(env, robot: int, *, height: float, time: float) -> None:
    """로봇 한 대의 예측 통과점을 정한다: 땅에서 ``height``(m) 높이로 ``time``초 뒤에 온다."""
    keeper = env.command_manager.get_term("motion").keeper
    crossing = keeper.crossing
    crossing.valid[robot] = True
    crossing.height[robot] = height
    crossing.time[robot] = time
    keeper.crossing = Crossing(*crossing)


def _goal(env, robot: int, x: float, y: float, heading_deg: float) -> None:
    """로봇 한 대의 실제 목표 오차(로봇 기준 x, y와 각도)를 정한다."""
    command = env.command_manager.get_term("motion")
    error = command.true_error()
    error[robot] = torch.tensor([x, y, math.radians(heading_deg)])
    command.true_error = lambda: error


def test_body_turned_while_walking_straight_costs(env) -> None:
    """곧게 걸을 때 몸이 5도 돌아가 있으면 기준 회전 속도(오차 x 4)를 따라 돌지 않는 만큼 벌점이다."""
    _goal(env, FAST, 3.0, 0.0, -5.0)  # 목표 방향이 몸보다 5도 오른쪽: 몸이 왼쪽으로 5도 돌아가 있다.
    expected = 1.0 - math.exp(-((4.0 * math.radians(5.0)) ** 2) / 1.0)
    assert _evaluate(env, "goal_yaw_rate")[FAST] == pytest.approx(expected, abs=1e-5)
    env.scene["robot"].data.root_com_ang_vel_b[FAST, 2] = -4.0 * math.radians(5.0)  # 기준대로 돈다.
    assert _evaluate(env, "goal_yaw_rate")[FAST] == pytest.approx(0.0, abs=1e-6)


def test_twisting_while_walking_straight_costs(env) -> None:
    """정면 목표로 걸으면서 몸통이 좌우로 돌면 벌점이다. 1 rad/s면 1 - e^-1(약 0.63)이다."""
    _goal(env, FAST, 3.0, 0.2, 0.0)
    for sign in (1.0, -1.0):
        env.scene["robot"].data.root_com_ang_vel_b[FAST, 2] = sign
        assert _evaluate(env, "goal_yaw_rate")[FAST] == pytest.approx(1 - math.exp(-1), abs=1e-5)


def test_standing_robot_is_charged_for_turning(env) -> None:
    """도착해 서 있으면 기준 회전 속도는 0이다. 0.5 rad/s로 돌면 1 - e^-0.25이다."""
    env.scene["robot"].data.root_com_ang_vel_b[STAND, 2] = 0.5
    assert _evaluate(env, "goal_yaw_rate")[STAND] == pytest.approx(1 - math.exp(-0.25), abs=1e-5)


def test_yaw_rate_is_free_on_side_goals_turning_goals_and_under_the_signal(env) -> None:
    """옆 목표, 도착해서 돌아야 하는 목표, 신호 1에서는 몸을 어떻게 돌려도 벌점이 없다."""
    env.scene["robot"].data.root_com_ang_vel_b[:, 2] = 1.0
    _goal(env, SLOW, 0.0, 3.0, 0.0)  # 바로 왼쪽 3 m
    _goal(env, FAST, 3.0, 0.0, 90.0)  # 정면 3 m, 도착하면 왼쪽을 본다.
    _goal(env, STOP, 3.0, 0.0, 0.0)
    env.command_manager.get_term("motion").arrived[STOP] = False
    _signal_on(env, STOP)
    torch.testing.assert_close(
        _evaluate(env, "goal_yaw_rate")[1:], torch.zeros(3)
    )
    _goal(env, FAST, 3.0, 1.6, 29.0)  # 목표 방향 28도, 도착 각도 29도: 아직 곧게 걷기다.
    assert _evaluate(env, "goal_yaw_rate")[FAST] > 0.0


def test_walking_to_the_goal_is_worth_what_29999_learned() -> None:
    """``goal_progress``는 29999가 배운 1.5 m/s에 2.0점이다. 1 m 다가갈 때의 점수는 v3(2.0 m/s에 2.67)와 같다."""
    term = walk_reward_cfgs()["goal_progress"]
    assert term.params["max_speed"] == 1.5 and term.weight == 2.0
    assert term.weight / term.params["max_speed"] == pytest.approx(2.67 / 2.0, abs=2e-3)


def test_goal_rewards_are_off_while_the_signal_is_on(env) -> None:
    """신호 1에서는 목표에 서 있어도 점수가 없고, 공을 돌아가는 거리로 다가간 것만 센다."""
    command = env.command_manager.get_term("motion")
    command.arrived[:] = True
    _signal_on(env)
    for name in ("goal_position_coarse", "goal_position_fine", "goal_heading"):
        torch.testing.assert_close(_evaluate(env, name), torch.tensor([1.0, 1.0, 0.0, 1.0]))
    command.arrived[FAST] = False  # 신호 1에서는 도착 상태가 되지 않는다.
    assert _evaluate(env, "goal_hold")[FAST] == 0.0
    # 가짜 신호가 돌려주는 접근 속도 1 m/s를 max_speed 1.5로 나눈 값이다.
    torch.testing.assert_close(
        _evaluate(env, "goal_progress"), torch.tensor([0.0, 0.0, 1.0 / 1.5, 0.0])
    )


def test_feet_rules_are_relaxed_to_a_quarter_under_the_signal(env) -> None:
    """발을 돌려 걷어내는 것을 막지 않도록 발 방향과 간격 벌점이 -1에서 -0.25가 된다 [v3]."""
    feet = env.scene["robot"].data
    feet.body_link_pos_w[:, 0, 1] = 0.046
    feet.body_link_quat_w[:, 0] = torch.tensor([math.cos(0.1), 0.0, 0.0, math.sin(0.1)])
    before = {n: _evaluate(env, n) for n in ("feet_distance", "feet_yaw_diff", "feet_yaw_mean")}
    _signal_on(env)
    for name, value in before.items():
        expected = value * torch.tensor([1.0, 1.0, 0.25, 1.0])
        assert value[FAST] > 0
        torch.testing.assert_close(_evaluate(env, name), expected, msg=name)


def test_tilting_after_the_clearing_kick_costs_twice(env) -> None:
    """걷어내려고 공에 닿은 뒤의 몸 기울기는 두 배로 센다 [v3][B]. 신호가 1인 것만으로는 아니다."""
    env.scene["robot"].data.projected_gravity_b[:, 0] = 0.1
    keeper = _signal_on(env)
    _signal_on(env, SLOW)
    keeper.following_through[FAST] = True
    torch.testing.assert_close(
        _evaluate(env, "orientation"), torch.tensor([0.01, 0.01, 0.02, 0.01])
    )


def test_touching_the_ball_is_never_charged_as_a_collision(env) -> None:
    """발이 아닌 부위가 닿으면 벌점이지만, 공이 로봇에 닿은 step은 신호와 상관없이 세지 않는다.

    골키퍼는 정강이, 몸통, 팔로 공을 막는다. 센서는 닿은 상대를 가리지 않으므로 그 step을 통째로 뺀다.
    """
    env.scene.sensors["nonfoot_ground"].data.force_history[:, 0, 0, 0] = 5.0
    torch.testing.assert_close(_evaluate(env, "collision"), torch.ones(4, dtype=torch.long))
    env.scene.sensors["ball_robot"].data.force_history[[SLOW, FAST], 0, 3, 0] = 5.0
    _signal_on(env)  # FAST는 신호 1, SLOW는 신호 0에서 공에 닿았다.
    assert _evaluate(env, "collision").tolist() == [1, 0, 0, 1]
    assert "command_name" not in walk_reward_cfgs()["collision"].params


def test_crouching_costs_a_quarter_under_the_signal(env) -> None:
    """몸통 높이 벌점은 신호 1에서 0.25배이다. 무릎을 굽혀 막아야 한다."""
    env.scene["robot"].data.root_link_pos_w[:, 2] = 0.42  # 목표 0.52 m보다 10 cm 낮다.
    torch.testing.assert_close(_evaluate(env, "base_height"), torch.full((4,), 0.01))
    _signal_on(env)
    torch.testing.assert_close(
        _evaluate(env, "base_height"), torch.tensor([0.01, 0.01, 0.0025, 0.01])
    )


def test_jumping_is_free_only_when_a_high_ball_arrives_within_a_second(env) -> None:
    """몸통 상하 속도 벌점은 신호 1에서 높은 공이 1초 안에 올 때만 0이다. 그때만 점프를 허용한다."""
    env.scene["robot"].data.root_com_lin_vel_b[:, 2] = 0.5
    _signal_on(env, SLOW), _signal_on(env, FAST), _signal_on(env, STOP)
    _ball_coming(env, STAND, height=1.0, time=0.5)  # 신호 0의 높은 공
    _ball_coming(env, SLOW, height=0.6, time=0.5)  # 중간 공
    _ball_coming(env, FAST, height=1.0, time=0.5)  # 곧 오는 높은 공
    _ball_coming(env, STOP, height=1.0, time=1.5)  # 아직 먼 높은 공
    torch.testing.assert_close(_evaluate(env, "lin_vel_z"), torch.tensor([0.25, 0.25, 0.0, 0.25]))


def test_arms_are_free_while_a_mid_or_high_ball_is_coming(env) -> None:
    """팔 자세 벌점은 신호 1에서 중간이나 높은 공이 오는 동안 0이다. 땅볼에는 그대로이다."""
    env.scene["robot"].data.joint_pos[:, WALK_JOINT_ORDER.index("Left_Shoulder_Roll")] = 0.3
    before = _evaluate(env, "arm_posture")
    assert (before > 0).all()
    _signal_on(env, SLOW), _signal_on(env, FAST), _signal_on(env, STOP)
    _ball_coming(env, STAND, height=0.6, time=0.5)  # 신호 0
    _ball_coming(env, SLOW, height=0.1, time=0.5)  # 땅볼
    _ball_coming(env, FAST, height=0.6, time=0.5)  # 중간 공
    _ball_coming(env, STOP, height=1.0, time=0.5)  # 높은 공
    expected = before * torch.tensor([1.0, 1.0, 0.0, 0.0])
    torch.testing.assert_close(_evaluate(env, "arm_posture"), expected)


def test_feet_need_not_lift_at_the_blocking_moment(env) -> None:
    """발 들기 보상과 발 높이 벌점은 신호 1에서 공이 0.6초 안에 올 때 0이다. 막는 순간에 발을 들지 않게 한다."""
    _lift(env, 0)
    swing, height = _evaluate(env, "feet_swing"), _evaluate(env, "feet_height")
    assert swing[SLOW] > 0 and swing[FAST] > 0 and height[SLOW] > 0 and height[FAST] > 0
    _signal_on(env, SLOW), _signal_on(env, FAST)
    _ball_coming(env, SLOW, height=0.1, time=0.8)  # 아직 0.6초 밖
    _ball_coming(env, FAST, height=0.1, time=0.5)
    keep = torch.tensor([1.0, 1.0, 0.0, 1.0])
    torch.testing.assert_close(_evaluate(env, "feet_swing"), swing * keep)
    torch.testing.assert_close(_evaluate(env, "feet_height"), height * keep)


def test_reward_files_are_split_by_role() -> None:
    """보상 이름과 파일이 맞는지 확인한다. 나중에 찾기 쉽게 하기 위해서다."""
    keeper = {
        "goal_conceded", "ball_saved", "ball_trap", "ball_direction", "ball_speed", "ball_strong",
        "wrong_touch", "intercept_cover", "clear_time", "far_ball_approach", "jump_landing",
    }  # fmt: skip
    for name, term in walk_reward_cfgs().items():
        if name in keeper:
            module = rewards_keeper
        elif name.startswith(("goal_", "stop_")) or name == "standing_yaw_hold":
            module = rewards_goal
        elif name.startswith(("feet_", "gait_")):
            module = rewards_feet
        else:
            module = rewards_body
        assert term.func.__module__ == module.__name__, name


def test_walking_reward_files_take_the_signal_conditions_from_the_keeper_file() -> None:
    """걷기 보상 파일이 골키퍼 파일의 조건 함수를 가져다 쓴다. 반대 방향으로는 import하지 않는다."""
    conditions = ("keeper_share", "upper_ball_coming", "high_ball_soon", "blocking_moment")
    used = {
        rewards_body: ("keeper_share", "upper_ball_coming", "high_ball_soon"),
        rewards_feet: ("keeper_share", "blocking_moment"),
        rewards_goal: ("keeper_share",),
    }
    for module, names in used.items():
        for name in names:
            assert getattr(module, name) is getattr(rewards_keeper, name), (module.__name__, name)
    assert all(hasattr(rewards_keeper, name) for name in conditions)
    tree = ast.parse(inspect.getsource(rewards_keeper))
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in node.names
    }
    walking_files = {module.__name__.rsplit(".", 1)[-1] for module in used}
    assert not walking_files & {str(name).rsplit(".", 1)[-1] for name in imported}
