"""보상의 가중치와 켜고 끄는 조건 검사(docs/PLAN_V3.md 7장)."""

import math
from types import SimpleNamespace

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.reward_cfgs import keeper_reward_cfgs
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp import rewards_body, rewards_feet, rewards_keeper

from .world import DT, World

# 7.1절과 7.2절의 표. 표에 "그대로"라고 적힌 것은 v1의 값이다.
WEIGHTS = {
    # 7.1 막기, 멈추기, 걷어내기
    "goal_conceded": -10.0, "ball_saved": 2.0, "intercept_cover": 2.0, "ball_trap": 5.0,
    "ball_direction": 10.0, "ball_speed": 4.0, "ball_strong": 5.0, "clear_time": -1.0,
    "wrong_touch": -1.0, "far_ball_approach": -3.0, "jump_landing": -5.0,
    # 7.2 자세와 안정
    "settle": 2.0, "face_kick": -2.0, "base_height": -40.0 * 0.25, "lin_vel_z": -2.0,
    "orientation": -5.0, "ang_vel_xy": -0.2, "root_acc": -1e-4, "fall": -12.0, "collision": -2.0,
    "arm_posture": -0.1, "torques": -2e-4, "torque_tiredness": -0.01, "power": -2e-4,
    "dof_vel": -1e-4, "dof_acc": -1e-7, "action_rate": -1.0, "dof_pos_limits": -1.0,
    "joint_target_limits": -1.0, "feet_swing": 3.0, "feet_height": -2.0, "feet_slip": -0.1,
    "feet_landing_speed": -0.1, "feet_roll": -0.1, "gait_frequency_range": -0.1,
    "feet_distance": -0.25, "feet_yaw_diff": -0.25, "feet_yaw_mean": -0.25,
}  # fmt: skip


def test_every_weight_of_the_plan_and_nothing_else() -> None:
    """모든 항목의 가중치가 표와 같고, 없앤 항목(목표로 걷기, 걷기의 비틀림, 서 있기)은 없다."""
    given = {name: cfg.weight for name, cfg in keeper_reward_cfgs().items()}
    assert given == pytest.approx(WEIGHTS)


def test_the_numbers_inside_the_rewards() -> None:
    """가중치 말고 표에 적힌 값: 목표 높이, 60도, 0.3 m/s, 착지 2 m/s, 팔의 몫."""
    params = {name: cfg.params for name, cfg in keeper_reward_cfgs().items()}
    assert params["base_height"]["target_height"] == 0.52
    assert params["face_kick"]["max_angle"] == pytest.approx(math.radians(60))
    assert params["settle"]["speed_scale"] == 0.3
    assert params["jump_landing"]["limit"] == 2.0
    assert params["intercept_cover"]["arm_share"] == 0.5


def _scene(world: World) -> SimpleNamespace:
    """보상 함수가 읽는 환경. 로봇은 0.40 m 높이에서 1 m/s로 내려앉는 중이다."""
    count = world.count
    data = SimpleNamespace(
        root_link_pos_w=torch.tensor([[0.0, 0.0, 0.40]]).repeat(count, 1),
        root_com_lin_vel_b=torch.tensor([[0.0, 0.0, -1.0]]).repeat(count, 1),
        root_link_lin_vel_w=torch.tensor([[0.5, 0.0, 0.0]]).repeat(count, 1),
        projected_gravity_b=torch.tensor([[0.1, 0.0, -1.0]]).repeat(count, 1),
    )
    term = SimpleNamespace(keeper=world.keeper)
    return SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)},
        command_manager=SimpleNamespace(get_term=lambda _: term),
        step_dt=DT,
    )


def _height(world: World) -> float:
    """몸통 높이 벌점의 값."""
    return rewards_body.base_height_l2(_scene(world), "keeper", 0.52).item()


def _bob(world: World) -> float:
    """몸통 상하 속도 벌점의 값."""
    return rewards_body.lin_vel_z_l2(_scene(world), "keeper").item()


@pytest.mark.parametrize(
    ("shot", "left_s", "height_off", "bob_off"),
    [
        (dict(speed=5.0), 1.2, False, False),  # 정면의 빠른 땅볼이 아직 멀다.
        (dict(speed=5.0), 0.9, True, True),
        (dict(speed=2.0), 0.9, True, False),  # 느린 땅볼
        (dict(speed=5.0, lateral=0.5), 0.9, True, False),  # 옆 땅볼
        (dict(speed=5.0, height=0.6), 0.5, False, False),  # 중간 공
        (dict(speed=4.0, height=1.0), 1.2, True, False),  # 높은 공은 오는 동안 늘 높이 벌점이 없다.
        (dict(speed=4.0, height=1.0), 0.9, True, True),
    ],
)
def test_height_and_bobbing_are_free_when_the_plan_says_so(
    shot, left_s, height_off, bob_off
) -> None:
    """``base_height``는 땅볼이 1초 안에 올 때와 높은 공이 올 때, ``lin_vel_z``는 정면의 빠른 땅볼과
    높은 공이 1초 안에 올 때 0이다."""
    world = World()
    world.shoot(**shot, time=left_s)
    assert _height(world) == pytest.approx(0.0144) and _bob(world) == pytest.approx(1.0)
    world.run(2.0, until=lambda: bool(world.keeper.launched[0]))
    assert world.keeper.time_to_plane.item() == pytest.approx(left_s, abs=0.03)
    assert _height(world) == pytest.approx(0.0 if height_off else 0.0144)
    assert _bob(world) == pytest.approx(0.0 if bob_off else 1.0)


def test_arms_are_free_while_a_mid_or_high_ball_comes() -> None:
    """팔 자세 벌점을 끄는 조건은 0.3 m보다 높이 오는 공이다."""
    for height, free in ((0.0, False), (0.5, True), (1.0, True)):
        world = World()
        world.shoot(height=height, speed=4.0, time=0.6)
        env = _scene(world)
        assert not rewards_keeper.upper_ball_coming(env, "keeper").any(), "아직 떠나지 않았다"
        world.run(2.0, until=lambda world=world: bool(world.keeper.launched[0]))
        assert rewards_keeper.upper_ball_coming(env, "keeper").item() is free


def test_the_moment_of_blocking() -> None:
    """공이 0.6초 안에 오거나, 1 m 안에서 1 m/s보다 빨리 움직일 때이다."""
    world = World()
    env = _scene(world)

    def blocking() -> bool:
        """지금이 막는 순간인가."""
        return rewards_keeper.blocking_moment(env, "keeper").item()

    world.shoot(speed=3.0, time=0.8)
    world.run(2.0, until=lambda: bool(world.keeper.launched[0]))
    assert not blocking()
    world.run(0.24)
    assert blocking()
    for x, vx, expected in ((0.9, 1.5, True), (1.2, 1.5, False), (0.9, 0.5, False)):
        world.ball_at(x, 0.0, vx, 0.0)
        world.run(DT)
        assert blocking() is expected


def test_clear_time_runs_only_for_a_near_ball_that_is_not_coming() -> None:
    """0.8 m 안의 공이 골문으로 오는 중이 아니고 아직 걷어내지 못한 동안만 1이다."""
    world = World()
    env = _scene(world)
    for ball, expected in (
        ((0.5, 0.0), 1.0), ((1.0, 0.0), 0.0), ((0.7, 0.0, -2.0, 0.0), 0.0), ((0.4, 0.0, 0.5), 1.0)
    ):  # fmt: skip
        world.ball_at(*ball)
        world.run(DT)
        assert rewards_keeper.clear_time(env, "keeper").item() == expected, ball
    world.strike(3.0)
    world.run(1.0, until=lambda: bool(world.keeper.ended[0]))
    assert rewards_keeper.clear_time(env, "keeper").item() == 0.0


def test_settle_is_paid_only_while_settling() -> None:
    """마무리 1초 동안 exp(-(속도 / 0.3)^2)이고, 그 밖에는 0이다."""
    world = World()
    env = _scene(world)
    env.scene["robot"].data.root_com_lin_vel_b = torch.tensor([[0.3, 0.0, 0.0]])
    world.ball_at(1.2, 0.0, 1.0, 0.0)
    assert rewards_body.settle(env, "keeper", 0.3).item() == 0.0
    world.run(1.0, until=lambda: bool(world.keeper.ended[0]))
    assert rewards_body.settle(env, "keeper", 0.3).item() == pytest.approx(math.exp(-1.0))
    world.run(1.0)
    assert rewards_body.settle(env, "keeper", 0.3).item() == 0.0


def test_face_kick_starts_at_60_degrees() -> None:
    """몸이 θ에서 60도를 넘은 만큼(rad)의 제곱이고 좌우가 같다."""
    world = World()
    world.ball_at(0.5, 0.0)
    for yaw, over in ((50, 0), (-50, 0), (90, 30), (-90, 30)):
        world.yaw[:] = math.radians(yaw)
        world.run(DT)
        value = rewards_body.face_kick(_scene(world), "keeper", math.radians(60)).item()
        assert value == pytest.approx(math.radians(over) ** 2, abs=1e-5)
        world.keeper.direction[:] = 0.0


def test_one_time_rewards_give_their_weight_once() -> None:
    """실점, 막음, 멈춤은 step 시간을 곱해 더하면 가중치 x 값이 한 번이다."""
    world = World()
    env, totals = _scene(world), {"conceded": 0.0, "saved": 0.0, "trap": 0.0}
    names = dict(
        conceded=rewards_keeper.goal_conceded,
        saved=rewards_keeper.ball_saved,
        trap=rewards_keeper.ball_trap,
    )

    world.shoot(speed=5.0, time=0.8)
    world.run(3.0, until=lambda: world.keeper.ball_b[0, 0] < 0.35)
    world.strike(1.0, 0.0)
    for _ in range(100):
        world.run(DT)
        for name, func in names.items():
            totals[name] += func(env, "keeper").item() * DT
    assert totals["saved"] == pytest.approx(1.0) and totals["conceded"] == 0.0
    assert totals["trap"] == pytest.approx(1 - world.keeper.stop.speed_out.item() / 2.4, abs=0.02)


def test_the_tilt_penalty_doubles_from_the_kick_to_the_end_of_settling() -> None:
    """걷어내려고 닿은 뒤부터 마무리가 끝날 때까지 기울기를 두 배로 센다. 막기만 한 것은 아니다."""
    world = World()
    env = _scene(world)
    world.ball_at(0.4, 0.0)
    world.run(DT)

    def tilt() -> float:
        """기울기 벌점의 값."""
        return rewards_body.projected_gravity_l2(env, "keeper").item()

    assert tilt() == pytest.approx(0.01)
    world.strike(3.0)
    assert tilt() == pytest.approx(0.02)
    world.run(0.8)
    assert world.keeper.settling.all() and tilt() == pytest.approx(0.02)


def test_wide_feet_are_not_punished() -> None:
    """발 간격 벌점은 19.2 cm보다 좁을 때만 있다."""
    for gap, expected in ((0.6, 0.0), (0.2, 0.0), (0.142, 0.05)):
        feet = torch.tensor([[[0.0, gap / 2, 0.0], [0.0, -gap / 2, 0.0]]])
        data = SimpleNamespace(
            body_link_pos_w=feet, root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]])
        )
        env = SimpleNamespace(scene={"robot": SimpleNamespace(data=data)})
        asset = SimpleNamespace(name="robot", body_ids=[0, 1])
        value = rewards_feet.feet_distance(env, asset, 0.192).item()
        assert value == pytest.approx(expected, abs=1e-6)
