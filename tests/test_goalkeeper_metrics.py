"""goalkeeper 학습 중 기록 검사(DESIGN.md 9.3절): 서 있는 높이와 회전, 착지 속도와 발 각도, 단계와 속도 상한, 성공률."""

import math

import pytest
import torch
from goalkeeper_world import QUIET, World, quat_from_yaw
from mjlab.managers.scene_entity_config import SceneEntityCfg

from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSightCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_command import WalkGoalCommand
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import BallKind, KeeperProgressCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_signal import KeeperCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.metrics import WalkMetrics
from goalkeeper_mjlab.tasks.goalkeeper.mdp.state import (
    FeetLanding,
    feet_contact_mask,
    terrain_height,
)

LEFT, RIGHT = 0, 1  # 가짜 환경(``World``)의 발 순서는 [왼발, 오른발]이다.


# --- 평균을 내는 방법 -----------------------------------------------------------------------


def test_walk_metrics_average_only_what_happened() -> None:
    """서 있은 로봇에게만 높이와 회전 속도가, 착지한 로봇에게만 착지 속도와 발 각도가 있다.

    잰 것이 없는 값은 0이 아니라 키 자체가 없어야 한다. 0을 넣으면 RSL-RL의 logger가 그 0까지 평균해서
    서 있는 높이가 실제보다 낮게 기록된다.
    """
    metrics = WalkMetrics(2, "cpu")
    dt = torch.full((2,), 0.02)
    no = torch.zeros(2, 2, dtype=torch.bool)
    for _ in range(50):  # 로봇 0은 0.5 m에 서서 초당 2도로 돌고, 로봇 1은 걷는다
        metrics.update(
            standing=torch.tensor([True, False]),
            base_height=torch.tensor([0.5, 0.54]),
            yaw_rate=torch.tensor([math.radians(2.0), 1.0]),
            landed=no,
            landing_speed=torch.zeros(2, 2),
            foot_yaw=torch.zeros(2, 2),
            dt=dt,
        )
    metrics.update(
        standing=torch.tensor([False, False]),
        base_height=torch.zeros(2),
        yaw_rate=torch.zeros(2),
        landed=torch.tensor([[False, False], [True, False]]),
        landing_speed=torch.tensor([[0.0, 0.0], [0.8, 0.0]]),
        foot_yaw=torch.tensor([[0.0, 0.0], [math.radians(10), 0.0]]),
        dt=dt,
    )
    first = metrics.pop(torch.tensor([0]))
    second = metrics.pop(torch.tensor([1]))
    assert first["stand_height_m"] == pytest.approx(0.5)
    assert first["stand_yaw_rate_deg_s"] == pytest.approx(2.0, rel=1e-3)
    # 로봇 0은 착지가 없었다
    assert "landing_speed_m_s" not in first and "landing_foot_yaw_deg" not in first
    assert second["landing_speed_m_s"] == pytest.approx(0.8)
    assert second["landing_foot_yaw_deg"] == pytest.approx(10.0, rel=1e-3)
    # 로봇 1은 선 적이 없다
    assert "stand_height_m" not in second and "stand_yaw_rate_deg_s" not in second
    assert metrics.pop(torch.tensor([0])) == {}  # 지운 뒤에는 값이 없다


def test_walk_metrics_weigh_robots_by_standing_time_and_by_landings() -> None:
    """여러 로봇을 함께 꺼내면 서 있은 시간과 착지 횟수로 평균한다. 방향은 크기만 본다.

    1초 선 로봇과 3초 선 로봇의 높이는 1 : 3으로 섞이고, 착지 속도는 착지 하나하나의 평균이다.
    """
    metrics = WalkMetrics(2, "cpu")
    dt = torch.full((2,), 0.02)
    quiet = dict(
        landed=torch.zeros(2, 2, dtype=torch.bool),
        landing_speed=torch.zeros(2, 2),
        foot_yaw=torch.zeros(2, 2),
    )
    for step in range(150):  # 로봇 0은 처음 1초만, 로봇 1은 3초 내내 서 있는다
        metrics.update(
            standing=torch.tensor([step < 50, True]),
            base_height=torch.tensor([0.50, 0.54]),
            yaw_rate=torch.tensor([math.radians(-4.0), math.radians(2.0)]),
            dt=dt,
            **quiet,
        )
    # 로봇 0은 두 발이 같은 step에, 로봇 1은 오른발 하나가 닿는다. 발이 안쪽으로 돈 것도 크기로 센다.
    metrics.update(
        standing=torch.tensor([False, False]),
        base_height=torch.zeros(2),
        yaw_rate=torch.zeros(2),
        landed=torch.tensor([[True, True], [False, True]]),
        landing_speed=torch.tensor([[0.4, 0.6], [9.0, 1.1]]),
        foot_yaw=torch.tensor([[math.radians(-6.0), math.radians(3.0)], [1.0, math.radians(9.0)]]),
        dt=dt,
    )
    both = metrics.pop(torch.tensor([0, 1]))
    assert both["stand_height_m"] == pytest.approx((0.50 * 1.0 + 0.54 * 3.0) / 4.0, abs=1e-5)
    assert both["stand_yaw_rate_deg_s"] == pytest.approx((4.0 * 1.0 + 2.0 * 3.0) / 4.0, rel=1e-3)
    assert both["landing_speed_m_s"] == pytest.approx((0.4 + 0.6 + 1.1) / 3.0, abs=1e-5)
    assert both["landing_foot_yaw_deg"] == pytest.approx((6.0 + 3.0 + 9.0) / 3.0, rel=1e-3)
    assert metrics.pop(torch.tensor([0, 1])) == {}


def test_walk_metrics_keep_a_robot_whose_time_did_not_pass() -> None:
    """``dt``가 0인 로봇에는 서 있은 시간도 착지도 더하지 않는다(일부 로봇만 reset하는 갱신)."""
    metrics = WalkMetrics(2, "cpu")
    metrics.update(
        standing=torch.tensor([True, True]),
        base_height=torch.tensor([0.5, 0.5]),
        yaw_rate=torch.zeros(2),
        landed=torch.ones(2, 2, dtype=torch.bool),
        landing_speed=torch.full((2, 2), 0.7),
        foot_yaw=torch.zeros(2, 2),
        dt=torch.tensor([0.02, 0.0]),
    )
    assert set(metrics.pop(torch.tensor([0]))) == {
        "stand_height_m",
        "stand_yaw_rate_deg_s",
        "stand_yaw_drift_deg_s",
        "landing_speed_m_s",
        "landing_foot_yaw_deg",
    }
    assert metrics.pop(torch.tensor([1])) == {}


def _turn(
    metrics: WalkMetrics,
    yaw_rates_deg_s: list[float],
    standing: list[bool] | None = None,
    dt: list[float] | None = None,
) -> None:
    """한 step을 더한다. 로봇마다 ``yaw_rates_deg_s``(도/초, 왼쪽이 +)로 돌고 착지는 없다.

    ``standing``을 주지 않으면 모두 서 있고, ``dt``(초)를 주지 않으면 모두 0.02초가 흐른다.
    """
    count = len(yaw_rates_deg_s)
    metrics.update(
        standing=torch.tensor([True] * count if standing is None else standing),
        base_height=torch.full((count,), 0.5),
        yaw_rate=torch.deg2rad(torch.tensor(yaw_rates_deg_s)),
        landed=torch.zeros(count, 2, dtype=torch.bool),
        landing_speed=torch.zeros(count, 2),
        foot_yaw=torch.zeros(count, 2),
        dt=torch.tensor([0.02] * count if dt is None else dt),
    )


def test_yaw_drift_cancels_a_wobble_that_the_yaw_rate_keeps() -> None:
    """좌우로 같은 시간씩 흔들린 로봇은 회전 속도가 그대로이고, 한쪽으로 돈 속도는 0이다.

    ``stand_yaw_rate_deg_s``는 yaw 각속도의 크기를 평균하므로 흔들림까지 들어간다.
    ``stand_yaw_drift_deg_s``는 각속도 x dt를 부호 그대로 더하므로 흔들림이 상쇄되고, 천천히 한쪽으로
    도는 것만 남는다. 한쪽으로만 돈 로봇은 두 값이 같다(오른쪽으로 돌아도 크기이다).
    """
    metrics = WalkMetrics(2, "cpu")
    for step in range(50):  # 로봇 0은 step마다 +2, -2도/초를 번갈아, 로봇 1은 줄곧 -2도/초로 돈다
        _turn(metrics, [2.0 if step % 2 == 0 else -2.0, -2.0])
    wobbling = metrics.pop(torch.tensor([0]))
    turning = metrics.pop(torch.tensor([1]))
    assert wobbling["stand_yaw_rate_deg_s"] == pytest.approx(2.0, rel=1e-3)
    assert wobbling["stand_yaw_drift_deg_s"] == pytest.approx(0.0, abs=1e-6)
    assert turning["stand_yaw_rate_deg_s"] == pytest.approx(2.0, rel=1e-3)
    assert turning["stand_yaw_drift_deg_s"] == pytest.approx(2.0, rel=1e-3)


def test_yaw_drift_of_robots_turning_opposite_ways_does_not_cancel() -> None:
    """함께 꺼낸 로봇들의 한쪽으로 돈 각도는 로봇마다 크기를 낸 뒤에 더한다. 로봇끼리는 상쇄하지 않는다.

    한 로봇은 왼쪽으로, 다른 로봇은 오른쪽으로 초당 1도씩 돌았으면 둘 다 초당 1도로 돈 것이다. 꺼낸
    로봇의 합은 지워지고, 꺼내지 않은 로봇의 합은 남는다.
    """
    metrics = WalkMetrics(3, "cpu")
    for _ in range(50):  # 1초 동안 로봇 0은 +1, 로봇 1은 -1, 로봇 2는 +3도/초로 서 있는다
        _turn(metrics, [1.0, -1.0, 3.0])
    both = metrics.pop(torch.tensor([0, 1]))
    assert both["stand_yaw_drift_deg_s"] == pytest.approx(1.0, rel=1e-3)
    assert both["stand_yaw_rate_deg_s"] == pytest.approx(1.0, rel=1e-3)
    # 꺼낸 로봇 0의 합은 지워졌다. 이번에는 반대쪽으로 1초 돌아도 지난 합과 상쇄되지 않는다.
    for _ in range(50):
        _turn(metrics, [-1.0, 0.0, 0.0], standing=[True, False, False])
    assert metrics.pop(torch.tensor([0]))["stand_yaw_drift_deg_s"] == pytest.approx(1.0, rel=1e-3)
    # 꺼내지 않은 로봇 2의 합은 그대로 남아 있었다.
    assert metrics.pop(torch.tensor([2]))["stand_yaw_drift_deg_s"] == pytest.approx(3.0, rel=1e-3)


def test_yaw_drift_counts_only_standing_time() -> None:
    """한쪽으로 돈 속도는 서 있는 동안의 회전만 센다. 선 적이 없는 로봇에는 키가 없다.

    로봇 0은 1초 동안 초당 30도로 돌며 걸은 뒤 1초 동안 돌지 않고 서 있었다. 로봇 1은 초당 30도로
    도는 채로 시간이 흐르지 않은 갱신(dt 0)을 받은 뒤 1초 동안 초당 2도로 돌며 서 있었다. 로봇 2는
    걷기만 했다. ``stand_*`` 키 셋은 함께 들어가고 함께 빠진다.
    """
    metrics = WalkMetrics(3, "cpu")
    _turn(metrics, [0.0, 30.0, 0.0], dt=[0.0, 0.0, 0.0])  # 시간이 흐르지 않았다. 더하지 않는다.
    for _ in range(50):  # 로봇 0과 2는 걷고, 로봇 1은 서 있다
        _turn(metrics, [30.0, 2.0, 30.0], standing=[False, True, False])
    for _ in range(50):  # 로봇 0이 서고, 로봇 1과 2는 걷는다
        _turn(metrics, [0.0, 0.0, 30.0], standing=[True, False, False])
    walked_then_stood = metrics.pop(torch.tensor([0]))
    stood = metrics.pop(torch.tensor([1]))
    walked = metrics.pop(torch.tensor([2]))
    assert walked_then_stood["stand_yaw_drift_deg_s"] == pytest.approx(0.0, abs=1e-6)
    assert stood["stand_yaw_drift_deg_s"] == pytest.approx(2.0, rel=1e-3)
    stand_keys = {"stand_height_m", "stand_yaw_rate_deg_s", "stand_yaw_drift_deg_s"}
    assert set(walked_then_stood) == stand_keys and set(stood) == stand_keys
    assert "stand_yaw_drift_deg_s" not in walked and walked == {}


# --- 명령이 돌려주는 기록 -------------------------------------------------------------------


def test_command_reports_level_and_caps(training_env) -> None:
    """reset이 돌려주는 기록에 단계(1부터), 속도 상한 세 개, 종류별 좌우별 성공률이 늘 들어 있다.

    걷기 지표 다섯은 잰 것이 있을 때만 들어간다. 두 번째 reset은 그 사이에 잰 것이 없다.
    """
    command = training_env.unwrapped.command_manager.get_term("motion")
    command.reset(torch.arange(4))
    extras = command.reset(torch.arange(4))  # 두 번째 reset: 그 사이에 잰 것이 없다
    for key in (
        "keeper_level",
        "cap_ground",
        "cap_mid",
        "cap_high",
        "success/near_left",
        "success/ground_right",
        "success/high_left",
    ):
        assert key in extras
    assert extras["keeper_level"] == 1.0 and extras["cap_ground"] == 1.5
    assert extras["cap_mid"] == 3.5 and extras["cap_high"] == 3.5
    assert "stand_height_m" not in extras and "landing_speed_m_s" not in extras


def test_reported_level_caps_and_rates_follow_the_keeper_progress() -> None:
    """단계와 상한이 바뀌면 기록도 그 값이다. 성공률은 ``success_rates()``의 키와 값 그대로이다."""
    world = World(2)
    keeper = KeeperCfg(sight=BallSightCfg(**QUIET), progress=KeeperProgressCfg(window=4))
    command = world.command(keeper=keeper)
    progress = command.keeper.progress
    # 가까운 공 네 개가 끝났다: 왼쪽은 둘 중 하나, 오른쪽은 둘 다 성공이다.
    progress.record(
        kind=torch.full((4,), int(BallKind.NEAR)),
        side=torch.tensor([1.0, 1.0, -1.0, -1.0]),
        speed=torch.zeros(4),
        success=torch.tensor([True, False, True, True]),
    )
    progress.pin(2, {BallKind.GROUND: 4.0, BallKind.MID: 5.5, BallKind.HIGH: 6.0})
    log = command.reset(torch.arange(2))
    assert log["keeper_level"] == 3.0
    assert (log["cap_ground"], log["cap_mid"], log["cap_high"]) == (4.0, 5.5, 6.0)
    rates = {name: value for name, value in log.items() if name.startswith("success/")}
    assert rates == {f"success/{name}": rate for name, rate in progress.success_rates().items()}
    assert len(rates) == 10
    assert rates["success/near_left"] == 0.5 and rates["success/near_right"] == 1.0
    assert rates["success/high_left"] == 0.0  # 아직 계산한 적이 없는 값


# --- 명령의 갱신이 재는 값: 서 있는 자세 ----------------------------------------------------


def test_reset_reports_the_height_of_a_robot_that_stood() -> None:
    """``command.arrived``로 서 있은 step들 뒤의 reset이 그 로봇의 몸통 높이와 회전 속도를 돌려준다.

    높이는 ``base_height`` 보상처럼 발밑 땅에서 잰다. 걷는 로봇에게는 두 값이 없다.
    """
    world = World(2)
    command = world.command()
    # 로봇 0은 0 0 0을 받아 서고, 로봇 1은 3 m 앞의 목표로 걷는다.
    command.set_goal_error(torch.tensor([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]]))
    world.ground[0, :, 2] = 0.03  # 로봇 0의 발밑 땅은 3 cm 높다.
    world.robot.root_link_pos_w[0, 2] = 0.53
    world.robot.root_com_ang_vel_b[:, 2] = -math.radians(3.0)  # 둘 다 초당 3도로 오른쪽으로 돈다.
    world.step(command, seconds=1.0)
    assert command.arrived.tolist() == [True, False]
    stood = command.reset(torch.tensor([0]))
    walked = command.reset(torch.tensor([1]))
    assert stood["stand_height_m"] == pytest.approx(0.50, abs=1e-5)
    assert stood["stand_yaw_rate_deg_s"] == pytest.approx(3.0, rel=1e-3)
    assert stood["stand_yaw_drift_deg_s"] == pytest.approx(3.0, rel=1e-3)  # 한쪽으로만 돌았다
    assert "stand_height_m" not in walked and "stand_yaw_rate_deg_s" not in walked
    assert "stand_yaw_drift_deg_s" not in walked
    # 꺼낸 값은 지워진다. 새 episode에서 잰 것이 없으면 키가 없다.
    assert "stand_height_m" not in command.reset(torch.tensor([0]))


def test_standing_robots_report_their_real_height_and_turning(training_env) -> None:
    """실제 환경에서 0 0 0을 받아 서 있은 step들 뒤의 reset이 그 로봇들의 몸통 높이와 회전 속도를 돌려준다.

    높이는 ``base_height`` 보상이 읽는 것과 같다: 몸통의 world 높이에서 높이 센서가 잰 발밑 땅의 높이를
    뺀 값이다. 보상과 명령은 그 step의 높이 센서를 새로 읽기 전에 계산되므로, 땅의 높이는 지난 step에
    잰 것이다. 회전은 두 값이다: yaw 각속도 크기의 평균(``stand_yaw_rate_deg_s``)과, 로봇마다 부호
    그대로 더한 양의 크기로 낸 한쪽으로 돈 속도(``stand_yaw_drift_deg_s``).
    """
    env = training_env.unwrapped
    env.reset(seed=5)
    command, robot = env.command_manager.get_term("motion"), env.scene["robot"]
    command.set_goal_error(torch.zeros((4, 3)))
    assert command.arrived.all()
    scanner = SceneEntityCfg("height_scanner")
    height, turning, turned, steps = torch.zeros(4), torch.zeros(4), torch.zeros(4), 25
    for _ in range(steps):
        ground = terrain_height(env, scanner).squeeze(-1).clone()
        _, _, terminated, timeout, _ = env.step(torch.zeros((4, 21)))
        assert command.arrived.all() and not (terminated | timeout).any()
        height += robot.data.root_link_pos_w[:, 2] - ground
        turning += robot.data.root_com_ang_vel_b[:, 2].abs()
        turned += robot.data.root_com_ang_vel_b[:, 2]  # 부호 그대로: 로봇마다 한쪽으로 돈 양
    log = command.reset(torch.arange(4))
    assert 0.4 < log["stand_height_m"] < 0.6
    assert log["stand_height_m"] == pytest.approx(height.sum().item() / (4 * steps), abs=1e-5)
    expected_turning = math.degrees(turning.sum().item() / (4 * steps))
    assert log["stand_yaw_rate_deg_s"] == pytest.approx(expected_turning, rel=1e-3)
    # 한쪽으로 돈 속도는 로봇마다 낸 크기의 합을 서 있은 시간의 합으로 나눈 값이다(step의 길이는 같다).
    expected_drift = math.degrees(turned.abs().sum().item() / (4 * steps))
    assert log["stand_yaw_drift_deg_s"] == pytest.approx(expected_drift, rel=1e-3, abs=1e-4)
    # 놓인 뒤 몸통이 좌우로 흔들리므로 한쪽으로 돈 속도가 더 작다. 부호를 잃은 값이면 위에서 걸린다.
    assert expected_drift < expected_turning


# --- 명령의 갱신이 재는 값: 착지 ------------------------------------------------------------


def _walk(world: World) -> WalkGoalCommand:
    """모든 로봇이 3 m 앞의 목표로 걷는 명령을 만든다. 신호는 0이다.

    두 발로 땅을 디딘 채 한 step을 보낸 뒤이다. 이번 episode에 땅을 디딘 적이 있는 발의 착지만 세기
    때문이다.
    """
    command = world.command()
    command.set_goal_error(torch.tensor([[3.0, 0.0, 0.0]]).repeat(world.count, 1))
    world.step(command)
    return command


def _swing(
    world: World, command: WalkGoalCommand, speeds: tuple[float, ...], robots=slice(None)
) -> None:
    """``robots``의 왼발이 땅에서 떨어져 step마다 ``speeds``(m/s)로 내려오게 한다. 아직 닿지 않는다."""
    for speed in speeds:
        world.feet_contact[robots, LEFT] = 0.0
        world.robot.body_link_lin_vel_w[robots, LEFT, 2] = -speed
        world.step(command)


def _touch(world: World, speed: float, robots=slice(None)) -> None:
    """``robots``의 왼발을 땅에 닿게 한다. 닿은 step의 발은 이미 ``speed``(m/s)로 느려져 있다."""
    world.feet_contact[robots, LEFT, :, 2] = 50.0
    world.robot.body_link_lin_vel_w[robots, LEFT, 2] = -speed


def test_landings_count_only_without_the_signal_and_use_the_speed_before_contact() -> None:
    """신호가 0인 로봇의 착지는 닿기 직전 step의 하강 속도로 들어가고, 신호가 1인 로봇의 착지는 세지 않는다.

    두 로봇의 왼발은 똑같이 움직인다: 0.3, 0.6 m/s로 내려오다가 닿고, 닿은 step에는 0.05 m/s이다.
    걷기의 착지 벌점처럼 부드럽게 기억한 값(0.19 m/s)도, 닿은 step의 값(0.05 m/s)도 아니어야 한다.
    발 각도는 닿은 step에 몸통에서 돌아가 있는 각도의 크기이다.
    """
    world = World(2)
    command = _walk(world)
    # 로봇 1에는 가까운 공을 주어 신호를 켠다.
    command.set_ball(torch.tensor([[0.6, 0.0]]), torch.zeros(1), env_ids=torch.tensor([1]))
    assert command.keeper.active.tolist() == [False, True]
    _swing(world, command, (0.3, 0.6))
    _touch(world, speed=0.05)
    world.robot.body_link_quat_w[:, LEFT] = quat_from_yaw(torch.tensor(math.radians(-10.0)))
    world.step(command)
    assert command.keeper.active.tolist() == [False, True]
    walking = world.reset(command, torch.tensor([0]))
    keeping = world.reset(command, torch.tensor([1]))
    assert walking["landing_speed_m_s"] == pytest.approx(0.6)
    assert walking["landing_foot_yaw_deg"] == pytest.approx(10.0, rel=1e-3)
    assert "landing_speed_m_s" not in keeping and "landing_foot_yaw_deg" not in keeping


def test_updates_without_time_do_not_touch_the_landing_memory() -> None:
    """시간이 흐르지 않은 갱신은 착지를 세지 않고, 착지를 찾는 기억도 바꾸지 않는다.

    로봇 0의 왼발이 0.6 m/s로 내려오는 중에 직접 준 목표(dt 0)와 다른 로봇만 reset하는 갱신(dt 0)이
    온다. 그 사이에 발이 닿았더라도, 착지는 시간이 흐른 다음 갱신에서 떠 있던 step의 속도로 센다.
    """
    world = World(2)
    command = _walk(world)
    _swing(world, command, (0.6,))
    _touch(world, speed=0.05)
    command.set_goal_error(torch.tensor([[3.0, 0.0, 0.0]]), torch.tensor([0]))
    command.reset(torch.tensor([1]))
    command.compute(0.0, torch.tensor([1]))
    assert command.walk_metrics.pop(torch.tensor([0])) == {}
    world.step(command)
    assert world.reset(command, torch.tensor([0]))["landing_speed_m_s"] == pytest.approx(0.6)


def test_a_robot_reset_onto_the_ground_does_not_log_a_landing_on_the_next_step() -> None:
    """reset한 로봇의 착지 기억은 지워진다. 발이 뜬 채 끝난 episode 뒤에 땅에 놓인 로봇의 접촉은 착지가 아니다.

    환경은 reset한 로봇의 접촉 기록을 0으로 지우고, 그 로봇에만 dt 0을 주어 명령을 갱신한다. reset한
    로봇의 발은 새 episode에서 아직 땅을 디딘 적이 없으므로, 다음 step의 접촉은 세지 않는다(reset이
    발의 표시와 착지 기억을 지운다). reset하지 않은 로봇의 착지는 그대로 센다.

    dt 0인 갱신이 착지를 찾는 기억을 바꾸지 않는 까닭은 이 접촉 때문이 아니다. dt가 0인 로봇의
    상태는 바꾸지 않는다는 규칙이고, 바꾸면 reset되지 않았는데 dt가 0인 로봇의 착지가 세어지지 않은
    채 사라진다(``test_updates_without_time_do_not_touch_the_landing_memory``가 본다).
    """
    world = World(2)
    command = _walk(world)
    _swing(world, command, (0.6,))
    world.feet_contact[1] = 0.0  # 로봇 1이 넘어져 reset된다. 환경이 접촉 기록을 지운다.
    world.reset(command, torch.tensor([1]))
    world.feet_contact[1, :, :, 2] = 50.0  # 새로 놓인 로봇의 두 발이 땅에 닿아 있다.
    _touch(world, speed=0.05, robots=0)
    world.step(command)
    assert "landing_speed_m_s" not in world.reset(command, torch.tensor([1]))
    assert world.reset(command, torch.tensor([0]))["landing_speed_m_s"] == pytest.approx(0.6)


def test_the_first_contact_of_an_episode_is_not_a_landing() -> None:
    """발이 뜬 채로 놓인 로봇이 처음 땅에 닿는 것은 착지가 아니다. 한 번 디딘 발의 착지부터 센다.

    환경은 로봇을 두 발이 땅에서 떨어진 높이에 놓는다. 놓인 뒤 처음 닿는 것은 걸음의 착지가 아니므로
    걷기 지표에 넣지 않는다. 디딘 적이 있는지는 발마다 따로 본다: 왼발이 디딘 뒤에도 오른발이 처음
    닿는 것은 세지 않는다. reset하지 않은 로봇의 착지는 그대로 센다.
    """
    world = World(2)
    command = _walk(world)
    world.feet_contact[1] = 0.0  # 로봇 1이 reset되어 두 발이 뜬 채로 놓인다.
    world.reset(command, torch.tensor([1]))
    # 두 로봇의 왼발이 0.6 m/s로 내려와 닿는다. 로봇 1에게는 이번 episode의 첫 접촉이다.
    _swing(world, command, (0.6,))
    _touch(world, speed=0.05)
    world.step(command)
    # 로봇 1의 왼발이 다시 떨어져 0.4 m/s로 내려와 닿는다. 같은 step에 오른발은 0.9 m/s로 처음 닿는다.
    world.robot.body_link_lin_vel_w[1, RIGHT, 2] = -0.9
    _swing(world, command, (0.4,), robots=1)
    _touch(world, speed=0.05, robots=1)
    world.feet_contact[1, RIGHT, :, 2] = 50.0
    world.step(command)
    assert world.reset(command, torch.tensor([1]))["landing_speed_m_s"] == pytest.approx(0.4)
    assert world.reset(command, torch.tensor([0]))["landing_speed_m_s"] == pytest.approx(0.6)


def test_updates_without_time_do_not_mark_a_foot_as_stepped() -> None:
    """시간이 흐르지 않은 갱신에서 본 접촉은 "땅을 디딘 적이 있다"로 적지 않는다.

    뜬 채로 놓인 로봇 1의 발에 접촉이 보이는 동안 다른 로봇만 reset하는 갱신(dt 0)이 온다. 로봇 1의
    기억은 그대로여야 하므로, 그 뒤에 시간이 흐르며 왼발이 처음 닿는 것은 여전히 착지가 아니다.
    """
    world = World(2)
    command = _walk(world)
    world.feet_contact[1] = 0.0  # 로봇 1이 reset되어 두 발이 뜬 채로 놓인다.
    world.reset(command, torch.tensor([1]))
    world.feet_contact[1, :, :, 2] = 50.0
    command.reset(torch.tensor([0]))
    command.compute(0.0, torch.tensor([0]))  # 로봇 0만 reset하는 갱신: 로봇 1의 dt도 0이다.
    _swing(world, command, (0.6,), robots=1)
    _touch(world, speed=0.05, robots=1)
    world.step(command)
    assert "landing_speed_m_s" not in world.reset(command, torch.tensor([1]))


def _signal_on(command: WalkGoalCommand, robot: int) -> None:
    """``robot``에게 가까운 공을 주어 신호를 1로 켠다."""
    command.set_ball(torch.tensor([[0.6, 0.0]]), torch.zeros(1), env_ids=torch.tensor([robot]))


def _signal_off(command: WalkGoalCommand, robot: int) -> None:
    """``robot``에게 3 m 앞의 걷기 목표를 직접 주어 이벤트를 끝낸다. 신호가 0이 된다."""
    command.set_goal_error(torch.tensor([[3.0, 0.0, 0.0]]), torch.tensor([robot]))


def test_a_foot_in_the_air_during_the_signal_does_not_log_its_first_touchdown() -> None:
    """신호가 1인 동안 떠 있던 발이 신호가 0이 된 뒤에 닿는 것은 걸음의 착지가 아니다. 그다음 착지부터 센다.

    점프나 킥의 이벤트가 공중에서 끝나면 그 발은 신호 0에서 땅에 닿는다. 두 로봇의 왼발은 똑같이
    움직이고(0.3, 0.6 m/s로 내려오다가 닿는다), 로봇 1만 발이 떠 있는 동안 신호가 1이었다. 로봇 1의 그
    착지는 세지 않고, 한 번 닿은 뒤 다시 떨어졌다가 0.4 m/s로 닿는 것은 센다. 신호가 줄곧 0이던 로봇
    0의 착지는 그대로 센다.
    """
    world = World(2)
    command = _walk(world)
    _signal_on(command, robot=1)
    _swing(world, command, (0.3, 0.6))  # 로봇 1의 왼발은 신호가 1인 step에 떠 있다.
    assert command.keeper.active.tolist() == [False, True]
    _signal_off(command, robot=1)  # 발이 닿기 전에 이벤트가 끝난다.
    _touch(world, speed=0.05)
    world.step(command)
    assert not command.keeper.active.any()  # 두 로봇 모두 신호 0에서 닿았다.
    _swing(world, command, (0.4,), robots=1)
    _touch(world, speed=0.05, robots=1)
    world.step(command)
    assert not command.keeper.active.any()
    assert world.reset(command, torch.tensor([1]))["landing_speed_m_s"] == pytest.approx(0.4)
    assert world.reset(command, torch.tensor([0]))["landing_speed_m_s"] == pytest.approx(0.6)


def test_a_foot_on_the_ground_during_the_signal_logs_its_first_landing_afterwards() -> None:
    """신호가 1인 동안 땅에 있던 발은 표시가 남는다. 신호가 0이 된 뒤 그 발의 첫 착지부터 센다.

    신호가 1인 step마다 두 발이 땅에 있었고, 신호가 0이 된 바로 다음 step에 왼발이 떨어진다. 신호가
    1이었다는 것만으로 표시를 지우면 이 착지(0.6 m/s)가 빠진다.
    """
    world = World(1)
    command = _walk(world)
    _signal_on(command, robot=0)
    for _ in range(3):
        world.step(command)
        assert command.keeper.active.all()
    _signal_off(command, robot=0)
    _swing(world, command, (0.6,))
    _touch(world, speed=0.05)
    world.step(command)
    assert not command.keeper.active.any()
    assert world.reset(command, torch.tensor([0]))["landing_speed_m_s"] == pytest.approx(0.6)


def test_updates_without_time_do_not_clear_the_mark_of_a_foot_in_the_air() -> None:
    """시간이 흐르지 않은 갱신에서는 신호가 1이고 발이 떠 있어도 "땅을 디딘 적이 있다"는 표시를 지우지 않는다.

    로봇 1의 왼발은 신호 0에서 떨어졌다. 그 뒤 신호가 켜지고, 다른 로봇만 reset하는 갱신(dt 0)이 온
    다음 신호가 다시 꺼진다. 시간이 흐른 step 가운데 신호가 1인 채 발이 떠 있던 step은 없으므로, 그
    착지(0.6 m/s)는 걸음의 착지로 센다.
    """
    world = World(2)
    command = _walk(world)
    _swing(world, command, (0.6,), robots=1)
    _signal_on(command, robot=1)
    command.reset(torch.tensor([0]))
    command.compute(0.0, torch.tensor([0]))  # 로봇 0만 reset하는 갱신: 로봇 1의 dt도 0이다.
    assert command.keeper.active.tolist() == [False, True]
    _signal_off(command, robot=1)
    _touch(world, speed=0.05, robots=1)
    world.step(command)
    assert not command.keeper.active.any()
    assert world.reset(command, torch.tensor([1]))["landing_speed_m_s"] == pytest.approx(0.6)


def test_the_drop_after_a_reset_is_not_a_walking_landing(training_env) -> None:
    """실제 환경에서 reset 뒤 발이 처음 땅에 닿는 것은 걷기 지표의 착지가 아니다.

    환경은 로봇을 몸통 높이 0.58 m에, 두 발이 땅에서 떨어진 채로 놓는다. 0 0 0을 받아 서 있기만 해도
    몇 step 뒤에 발이 땅에 떨어진다(로봇마다 처음 닿은 발 가운데 빠른 쪽이 0.6~1.1 m/s [실측]). 걷지
    않은 로봇에게 이 속도가 착지로 기록되면 안 된다. 한 번 디딘 발이 다시 떨어졌다가 닿는 것(놓인 뒤의
    흔들림)은 착지이고, 닿기 직전 step의 하강 속도로 들어간다. 로봇의 움직임은 실행마다 조금씩
    다르므로, 어느 발이 언제 닿는지는 접촉 센서를 직접 읽어 따라간다.
    """
    env = training_env.unwrapped
    env.reset(seed=5)
    command, robot = env.command_manager.get_term("motion"), env.scene["robot"]
    command.set_goal_error(torch.zeros((4, 3)))
    feet = robot.find_bodies(("left_foot_link", "right_foot_link"), preserve_order=True)[0]
    touching = feet_contact_mask(env, "feet_ground", 1.0)
    assert not touching.any()  # 환경은 reset한 로봇의 접촉 기록을 비운다.
    stepped = torch.zeros_like(touching)  # 이번 episode에 땅을 디딘 적이 있는 발
    drop_speed = torch.zeros(4)  # 로봇마다, 처음 닿은 발 가운데 가장 빠른 것의 하강 속도
    again, again_speed = torch.zeros(4), torch.zeros(4)  # 디딘 발이 다시 닿은 횟수와 그 속도의 합
    for _ in range(12):
        falling = -robot.data.body_link_lin_vel_w[:, feet, 2].clone()  # 닿기 직전 step의 하강 속도
        was_touching = touching
        _, _, terminated, timeout, _ = env.step(torch.zeros((4, 21)))
        assert not (terminated | timeout).any() and not command.keeper.active.any()
        touching = feet_contact_mask(env, "feet_ground", 1.0)
        landed = touching & ~was_touching
        first, repeated = landed & ~stepped, landed & stepped
        drop_speed = torch.maximum(drop_speed, torch.where(first, falling, 0.0).amax(dim=-1))
        again += repeated.sum(dim=-1)
        again_speed += torch.where(repeated, falling, 0.0).sum(dim=-1)
        stepped |= touching
    assert (drop_speed > 0.3).all()  # 네 로봇 모두 이 동안에 0.3 m/s보다 빠르게 땅에 떨어졌다.
    for index in range(4):
        log = command.reset(torch.tensor([index]))
        if again[index] > 0:
            expected = (again_speed[index] / again[index]).item()
            assert log["landing_speed_m_s"] == pytest.approx(expected, abs=1e-5)
        else:
            assert "landing_speed_m_s" not in log and "landing_foot_yaw_deg" not in log


def test_feet_landing_can_leave_some_robots_untouched() -> None:
    """``FeetLanding``에 볼 로봇을 주면, 나머지 로봇은 착지로 세지 않고 기억(접촉, 속도)도 그대로 둔다.

    건너뛴 로봇의 착지는 사라지지 않는다. 다음에 볼 때 떠 있던 step의 속도와 함께 착지로 나온다.
    """
    world = World(2)
    env, feet = world.env, FeetLanding(world.env)
    world.feet_contact[:, LEFT] = 0.0
    assert not feet.landed(env, "feet_ground", 1.0).any()
    feet.remember(torch.tensor([[-0.6, 0.0], [-0.6, 0.0]]))
    smoothed = feet.falling_speed.clone()

    world.feet_contact[:, LEFT, :, 2] = 50.0
    only_first = torch.tensor([True, False])
    landed = feet.landed(env, "feet_ground", 1.0, rows=only_first)
    assert landed.tolist() == [[True, False], [False, False]]
    feet.remember(torch.tensor([[-0.05, 0.0], [-0.05, 0.0]]), rows=only_first)
    assert feet.last_falling_speed[:, LEFT].tolist() == pytest.approx([0.05, 0.6])
    assert torch.equal(feet.falling_speed[1], smoothed[1])
    assert not torch.equal(feet.falling_speed[0], smoothed[0])
    assert feet.landed(env, "feet_ground", 1.0).tolist() == [[False, False], [True, False]]
