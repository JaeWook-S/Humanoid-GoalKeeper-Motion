"""goalkeeper 슛 검사: 출발 속도, 예측 통과점, 골라인까지의 시간, 실점 판정, 막을 수 있는 범위,
뽑은 슛."""

import math

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper.mdp.shots import (
    GoalMouth,
    ShotCfg,
    crossed_goal,
    flight_velocity,
    ground_launch_speed,
    on_target,
    predict_crossing,
    reach,
    sample_shots,
    time_to_goal_line,
)


def _goal(n=1, width=2.4, height=1.6):
    """골라인이 x = -0.5에 있고 경기장이 +x 쪽인 골문."""
    return GoalMouth(
        torch.tensor([[-0.5, 0.0]]).repeat(n, 1),
        torch.zeros(n),
        torch.full((n,), width),
        torch.full((n,), height),
    )


def test_launch_speeds() -> None:
    """땅볼의 출발 속도는 구르는 저항만큼 빠르고, 뜬 공의 수직 속도는 통과 높이에 맞는다."""
    launch = ground_launch_speed(torch.tensor([3.0]), torch.tensor([5.0]))
    assert launch.item() == pytest.approx(math.sqrt(12.0))
    vxy, vz = flight_velocity(
        torch.tensor([4.0]), torch.tensor([0.5]), torch.tensor([0.1]), torch.tensor([0.6])
    )
    assert vxy.item() == pytest.approx(4.0) and vz.item() == pytest.approx(1.0 + 9.81 * 0.25)


def test_crossing_of_rolling_and_flying_balls() -> None:
    """구르는 공과 뜬 공이 로봇 면을 지나는 좌우 위치, 높이, 남은 시간."""
    radius = torch.tensor([0.103])
    robot = torch.zeros(1, 2)
    roll = predict_crossing(
        torch.tensor([[3.0, 0.2, 0.103]]), torch.tensor([[-3.0, 0.0, 0.0]]), robot, radius
    )
    assert (
        roll.valid.all()
        and roll.lateral.item() == pytest.approx(0.2)
        and roll.height.item() == pytest.approx(0.103)
    )
    # 구르는 저항 포함
    assert roll.time.item() == pytest.approx((3.0 - math.sqrt(9.0 - 1.8)) / 0.3, abs=1e-3)
    fly = predict_crossing(
        torch.tensor([[2.0, 0.0, 0.5]]), torch.tensor([[-4.0, 0.0, 2.0]]), robot, radius
    )
    assert fly.time.item() == pytest.approx(0.5) and fly.height.item() == pytest.approx(
        0.5 + 1.0 - 4.905 * 0.25, abs=1e-3
    )
    drop = predict_crossing(
        torch.tensor([[2.0, 0.0, 0.5]]), torch.tensor([[-4.0, 0.0, 1.0]]), robot, radius
    )
    assert drop.height.item() == pytest.approx(0.103)  # 먼저 땅에 떨어지면 땅볼로 본다
    away = predict_crossing(
        torch.tensor([[2.0, 0.0, 0.1]]), torch.tensor([[3.0, 0.0, 0.0]]), robot, radius
    )
    slow = predict_crossing(
        torch.tensor([[2.0, 0.0, 0.1]]), torch.tensor([[-0.4, 0.0, 0.0]]), robot, radius
    )
    assert not away.valid.any() and not slow.valid.any()


def test_goal_crossing() -> None:
    """골문 면을 폭과 높이 안에서 안쪽으로 지나야 실점이고, 골문으로 가는 길만 on_target이다."""
    goal = _goal()
    inside = crossed_goal(torch.tensor([[-0.4, 0.5, 0.3]]), torch.tensor([[-0.6, 0.5, 0.3]]), goal)
    wide = crossed_goal(torch.tensor([[-0.4, 1.3, 0.3]]), torch.tensor([[-0.6, 1.3, 0.3]]), goal)
    over = crossed_goal(torch.tensor([[-0.4, 0.0, 1.7]]), torch.tensor([[-0.6, 0.0, 1.7]]), goal)
    outward = crossed_goal(torch.tensor([[-0.6, 0.0, 0.3]]), torch.tensor([[-0.4, 0.0, 0.3]]), goal)
    assert inside.all() and not wide.any() and not over.any() and not outward.any()
    assert on_target(torch.tensor([[3.0, 0.0, 0.1]]), torch.tensor([[-3.0, 0.5, 0.0]]), goal).all()
    assert not on_target(
        torch.tensor([[3.0, 0.0, 0.1]]), torch.tensor([[-3.0, 2.0, 0.0]]), goal
    ).any()


def test_time_to_goal_line() -> None:
    """골라인까지 남은 시간: 구르는 공은 구르는 저항을 넣고, 못 닿는 공은 inf, 뜬 공은 거리 / 수평 속도."""
    goal = _goal()
    on_ground = torch.tensor([[3.0, 0.4, 0.103]])
    # 구르는 공. 골라인(x = -0.5)까지 3.5 m이고 남은 시간은 3.5 = 3 t - 0.15 t^2의 작은 해이다.
    roll = time_to_goal_line(on_ground, torch.tensor([[-3.0, 0.0, 0.0]]), goal)
    assert roll.item() == pytest.approx((3.0 - math.sqrt(9.0 - 0.6 * 3.5)) / 0.3, abs=1e-4)
    # 비스듬히 구르는 공. 거리와 속도는 공이 가는 길을 따라 잰다.
    speed = math.hypot(3.0, 0.5)
    path = 3.5 * speed / 3.0
    slant = time_to_goal_line(on_ground, torch.tensor([[-3.0, 0.5, 0.0]]), goal)
    assert slant.item() == pytest.approx((speed - math.sqrt(speed**2 - 0.6 * path)) / 0.3, abs=1e-4)
    # 1 m/s로 구르는 공은 1 / 0.6 = 1.67 m를 가서 멈춘다. 3.5 m 앞의 골라인에 닿지 못한다.
    stop = time_to_goal_line(on_ground, torch.tensor([[-1.0, 0.0, 0.0]]), goal)
    assert stop.item() == math.inf
    # 골대에서 멀어지는 공
    away = time_to_goal_line(on_ground, torch.tensor([[3.0, 0.0, 0.0]]), goal)
    assert away.item() == math.inf
    # 뜬 공. 2 m를 4 m/s로 간다. 그때 높이가 0.5 + 1.0 - 4.905 x 0.25 = 0.27 m여서 아직 떠 있다.
    fly = time_to_goal_line(torch.tensor([[1.5, 0.0, 0.5]]), torch.tensor([[-4.0, 0.0, 2.0]]), goal)
    assert fly.item() == pytest.approx(2.0 / 4.0)


def test_on_target_margin() -> None:
    """margin만큼 골문을 넓혀서 본다. 길만 보고, 공이 골라인에 닿는지는 보지 않는다."""
    goal = _goal()
    velocity = torch.tensor([[-3.0, 0.0, 0.0]])
    outside = torch.tensor([[3.0, 1.4, 0.103]])  # 골대 기둥(y = 1.2)에서 0.2 m 바깥을 지나는 길
    assert not on_target(outside, velocity, goal, margin=0.0).any()
    assert on_target(outside, velocity, goal, margin=0.3).all()
    mouth = torch.tensor([[3.0, 0.5, 0.103]])  # 골문 안을 지나는 길
    assert on_target(mouth, velocity, goal, margin=0.0).all()
    assert on_target(mouth, velocity, goal, margin=0.3).all()
    # 골문으로 가는 길이면 골라인 앞에서 멈출 공도 True이다. 닿는지는 time_to_goal_line이 본다.
    slow = torch.tensor([[-1.0, 0.0, 0.0]])
    assert on_target(mouth, slow, goal).all()
    assert time_to_goal_line(mouth, slow, goal).item() == math.inf


def test_reach() -> None:
    """막을 수 있는 좌우 범위: 반응 시간까지는 서서 닿는 폭, 그 뒤로는 옆으로 가는 만큼 넓어진다."""
    cfg = ShotCfg()
    assert reach(torch.tensor([2]), torch.tensor([0.25]), cfg).item() == pytest.approx(0.15)
    assert reach(torch.tensor([2]), torch.tensor([1.25]), cfg).item() == pytest.approx(0.15 + 0.5)
    assert reach(torch.tensor([3]), torch.tensor([0.1]), cfg).item() == pytest.approx(0.25)


def test_sampled_shots_are_on_target_and_reachable() -> None:
    """뽑은 슛은 모두 골문 안으로 향하고 좌우가 막을 수 있는 범위 안이다(Review Focus 5)."""
    torch.manual_seed(0)
    n = 2000
    cfg = ShotCfg()
    goal = _goal(n)
    radius = torch.full((n,), 0.103)
    for kind, speed in ((2, 1.5), (2, 8.0), (3, 3.0), (3, 8.0), (4, 6.0)):
        shots = sample_shots(
            torch.zeros(n, 2),
            goal,
            torch.full((n,), kind),
            torch.full((n,), speed),
            torch.full((n,), 1.5),
            1.0,
            torch.zeros(n, dtype=torch.bool),
            radius,
            cfg,
        )
        assert on_target(shots.position, shots.velocity, goal).all()
        crossing = predict_crossing(shots.position, shots.velocity, torch.zeros(n, 2), radius)
        assert crossing.valid.all()
        limit = reach(torch.full((n,), kind), shots.time_left, cfg)
        assert (crossing.lateral.abs() <= limit + 1e-3).all()
        # 좌우 반반
        assert (shots.lateral > 0).float().mean().item() == pytest.approx(0.5, abs=0.05)
        if kind == 3:
            assert ((crossing.height >= 0.3 - 1e-3) & (crossing.height <= 0.9 + 1e-3)).all()
        if kind == 4:
            assert ((crossing.height >= 0.9 - 1e-3) & (crossing.height <= 1.2 + 1e-3)).all()


def test_flying_shots_start_at_or_above_the_ball_radius() -> None:
    """뜬 공은 공 반지름보다 낮은 곳에서 출발하지 않고, 통과 높이는 뽑은 범위 그대로이다."""
    torch.manual_seed(0)
    n = 2000
    goal = _goal(n)
    radius = torch.full((n,), 0.113)  # 가장 큰 공. 출발 높이의 아래쪽 0.1 m보다 크다
    for kind, speed, low, high in ((3, 3.0, 0.3, 0.9), (4, 6.0, 0.9, 1.2)):
        shots = sample_shots(
            torch.zeros(n, 2),
            goal,
            torch.full((n,), kind),
            torch.full((n,), speed),
            torch.full((n,), 1.5),
            1.0,
            torch.zeros(n, dtype=torch.bool),
            radius,
            ShotCfg(),
        )
        assert (shots.position[:, 2] >= radius).all()
        assert shots.position[:, 2].max() > 0.35  # 위쪽은 그대로 0.4 m까지 뽑는다
        crossing = predict_crossing(shots.position, shots.velocity, torch.zeros(n, 2), radius)
        assert crossing.valid.all()
        assert ((crossing.height >= low - 1e-3) & (crossing.height <= high + 1e-3)).all()


def _goal_line_y(position: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
    """``_goal``의 골라인(x = -0.5)을 공이 지나는 점의 y. 골문 중앙이 0이고 기둥이 폭의 절반이다."""
    time = (position[:, 0] + 0.5) / -velocity[:, 0]
    return position[:, 1] + velocity[:, 1] * time


def test_anywhere_shots_ignore_reach() -> None:
    """골문 안 아무 곳으로 가는 슛은 막을 수 있는 범위를 넘어도 되지만 골문 안으로는 향한다."""
    torch.manual_seed(0)
    n = 2000
    goal = _goal(n)
    radius = torch.full((n,), 0.103)
    shots = sample_shots(
        torch.zeros(n, 2),
        goal,
        torch.full((n,), 2),
        torch.full((n,), 8.0),
        torch.full((n,), 1.5),
        1.0,
        torch.ones(n, dtype=torch.bool),
        radius,
        ShotCfg(),
    )
    assert on_target(shots.position, shots.velocity, goal).all()
    crossing = predict_crossing(shots.position, shots.velocity, torch.zeros(n, 2), radius)
    assert crossing.lateral.abs().max() > 0.6

    # 로봇이 골문 중앙에서 옆으로 0.6 m 벗어나 서 있어도 로봇이 아니라 골문 안의 점을 겨눈다.
    robot = torch.tensor([[0.0, 0.6]]).repeat(n, 1)
    for kind, speed in ((2, 8.0), (3, 3.0), (4, 6.0)):
        shots = sample_shots(
            robot,
            goal,
            torch.full((n,), kind),
            torch.full((n,), speed),
            torch.full((n,), 1.5),
            1.0,
            torch.ones(n, dtype=torch.bool),
            radius,
            ShotCfg(),
        )
        assert on_target(shots.position, shots.velocity, goal).all()
        aimed = _goal_line_y(shots.position, shots.velocity)
        # 공 전체가 기둥 안쪽이다: 공 중심이 기둥(1.2 m)에서 반지름보다 가깝지 않다.
        assert (aimed.abs() <= 1.2 - 0.103 + 1e-3).all()
        # 고르게 간다: 골문의 왼쪽 절반과 오른쪽 절반에 반반, 양쪽 기둥 가까이까지,
        # 가운데 절반(겨누는 폭 ±1.097 m의 절반인 ±0.55 m)에 절반.
        assert (aimed > 0).float().mean().item() == pytest.approx(0.5, abs=0.05)
        assert aimed.min() < -0.9 and aimed.max() > 0.9
        assert (aimed.abs() < 0.55).float().mean().item() == pytest.approx(0.5, abs=0.05)
        # 돌려주는 좌우는 그 길이 로봇 면을 지나는 곳이다.
        crossing = predict_crossing(shots.position, shots.velocity, robot, radius)
        assert crossing.valid.all()
        assert torch.allclose(crossing.lateral, shots.lateral, atol=1e-3)
