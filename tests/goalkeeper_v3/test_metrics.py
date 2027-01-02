"""tensorboard에 남기는 값 검사(docs/PLAN_V3.md 9장)."""

import math

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.metrics import KeeperMetrics
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import Aim

from .world import DT, World


def _measured(count: int = 1) -> tuple[World, KeeperMetrics]:
    """step마다 기록을 더하는 가짜 환경."""
    world = World(count)
    metrics = KeeperMetrics(world.env, world.entity, world.keeper)
    world.after_step = lambda: metrics.update(torch.full((count,), DT))
    return world, metrics


def _ended(world: World):
    """첫 로봇의 이벤트가 끝났는가."""
    return lambda: bool(world.keeper.ended[0])


def test_nothing_measured_leaves_no_keys() -> None:
    """잰 것이 없으면 키가 없고, 꺼낸 기록은 지워진다."""
    world, metrics = _measured()
    world.ball_at(0.4, 0.0)
    world.run(0.2)
    assert metrics.pop(world.everyone) == {}
    world.strike(3.0)
    world.run(1.0, until=_ended(world))
    assert metrics.pop(world.everyone) == {"kick_toe": 1.0, "kick_inside": 0.0, "kick_outside": 0.0}
    assert metrics.pop(world.everyone) == {}


@pytest.mark.parametrize(
    ("foot", "angle", "part"),
    [(0, 10, "toe"), (0, -60, "inside"), (0, 60, "outside"), (1, 60, "inside"), (1, -60, "outside")],
)
def test_the_part_of_the_foot_that_kicked(foot, angle, part) -> None:
    """왼발의 오른쪽과 오른발의 왼쪽이 안쪽이다. 발이 보는 방향에서 30도 안은 발끝이다."""
    world, metrics = _measured()
    world.robot.body_link_pos_w[0, 1 - foot, 0] = -5.0  # 다른 발은 멀리 있다.
    place = world.robot.body_link_pos_w[0, foot]
    turn = math.radians(angle)
    world.ball_at(place[0].item() + 0.2 * math.cos(turn), place[1].item() + 0.2 * math.sin(turn))
    world.run(0.1)
    world.strike(3.0)
    world.run(1.0, until=_ended(world))
    log = metrics.pop(world.everyone)
    assert {name for name in log if log[name] == 1.0} == {f"kick_{part}"}


def test_the_foot_gap_is_taken_at_the_first_touch_of_a_lunge_ball() -> None:
    """발 뻗기 공에 처음 닿은 순간의 좌우 간격만 잰다."""
    for aim, expected in ((Aim.LUNGE, 0.6), (Aim.WALK, None)):
        world, metrics = _measured()
        world.shoot(lateral=0.35, speed=4.0, time=0.8)
        world.keeper.aim[:] = int(aim)
        world.run(3.0, until=lambda world=world: world.keeper.ball_b[0, 0] < 0.3)
        world.robot.body_link_pos_w[0, :, 1] = torch.tensor([0.4, -0.2])
        world.strike(5.0)
        world.robot.body_link_pos_w[0, :, 1] = torch.tensor([0.1, -0.1])
        world.run(1.0, until=_ended(world))
        log = metrics.pop(world.everyone)
        assert log.get("lunge_foot_gap_m") == (pytest.approx(expected) if expected else None)
        assert log["blocked_then_cleared"] == 1.0 and "front_fast_stopped" not in log


def test_stopped_front_balls_and_their_speed() -> None:
    """멈춘 비율은 정면의 빠른 땅볼 모두에서, 닿은 뒤 속도는 그 속도를 잰 공에서 평균한다."""
    world, metrics = _measured()
    world.shoot(speed=5.0, time=0.8)
    world.run(3.0, until=lambda: world.keeper.ball_b[0, 0] < 0.35)
    world.strike(0.5)
    world.run(9.0, until=_ended(world))
    log = metrics.pop(world.everyone)
    assert log["front_fast_stopped"] == 1.0
    assert log["front_fast_speed_out"] == pytest.approx(0.41, abs=0.02)
    assert log["blocked_then_cleared"] == 0.0
    world.shoot(speed=5.0, time=0.8)
    world.run(3.0, until=_ended(world))
    log = metrics.pop(world.everyone)
    assert log == {"front_fast_stopped": 0.0}, "닿지 않은 실점이다"


def test_falls_while_settling() -> None:
    """마무리에서 넘어진 것만 센다. 이벤트 도중에 넘어진 것은 들어가지 않는다."""
    world, metrics = _measured(3)
    world.ball_at(1.2, 0.0, 1.0, 0.0)
    world.run(1.0, until=_ended(world))
    world.run(0.3)
    metrics.note_falls(torch.tensor([0]))
    world.restart(torch.tensor([0]))
    world.run(1.0)
    metrics.note_falls(torch.tensor([1]))  # 마무리가 이미 끝났다.
    assert metrics.pop(world.everyone)["settle_fall"] == pytest.approx(1 / 3)


def test_landing_speed_skips_the_first_contact_of_the_episode() -> None:
    """놓인 뒤 처음 닿은 것은 빼고, 떨어졌다가 닿은 발의 직전 step 하강 속도를 잰다."""
    world, metrics = _measured()
    world.feet_contact[:] = 0.0
    world.run(3 * DT)
    world.robot.body_link_lin_vel_w[..., 2] = -3.0
    world.run(DT)
    world.feet_contact[:] = 50.0
    world.run(2 * DT)
    world.feet_contact[:, 0] = 0.0
    world.robot.body_link_lin_vel_w[:, 0, 2] = -0.7
    world.run(2 * DT)
    world.feet_contact[:] = 50.0
    world.robot.body_link_lin_vel_w[..., 2] = 0.0
    world.run(DT)
    assert metrics.pop(world.everyone) == {"landing_speed": pytest.approx(0.7)}
