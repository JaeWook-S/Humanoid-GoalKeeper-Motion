"""이벤트의 시작, 끝, 마무리, 다음 공, 성공 세기 검사(docs/PLAN_V3.md 5장, 8장)."""

import math
from dataclasses import fields, is_dataclass

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.keeper import Phase
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import BallKind

from .world import DT, World

IDLE, WAITING, FLYING, SETTLING = Phase.IDLE, Phase.WAITING, Phase.FLYING, Phase.SETTLING


@pytest.fixture(autouse=True)
def _seed() -> None:
    """테스트마다 같은 난수로 시작한다."""
    torch.manual_seed(0)


def _results(world: World) -> list[tuple]:
    """``progress.record``에 들어가는 (종류, 성공, outer, near_cap)을 모은다."""
    seen, record = [], world.keeper.progress.record

    def spy(kind, aim, left, success, outer, near_cap) -> None:
        """받은 값을 적고 그대로 넘긴다."""
        seen.extend(zip(*(v.tolist() for v in (kind, success, outer, near_cap)), strict=True))
        record(kind, aim, left, success, outer, near_cap)

    world.keeper.progress.record = spy
    return seen


def _ended(world: World):
    """첫 로봇의 이벤트가 끝났는가."""
    return lambda: bool(world.keeper.ended[0])


# --- 시작 -----------------------------------------------------------------------------------


def test_the_ball_waits_and_then_leaves_from_where_it_was() -> None:
    """슛은 출발할 자리에 멈춰 있다가 정해진 시간 뒤에 떠난다."""
    world = World()
    world.shoot(speed=3.0, time=0.8)
    keeper, start = world.keeper, world.ball.root_link_pos_w.clone()
    assert world.phases() == [WAITING] and keeper.event_running.all() and not keeper.launched.any()
    waited = world.run(2.0, until=lambda: world.phases() == [FLYING])
    assert waited == pytest.approx(0.31, abs=0.021), "기다리는 시간은 가운데 값인 0.3초이다"
    torch.testing.assert_close(world.ball.root_link_pos_w, start)
    assert keeper.launched.all() and keeper.incoming.all()
    assert keeper.time_to_plane.item() == pytest.approx(0.8, abs=0.02)
    assert keeper.ball.velocity[0, 0].item() == pytest.approx(-3.24, abs=0.01)


def test_a_ball_touched_while_it_waits_is_not_launched() -> None:
    """기다리는 공을 로봇이 먼저 차면 그 공이 그대로 나간다. 준비한 속도로 덮어쓰지 않는다."""
    world = World()
    world.shoot(time=0.8)
    world.run(0.1)
    world.strike(2.0)
    assert world.phases() == [FLYING]
    world.run(0.1)
    assert world.ball.root_link_lin_vel_w[0, 0].item() == pytest.approx(2.0, abs=0.05)


def test_a_new_episode_gets_a_goal_and_a_ball_in_the_first_update() -> None:
    """Reset한 뒤 dt 0인 첫 갱신에서 골문과 첫 공이 놓이고, 정책이 볼 기록도 그 공으로 차 있다."""
    world = World(200, draws_balls=True)
    keeper = world.keeper
    assert (keeper.phase == WAITING).all() and (keeper.kind != BallKind.NONE).all()
    gap = (keeper.goal.center - keeper.home).norm(dim=-1)
    torch.testing.assert_close(gap, torch.full((200,), 0.65))
    true = keeper.ball_b.repeat(1, 10)
    far = keeper.ball_b[:, :2].norm(dim=-1) < 6.0
    torch.testing.assert_close(keeper.sight.frames()[far], true[far])
    assert keeper.theta.abs().max() <= math.radians(45) + 1e-5
    assert keeper.event_s.abs().max() == 0.0


# --- 끝 -------------------------------------------------------------------------------------


def test_a_clear_ends_the_event_with_the_verdict() -> None:
    """걷어냄 판정이 난 step(닿은 뒤 0.2초)에 끝난다. 그 step의 판정은 다음 step의 보상이 읽는다."""
    world = World()
    world.ball_at(0.4, 0.0)
    world.run(0.1)
    world.strike(3.0)
    left = world.run(1.0, until=_ended(world))
    keeper = world.keeper
    assert left == pytest.approx(9 * DT) and keeper.clear.good.all()
    assert keeper.cleared.all() and not (keeper.safe | keeper.timed_out).any()
    assert world.phases() == [SETTLING] and keeper.following_through.all()


def test_a_harmless_far_ball_is_safe_after_0_3_seconds() -> None:
    """골문으로 가지 않고 0.8 m 밖에 있는 공은 0.3초 뒤에 안전으로 끝난다."""
    world = World()
    world.ball_at(1.2, 0.0, 1.0, 0.0)
    assert world.run(1.0, until=_ended(world)) == pytest.approx(0.3, abs=0.021)
    assert world.keeper.safe.all() and not world.keeper.cleared.any()


def test_a_ball_rolling_past_the_robot_is_not_safe_until_it_has_passed() -> None:
    """옆에서 굴러와 로봇 0.5 m 안을 지나갈 공은, 0.8 m 밖에서 오는 동안 안전으로 끝나지 않는다."""
    world = World()
    world.ball_at(0.4, 2.0, 0.0, -2.0)
    world.run(0.5)
    assert world.phases() == [FLYING]
    world.run(3.0, until=_ended(world))
    assert world.keeper.safe.all() and world.ball.root_link_pos_w[0, 1] < -0.8, "지나간 뒤에 끝난다"


def test_a_near_or_incoming_ball_is_not_safe() -> None:
    """0.8 m 안에 멈춘 공과 골문으로 오는 먼 공은 안전이 아니다."""
    world = World()
    world.ball_at(0.7, 0.0)
    world.run(1.0)
    assert world.phases() == [FLYING]
    world.ball_at(3.0, 0.0, -3.0, 0.0)
    world.run(0.6)
    assert world.phases() == [FLYING]


def test_a_ball_that_crosses_the_line_beside_the_goal_is_safe() -> None:
    """골문 밖으로 골라인을 넘은 공은 0.3초를 기다리지 않고 끝난다."""
    world = World()
    world.ball_at(0.3, 1.5, -6.0, 0.0)
    assert world.run(1.0, until=_ended(world)) < 0.25
    assert world.keeper.safe.all() and not world.keeper.conceded.any()


def test_a_goal_ends_the_event_and_is_reported_once() -> None:
    """골문에 들어가면 그 step에 실점으로 끝나고, 실점 표시는 한 step뿐이다."""
    world = World()
    world.shoot(speed=3.0, time=0.6)
    world.run(3.0, until=_ended(world))
    keeper = world.keeper
    assert keeper.conceded.all() and not (keeper.cleared | keeper.safe | keeper.timed_out).any()
    world.run(DT)
    assert not keeper.conceded.any() and not keeper.ended.any()


def test_an_untouched_ball_times_out_8_seconds_after_the_launch() -> None:
    """가까이 멈춰 있는 공을 걷어내지 않으면 8초에 끝난다."""
    world = World()
    world.ball_at(0.5, 0.0)
    assert world.run(9.0, until=_ended(world)) == pytest.approx(8.0, abs=0.041)
    assert world.keeper.timed_out.all()


def test_ending_waits_for_the_verdicts_that_are_still_open() -> None:
    """한 번에 차낸 옆 공은 막음과 걷어냄을 모두 받고 끝난다. 그 전에 안전으로 끝나지 않는다."""
    world = World()
    world.shoot(lateral=0.35, speed=4.0, time=0.8)
    world.run(3.0, until=lambda: world.keeper.ball_b[0, 0] < 0.35)
    world.strike(5.0)
    assert world.run(1.0, until=_ended(world)) == pytest.approx(9 * DT)
    keeper = world.keeper
    assert keeper.save.saved.all() and keeper.clear.good.all() and keeper.cleared.all()
    assert keeper.blocked.all()


def test_a_fast_front_ball_waits_for_the_stop_score() -> None:
    """정면의 빠른 땅볼을 멈추고 바로 차도, 멈춤 점수(닿고 0.3초 뒤)가 나온 뒤에 끝난다."""
    world = World()
    world.shoot(speed=5.0, time=0.8)
    keeper = world.keeper
    assert keeper.front_fast.all()
    world.run(3.0, until=lambda: keeper.ball_b[0, 0] < 0.35)
    world.strike(0.2, math.pi)
    world.run(2 * DT)
    world.strike(4.0)
    left = world.run(1.0, until=_ended(world))
    assert left == pytest.approx(11 * DT), "닿은 step이 1일 때 15번째 step이다"
    assert keeper.stop.score.item() > 0.8 and keeper.stopped.all() and keeper.cleared.all()


def test_a_ball_slapped_straight_back_is_only_a_save() -> None:
    """정면의 빠른 땅볼을 한 번에 튕겨 내면 걷어낸 점수가 없고 안전으로 끝난다."""
    world = World()
    world.shoot(speed=5.0, time=0.8)
    keeper = world.keeper
    world.run(3.0, until=lambda: keeper.ball_b[0, 0] < 0.35)
    scores = []
    world.strike(4.0)

    def ended() -> bool:
        """점수를 모으며 끝나기를 기다린다."""
        scores.append(keeper.clear.direction_score.item())
        return bool(keeper.ended[0])

    world.run(1.0, until=ended)
    assert sum(scores) == 0.0 and keeper.safe.all() and keeper.blocked.all()


def test_a_wrong_touch_right_after_a_block_is_excused() -> None:
    """막은 공이 발에 닿은 채 있는 것은 벌점이 없다. 멈춘 공을 건드리기만 한 것은 벌점이다."""
    for blocked in (True, False):
        world = World()
        keeper = world.keeper
        if blocked:
            world.shoot(lateral=0.3, speed=2.0, time=0.8)
            world.run(3.0, until=lambda keeper=keeper: keeper.ball_b[0, 0] < 0.3)
            world.strike(0.05, swing=0.0)
            world.run(2 * DT)
        else:
            world.ball_at(0.3, 0.0)
            world.run(0.1)
        world.strike(0.2)
        world.run(1.0, until=lambda keeper=keeper: bool(keeper.clear.wrong[0]))
        assert keeper.wrong_touch.item() is not blocked


# --- 마무리와 다음 공 -----------------------------------------------------------------------


def test_settling_lasts_one_second_and_then_the_success_is_counted_once() -> None:
    """성공은 이벤트가 끝날 때가 아니라 마무리 1.0초가 끝날 때 한 번 센다."""
    world = World()
    results = _results(world)
    world.ball_at(0.4, 0.0)
    world.run(0.1)
    world.strike(3.0)
    world.run(1.0, until=_ended(world))
    assert world.run(2.0, until=lambda: bool(world.keeper.settled[0])) == pytest.approx(1.0)
    assert [row[:2] for row in results] == [(BallKind.NEAR, True)]
    world.run(1.0)
    assert len(results) == 1 and world.phases() == [IDLE]


@pytest.mark.parametrize("settling", (False, True))
def test_a_fall_is_a_failure_even_while_settling(settling) -> None:
    """이벤트나 마무리 도중에 넘어지면 이미 걷어냈어도 실패이다. 한 번만 센다."""
    world = World()
    results = _results(world)
    world.ball_at(0.4, 0.0)
    world.run(0.1)
    world.strike(3.0)
    if settling:
        world.run(1.0, until=_ended(world))
        world.run(0.5)
    world.keeper.count_falls(world.everyone)
    world.restart(world.everyone)
    world.run(2.0)
    assert [row[:2] for row in results] == [(BallKind.NEAR, False)]


def test_an_event_cut_by_the_end_of_the_episode_is_not_counted() -> None:
    """넘어지지 않고 reset된 이벤트는 세지 않는다."""
    world = World()
    results = _results(world)
    world.ball_at(0.4, 0.0)
    world.run(0.1)
    world.restart(world.everyone)
    world.run(2.0)
    assert results == []


def test_half_stay_for_the_next_ball_and_the_others_end_the_episode() -> None:
    """처음 자리에서 0.6 m 안이면 절반이 같은 골문으로 다음 공을 받고, 나머지와 먼 로봇은 끝난다."""
    world = World(2000, draws_balls=True)
    keeper = world.keeper
    world.ball_at(1.2, 0.0, 1.0, 0.0)
    world.run(0.34)
    assert keeper.settling.all()
    goal = keeper.goal.center.clone()
    far = world.everyone < 1000
    world.robot.root_link_pos_w[far, 0] += 0.7
    world.run(0.98)
    stays = keeper.event_running
    assert not stays[far].any() and keeper.episode_over[far].all()
    assert stays[~far].float().mean().item() == pytest.approx(0.5, abs=0.05)
    assert (keeper.episode_over == ~stays).all() and (keeper.phase[~stays] == IDLE).all()
    torch.testing.assert_close(keeper.goal.center, goal)
    keeper.reset(world.everyone)
    assert not keeper.episode_over.any()


def test_balls_drawn_before_a_raise_do_not_count_for_the_new_difficulty() -> None:
    """공을 뽑은 뒤 난이도가 바뀌면 outer와 near_cap을 넘기지 않는다. 성공률에는 센다."""
    for raised in (False, True):
        world = World(400, draws_balls=True)
        keeper = world.keeper
        marks = keeper._outer | keeper._near_cap
        assert marks.any()
        results = _results(world)
        if raised:
            keeper.progress.pin(0, lunge=0.1)
        keeper.count_falls(world.everyone)
        assert len(results) == 400
        assert [row[2] or row[3] for row in results] == (marks & (not raised)).tolist()


# --- 일부만 reset ---------------------------------------------------------------------------


def _state(world: World) -> dict[str, torch.Tensor]:
    """``Keeper``와 그 안의 공, 판정기, 공 좌표가 가진 모든 로봇별 tensor."""
    keeper, state = world.keeper, {}
    for owner in (keeper, keeper.ball, keeper.sight, keeper.save, keeper.stop, keeper.clear):
        for name, value in vars(owner).items():
            parts = value if isinstance(value, tuple) else (value,)
            for index, part in enumerate(parts):
                if isinstance(part, torch.Tensor) and part.shape[:1] == (world.count,):
                    state[f"{type(owner).__name__}.{name}.{index}"] = part.clone()
    assert not any(is_dataclass(value) and fields(value) for value in state)
    return state


def test_a_partial_reset_leaves_the_other_robots_as_they_are() -> None:
    """한 로봇만 reset해도 나머지의 상태와, 아직 보상이 읽지 않은 판정은 그대로이다."""
    # 그 step의 기록이 이미 읽은 표시이다. 시간이 흐르지 않은 갱신에서는 False가 된다.
    read = {f"Keeper.{name}.0" for name in ("ended", "settled", "first_touch")}
    for moment in ("waiting", "flying", "verdict", "settling"):
        world = World(3, draws_balls=True)
        world.shoot(lateral=0.35, speed=4.0, time=0.8)
        if moment != "waiting":
            world.run(3.0, until=lambda world=world: world.keeper.ball_b[0, 0] < 0.35)
        if moment in ("verdict", "settling"):
            world.strike(5.0)
            world.run(1.0, until=_ended(world))
        if moment == "settling":
            world.run(0.4)
        before = _state(world)
        world.restart(torch.tensor([1]))
        after = _state(world)
        for name, value in before.items():
            if name not in read and not name.endswith("_everyone.0"):
                torch.testing.assert_close(after[name][[0, 2]], value[[0, 2]], msg=f"{moment} {name}")
        assert world.keeper.event_s[1] == 0.0 and not world.keeper.conceded[1]
        if moment == "verdict":
            assert world.keeper.save.saved.tolist() == [True, False, True]


# --- 보상이 읽는 값 -------------------------------------------------------------------------


def test_far_ball_approach_counts_only_harmless_far_balls() -> None:
    """0.8 m에서 0, 1.0 m부터 전부이다. 골문으로 오는 공과 멀어지는 움직임은 세지 않는다."""
    forward = torch.tensor([[0.5, 0.0]])
    for x, share in ((0.7, 0.0), (0.9, 0.5), (1.0, 1.0), (3.0, 1.0)):
        world = World()
        world.ball_at(x, 0.0)
        world.run(DT)
        assert world.keeper.far_ball_approach(forward).item() == pytest.approx(0.5 * share, abs=1e-3)
        assert world.keeper.far_ball_approach(-forward).item() == 0.0
    world.ball_at(3.0, 0.0, -3.0, 0.0)
    world.run(DT)
    assert world.keeper.far_ball_approach(forward).item() == 0.0


def test_theta_is_seen_from_the_body_and_the_ball_hides_only_while_kicking() -> None:
    """θ는 몸이 돌면 반대로 돈다. 공은 막기만 해서는 가려지지 않고, 이벤트가 끝나면 다시 보인다."""
    world = World()
    world.ball_at(0.4, 0.0)
    world.yaw[:] = 0.5
    world.run(DT)
    assert world.keeper.theta.item() == pytest.approx(-0.5)
    world.yaw[:] = 0.0
    world.keeper.sight._freezes[:] = True
    world.strike(3.0)
    world.run(5 * DT)
    seen = world.keeper.sight.frames()[0, -3].item()
    assert seen < 0.5 and world.keeper.ball_b[0, 0] > 0.6
    world.run(1.0, until=_ended(world))
    world.run(2 * DT)
    frame = world.keeper.sight.frames()[0, -3:]
    torch.testing.assert_close(frame, world.keeper.ball_b[0], atol=1e-3, rtol=0)
