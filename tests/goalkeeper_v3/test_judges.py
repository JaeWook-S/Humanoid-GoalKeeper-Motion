"""판정 검사: 걷어냄과 그 점수, 정면의 빠른 땅볼 규칙, 막음, 멈춤 점수, 끝난 이벤트의 성공.

기대값은 docs/PLAN_V3.md 7.1절의 표 두 개와 8장에서 온다.
"""

from typing import NamedTuple

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.judges import (
    ClearJudgeCfg,
    ClearState,
    ClearTracker,
    SaveJudgeCfg,
    SaveState,
    SaveTracker,
    StopJudgeCfg,
    StopState,
    StopTracker,
    judge_success,
)
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import BallKind

DT = 0.02
SCORES = ("direction_score", "speed_score", "strong_score")
VERDICTS = ("good", "wrong", "succeeded")
FULL = sum(1.0 - step / 50.0 for step in range(10)) * DT  # 0.2초 동안의 방향 점수를 다 받은 값


# --- 걷어냄의 판정과 점수 -------------------------------------------------------------------


def _clear_state(count: int = 1, **values) -> ClearState:
    """로봇 ``count``대의 한 step. 안 적은 값은 서 있는 로봇과 닿지 않은 멈춘 공이다.

    ``speed``(m/s)와 ``angle``(도)은 공의 속도와, 걷어낼 방향(+x)에서 벗어난 각도이다. 값 하나이거나
    로봇마다의 값이다.
    """

    def each(name: str, default, dtype=torch.float32) -> torch.Tensor:
        """``name``의 값을 로봇마다 하나씩으로 만든다."""
        return torch.as_tensor(values.get(name, default), dtype=dtype).expand(count).clone()

    speed, angle = each("speed", 0.0), torch.deg2rad(each("angle", 0.0))
    return ClearState(
        signal=each("signal", True, torch.bool),
        allowed=each("allowed", True, torch.bool),
        touched=each("touched", False, torch.bool),
        closing_speed=each("closing", 0.0),
        ball_velocity=torch.stack((speed * angle.cos(), speed * angle.sin()), dim=-1),
        direction=torch.zeros(count),
        base_height=each("height", 0.52),
    )


class _Kick:
    """공 하나를 손으로 차 보는 시험대. 걷어낼 방향은 항상 +x이다."""

    def __init__(self, ball_speed: float = 0.0) -> None:
        """새 공을 받은 로봇 한 대를 만든다."""
        self.tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
        self.tracker.start(torch.tensor([0]), torch.tensor([ball_speed]))
        self.points = dict.fromkeys(SCORES, 0.0)
        self.counts = dict.fromkeys(VERDICTS, 0)

    def run(self, steps: int = 1, **values) -> "_Kick":
        """``steps`` 동안 ``values``의 상태(``_clear_state``)를 그대로 넣고 점수와 판정을 쌓는다."""
        for _ in range(steps):
            self.tracker.update(_clear_state(**values), torch.tensor([DT]))
            for name in SCORES:
                self.points[name] += getattr(self.tracker, name).item() * DT
            for name in VERDICTS:
                self.counts[name] += int(getattr(self.tracker, name))
        return self

    def strike(self, **how) -> "_Kick":
        """공을 한 번 차고 0.3초 동안 본다."""
        return self.run(touched=True, closing=3.0, **how).run(15, **how)

    @property
    def verdicts(self) -> tuple[int, int, int]:
        """지금까지 난 (걷어냄, 잘못 건드림, 성공)의 수."""
        return tuple(self.counts.values())


def test_a_strong_straight_kick_succeeds_once_and_earns_the_full_score() -> None:
    """정확하고 빠른 킥은 한 번만 인정되고, 0.2초 동안의 방향 점수를 모두 받는다."""
    kick = _Kick().run().strike(speed=5.0)
    assert kick.verdicts == (1, 0, 1)
    assert kick.tracker.kicked.item()
    assert kick.points["direction_score"] == pytest.approx(FULL, rel=1e-3)
    assert kick.points["speed_score"] == pytest.approx(FULL, rel=1e-3)
    assert kick.points["strong_score"] == pytest.approx(5.0 * FULL, rel=1e-3)


@pytest.mark.parametrize(
    ("angle", "share"), ((0, 1.0), (30, 1.0), (45, 0.67), (60, 0.33), (75, 0.0), (-45, 0.67))
)
def test_the_direction_table_of_the_plan(angle, share) -> None:
    """7.1절의 방향 점수 표: 30도까지 100%, 45도 67%, 60도 33%, 75도 0%. 왼쪽과 오른쪽이 같다."""
    points = _Kick().run().strike(speed=5.0, angle=angle).points
    assert points["direction_score"] == pytest.approx(share * FULL, abs=0.005 * FULL)
    # 속도 점수들은 방향 점수에 곱한다.
    assert points["speed_score"] == pytest.approx(share * FULL, abs=0.005 * FULL)
    assert points["strong_score"] == pytest.approx(5.0 * share * FULL, abs=0.025 * FULL)


def test_a_kick_beyond_75_degrees_is_punished() -> None:
    """90도는 벌점이다. 방향 점수 -1/3에 v1의 몫 0.1을 곱하고, 속도 점수들도 음수이다."""
    points = _Kick().run().strike(speed=3.0, angle=90).points
    assert points["direction_score"] == pytest.approx(-FULL / 3 * 0.1, rel=1e-3)
    assert points["speed_score"] < 0.0 and points["strong_score"] < 0.0
    back = _Kick().run().strike(speed=3.0, angle=180).points
    assert back["direction_score"] == pytest.approx(-FULL * 0.1, rel=1e-3)  # -1에서 잘린다.


def test_a_ball_that_was_already_rolling_loses_less_for_a_wrong_direction() -> None:
    """2 m/s로 구르던 공은 반대로 나가도 멈춘 공의 10분의 1만 깎는다 [v1]."""
    back = {"speed": 3.0, "angle": 180}
    still = _Kick().run().strike(**back).points["direction_score"]
    rolling = _Kick(ball_speed=2.0).run(speed=2.0).strike(**back).points["direction_score"]
    assert still < 0.0
    assert rolling == pytest.approx(0.1 * still, rel=1e-3)


@pytest.mark.parametrize(
    ("speed", "angle", "good", "succeeded"),
    (
        (3.0, 0, 1, 1),
        (3.0, 59, 1, 1),  # v1에서는 45도를 넘어 잘못 건드린 것이었다.
        (3.0, 61, 0, 0),
        (2.1, 0, 1, 1),
        (1.9, 0, 1, 0),  # 걷어낸 것이지만 성공은 아니다.
        (1.1, 59, 1, 0),
        (0.9, 0, 0, 0),
        (3.0, 180, 0, 0),
    ),
)
def test_the_result_decides_between_a_kick_and_a_wrong_touch(speed, angle, good, succeeded) -> None:
    """60도 안으로 1 m/s 이상이면 걷어낸 것, 2 m/s 이상이면 성공이다. 나머지는 잘못 건드린 것이다."""
    kick = _Kick().run().strike(speed=speed, angle=angle)
    assert kick.verdicts == (good, 1 - good, succeeded)
    assert kick.tracker.kicked.item() == bool(good)


def test_the_score_keeps_asking_for_a_harder_kick_up_to_five() -> None:
    """목표는 5.0 m/s이다. 가중치 4, 5로 더한 속도 점수가 5.0까지 계속 는다."""
    scores = []
    for speed in (2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0):
        points = _Kick().run().strike(speed=speed).points
        scores.append(4.0 * points["speed_score"] + 5.0 * points["strong_score"])
    assert scores == sorted(scores)
    assert scores[5] > 1.4 * scores[3]


@pytest.mark.parametrize(
    ("height", "share"), ((0.52, 1.0), (0.40, 1.0), (0.38, 1.0), (0.355, 0.5), (0.33, 0.0))
)
def test_a_crouched_kick_earns_everything_down_to_38_cm(height, share) -> None:
    """몸통이 0.38 m까지 내려간 킥은 점수를 다 받고, 0.33 m에서 0이다. 판정은 높이를 보지 않는다."""
    kick = _Kick().run().strike(speed=5.0, height=height)
    assert kick.points["direction_score"] == pytest.approx(share * FULL, abs=1e-3 * FULL)
    assert kick.points["strong_score"] == pytest.approx(5.0 * share * FULL, abs=5e-3 * FULL)
    assert kick.verdicts == (1, 0, 1)


def test_a_rolling_ball_that_hits_the_robot_is_not_its_fault() -> None:
    """구르는 공이 와서 부딪히면 세지 않고, 발이 공 쪽으로 움직였을 때만 센다."""
    bumped = _Kick(ball_speed=0.8).run(speed=0.8).run(touched=True, speed=0.5, angle=115).run(15)
    assert bumped.verdicts == (0, 0, 0)
    kicked = _Kick(ball_speed=0.8).run(speed=0.8).strike(speed=3.0)
    assert kicked.verdicts == (1, 0, 1)
    # 가만히 선 다리에 맞고 튕긴 공도 걷어낸 것이 아니다.
    rebound = _Kick(ball_speed=3.0).run(touched=True, speed=2.5).run(15, speed=2.5)
    assert rebound.verdicts == (0, 0, 0) and not rebound.tracker.kicked.item()


def test_a_ball_stuck_at_the_feet_is_punished_once() -> None:
    """공이 발에 붙어 있어도 벌점은 한 번이고, 떨어졌다가 다시 닿으면 새로 센다."""
    kick = _Kick().run(60, touched=True, closing=0.5, speed=0.3)
    assert kick.verdicts == (0, 1, 0) and not kick.tracker.kicked.item()
    kick.run(6).run(touched=True, closing=3.0, speed=3.0).run(12, speed=3.0)
    assert kick.verdicts == (1, 1, 1)


def test_wrong_touch_only_for_slow_balls() -> None:
    """0.5 m/s보다 느리던 공을 밀기만 하면 잘못 건드린 것이고, 오는 공을 막은 것은 아니다."""
    assert _Kick().run().strike(speed=0.5).verdicts == (0, 1, 0)
    assert _Kick(ball_speed=0.4).strike(speed=0.3).verdicts == (0, 1, 0)
    assert _Kick(ball_speed=0.6).strike(speed=0.3).verdicts == (0, 0, 0)
    assert _Kick(ball_speed=3.0).strike(speed=1.5, angle=120).verdicts == (0, 0, 0)


def test_nothing_is_counted_without_the_signal_but_a_started_kick_is_finished() -> None:
    """``signal``이 False이면 닿아도 세지 않는다. 닿은 뒤에 꺼지면 그 킥은 끝까지 본다."""
    idle = _Kick().run(5, signal=False).run(5, touched=True, speed=3.0, signal=False)
    assert idle.verdicts == (0, 0, 0)
    started = _Kick().run(touched=True, closing=3.0, speed=3.0).run(12, speed=3.0, signal=False)
    assert started.verdicts == (1, 0, 1)


@pytest.mark.parametrize("first_angle", (180, 90, 65), ids=("incoming", "sideways", "slanted"))
def test_the_speed_a_shot_arrived_with_is_not_the_speed_of_a_clear(first_angle) -> None:
    """오던 공은 θ에서 60도 안으로 가는 동안의 속도만 찬 속도이다. 멈춘 공은 걷어낸 것이 아니다."""
    trapped = _Kick(ball_speed=5.0).run(touched=True, closing=1.0, speed=4.9, angle=first_angle)
    trapped.run(9, speed=0.3)
    assert trapped.verdicts == (0, 0, 0)
    assert trapped.tracker.peak_speed.item() == pytest.approx(0.3)
    # 50도는 v1에서 세지 않던 방향이다.
    slanted = _Kick(ball_speed=5.0).run(touched=True, closing=1.0, speed=4.9, angle=180)
    slanted.run(9, speed=2.4, angle=50)
    assert slanted.verdicts == (1, 0, 1)
    assert slanted.tracker.peak_speed.item() == pytest.approx(2.4)


def test_a_side_ball_hit_in_one_touch_gets_everything() -> None:
    """옆으로 오는 공은 빠르게 오다가 한 번에 차내도 점수를 다 받는다(``allowed``가 늘 True)."""
    kick = _Kick(ball_speed=6.0).run(3, speed=6.0, angle=180).strike(speed=5.0, angle=25)
    assert kick.verdicts == (1, 0, 1)
    for name, full in zip(SCORES, (FULL, FULL, 5.0 * FULL), strict=True):
        assert kick.points[name] == pytest.approx(full, rel=1e-3), name


def test_a_new_ball_starts_from_a_clean_record() -> None:
    """새 공을 받으면 앞 공의 잘못 건드림과 걷어냄이 남지 않아, 곧바로 다시 걷어낼 수 있다."""
    kick = _Kick().run().strike(speed=0.5)
    assert kick.verdicts == (0, 1, 0)
    for count in (1, 2):
        kick.tracker.start(torch.tensor([0]), torch.zeros(1))
        assert not kick.tracker.kicked.item()
        assert kick.strike(speed=3.0).verdicts == (count, 1, count)


# --- 정면의 빠른 땅볼: 느려진 적이 있어야 걷어낸 것을 센다 ----------------------------------


def _stop(kick: _Kick, *, speed: float = 0.3, at: int = 2, **lingering) -> _Kick:
    """정면 5 m/s 땅볼을 발로 막는다. ``at``번째 step에 공이 ``speed``가 되고 ``allowed``가 켜진다."""
    kick.run(3, speed=5.0, angle=180, allowed=False)
    kick.run(touched=True, closing=1.0, speed=3.0, angle=180, allowed=False)
    kick.run(at - 2, speed=2.0, angle=10, allowed=False)
    return kick.run(speed=speed, angle=10, **lingering)


def test_a_fast_front_ball_slapped_straight_back_gets_nothing() -> None:
    """한 번도 느려지지 않고 3 m/s로 튕겨 나간 공은 점수도 판정도 없다."""
    slap = _Kick(ball_speed=5.0).run(speed=5.0, angle=180, allowed=False)
    slap.strike(speed=3.0, allowed=False)
    assert slap.verdicts == (0, 0, 0) and not slap.tracker.kicked.item()
    assert slap.points == dict.fromkeys(SCORES, 0.0)
    # 같은 공이 정면의 빠른 땅볼이 아니면 걷어낸 것이다.
    side = _Kick(ball_speed=5.0).run(speed=5.0, angle=180).strike(speed=3.0)
    assert side.verdicts == (1, 0, 1) and side.points["direction_score"] > 0.0


def test_a_slap_that_slows_down_by_itself_is_still_not_a_kick() -> None:
    """튕겨 나간 공이 지켜보는 동안 저절로 1.5 m/s보다 느려져도, 그 접촉은 걷어낸 것이 아니다."""
    slap = _Kick(ball_speed=5.0).run(speed=5.0, angle=180, allowed=False)
    slap.run(touched=True, closing=1.0, speed=1.6, allowed=False).run(6, speed=1.55, allowed=False)
    slap.run(10, speed=1.45)
    assert slap.verdicts == (0, 0, 0)
    assert slap.points == dict.fromkeys(SCORES, 0.0)


@pytest.mark.parametrize("wait", (0, 1, 4, 5, 7, 8, 9, 12, 30))
@pytest.mark.parametrize("touching", (False, True), ids=("released", "still touching"))
def test_a_kick_after_the_stop_gets_the_full_score(wait, touching) -> None:
    """발로 멈춘 공을 다시 차면, 막은 접촉의 0.2초 안이든 뒤든 처음부터 찬 것과 같은 점수를 받는다.

    ``wait``는 멈춘 뒤 찰 때까지의 step이다(5이면 0.1초). 그동안 공이 발에 계속 닿아 있어도 같고,
    잘못 건드린 것도 아니다.
    """
    lingering = {"touched": touching, "closing": 0.2 if touching else 0.0}
    kick = _stop(_Kick(ball_speed=5.0), **lingering)
    kick.run(wait, speed=0.3, angle=10, **lingering)
    assert kick.verdicts == (0, 0, 0)
    assert kick.points == dict.fromkeys(SCORES, 0.0)
    kick.strike(speed=5.0)
    assert kick.verdicts == (1, 0, 1)
    expected = _Kick().run().strike(speed=5.0).points
    assert kick.points == pytest.approx(expected, rel=1e-4)


def test_touching_every_other_step_does_not_spoil_the_kick() -> None:
    """멈춘 공이 발에 닿았다 떨어졌다 해도, 그다음 킥은 점수를 다 받고 벌점이 없다."""
    kick = _stop(_Kick(ball_speed=5.0), speed=1.2)
    for _ in range(6):
        kick.run(touched=True, closing=0.3, speed=0.4, angle=90).run(speed=0.3, angle=90)
    assert kick.strike(speed=5.0).verdicts == (1, 0, 1)
    assert kick.points["direction_score"] == pytest.approx(FULL, rel=1e-3)


def test_a_bad_kick_after_the_stop_is_judged_as_usual() -> None:
    """멈춘 뒤 엉뚱한 쪽으로 차면 벌점이고, 떨어졌다가 다시 밀기만 한 것도 잘못 건드린 것이다."""
    backward = _stop(_Kick(ball_speed=5.0)).run(4, speed=0.3).strike(speed=3.0, angle=180)
    assert backward.verdicts == (0, 1, 0)
    assert backward.points["direction_score"] == pytest.approx(
        _Kick().run().strike(speed=3.0, angle=180).points["direction_score"], rel=0.2
    )
    pushed = _stop(_Kick(ball_speed=5.0)).run(6, speed=0.3).strike(speed=0.5)
    assert pushed.verdicts == (0, 1, 0)


def test_a_kick_that_speeds_the_ball_up_over_two_steps_gets_the_full_score() -> None:
    """발이 두 step에 걸쳐 공을 밀어 차도(0.3 → 0.8 → 5 m/s) 점수를 다 받는다."""
    kick = _stop(_Kick(ball_speed=5.0)).run(3, speed=0.3)
    kick.run(touched=True, closing=3.0, speed=0.8).strike(speed=5.0)
    assert kick.verdicts == (1, 0, 1)
    assert kick.points["direction_score"] == pytest.approx(FULL, rel=1e-3)


# --- 시간이 흐르지 않은 로봇과 일부만 새 공을 받은 로봇 --------------------------------------


def test_clear_tracker_leaves_a_robot_with_zero_dt_as_it_is() -> None:
    """``dt``가 0인 로봇의 지켜보기는 멈춰 있고, 다른 로봇의 판정은 그대로 진행된다."""
    tracker = ClearTracker(2, "cpu", ClearJudgeCfg())
    tracker.start(torch.tensor([0, 1]), torch.zeros(2))
    how = {"closing": 3.0, "speed": 3.0}
    tracker.update(_clear_state(2, touched=True, **how), torch.tensor([DT, DT]))
    for _ in range(9):
        tracker.update(_clear_state(2, touched=True, **how), torch.tensor([DT, 0.0]))
    assert tracker.good.tolist() == [True, False]
    assert tracker.kicked.tolist() == [True, False]
    assert tracker.steps.tolist() == [0, 1]
    assert tracker.direction_score[1].item() == 0.0  # 멈춘 동안에는 점수도 없다.
    for _ in range(9):
        tracker.update(_clear_state(2, **how), torch.tensor([0.0, DT]))
    assert tracker.good.tolist() == [False, True]
    assert tracker.kicked.tolist() == [True, True]


def test_the_front_ball_rule_does_not_move_while_the_time_is_stopped() -> None:
    """``dt``가 0인 갱신의 접촉과 ``allowed``는 남지 않는다. 막은 접촉을 기다리던 것도 그대로이다."""
    tracker = ClearTracker(2, "cpu", ClearJudgeCfg())
    tracker.start(torch.tensor([0, 1]), torch.full((2,), 5.0))
    both, second = torch.tensor([DT, DT]), torch.tensor([0.0, DT])
    block = {"touched": True, "closing": 1.0, "speed": 3.0, "angle": 180.0}
    tracker.update(_clear_state(2, allowed=False, **block), both)
    assert tracker.steps.tolist() == [1, 1]
    # 로봇 0의 시간이 멈춘 동안 로봇 1의 공만 느려진다. 로봇 0의 지켜보기는 닫히지 않는다.
    for _ in range(8):
        tracker.update(_clear_state(2, speed=0.3), second)
    assert tracker.steps.tolist() == [1, 0]
    # 로봇 1은 멈춘 공을 차고, 로봇 0의 공은 튕겨 나가는 중이다.
    hit = {"touched": [False, True], "closing": 3.0, "allowed": [False, True], "speed": 3.0}
    tracker.update(_clear_state(2, **hit), both)
    for _ in range(9):
        tracker.update(_clear_state(2, allowed=[False, True], speed=3.0), both)
    assert tracker.good.tolist() == [False, True]
    # 멈춘 동안 본 막은 접촉은 남지 않아서, 그다음에 밀기만 한 공은 잘못 건드린 것이다.
    tracker.start(torch.tensor([0, 1]), torch.zeros(2))
    tracker.update(_clear_state(2, allowed=False, **block), second)
    push = {"closing": 1.0, "speed": 0.4}
    for step in range(10):
        tracker.update(_clear_state(2, touched=step == 0, **push), both)
    assert tracker.wrong.tolist() == [True, False]


def test_a_partial_start_leaves_the_other_robots_as_they_are() -> None:
    """한 로봇만 새 공을 받아도, 막은 뒤 차려던 다른 로봇의 상태와 점수는 그대로이다."""

    def play(restart: bool) -> torch.Tensor:
        """두 로봇이 같은 공을 막고 차는 동안 로봇 1의 점수를 적는다. ``restart``면 로봇 0만 새 공."""
        tracker, seen = ClearTracker(2, "cpu", ClearJudgeCfg()), []
        tracker.start(torch.tensor([0, 1]), torch.full((2,), 5.0))
        states = [_clear_state(2, touched=True, closing=1.0, speed=3.0, angle=180.0, allowed=False)]
        states += [_clear_state(2, speed=0.3)] * 3
        states += [_clear_state(2, touched=True, closing=3.0, speed=4.0)]
        states += [_clear_state(2, speed=4.0)] * 9
        for step, state in enumerate(states):
            if restart and step in (1, 3, 7):
                tracker.start(torch.tensor([0]), torch.tensor([2.0]))
            tracker.update(state, torch.tensor([DT, DT]))
            seen.append([float(getattr(tracker, name)[1]) for name in SCORES + VERDICTS])
        return torch.tensor(seen)

    alone = play(restart=False)
    assert torch.equal(alone, play(restart=True))
    assert alone[-1, len(SCORES)] == 1.0  # 로봇 1은 걷어냈다.


def test_clear_tracker_keeps_the_verdict_of_a_robot_whose_time_did_not_flow() -> None:
    """시간이 흐르지 않은 로봇(``frozen``)의 한 step짜리 판정과 점수는 지난 갱신의 값 그대로 남는다.

    다른 로봇만 reset하는 갱신에서는 모든 로봇의 시간이 흐르지 않는다. 그때 판정을 지우면 다음 step의
    보상이 읽지 못한다. ``dt``만 0인 로봇(판정기만 멈춘 로봇)의 판정과 점수는 그 갱신에서 없어진다.
    ``forget_verdicts``는 고른 로봇의 판정과 점수만 지운다.
    """
    tracker = ClearTracker(3, "cpu", ClearJudgeCfg())

    def judged(speed: float) -> None:
        """멈춘 새 공을 차서, 닿은 지 열 번째 step(판정이 나는 step)까지 돌린다."""
        tracker.start(torch.arange(3), torch.zeros(3))
        for step in range(10):
            state = _clear_state(3, touched=step == 0, closing=3.0, speed=speed)
            tracker.update(state, torch.full((3,), DT))

    # 로봇 0은 시간이 흐르지 않았고, 로봇 1은 판정기만 멈췄고, 로봇 2는 한 step 더 진행한다.
    dt, frozen = torch.tensor([0.0, 0.0, DT]), torch.tensor([True, False, False])
    judged(speed=3.0)
    assert tracker.good.all() and tracker.succeeded.all() and not tracker.wrong.any()
    before = {name: getattr(tracker, name)[0].item() for name in SCORES}
    assert all(value > 0.0 for value in before.values())
    for _ in range(2):
        tracker.update(_clear_state(3, speed=3.0), dt, frozen)
        assert tracker.good.tolist() == tracker.succeeded.tolist() == [True, False, False]
        for name in SCORES:
            assert getattr(tracker, name).tolist() == [before[name], 0.0, 0.0], name
    tracker.forget_verdicts(torch.tensor([0]))
    assert not tracker.good.any() and not tracker.succeeded.any()
    assert all(torch.count_nonzero(getattr(tracker, name)) == 0 for name in SCORES)
    # 판정만 지운다. 걷어낸 공이라는 것과 공이 나간 속도는 그대로이다.
    assert tracker.kicked.all() and tracker.peak_speed.tolist() == [3.0] * 3

    judged(speed=0.5)  # 건드리기만 한 공
    assert tracker.wrong.all() and not tracker.good.any()
    tracker.update(_clear_state(3, speed=0.5), dt, frozen)
    assert tracker.wrong.tolist() == [True, False, False]


# --- 막음 -----------------------------------------------------------------------------------


def _watch(tracker, steps: int, *, touched=(0,), on_target=(0,), before: int = 0) -> list[bool]:
    """공 하나를 ``steps`` 동안 지켜보고 step마다의 ``saved``를 돌려준다.

    ``touched``와 ``on_target``은 그 값이 True인 step의 번호들이다. ``before``를 주면 0번 step 앞에
    그만큼의 step(번호 ``-before`` ~ ``-1``)을 먼저 돌리고, 그 결과는 돌려주지 않는다.
    """
    tracker.start(torch.tensor([0]))
    saved = []
    for step in range(-before, steps):
        state = SaveState(
            touched=torch.tensor([step in touched]), on_target=torch.tensor([step in on_target])
        )
        tracker.update(state, torch.tensor([DT]))
        saved.append(bool(tracker.saved.item()))
    return saved[before:]


def _saved_at(step: int | None, steps: int) -> list[bool]:
    """``step``번에만 True인 목록. None이면 모두 False이다."""
    return [index == step for index in range(steps)]


@pytest.mark.parametrize(
    ("touched", "on_target", "before", "verdict"),
    (
        ((0,), (0,), 0, 9),  # 골문으로 가던 공이 닿은 뒤 골문으로 가지 않는다.
        (range(60), (0,), 0, 9),  # 계속 닿아 있어도 한 번이다.
        ((0,), range(60), 0, None),  # 맞고도 계속 골문으로 간다.
        ((0,), (), 0, None),  # 골문으로 가지 않던 공
        ((), range(60), 0, None),  # 닿지 않았다.
        ((0,), (-2, -1), 2, 9),  # 닿은 것을 안 step에 이미 튕겨 나가 있다.
        ((0, 14), range(16), 0, 23),  # 정강이에 맞고도 가던 공을 발로 막는다.
        ((0, 14, 35), (*range(16), *range(30, 40)), 0, 23),  # 이벤트마다 한 번만 낸다.
        ((0, 20), range(20), 0, 29),
        ((0, 20), range(12), 0, None),  # 다시 닿기 전에 이미 골문에서 벗어났다.
        ((0, 5), range(7), 0, 9),  # 지켜보는 동안 또 닿은 것은 새로 세지 않는다.
        ((0, 9), range(10), 0, 18),  # 지켜보기가 끝나는 step의 접촉이 다음 지켜보기의 시작이다.
        (range(60), range(25), 0, 27),
        (range(0, 60, 3), range(60), 0, None),
        ((0, 14), range(3, 16), 0, None),  # 로봇이 골문 쪽으로 보낸 공을 다시 막았다.
    ),
)
def test_saved_is_judged_like_before(touched, on_target, before, verdict) -> None:
    """골문으로 가던 공이 닿고 0.2초 뒤 골문으로 가지 않으면 막은 것이다. 규칙은 v1과 같다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    for _ in range(2):  # 새 공에서도 같다.
        seen = _watch(tracker, 60, touched=touched, on_target=on_target, before=before)
        assert seen == _saved_at(verdict, 60)
        assert tracker.touched_ever.item() == (len(touched) > 0)


def test_a_new_ball_in_the_middle_of_a_watch_is_watched_from_its_own_touch() -> None:
    """지켜보는 중에 새 공을 받으면 앞 공의 지켜보기는 남지 않는다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    _watch(tracker, 5, on_target=range(5))  # 닿고 5 step 만에 이벤트가 끝난다.
    assert tracker.watching.item()
    assert _watch(tracker, 30, touched=(3,), on_target=range(4)) == _saved_at(12, 30)


def test_watching_lasts_from_the_touch_to_the_step_before_the_verdict() -> None:
    """``watching``은 닿은 step부터 판정 직전 step까지 True이다. ``dt``가 0이면 그대로 남는다."""
    tracker = SaveTracker(3, "cpu", SaveJudgeCfg())
    tracker.start(torch.arange(3))
    watching, saved = [], []
    # 세 로봇 모두 2번 step에 골문으로 가던 공에 닿는다. 1번은 판정하는 11번 step에 또 닿아 그때부터
    # 다시 지켜보고, 2번은 5번 step부터 시간이 멈춘다.
    for step in range(25):
        state = SaveState(
            touched=torch.tensor([step == 2, step in (2, 11), step == 2]),
            on_target=torch.tensor([step < 3, step < 13, step < 3]),
        )
        tracker.update(state, torch.tensor([DT, DT, DT if step < 5 else 0.0]))
        watching.append(tracker.watching.tolist())
        saved.append(tracker.saved.tolist())
    for robot, verdict in enumerate((11, 20, 25)):
        assert [row[robot] for row in watching] == [2 <= step < verdict for step in range(25)]
        assert [row[robot] for row in saved] == _saved_at(verdict, 25)
    tracker.start(torch.arange(3))  # 새 공을 받으면 지켜보기가 지워진다.
    assert not tracker.watching.any()


def test_save_tracker_leaves_other_robots_as_they_are() -> None:
    """``dt``가 0인 로봇과 새 공을 받지 않은 로봇의 판정은 다른 로봇 때문에 바뀌지 않는다."""
    tracker = SaveTracker(2, "cpu", SaveJudgeCfg())
    tracker.start(torch.tensor([0, 1]))

    def step(dt: list[float], *, touched: bool = False, on_target: bool = False) -> list[bool]:
        """두 로봇에 같은 공을 보여 주며 한 step을 돌리고 ``saved``를 돌려준다."""
        state = SaveState(torch.tensor([touched] * 2), torch.tensor([on_target] * 2))
        tracker.update(state, torch.tensor(dt))
        return tracker.saved.tolist()

    step([DT, DT], touched=True, on_target=True)
    for _ in range(4):
        step([DT, 0.0])
    tracker.start(torch.tensor([0]))  # 0번 로봇만 새 공을 받는다.
    assert tracker.touched_ever.tolist() == [False, True]
    for _ in range(8):
        assert step([0.0, DT]) == [False, False]
    assert step([0.0, DT]) == [False, True]  # 1번 로봇이 닿은 뒤 열 번째로 진행한 step
    assert step([0.0, 0.0], touched=True, on_target=True) == [False, False]
    assert tracker.touched_ever.tolist() == [False, True]
    # 멈춘 step에 본 공의 방향은 남지 않는다. 0번 로봇이 닿은 공은 골문으로 가던 공이 아니다.
    for _ in range(10):
        assert step([DT, DT], touched=True) == [False, False]


def test_save_tracker_keeps_the_verdict_of_a_robot_whose_time_did_not_flow() -> None:
    """``frozen``인 로봇의 막음은 지난 값 그대로이고, ``forget_verdicts``는 고른 로봇만 지운다."""
    tracker = SaveTracker(3, "cpu", SaveJudgeCfg())
    tracker.start(torch.arange(3))
    for step in range(10):
        first = torch.full((3,), step == 0)
        tracker.update(SaveState(first, first), torch.full((3,), DT))
    assert tracker.saved.all()
    nothing = torch.zeros(3, dtype=torch.bool)
    for _ in range(2):
        tracker.update(
            SaveState(nothing, nothing),
            torch.tensor([0.0, 0.0, DT]),
            torch.tensor([True, False, False]),
        )
        assert tracker.saved.tolist() == [True, False, False]
    tracker.forget_verdicts(torch.tensor([0]))
    assert not tracker.saved.any() and tracker.touched_ever.all()


# --- 멈춤 점수 ------------------------------------------------------------------------------


class _Ball(NamedTuple):
    """한 step의 공: 속도(m/s), 로봇에 닿았는가, 로봇 앞으로의 거리(m), 왼쪽으로의 거리(m)."""

    speed: float
    touched: bool = False
    x: float = 0.3
    y: float = 0.0


def test_soft_touches_earn_nothing() -> None:
    """1 m/s에 못 미치게 살살 밀면 방향이 맞아도 점수가 없다. 여러 번 건드려서 점수를 쌓을 수 없다."""
    kick = _Kick()
    for _ in range(20):
        kick.run(touched=True, closing_speed=0.5, speed=0.95).run(14, speed=0.95)
    assert kick.counts["good"] == 0 and max(kick.points.values()) <= 0.0
    hard = _Kick().run(touched=True, closing_speed=3.0, speed=5.0).run(12, speed=5.0)
    assert hard.counts["good"] == 1 and min(hard.points.values()) > 0.0


def _run_stop(tracker: StopTracker, balls: list[_Ball], *, speed_in=5.0, front_fast=True) -> dict:
    """``speed_in``으로 오던 공이 ``balls``처럼 움직이는 동안 step마다의 출력을 모은다."""
    tracker.start(torch.tensor([0]))
    seen = {"score": [], "stopped": [], "slowed": [], "watching": []}
    before = speed_in
    for ball in balls:
        state = StopState(
            touched=torch.tensor([ball.touched]),
            ball_speed=torch.tensor([ball.speed]),
            ball_b=torch.tensor([[ball.x, ball.y]]),
            front_fast=torch.tensor([front_fast]),
            speed_in=torch.tensor([before]),
        )
        tracker.update(state, torch.tensor([DT]))
        for name, values in seen.items():
            values.append(getattr(tracker, name).item())
        before = ball.speed
    return seen


def _stopped_ball(speed_out: float, steps: int = 40, **place) -> list[_Ball]:
    """첫 step에 닿고, 세 번째 step부터 ``speed_out``으로 움직이는 공."""
    return [_Ball(3.0, True, **place), _Ball(2.0, **place)] + [_Ball(speed_out, **place)] * steps


@pytest.mark.parametrize(
    ("speed_in", "speed_out", "points"),
    ((5.0, 1.0, 2.9), (5.0, 0.3, 4.4), (5.0, 2.4, 0.0), (5.0, 3.1, 0.0), (3.0, 0.72, 2.5)),
)
def test_the_stop_score_of_the_plan(speed_in, speed_out, points) -> None:
    """5 m/s 공을 1.0 m/s로 만들면 2.9점, 0.3 m/s면 4.4점이다. 그냥 튕긴 공은 0점이다(가중치 5)."""
    tracker = StopTracker(1, "cpu", StopJudgeCfg())
    seen = _run_stop(tracker, _stopped_ball(speed_out), speed_in=speed_in)
    assert 5.0 * seen["score"][14] == pytest.approx(points, abs=0.05)
    # 닿은 step이 첫 step이고, 0.3초(15 step)째에 한 번만 준다.
    given = [value != 0.0 for value in seen["score"]]
    assert given == _saved_at(14 if points > 0.0 else None, 42)
    assert seen["stopped"] == _saved_at(14 if speed_out < 1.0 else None, 42)
    assert tracker.speed_out.item() == pytest.approx(speed_out)  # 다음 공까지 남는다.
    assert seen["watching"] == [step < 14 for step in range(42)]


@pytest.mark.parametrize(
    ("place", "given"),
    (
        ({"x": 0.55}, True),
        ({"x": 0.3, "y": -0.5}, True),
        ({"x": 0.65}, False),
        ({"x": 0.45, "y": 0.45}, False),  # 0.64 m
        ({"x": -0.3}, False),  # 로봇 뒤
    ),
)
def test_the_ball_has_to_lie_within_60_cm_in_front(place, given) -> None:
    """닿고 0.3초 뒤 공이 로봇 앞 0.6 m 안에 있어야 점수가 있다."""
    tracker = StopTracker(1, "cpu", StopJudgeCfg())
    seen = _run_stop(tracker, _stopped_ball(0.3, **place))
    assert (max(seen["score"]) > 0.0) == any(seen["stopped"]) == given
    assert tracker.speed_out.item() == pytest.approx(0.3)


def test_only_a_fast_front_ground_ball_has_a_stop_score() -> None:
    """정면의 빠른 땅볼이 아니면 멈춰도 점수가 없고, 기다릴 것도 없다. ``slowed``는 그래도 적는다."""
    tracker = StopTracker(1, "cpu", StopJudgeCfg())
    seen = _run_stop(tracker, _stopped_ball(0.3), front_fast=False)
    assert not any(seen["score"]) and not any(seen["stopped"]) and not any(seen["watching"])
    assert seen["slowed"] == [step >= 2 for step in range(42)]
    untouched = _run_stop(tracker, [_Ball(0.3)] * 20)
    assert not any(untouched["score"]) and not any(untouched["slowed"])


def test_slowed_stays_on_until_the_next_ball() -> None:
    """공이 닿은 뒤 1.5 m/s보다 느려진 step부터 이벤트가 끝날 때까지 True이다."""
    tracker = StopTracker(1, "cpu", StopJudgeCfg())
    balls = [_Ball(5.0), _Ball(3.0, True), _Ball(1.6), _Ball(1.4), _Ball(4.0, True), _Ball(4.0)]
    assert _run_stop(tracker, balls)["slowed"] == [False, False, False, True, True, True]
    tracker.start(torch.tensor([0]))
    assert not tracker.slowed.item()


def test_the_moment_a_slapped_ball_turns_around_is_not_slow() -> None:
    """튕기는 공은 방향이 바뀌는 순간 속도가 0을 지난다. 닿은 step에 그 순간이 찍혀도 느려진 것이 아니다."""
    tracker = StopTracker(1, "cpu", StopJudgeCfg())
    slap = [_Ball(5.0), _Ball(0.2, True), _Ball(3.0, True), _Ball(3.0, x=0.35)]
    seen = _run_stop(tracker, slap + [_Ball(3.0, x=0.5)] * 20)
    assert not any(seen["slowed"]) and not any(seen["score"])
    # 닿은 step에 정말로 멈춘 공은 바로 다음 step부터 느려진 것이다.
    seen = _run_stop(tracker, [_Ball(5.0), _Ball(0.2, True)] + [_Ball(0.2)] * 20)
    assert seen["slowed"][:3] == [False, False, True]
    assert 5.0 * max(seen["score"]) == pytest.approx(5.0 * (1.0 - 0.2 / 2.4))


@pytest.mark.parametrize("wait", (1, 2, 5, 10))
def test_kicking_the_stopped_ball_away_quickly_keeps_the_stop_score(wait) -> None:
    """0.3초가 되기 전에 다시 찬 공은 가장 느렸던 순간의 속도와 자리로 잰다."""
    tracker = StopTracker(1, "cpu", StopJudgeCfg())
    balls = [_Ball(3.0, True), *[_Ball(0.3)] * wait, _Ball(4.0, True, x=0.4)]
    balls += [_Ball(4.0, x=0.4 + 0.08 * step) for step in range(1, 30)]
    seen = _run_stop(tracker, balls)
    assert seen["score"][14] == pytest.approx(1.0 - 0.3 / 2.4)
    assert seen["stopped"] == _saved_at(14, len(balls))
    assert tracker.speed_out.item() == pytest.approx(0.3)


def test_a_ball_that_rolled_out_by_itself_is_measured_after_0_3_seconds() -> None:
    """로봇이 다시 차지 않은 공은 한때 느렸어도 0.3초 뒤의 속도와 자리로 잰다."""
    tracker = StopTracker(1, "cpu", StopJudgeCfg())
    # 앞 공을 다시 찼던 것은 새 공에 남지 않는다.
    _run_stop(tracker, [_Ball(3.0, True), _Ball(0.3), _Ball(4.0, True), *[_Ball(4.0)] * 20])
    balls = [_Ball(3.0, True), _Ball(0.3), *[_Ball(1.2)] * 20]
    assert _run_stop(tracker, balls)["score"][14] == pytest.approx(0.5)
    far = [_Ball(3.0, True), _Ball(0.3), *[_Ball(1.2, x=0.7)] * 20]
    assert not any(_run_stop(tracker, far)["score"])
    # 로봇 뒤에서 느려진 공을 다시 차도 멈춘 것이 아니다.
    behind = [_Ball(3.0, True), _Ball(0.3, x=-0.2), _Ball(4.0, True), *[_Ball(4.0)] * 20]
    assert not any(_run_stop(tracker, behind)["score"])


def test_stop_tracker_leaves_other_robots_as_they_are() -> None:
    """일부만 새 공을 받거나 ``dt``가 0이어도 다른 로봇은 그대로이고, ``frozen``은 판정을 남긴다."""
    tracker = StopTracker(3, "cpu", StopJudgeCfg())
    tracker.start(torch.arange(3))

    def step(dt: list[float], frozen=None, *, touched: bool = False, speed: float = 0.3) -> None:
        """세 로봇 앞 0.3 m의 공이 ``speed``로 움직이는 한 step을 돌린다."""
        state = StopState(
            touched=torch.full((3,), touched),
            ball_speed=torch.full((3,), speed),
            ball_b=torch.tensor([[0.3, 0.0]]).repeat(3, 1),
            front_fast=torch.ones(3, dtype=torch.bool),
            speed_in=torch.full((3,), 5.0),
        )
        tracker.update(state, torch.tensor(dt), None if frozen is None else torch.tensor(frozen))

    step([DT] * 3, touched=True, speed=3.0)
    for _ in range(5):
        step([DT, 0.0, DT])
    assert tracker.slowed.tolist() == [True, False, True]
    tracker.start(torch.tensor([0]))  # 0번 로봇만 새 공을 받는다.
    assert tracker.slowed.tolist() == [False, False, True]
    assert tracker.watching.tolist() == [False, True, True]
    for _ in range(9):
        step([DT] * 3)
    assert tracker.score.tolist() == pytest.approx([0.0, 0.0, 0.875])  # 0번은 아직 닿지 않았다.
    assert tracker.stopped.tolist() == [False, False, True]
    step([0.0] * 3, [True] * 3, speed=3.0)
    assert tracker.score.tolist() == pytest.approx([0.0, 0.0, 0.875])
    assert tracker.stopped.tolist() == [False, False, True]
    for _ in range(5):
        step([0.0, DT, 0.0])
    assert tracker.score.tolist() == pytest.approx([0.0, 0.875, 0.0])  # 1번 로봇의 열다섯 번째 step
    tracker.forget_verdicts(torch.tensor([1]))
    assert not tracker.score.any() and not tracker.stopped.any()
    assert tracker.speed_out.tolist() == pytest.approx([0.0, 0.3, 0.3])


# --- 세 판정기를 이어서: 점수가 만드는 순서 -------------------------------------------------


def _points(balls: list[tuple[float, float, bool]], *, front_fast: bool) -> float:
    """5 m/s로 오던 공 하나의 점수를 7.1절의 가중치로 더한다. 한 step의 순서는 실제로 부르는 것과 같다.

    ``balls``는 step마다의 (속도, θ에서 벗어난 각도(도), 로봇이 닿았는가)이다.
    """
    robot, dt = torch.tensor([0]), torch.tensor([DT])
    clear = ClearTracker(1, "cpu", ClearJudgeCfg())
    save = SaveTracker(1, "cpu", SaveJudgeCfg())
    stop = StopTracker(1, "cpu", StopJudgeCfg())
    clear.start(robot, torch.tensor([5.0]))
    save.start(robot)
    stop.start(robot)
    total, front, before = 0.0, torch.tensor([front_fast]), 5.0
    for speed, angle, touched in [(5.0, 180.0, False), *balls]:
        hit = torch.tensor([touched])
        save.update(SaveState(hit, torch.tensor([abs(angle) > 90.0])), dt)
        ball_b = torch.tensor([[0.3, 0.0]])
        stop.update(
            StopState(hit, torch.tensor([speed]), ball_b, front, torch.tensor([before])), dt
        )
        allowed = (~front | stop.slowed).item()
        clear.update(
            _clear_state(touched=touched, closing=1.0, speed=speed, angle=angle, allowed=allowed),
            dt,
        )
        total += 2.0 * save.saved.item() + 5.0 * stop.score.item()
        for name, weight in zip(SCORES, (10.0, 4.0, 5.0), strict=True):
            total += weight * getattr(clear, name).item() * DT
        before = speed
    return total


@pytest.mark.parametrize("wait", (2, 5, 12, 20))
def test_the_outcome_order_of_the_plan(wait) -> None:
    """정면의 빠른 땅볼은 멈추고 걷어냄 > 막기만 함 >= 한 번에 차냄이고, 옆 공은 둘 다 전부이다."""
    still, out = [(0.3, 0.0, False)], [(5.0, 0.0, False)]
    stop = [(3.0, 180.0, True)]
    both = stop + still * wait + [(5.0, 0.0, True)] + out * 20
    slap = [(5.0, 0.0, True)] + out * 20
    block = stop + still * 20
    clear = 10.0 * FULL + 4.0 * FULL + 5.0 * 5.0 * FULL
    assert _points(both, front_fast=True) == pytest.approx(2.0 + 4.375 + clear, rel=1e-3)
    assert _points(slap, front_fast=True) == pytest.approx(2.0)
    # 튕기는 순간(0.2 m/s)이 닿은 step에 찍혀도 한 번에 차낸 것이다.
    assert _points([(0.2, 0.0, True), *slap], front_fast=True) == pytest.approx(2.0)
    assert 2.0 < _points(block, front_fast=True) == pytest.approx(2.0 + 4.375)
    assert _points(slap, front_fast=False) == pytest.approx(2.0 + clear, rel=1e-3)


# --- 끝난 이벤트의 성공 ---------------------------------------------------------------------

_ENDINGS = ("cleared", "cleared_well", "safe", "timed_out", "conceded", "fell")


def _judge(kind: BallKind, *happened: str, reached: bool = True) -> tuple[bool, bool]:
    """``happened``의 일이 있었던 이벤트 하나의 (세는가, 성공인가)."""
    flags = {name: torch.tensor([name in happened]) for name in _ENDINGS}
    counted, success = judge_success(
        torch.tensor([int(kind)]), reached=torch.tensor([reached]), **flags
    )
    return bool(counted), bool(success)


@pytest.mark.parametrize(
    ("happened", "ground", "high", "near"),
    (
        (("cleared", "cleared_well"), True, True, True),
        (("cleared",), True, True, False),  # 1 m/s는 넘었지만 2 m/s에 못 미친 걷어냄
        (("safe",), True, True, False),
        (("timed_out",), False, True, False),
        (("conceded",), False, False, False),
        (("cleared", "cleared_well", "conceded"), False, False, False),
        (("cleared", "cleared_well", "fell"), False, False, False),  # 마무리에서 넘어졌다.
        (("safe", "fell"), False, False, False),
        (("fell",), False, False, False),
    ),
)
def test_the_success_rule_of_every_kind(happened, ground, high, near) -> None:
    """8장의 성공: 땅볼과 중간 공은 걷어냄이나 안전, 가까운 공은 2 m/s로 걷어냄, 높은 공은 실점만 없으면."""
    assert _judge(BallKind.GROUND, *happened) == (True, ground)
    assert _judge(BallKind.MID, *happened) == (True, ground)
    assert _judge(BallKind.HIGH, *happened) == (True, high)
    assert _judge(BallKind.NEAR, *happened) == (True, near)


def test_events_that_are_not_counted() -> None:
    """끝나는 조건에 걸리지 않은 이벤트, 공이 없는 로봇, 0.8 m 안에 오지 않은 가까운 공은 세지 않는다."""
    for kind in (BallKind.GROUND, BallKind.MID, BallKind.HIGH, BallKind.NEAR):
        assert not _judge(kind)[0]
    assert not _judge(BallKind.NONE, "fell")[0]
    assert not _judge(BallKind.NEAR, "safe", reached=False)[0]
    assert _judge(BallKind.NEAR, "conceded", reached=False) == (True, False)
    assert _judge(BallKind.NEAR, "safe", "fell", reached=False) == (True, False)
    assert _judge(BallKind.GROUND, "safe", reached=False) == (True, True)


def test_every_robot_is_judged_by_its_own_event() -> None:
    """여러 로봇을 한꺼번에 넘겨도 로봇마다 자기 종류와 결과로 정한다."""
    flags = {name: torch.zeros(4, dtype=torch.bool) for name in _ENDINGS}
    flags["safe"][:] = True
    flags["conceded"][2] = True
    counted, success = judge_success(
        torch.tensor([0, 3, 2, 2]), reached=torch.ones(4, dtype=torch.bool), **flags
    )
    assert counted.all()
    assert success.tolist() == [True, False, False, True]
