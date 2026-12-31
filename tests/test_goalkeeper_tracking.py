"""goalkeeper 판정 검사: 돌아가는 거리, 걷어내기 판정과 점수, 막음, 발 앞에 멈춤."""

import math

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper.config.k1.reward_cfgs import walk_reward_cfgs
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_tracking import (
    ApproachCfg,
    ClearJudgeCfg,
    ClearState,
    ClearTracker,
    SaveJudgeCfg,
    SaveState,
    SaveTracker,
    path_to_ball,
)

DT = 0.02


# --- 돌아가는 거리 (v3의 검사 그대로) -------------------------------------------------------


def _path(x: float, y: float) -> float:
    """원점의 공을 +x로 걷어낼 때 ``(x, y)``에 있는 로봇의 거리."""
    return path_to_ball(
        torch.tensor([[x, y]]), torch.zeros((1, 2)), torch.zeros(1), ApproachCfg()
    ).item()


def test_a_robot_behind_the_ball_walks_straight_to_it() -> None:
    """이미 뒤쪽이면 공까지의 직선거리이다."""
    assert _path(-2.0, 0.0) == pytest.approx(2.0, abs=1e-5)
    assert _path(-0.2, 0.0) == pytest.approx(0.2, abs=1e-5)


def test_a_robot_in_front_has_to_walk_around_the_ball() -> None:
    """공 앞 2 m에 있으면 원에 닿는 선 + 원둘레 + 뒤에서 들어가는 거리이다."""
    radius, around = 0.35, math.radians(150)
    tangent = math.sqrt(2.0**2 - radius**2)
    expected = tangent + radius * (around - math.acos(radius / 2.0)) + radius
    assert _path(2.0, 0.0) == pytest.approx(expected, abs=1e-4)
    assert _path(0.35, 0.0) == pytest.approx(radius * (1.0 + around), abs=1e-4)


def test_the_path_has_no_jumps_and_never_pays_for_pushing_through() -> None:
    """가까운 두 점의 거리는 비슷하고, 앞에서 공에 다가가도 이득이 없다."""
    torch.manual_seed(0)
    robot = torch.empty((200_000, 2)).uniform_(-1.5, 1.5)
    step = 0.001 * torch.nn.functional.normalize(torch.randn_like(robot), dim=-1)
    ball, direction = torch.zeros_like(robot), torch.zeros(len(robot))
    change = path_to_ball(robot + step, ball, direction, ApproachCfg()) - path_to_ball(
        robot, ball, direction, ApproachCfg()
    )
    away = robot.norm(dim=-1) > 0.2  # 공 반지름과 발 크기 때문에 몸통은 이보다 가까울 수 없다.
    assert change[away].abs().max() < 0.0035  # 원 안에서는 각도가 빨리 변해 조금 더 크다.
    assert _path(0.35, 0.0) == pytest.approx(_path(0.2, 0.0), abs=1e-4)
    assert _path(0.6, 0.0) > _path(0.0, 0.6) > _path(-0.6, 0.0)


# --- 걷어내기 판정: v3의 킥 판정에서 옮긴 검사 ----------------------------------------------


class _Kick:
    """공 하나를 손으로 차 보는 시험대. 걷어낼 방향은 항상 +x이다."""

    def __init__(self, ball_speed: float = 0.0) -> None:
        """새 공을 받은 로봇 한 대를 만든다."""
        self.tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
        self.tracker.start(torch.tensor([0]), torch.tensor([ball_speed]))
        self.points = {"direction": 0.0, "speed": 0.0, "strong": 0.0}
        self.good = self.wrong = self.succeeded = 0

    def run(self, steps: int = 1, *, speed=0.0, angle=0.0, touched=False, closing=0.0, **other):
        """``steps`` 동안 공이 ``speed``, ``angle``로 움직이는 것을 지켜본다."""
        for _ in range(steps):
            state = ClearState(
                signal=torch.tensor([other.get("signal", True)]),
                touched=torch.tensor([touched]),
                closing_speed=torch.tensor([closing]),
                ball_velocity=torch.tensor([[speed * math.cos(angle), speed * math.sin(angle)]]),
                direction=torch.zeros(1),
                base_height=torch.tensor([other.get("height", 0.52)]),
            )
            self.tracker.update(state, torch.tensor([DT]))
            for name in self.points:
                score = getattr(self.tracker, f"{name}_score")
                self.points[name] += score.item() * DT
            self.good += int(self.tracker.good)
            self.wrong += int(self.tracker.wrong)
            self.succeeded += int(self.tracker.succeeded)
        return self

    def strike(self, **how):
        """멈춘 공을 한 번 찬다."""
        return self.run().run(touched=True, closing=3.0, **how).run(15, **how)


def test_a_strong_straight_kick_succeeds_once_and_earns_the_full_score() -> None:
    """정확하고 빠른 킥은 한 번만 인정되고, 0.2초 동안의 방향 점수를 모두 받는다."""
    kick = _Kick().strike(speed=5.0)
    assert (kick.good, kick.wrong, kick.succeeded) == (1, 0, 1)
    assert kick.tracker.kicked.item()
    full = sum(1.0 - step / 50.0 for step in range(10)) * DT
    assert kick.points["direction"] == pytest.approx(full, rel=1e-3)
    assert kick.points["speed"] == pytest.approx(full, rel=1e-2)
    assert kick.points["strong"] == pytest.approx(5.0 * full, rel=1e-3)


@pytest.mark.parametrize(
    ("speed", "angle", "good", "succeeded"),
    (
        (3.0, math.radians(14), 1, 1),
        (3.0, math.radians(16), 1, 1),  # v3에서는 15도를 넘어 성공이 아니었다.
        (1.5, 0.0, 1, 0),  # 걷어낸 것이지만 성공은 아니다.
        (3.0, math.radians(50), 0, 0),
        (0.8, 0.0, 0, 0),
        (3.0, math.pi, 0, 0),
    ),
)
def test_the_result_decides_between_a_kick_and_a_wrong_touch(speed, angle, good, succeeded) -> None:
    """멈춘 공을 45도 넘게 틀리게 보내거나 1 m/s보다 느리게 보내면 잘못 건드린 것이다."""
    kick = _Kick().strike(speed=speed, angle=angle)
    assert (kick.good, kick.wrong, kick.succeeded) == (good, 1 - good, succeeded)
    assert kick.tracker.kicked.item() == bool(good)


def test_the_direction_is_judged_as_loosely_as_the_first_level_of_v3() -> None:
    """방향 기준은 v3의 1단계 값이다. 10도 틀려도 점수가 거의 그대로이고 20도 틀려도 이득이다."""
    straight = _Kick().strike(speed=3.0).points["direction"]
    assert _Kick().strike(speed=3.0, angle=math.radians(10)).points["direction"] > 0.9 * straight
    assert _Kick().strike(speed=3.0, angle=math.radians(20)).points["direction"] > 0.1


def test_the_score_keeps_asking_for_a_harder_kick_up_to_five() -> None:
    """목표는 5.0 m/s이다. 3.5에서 4.5로 세게 차면 속도 점수가 40% 넘게 늘어야 한다."""
    cfg = walk_reward_cfgs()
    speeds = [2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    scores = []
    for speed in speeds:
        points = _Kick().strike(speed=speed).points
        scores.append(
            cfg["ball_speed"].weight * points["speed"]
            + cfg["ball_strong"].weight * points["strong"]
        )
    assert scores == sorted(scores)
    assert scores[5] > 1.4 * scores[3]


def test_kicking_the_wrong_way_hard_never_pays() -> None:
    """반대로 세게 차면 방향과 속도 점수가 모두 음수이다."""
    points = _Kick().strike(speed=3.5, angle=math.pi).points
    assert points["direction"] < 0 and points["strong"] < 0


def test_a_ball_that_was_already_rolling_loses_less_for_a_wrong_direction() -> None:
    """2 m/s로 구르던 공은 반대로 나가도 멈춘 공의 10분의 1만 깎는다(B-Human)."""
    back = {"speed": 3.0, "angle": math.pi}
    still = _Kick().strike(**back).points["direction"]
    rolling = _Kick(ball_speed=2.0).run(speed=2.0).run(touched=True, closing=3.0, **back)
    assert still < 0
    assert rolling.run(15, **back).points["direction"] == pytest.approx(0.1 * still, rel=1e-3)


def test_a_rolling_ball_that_hits_the_robot_is_not_its_fault() -> None:
    """구르는 공이 와서 부딪히면 세지 않고, 발이 공 쪽으로 움직였을 때만 센다."""
    bumped = _Kick(ball_speed=0.8).run(speed=0.8).run(touched=True, speed=0.5, angle=2.0).run(15)
    assert (bumped.good, bumped.wrong) == (0, 0)
    kicked = _Kick(ball_speed=0.8).run(speed=0.8).run(touched=True, closing=2.0, speed=3.0)
    assert kicked.run(15, speed=3.0).good == 1


def test_a_ball_stuck_at_the_feet_is_punished_once() -> None:
    """공이 발에 붙어 있어도 벌점은 한 번이고, 떨어졌다가 다시 닿으면 새로 센다."""
    kick = _Kick().run(60, touched=True, closing=0.5, speed=0.3)
    assert kick.wrong == 1 and not kick.tracker.kicked.item()
    kick.run(6).run(touched=True, closing=3.0, speed=3.0).run(12, speed=3.0)
    assert (kick.wrong, kick.good) == (1, 1)


def test_nothing_is_counted_without_the_signal_but_a_started_kick_is_finished() -> None:
    """신호 0에서는 닿아도 세지 않는다. 닿은 뒤에 신호가 꺼지면 그 킥은 끝까지 본다."""
    walking = _Kick().run(5, signal=False).run(5, touched=True, speed=3.0, signal=False)
    assert (walking.good, walking.wrong) == (0, 0)
    started = _Kick().run(touched=True, closing=3.0, speed=3.0).run(12, speed=3.0, signal=False)
    assert started.good == 1


# --- 걷어내기 판정: 골키퍼에서 달라진 것 ----------------------------------------------------


def _clear(tracker, *, speed_before, angle_deg, speed_after, closing=1.0, height=0.52):
    """공에 한 번 닿고 0.2초 동안 공이 angle_deg 방향으로 speed_after로 나가는 상황을 돌린다."""
    one = torch.ones(1)
    tracker.start(torch.tensor([0]), torch.tensor([speed_before]))
    angle = math.radians(angle_deg)
    velocity = speed_after * torch.tensor([[math.cos(angle), math.sin(angle)]])
    for step in range(10):
        tracker.update(
            ClearState(
                signal=one.bool(),
                touched=torch.tensor([step == 0]),
                closing_speed=torch.tensor([closing]),
                ball_velocity=velocity,
                direction=torch.zeros(1),
                base_height=torch.tensor([height]),
            ),
            0.02 * one,
        )


def test_rough_direction_counts_as_cleared() -> None:
    """40도 틀리게 3 m/s로 나가도 걷어낸 것이고 성공이다."""
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
    _clear(tracker, speed_before=0.0, angle_deg=40, speed_after=3.0)
    assert tracker.good.all() and tracker.succeeded.all() and not tracker.wrong.any()


def test_no_ready_pose_needed_for_a_moving_ball() -> None:
    """오는 공을 자세를 잡지 않고 바로 걷어내도 성공이고 방향 점수를 받는다."""
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
    _clear(tracker, speed_before=3.0, angle_deg=0, speed_after=5.0)
    assert tracker.succeeded.all() and tracker.direction_score.item() > 0.0


def test_wrong_touch_only_for_slow_balls() -> None:
    """멈춘 공을 밀기만 하면 잘못 건드린 것이고, 오는 공을 막은 것은 아니다."""
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
    _clear(tracker, speed_before=0.0, angle_deg=0, speed_after=0.5)
    assert tracker.wrong.all()  # 멈춘 공을 밀기만 함
    _clear(tracker, speed_before=3.0, angle_deg=120, speed_after=1.5)
    assert not tracker.wrong.any()  # 오는 공을 막은 것


def _touch_incoming(speeds: tuple[float, ...], angles_deg: tuple[float, ...]) -> ClearTracker:
    """오는 공에 발을 대고, 닿은 step부터 step마다 공의 속도와 방향이 주어진 대로인 상황을 돌린다."""
    tracker, one = ClearTracker(1, "cpu", ClearJudgeCfg()), torch.ones(1)
    tracker.start(torch.tensor([0]), torch.tensor([5.0]))
    for step in range(10):
        speed = speeds[min(step, len(speeds) - 1)]
        angle = math.radians(angles_deg[min(step, len(angles_deg) - 1)])
        tracker.update(
            ClearState(
                signal=one.bool(),
                touched=torch.tensor([step == 0]),
                closing_speed=one,
                ball_velocity=speed * torch.tensor([[math.cos(angle), math.sin(angle)]]),
                direction=torch.zeros(1),
                base_height=torch.tensor([0.52]),
            ),
            0.02 * one,
        )
    return tracker


@pytest.mark.parametrize("first_angle", (180, 85, 60), ids=("incoming", "sideways", "slanted"))
def test_the_speed_a_shot_arrived_with_is_not_the_speed_of_a_clear(first_angle) -> None:
    """오던 속도나 옆으로 튄 속도는 걷어낸 속도가 아니다. 멈춘 공이 천천히 나오면 걷어낸 것이 아니다."""
    trapped = _touch_incoming((4.9, 0.3), (first_angle, 0))
    assert not trapped.good.any() and not trapped.kicked.any() and not trapped.wrong.any()
    assert trapped.peak_speed.item() == pytest.approx(0.3)


def test_an_incoming_ball_sent_out_is_judged_by_the_speed_it_leaves_with() -> None:
    """닿은 step에 아직 골대 쪽으로 가던 공도 2.4 m/s로 나가면 걷어낸 것이고, 속도는 2.4 m/s이다."""
    cleared = _touch_incoming((4.9, 2.4), (180, 20))
    assert cleared.good.all() and cleared.succeeded.all()
    assert cleared.peak_speed.item() == pytest.approx(2.4)


def test_passive_rebound_is_not_a_clear() -> None:
    """가만히 선 다리에 맞고 튕긴 공은 걷어낸 것이 아니다."""
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
    _clear(tracker, speed_before=3.0, angle_deg=0, speed_after=2.5, closing=0.0)
    assert not tracker.good.any() and not tracker.kicked.any()


def test_crouched_kick_scores_zero() -> None:
    """몸통이 0.45 m 아래로 주저앉은 채 차면 방향 점수가 0이다."""
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
    _clear(tracker, speed_before=0.0, angle_deg=0, speed_after=4.0, height=0.40)
    assert tracker.direction_score.item() == 0.0


def test_a_new_ball_starts_from_a_clean_record() -> None:
    """새 공을 받으면 앞 공의 잘못 건드림과 걷어냄이 남지 않아, 곧바로 다시 걷어낼 수 있다."""
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
    _clear(tracker, speed_before=0.0, angle_deg=0, speed_after=0.5)
    assert tracker.wrong.all()
    for _ in range(2):
        _clear(tracker, speed_before=0.0, angle_deg=0, speed_after=3.0)
        assert tracker.good.all() and tracker.kicked.all()


def test_clear_tracker_leaves_a_robot_with_zero_dt_as_it_is() -> None:
    """``dt``가 0인 로봇의 판정은 멈춰 있고, 다른 로봇의 판정은 그대로 진행된다."""
    tracker = ClearTracker(2, "cpu", ClearJudgeCfg())
    tracker.start(torch.tensor([0, 1]), torch.zeros(2))

    def step(dt: list[float], touched: bool) -> None:
        """두 로봇의 공이 +x로 3 m/s로 나가는 한 step을 돌린다."""
        state = ClearState(
            signal=torch.ones(2, dtype=torch.bool),
            touched=torch.tensor([touched, touched]),
            closing_speed=torch.full((2,), 3.0),
            ball_velocity=torch.tensor([[3.0, 0.0], [3.0, 0.0]]),
            direction=torch.zeros(2),
            base_height=torch.full((2,), 0.52),
        )
        tracker.update(state, torch.tensor(dt))

    step([DT, DT], touched=True)
    for _ in range(9):
        step([DT, 0.0], touched=True)
    assert tracker.good.tolist() == [True, False]
    assert tracker.kicked.tolist() == [True, False]
    assert tracker.steps.tolist() == [0, 1]
    assert tracker.peak_speed.tolist() == [3.0, 3.0]
    assert tracker.direction_score[1].item() == 0.0  # 멈춘 동안에는 점수도 없다.
    for _ in range(9):
        step([0.0, DT], touched=False)
    assert tracker.good.tolist() == [False, True]
    assert tracker.kicked.tolist() == [True, True]


def test_clear_tracker_keeps_the_verdict_of_a_robot_whose_time_did_not_flow() -> None:
    """시간이 흐르지 않은 로봇(``frozen``)의 한 step짜리 판정과 점수는 지난 갱신의 값 그대로 남는다.

    다른 로봇만 reset하는 갱신에서는 모든 로봇의 시간이 흐르지 않는다. 그때 판정을 지우면 다음 step의
    보상이 읽지 못한다. ``dt``만 0인 로봇(이벤트가 진행 중이 아니어서 판정기만 멈춘 로봇)의 판정과
    점수는 전처럼 그 갱신에서 없어진다. ``forget_verdicts``는 고른 로봇의 판정과 점수만 지운다.
    """
    tracker = ClearTracker(3, "cpu", ClearJudgeCfg())
    scores = ("direction_score", "speed_score", "strong_score")

    def step(dt: list[float], frozen: list[bool] | None = None, *, touched: bool, speed: float):
        """세 로봇의 공이 +x로 ``speed``(m/s)로 나가는 한 step을 돌린다."""
        state = ClearState(
            signal=torch.ones(3, dtype=torch.bool),
            touched=torch.full((3,), touched),
            closing_speed=torch.full((3,), 3.0),
            ball_velocity=torch.tensor([[speed, 0.0]]).repeat(3, 1),
            direction=torch.zeros(3),
            base_height=torch.full((3,), 0.52),
        )
        tracker.update(state, torch.tensor(dt), None if frozen is None else torch.tensor(frozen))

    def judged(speed: float) -> None:
        """멈춘 새 공을 차서, 닿은 지 열 번째 step(판정이 나는 step)까지 돌린다."""
        tracker.start(torch.arange(3), torch.zeros(3))
        step([DT] * 3, touched=True, speed=speed)
        for _ in range(9):
            step([DT] * 3, touched=False, speed=speed)

    # 로봇 0은 시간이 흐르지 않았고, 로봇 1은 판정기만 멈췄고, 로봇 2는 한 step 더 진행한다.
    stopped = dict(dt=[0.0, 0.0, DT], frozen=[True, False, False])
    judged(speed=3.0)
    assert tracker.good.all() and tracker.succeeded.all() and not tracker.wrong.any()
    before = {name: getattr(tracker, name)[0].item() for name in scores}
    assert before["direction_score"] > 0.5 and all(value > 0.0 for value in before.values())
    for _ in range(2):
        step(**stopped, touched=False, speed=3.0)
        assert tracker.good.tolist() == [True, False, False]
        assert tracker.succeeded.tolist() == [True, False, False]
        for name in scores:
            assert getattr(tracker, name).tolist() == [before[name], 0.0, 0.0], name
    tracker.forget_verdicts(torch.tensor([0]))
    assert not tracker.good.any() and not tracker.succeeded.any()
    assert all(torch.count_nonzero(getattr(tracker, name)) == 0 for name in scores)
    # 판정만 지운다. 걷어낸 공이라는 것과 공이 나간 속도는 그대로이다.
    assert tracker.kicked.all() and tracker.peak_speed.tolist() == [3.0] * 3

    judged(speed=0.5)  # 건드리기만 한 공
    assert tracker.wrong.all() and not tracker.good.any()
    step(**stopped, touched=False, speed=0.5)
    assert tracker.wrong.tolist() == [True, False, False]
    tracker.forget_verdicts(torch.tensor([0]))
    assert not tracker.wrong.any()


# --- 막음과 발 앞에 멈춤 --------------------------------------------------------------------


def _save(tracker, *, incoming, speeds, on_target_after, ground=True, ball_x=0.3):
    """오던 공에 닿은 뒤 step마다 speeds의 속도가 되는 상황을 돌린다."""
    tracker.start(torch.tensor([0]), torch.tensor([incoming]))
    seen = {"saved": False, "trapped": False}
    for step, speed in enumerate(speeds):
        tracker.update(
            SaveState(
                touched=torch.tensor([step == 0]),
                on_target=torch.tensor([step == 0 or on_target_after]),
                ball_speed=torch.tensor([speed]),
                ball_b=torch.tensor([[ball_x, 0.0]]),
                ground=torch.tensor([ground]),
            ),
            torch.tensor([0.02]),
        )
        seen["saved"] |= bool(tracker.saved.item())
        seen["trapped"] |= bool(tracker.trapped.item())
    return seen


def test_saved_once_when_ball_no_longer_goes_in() -> None:
    """골문으로 가던 공이 닿은 뒤 골문으로 가지 않으면 막은 것이다. 맞고 들어가면 아니다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    assert _save(tracker, incoming=3.0, speeds=[2.0] * 20, on_target_after=False) == {
        "saved": True,
        "trapped": False,
    }
    # 맞고 들어가는 중
    assert _save(tracker, incoming=3.0, speeds=[2.0] * 20, on_target_after=True)["saved"] is False


def test_trap_only_for_fast_ground_balls_stopped_in_front() -> None:
    """4 m/s 넘게 오던 땅볼이 0.3초 안에 발 앞 0.6 m 안에서 느려졌을 때만 멈춘 것이다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    stopped = [3.0, 2.0, 1.5] + [0.5] * 17
    assert _save(tracker, incoming=5.0, speeds=stopped, on_target_after=False)["trapped"] is True
    # 4 m/s 아래
    assert _save(tracker, incoming=3.0, speeds=stopped, on_target_after=False)["trapped"] is False
    # 튕겨 나감
    assert (
        _save(tracker, incoming=5.0, speeds=[3.0] * 20, on_target_after=False)["trapped"] is False
    )
    assert (
        _save(tracker, incoming=5.0, speeds=stopped, on_target_after=False, ball_x=0.9)["trapped"]
        is False
    )
    assert (
        _save(tracker, incoming=5.0, speeds=stopped, on_target_after=False, ground=False)["trapped"]
        is False
    )


def test_a_ball_stopped_behind_the_robot_is_not_trapped() -> None:
    """공이 로봇 뒤 0.3 m에서 느려진 것은 발 앞에 멈춘 것이 아니다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    stopped = [3.0, 2.0, 1.5] + [0.5] * 17
    assert (
        _save(tracker, incoming=5.0, speeds=stopped, on_target_after=False, ball_x=-0.3)["trapped"]
        is False
    )


def _watch(tracker, steps, *, incoming=5.0, speed=0.5, touched=(0,), on_target=(0,), before=0):
    """공 하나를 ``steps`` 동안 지켜보고 step마다의 ``saved``, ``trapped``를 돌려준다.

    ``touched``와 ``on_target``은 그 값이 True인 step의 번호들이다. ``speed``는 값 하나이거나 0번
    step부터의 step별 값이다. ``before``를 주면 0번 step 앞에 그만큼의 step(번호 ``-before`` ~
    ``-1``)을 먼저 돌리고, 그 결과는 돌려주지 않는다.
    """
    tracker.start(torch.tensor([0]), torch.tensor([incoming]))
    saved, trapped = [], []
    for step in range(-before, steps):
        tracker.update(
            SaveState(
                touched=torch.tensor([step in touched]),
                on_target=torch.tensor([step in on_target]),
                ball_speed=torch.tensor(
                    [speed if isinstance(speed, float) else speed[max(step, 0)]]
                ),
                ball_b=torch.tensor([[0.3, 0.0]]),
                ground=torch.tensor([True]),
            ),
            torch.tensor([DT]),
        )
        saved.append(bool(tracker.saved.item()))
        trapped.append(bool(tracker.trapped.item()))
    return saved[before:], trapped[before:]


def test_saved_and_trapped_are_reported_for_one_step_each() -> None:
    """막음은 처음 닿고 0.2초 뒤에, 멈춤은 조건이 맞은 첫 step에 한 번씩만 낸다. 새 공에서도 같다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    for _ in range(2):
        saved, trapped = _watch(tracker, 30, touched=range(30))
        assert saved == [False] * 9 + [True] + [False] * 20
        assert trapped == [True] + [False] * 29
        assert tracker.touched_ever.item()


def test_a_ball_that_was_not_going_in_cannot_be_saved() -> None:
    """골문으로 가지 않던 공은 건드려도 막은 것이 아니다. 닿은 적이 있다는 것만 남는다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    still = {"incoming": 0.0, "speed": 0.0, "on_target": ()}
    saved, _ = _watch(tracker, 30, **still)
    assert not any(saved) and tracker.touched_ever.item()
    never_touched, _ = _watch(tracker, 30, touched=(), on_target=range(30))
    assert not any(never_touched) and not tracker.touched_ever.item()
    # 앞 공이 골문으로 가고 있었던 것은 새 공에 남지 않는다.
    saved, _ = _watch(tracker, 30, **still)
    assert not any(saved)


def test_a_ball_deflected_within_the_contact_step_is_saved() -> None:
    """닿은 것을 아는 step에 공이 이미 튕겨 나갔어도, 그 직전에 골문으로 가고 있었으면 막은 것이다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    saved, _ = _watch(tracker, 30, speed=2.0, on_target=(-2, -1), before=2)
    assert saved == [False] * 9 + [True] + [False] * 20


def test_a_second_touch_that_stops_the_ball_is_saved_once() -> None:
    """처음 닿고 0.2초 뒤에도 골문으로 가던 공을 다시 닿아 막으면, 그 접촉의 0.2초 뒤에 한 번 막은 것이다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    # 0번 step에 정강이에, 14번 step에 발에 닿는다. 공은 15번 step까지 골문으로 간다.
    saved, _ = _watch(tracker, 60, speed=2.0, touched=(0, 14), on_target=range(16))
    assert saved == [False] * 23 + [True] + [False] * 36
    # 막은 뒤에 공이 다시 골문으로 가서 또 막아도, 이벤트마다 한 번만 낸다.
    twice = (*range(16), *range(30, 40))
    saved, _ = _watch(tracker, 60, speed=2.0, touched=(0, 14, 35), on_target=twice)
    assert saved == [False] * 23 + [True] + [False] * 36


def test_a_second_touch_is_judged_like_the_first() -> None:
    """다시 닿은 것도 닿은 step이나 그 직전 step에 골문으로 가던 공이어야 막은 것이다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    # 20번 step에 다시 닿은 것을 알았을 때 공은 이미 튕겨 나갔다. 19번 step에는 골문으로 가고 있었다.
    saved, _ = _watch(tracker, 60, speed=2.0, touched=(0, 20), on_target=range(20))
    assert saved == [False] * 29 + [True] + [False] * 30
    # 다시 닿기 전에 이미 골문에서 벗어난 공은 건드려도 막은 것이 아니다.
    saved, _ = _watch(tracker, 60, speed=2.0, touched=(0, 20), on_target=range(12))
    assert not any(saved)
    # 지켜보는 0.2초 안에 또 닿은 것은 새로 세지 않는다. 처음 닿고 0.2초 뒤에 판정한다.
    saved, _ = _watch(tracker, 60, speed=2.0, touched=(0, 5), on_target=range(7))
    assert saved == [False] * 9 + [True] + [False] * 50


def test_a_touch_on_the_step_the_watch_ends_starts_the_next_watch() -> None:
    """0.2초가 끝나는 step에 닿은 것은 그다음 지켜보기의 시작이다. 그 step은 빠지지 않는다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    saved, _ = _watch(tracker, 60, speed=2.0, touched=(0, 9), on_target=range(10))
    assert saved == [False] * 18 + [True] + [False] * 41
    # 계속 닿아 있어도 같다. 골문으로 가는 동안에는 막은 것이 아니고, 벗어난 뒤의 판정에서 한 번 낸다.
    saved, _ = _watch(tracker, 60, speed=2.0, touched=range(60), on_target=range(25))
    assert saved == [False] * 27 + [True] + [False] * 32


def test_watching_lasts_from_the_touch_to_the_step_before_the_verdict() -> None:
    """``watching``은 닿은 step부터 판정 직전 step까지 True이고, 판정한 step에 False로 돌아간다."""
    tracker = SaveTracker(3, "cpu", SaveJudgeCfg())
    everyone = torch.arange(3)
    tracker.start(everyone, torch.full((3,), 5.0))
    assert tracker.watching.tolist() == [False] * 3
    watching, saved = [], []
    # 세 로봇 모두 2번 step에 골문으로 가던 공에 닿는다.
    # 0번: 공이 튕겨 나간다. 11번 step(닿은 지 10 step째)에 막음이 난다.
    # 1번: 공이 12번 step까지 골문으로 가고, 판정하는 11번 step에 또 닿는다. 그 step부터 다시 지켜본다.
    # 2번: 5번 step부터 시간이 멈춘다(dt = 0). 지켜보기는 그대로 남는다.
    for step in range(25):
        tracker.update(
            SaveState(
                touched=torch.tensor([step == 2, step in (2, 11), step == 2]),
                on_target=torch.tensor([step < 3, step < 13, step < 3]),
                ball_speed=torch.full((3,), 2.0),
                ball_b=torch.tensor([[0.3, 0.0]]).repeat(3, 1),
                ground=torch.ones(3, dtype=torch.bool),
            ),
            torch.tensor([DT, DT, DT if step < 5 else 0.0]),
        )
        watching.append(tracker.watching.tolist())
        saved.append(tracker.saved.tolist())
    for robot, (first, verdict) in enumerate(((2, 11), (2, 20), (2, 25))):
        seen = [row[robot] for row in watching]
        assert seen == [first <= step < verdict for step in range(25)], robot
        assert [row[robot] for row in saved] == [step == verdict for step in range(25)], robot
    tracker.start(everyone, torch.full((3,), 5.0))  # 새 공을 받으면 지켜보기가 지워진다.
    assert tracker.watching.tolist() == [False] * 3


def test_a_new_ball_in_the_middle_of_a_watch_is_watched_from_its_own_touch() -> None:
    """지켜보는 중에 새 공을 받으면 앞 공의 지켜보기는 남지 않는다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    _watch(tracker, 5, speed=2.0, on_target=range(5))  # 닿고 5 step 만에 이벤트가 끝난다.
    saved, _ = _watch(tracker, 30, speed=2.0, touched=(3,), on_target=range(4))
    assert saved == [False] * 12 + [True] + [False] * 17


def test_a_one_step_watch_judges_every_touch_on_its_own_step() -> None:
    """``watch_steps``가 1이면 닿은 step마다 바로 판정하고, 다음 step의 접촉을 새로 본다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg(watch_steps=1))
    saved, _ = _watch(tracker, 10, speed=2.0, touched=range(10), on_target=range(3))
    assert saved == [False] * 3 + [True] + [False] * 6


def test_a_ball_that_keeps_going_in_is_never_saved() -> None:
    """지켜보기가 몇 번 이어져도, 끝날 때마다 골문으로 가고 있는 공은 막은 것이 아니다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    for touched in ((0, 14, 30), range(60), range(0, 60, 3), range(9, 60, 9)):
        saved, _ = _watch(tracker, 60, speed=2.0, touched=touched, on_target=range(60))
        assert not any(saved), touched
    # 지켜보기가 끝난 뒤에 닿지 않고 골문에서 벗어난 것도 막은 것이 아니다.
    saved, _ = _watch(tracker, 60, speed=2.0, touched=(0,), on_target=range(12))
    assert not any(saved)


def test_a_ball_the_robot_sent_toward_the_goal_itself_is_not_saved() -> None:
    """골문으로 가지 않던 공에 닿아 골문 쪽으로 보낸 뒤 다시 막은 것은 막음이 아니다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    saved, _ = _watch(tracker, 60, incoming=0.0, speed=2.0, touched=(0, 14), on_target=range(3, 16))
    assert not any(saved)


def test_trap_is_still_timed_from_the_first_touch() -> None:
    """다시 지켜보기 시작해도 발 앞에 멈춤은 이벤트에서 처음 닿은 때부터 0.3초 안에만 센다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    # 12번 step에 다시 닿아 공이 멈춘다. 처음 닿고 0.3초 안이다.
    speeds = [3.0] * 12 + [0.5] * 28
    saved, trapped = _watch(tracker, 40, speed=speeds, touched=(0, 12), on_target=range(13))
    assert saved == [False] * 21 + [True] + [False] * 18
    assert trapped == [False] * 12 + [True] + [False] * 27
    # 20번 step에 다시 닿아 공이 멈춘다. 처음 닿고 0.3초가 지났으므로 막음만 있다.
    speeds = [3.0] * 20 + [0.5] * 20
    saved, trapped = _watch(tracker, 40, speed=speeds, touched=(0, 20), on_target=range(21))
    assert saved == [False] * 29 + [True] + [False] * 10
    assert not any(trapped)


def test_trap_window_ends_fifteen_steps_after_the_touch() -> None:
    """닿은 step부터 15번째 step까지 느려지면 멈춘 것이고, 그 뒤에 느려지면 아니다."""
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    for fast_steps, trapped in ((14, True), (15, False)):
        speeds = [3.0] * fast_steps + [0.5] * 5
        seen = _save(tracker, incoming=5.0, speeds=speeds, on_target_after=False)
        assert seen["trapped"] is trapped, fast_steps


def test_save_tracker_leaves_other_robots_as_they_are() -> None:
    """``dt``가 0인 로봇과 새 공을 받지 않은 로봇의 판정은 다른 로봇 때문에 바뀌지 않는다."""
    tracker = SaveTracker(2, "cpu", SaveJudgeCfg())
    tracker.start(torch.tensor([0, 1]), torch.tensor([5.0, 5.0]))

    def step(dt: list[float], *, touched: bool = False, on_target: bool = False) -> None:
        """두 로봇 앞 0.3 m에서 공이 2 m/s로 움직이는 한 step을 돌린다."""
        state = SaveState(
            touched=torch.tensor([touched, touched]),
            on_target=torch.tensor([on_target, on_target]),
            ball_speed=torch.full((2,), 2.0),
            ball_b=torch.tensor([[0.3, 0.0], [0.3, 0.0]]),
            ground=torch.ones(2, dtype=torch.bool),
        )
        tracker.update(state, torch.tensor(dt))

    step([DT, DT], touched=True, on_target=True)
    for _ in range(4):
        step([DT, 0.0])
    tracker.start(torch.tensor([0]), torch.tensor([5.0]))  # 0번 로봇만 새 공을 받는다.
    assert tracker.touched_ever.tolist() == [False, True]
    for _ in range(8):
        step([0.0, DT])
    assert tracker.saved.tolist() == [False, False]
    step([0.0, DT])  # 1번 로봇이 닿은 뒤 열 번째로 진행한 step
    assert tracker.saved.tolist() == [False, True]
    step([0.0, 0.0], touched=True, on_target=True)  # 둘 다 멈춘 step
    assert tracker.saved.tolist() == [False, False]
    assert tracker.touched_ever.tolist() == [False, True]
    # 멈춘 step에 본 공의 방향은 남지 않는다. 0번 로봇이 닿은 공은 골문으로 가던 공이 아니다.
    for _ in range(10):
        step([DT, DT], touched=True)
        assert tracker.saved.tolist() == [False, False]
    assert tracker.touched_ever.tolist() == [True, True]


def test_a_stopped_robot_keeps_its_second_watch_as_it_is() -> None:
    """``dt``가 0인 로봇은 다시 닿기를 기다리는 중에도, 다시 지켜보는 중에도 그대로 남는다."""
    tracker = SaveTracker(2, "cpu", SaveJudgeCfg())
    tracker.start(torch.tensor([0, 1]), torch.tensor([3.0, 3.0]))

    def step(dt: list[float], *, touched: bool = False, on_target: bool = True) -> list[bool]:
        """두 로봇에 같은 공을 보여 주며 한 step을 돌리고 ``saved``를 돌려준다."""
        state = SaveState(
            touched=torch.tensor([touched, touched]),
            on_target=torch.tensor([on_target, on_target]),
            ball_speed=torch.full((2,), 2.0),
            ball_b=torch.tensor([[0.3, 0.0], [0.3, 0.0]]),
            ground=torch.ones(2, dtype=torch.bool),
        )
        tracker.update(state, torch.tensor(dt))
        return tracker.saved.tolist()

    # 둘 다 처음 닿고 0.2초 뒤에도 공이 골문으로 간다.
    assert step([DT, DT], touched=True) == [False, False]
    for _ in range(11):
        assert step([DT, DT]) == [False, False]
    # 1번 로봇이 멈춘 동안 0번 로봇만 다시 닿아 막는다.
    assert step([DT, 0.0], touched=True) == [False, False]
    for _ in range(8):
        assert step([DT, 0.0], on_target=False) == [False, False]
    assert step([DT, 0.0], on_target=False) == [True, False]
    # 1번 로봇이 이제 다시 닿는다. 멈춘 동안의 접촉과 공의 방향은 남지 않아서, 마지막으로 진행한
    # step에 골문으로 가던 공에 지금 처음 다시 닿은 것이다.
    assert step([0.0, DT], touched=True, on_target=False) == [False, False]
    for _ in range(4):
        assert step([0.0, DT], on_target=False) == [False, False]
    for _ in range(3):  # 다시 지켜보는 중에 둘 다 멈춘다.
        assert step([0.0, 0.0], touched=True) == [False, False]
    for _ in range(4):
        assert step([0.0, DT], on_target=False) == [False, False]
    assert step([0.0, DT], on_target=False) == [False, True]  # 진행한 step으로 열 번째
    assert step([DT, DT], touched=True) == [False, False]
    assert tracker.touched_ever.tolist() == [True, True]


def test_save_tracker_keeps_the_verdict_of_a_robot_whose_time_did_not_flow() -> None:
    """시간이 흐르지 않은 로봇(``frozen``)의 막음과 발 앞에 멈춤은 지난 갱신의 값 그대로 남는다.

    ``dt``만 0인 로봇(판정기만 멈춘 로봇)의 판정은 전처럼 그 갱신에서 없어지고, ``forget_verdicts``는
    고른 로봇의 판정만 지운다.
    """
    tracker = SaveTracker(3, "cpu", SaveJudgeCfg())

    def step(dt: list[float], frozen: list[bool] | None = None, *, first: bool = False) -> None:
        """5 m/s로 오던 땅볼이 세 로봇 앞 0.3 m에서 0.5 m/s가 된 한 step. ``first``면 그 step에 닿았다."""
        state = SaveState(
            touched=torch.full((3,), first),
            on_target=torch.full((3,), first),
            ball_speed=torch.full((3,), 0.5),
            ball_b=torch.tensor([[0.3, 0.0]]).repeat(3, 1),
            ground=torch.ones(3, dtype=torch.bool),
        )
        tracker.update(state, torch.tensor(dt), None if frozen is None else torch.tensor(frozen))

    # 로봇 0은 시간이 흐르지 않았고, 로봇 1은 판정기만 멈췄고, 로봇 2는 한 step 더 진행한다.
    stopped = dict(dt=[0.0, 0.0, DT], frozen=[True, False, False])
    tracker.start(torch.arange(3), torch.full((3,), 5.0))
    step([DT] * 3, first=True)
    assert tracker.trapped.all(), "닿은 step에 발 앞에서 느려져 있다"
    for _ in range(2):
        step(**stopped)
        assert tracker.trapped.tolist() == [True, False, False]
    tracker.forget_verdicts(torch.tensor([0]))
    assert not tracker.trapped.any()

    tracker.start(torch.arange(3), torch.full((3,), 5.0))
    step([DT] * 3, first=True)
    for _ in range(9):
        step([DT] * 3)
    assert tracker.saved.all(), "닿은 지 열 번째 step에 막음이 난다"
    for _ in range(2):
        step(**stopped)
        assert tracker.saved.tolist() == [True, False, False]
    tracker.forget_verdicts(torch.tensor([0]))
    assert not tracker.saved.any() and tracker.touched_ever.all()  # 판정만 지운다
