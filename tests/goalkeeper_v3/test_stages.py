"""단계, 발 뻗기 거리 G, 팔로 닿는 거리 A, 속도 상한 검사(docs/PLAN_V3.md 8장)."""

import io

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import (
    STAGES,
    Aim,
    BallKind,
    StageProgress,
    StageProgressCfg,
)

GROUND, MID, HIGH, NEAR = BallKind.GROUND, BallKind.MID, BallKind.HIGH, BallKind.NEAR
GOOD = (0.72, 0.70)  # 왼쪽과 오른쪽의 성공률. 통과한다.


def _record(
    progress, kind, rates=GOOD, count=2000, aim=Aim.NONE, *, outer=False, near_cap=False
) -> None:
    """같은 종류의 공 ``count``개를 왼쪽과 오른쪽에 반씩 나눠, 준 성공률대로 끝난 것으로 넣는다."""
    half = count // 2
    left = torch.arange(count) < half
    order = torch.cat((torch.arange(half), torch.arange(count - half)))
    success = order < torch.where(left, round(rates[0] * half), round(rates[1] * (count - half)))
    progress.record(
        torch.full((count,), int(kind)),
        torch.full((count,), int(aim)),
        left,
        success,
        torch.full((count,), outer),
        torch.full((count,), near_cap),
    )


def _lunge(progress, rates=GOOD, count=2000) -> None:
    """가장자리 근처의 발 뻗기 공 ``count``개가 끝난다."""
    _record(progress, GROUND, rates, count, Aim.LUNGE, outer=True)


def _fast(progress, kind, rates=GOOD, count=2000) -> None:
    """속도 상한 근처의 공 ``count``개가 끝난다."""
    _record(progress, kind, rates, count, near_cap=True)


def _arm(progress, rates=GOOD, count=2000) -> None:
    """팔로 닿는 거리의 끝에 있는 중간 공 ``count``개가 끝난다."""
    _record(progress, MID, rates, count, outer=True)


def _start() -> StageProgress:
    """처음 상태."""
    return StageProgress(StageProgressCfg())


def test_stage_table() -> None:
    """단계마다 공의 비율과 높은 공의 자리가 계획의 표와 같다."""
    assert [stage.mix for stage in STAGES] == [
        (0.60, 0.15, 0.0, 0.10, 0.15),
        (0.35, 0.45, 0.0, 0.10, 0.10),
        (0.25, 0.25, 0.35, 0.05, 0.10),
        (0.25, 0.20, 0.40, 0.05, 0.10),
    ]
    for stage in STAGES:
        assert sum(stage.mix) == pytest.approx(1.0)
    assert (STAGES[2].high_height, STAGES[2].high_lateral) == ((0.9, 1.05), 0.15)
    assert (STAGES[3].high_height, STAGES[3].high_lateral) == ((1.05, 1.2), 0.25)


def test_the_first_values() -> None:
    """1단계, G 0.05 m, A 0, 상한은 땅볼 4.5, 중간 8, 높은 공 3.5 m/s에서 시작한다."""
    progress = _start()
    assert progress.index == 0 and progress.stage is STAGES[0]
    assert (progress.lunge, progress.arm) == (0.05, 0.0)
    assert progress.caps == {GROUND: 4.5, MID: 8.0, HIGH: 3.5}
    assert progress.rates() == {}, "아직 잰 성공률이 없다"


@pytest.mark.parametrize(
    ("rates", "passes"),
    [
        ((0.72, 0.70), True),
        ((0.70, 0.70), True),
        ((0.95, 0.47), False),  # 전체는 71%이지만 오른쪽이 60%가 안 된다.
        ((0.47, 0.95), False),
        ((0.81, 0.60), True),
        ((0.69, 0.69), False),  # 양쪽이 60%를 넘지만 전체가 70%가 안 된다.
    ],
)
def test_both_the_total_and_each_side_must_pass(rates, passes) -> None:
    """전체 70%와 좌우 각각 60%를 모두 넘어야 한 칸 오른다."""
    progress = _start()
    _lunge(progress, rates)
    _fast(progress, GROUND, rates)
    assert progress.lunge == pytest.approx(0.10 if passes else 0.05)
    assert progress.caps[GROUND] == (5.0 if passes else 4.5)


def test_one_sided_batches_do_not_pass() -> None:
    """한쪽으로 온 공이 하나도 없으면 통과하지 못한다."""
    progress = _start()
    count = 2000
    every = torch.ones(count, dtype=torch.bool)
    kind = torch.full((count,), int(GROUND))
    progress.record(kind, torch.full((count,), int(Aim.LUNGE)), every, every, every, every)
    assert progress.lunge == 0.05 and progress.caps[GROUND] == 4.5


def test_a_batch_is_judged_at_2000_and_then_starts_over() -> None:
    """2000개가 모여야 판단한다. 떨어진 묶음은 버리고 처음부터 다시 세며, 값은 내려가지 않는다."""
    progress = _start()
    _lunge(progress, count=1000)
    _lunge(progress, count=998)
    assert progress.lunge == 0.05
    _lunge(progress, count=2)
    assert progress.lunge == pytest.approx(0.10)
    _lunge(progress, rates=(0.0, 0.0))  # 모두 실패해도 내려가지 않는다.
    assert progress.lunge == pytest.approx(0.10)
    _lunge(progress, count=1000, rates=(1.0, 1.0))  # 앞의 실패가 남아 있지 않고, 아직 모자라다.
    assert progress.lunge == pytest.approx(0.10)
    _lunge(progress, count=1000, rates=(0.5, 0.5))  # 새 묶음은 합쳐서 75%이다.
    assert progress.lunge == pytest.approx(0.15)


def test_each_difficulty_counts_only_its_own_balls() -> None:
    """G는 가장자리의 발 뻗기 공만, 상한은 그 종류의 상한 근처 공만 센다."""
    progress = _start()
    _record(progress, GROUND, aim=Aim.LUNGE)  # 가장자리도 상한 근처도 아니다.
    _record(progress, GROUND, aim=Aim.WALK, outer=True)
    _record(progress, GROUND, aim=Aim.FRONT, outer=True)
    _record(progress, NEAR, outer=True, near_cap=True)
    _record(progress, BallKind.NONE, aim=Aim.LUNGE, outer=True, near_cap=True)
    assert (progress.lunge, progress.arm) == (0.05, 0.0)
    assert progress.caps == {GROUND: 4.5, MID: 8.0, HIGH: 3.5}
    _record(progress, GROUND, aim=Aim.LUNGE, outer=True, near_cap=True)  # 둘 다에 든다.
    assert progress.lunge == pytest.approx(0.10) and progress.caps[GROUND] == 5.0


def test_values_stop_at_the_end() -> None:
    """G는 0.35 m, 상한은 8 m/s에서 멈춘다."""
    progress = _start()
    for _ in range(10):
        _lunge(progress)
    assert progress.lunge == 0.35
    for _ in range(10):
        _fast(progress, GROUND)
        _fast(progress, MID)
    assert progress.caps[GROUND] == 8.0 and progress.caps[MID] == 8.0


def test_the_way_through_the_four_stages() -> None:
    """표의 조건을 모두 채워야 다음 단계로 가고, 4단계에서는 높은 공의 상한이 3.5로 돌아간다."""
    progress = _start()
    for _ in range(5):
        _lunge(progress)
    _arm(progress)  # A는 2단계부터 올린다.
    for _ in range(3):
        _fast(progress, GROUND)
    assert progress.caps[GROUND] == 6.0 and progress.lunge == pytest.approx(0.30)
    assert progress.index == 0 and progress.arm == 0.0
    _lunge(progress)
    assert progress.index == 1 and progress.stage is STAGES[1]

    for step in range(1, 5):
        _arm(progress)
        assert progress.arm == pytest.approx(0.05 * step) and progress.index == 1
    _fast(progress, GROUND)  # 땅볼 상한은 1단계가 끝난 뒤에도 8까지 오른다.
    assert progress.caps[GROUND] == 6.5
    _arm(progress)
    assert progress.arm == 0.25 and progress.index == 2

    for cap in (4.0, 4.5, 5.0, 5.5):
        _fast(progress, HIGH)
        assert progress.caps[HIGH] == cap and progress.index == 2
    _fast(progress, HIGH)
    assert progress.index == 3 and progress.stage is STAGES[3]
    assert progress.caps == {GROUND: 6.5, MID: 8.0, HIGH: 3.5}

    for _ in range(12):
        _fast(progress, HIGH)
    assert progress.index == 3 and progress.caps[HIGH] == 8.0
    assert (progress.lunge, progress.arm) == (0.35, 0.25)


def test_the_last_stage_counts_high_balls_from_zero() -> None:
    """4단계의 높은 공은 더 높으므로, 3단계에서 통과한 묶음을 이어서 세지 않는다."""
    progress = _start()
    progress.pin(2, caps={HIGH: 5.5})
    progress.unpin()
    _fast(progress, HIGH, count=1000, rates=(1.0, 1.0))
    _fast(progress, HIGH, count=1000)
    assert progress.index == 3 and progress.caps[HIGH] == 3.5
    _fast(progress, HIGH, count=1998)
    assert progress.caps[HIGH] == 3.5
    _fast(progress, HIGH, count=2)
    assert progress.caps[HIGH] == 4.0


def test_rates_are_the_latest_batch_of_each_kind() -> None:
    """성공률은 종류마다 2000개가 모일 때 새로 적는다. 난이도의 끝에 있지 않은 공도 모두 센다."""
    progress = _start()
    _record(progress, NEAR, (0.9, 0.4), count=1998)
    assert progress.rates() == {}, "아직 잰 것이 없다"
    _record(progress, NEAR, (1.0, 0.0), count=2)
    rates = progress.rates()
    assert rates["near_left"] == pytest.approx(0.9, abs=0.002)
    assert rates["near_right"] == pytest.approx(0.4, abs=0.002)
    _record(progress, GROUND, (0.3, 0.5), aim=Aim.LUNGE)
    _record(progress, GROUND, (0.8, 0.6), aim=Aim.WALK)
    rates = progress.rates()
    assert (rates["lunge_left"], rates["lunge_right"]) == pytest.approx((0.3, 0.5))
    assert (rates["ground_left"], rates["ground_right"]) == pytest.approx((0.8, 0.6))
    assert rates["near_left"] == pytest.approx(0.9, abs=0.002)  # 다른 종류는 그대로이다.
    assert "high_left" not in rates


def test_no_events_change_nothing() -> None:
    """끝난 공이 없는 step은 아무것도 바꾸지 않는다."""
    progress = _start()
    none, no = torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.bool)
    progress.record(none, none, no, no, no, no)
    assert progress.state_dict() == _start().state_dict()


def test_state_dict_round_trip() -> None:
    """checkpoint로 저장하고 불러오면 단계, G, A, 상한이 같다."""
    progress = _start()
    progress.pin(2, lunge=0.3, arm=0.15, caps={GROUND: 6.5, HIGH: 4.5})
    file = io.BytesIO()
    torch.save(progress.state_dict(), file)
    file.seek(0)
    other = _start()
    other.load_state_dict(torch.load(file, weights_only=True))
    assert (other.index, other.lunge, other.arm) == (2, 0.3, 0.15)
    assert other.caps == {GROUND: 6.5, MID: 8.0, HIGH: 4.5}
    # 불러온 것은 고정이 아니다. 저장한 값을 고쳐도 불러온 쪽은 그대로이다.
    _arm(other)
    assert other.arm == pytest.approx(0.20)
    assert progress.arm == 0.15


def test_pin_holds_everything_but_the_rates() -> None:
    """고정한 동안에는 성공률만 적고 단계, G, A, 상한은 그대로이다. 풀면 다시 오른다."""
    progress = _start()
    _lunge(progress, count=1998)
    progress.pin(0, lunge=0.35, caps={GROUND: 7.0})
    assert (progress.index, progress.lunge, progress.arm) == (0, 0.35, 0.0)
    assert progress.caps == {GROUND: 7.0, MID: 8.0, HIGH: 3.5}  # 주지 않은 상한은 그대로이다.
    for _ in range(3):
        _record(progress, GROUND, aim=Aim.LUNGE, outer=True, near_cap=True)
    assert (progress.index, progress.caps[GROUND]) == (0, 7.0)
    assert progress.rates()["lunge_left"] == pytest.approx(0.72)
    progress.pin(9)
    assert progress.index == 3  # 마지막 단계로 자른다.
    progress.pin(1, arm=0.1)
    progress.unpin()
    _arm(progress)
    assert progress.index == 1 and progress.arm == pytest.approx(0.15)


def test_version_changes_only_when_a_value_changes() -> None:
    """단계나 난이도가 바뀔 때만 번호가 오른다. 이미 끝 값인 상한이 통과한 것은 바뀐 것이 아니다."""
    progress = _start()
    versions = [progress.version]
    for change in (
        lambda: _fast(progress, MID),  # 중간 공의 상한은 처음부터 끝 값이다.
        lambda: _lunge(progress, (0.1, 0.1)),  # 통과하지 못했다.
    ):
        change()
        versions.append(progress.version)
    assert len(set(versions)) == 1
    _lunge(progress)
    assert progress.version == versions[-1] + 1
    progress.pin(0, lunge=0.35, caps={GROUND: 5.5})
    progress.unpin()
    before = progress.version
    _fast(progress, GROUND)
    assert progress.index == 1 and progress.version > before
    before = progress.version
    progress.load_state_dict(progress.state_dict())
    assert progress.version > before
