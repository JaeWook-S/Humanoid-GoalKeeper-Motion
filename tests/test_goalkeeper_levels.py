"""goalkeeper 단계와 속도 상한 검사: 단계를 넘기는 기준, 속도 상한이 오르는 조건, 뽑는 종류와 속도,
저장과 복원, 단계 고정."""

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import (
    KEEPER_LEVELS,
    BallKind,
    KeeperProgress,
    KeeperProgressCfg,
)


def _feed(progress, kind, count, rate_left, rate_right, speed=0.0):
    """count개의 이벤트를 좌우 반반으로, 주어진 성공률로 넣는다."""
    half = count // 2
    side = torch.cat((torch.ones(half), -torch.ones(half)))
    success = torch.cat(
        (torch.arange(half) < rate_left * half, torch.arange(half) < rate_right * half)
    )
    progress.record(torch.full((count,), int(kind)), side, torch.full((count,), speed), success)


def test_starts_at_level_one_with_slow_caps() -> None:
    """1단계에서 시작하고, 속도 상한은 땅볼 1.5, 중간과 높은 공 3.5 m/s이다."""
    progress = KeeperProgress(KeeperProgressCfg())
    assert progress.level_index == 0 and len(KEEPER_LEVELS) == 6
    assert progress.caps == {BallKind.GROUND: 1.5, BallKind.MID: 3.5, BallKind.HIGH: 3.5}


def test_level_needs_both_sides() -> None:
    """전체 성공률이 넘어도 한쪽이 60%가 안 되면 단계가 오르지 않는다."""
    progress = KeeperProgress(KeeperProgressCfg())
    _feed(progress, BallKind.NEAR, 5000, 0.9, 0.5)
    assert progress.level_index == 0  # 오른쪽 50%
    _feed(progress, BallKind.NEAR, 5000, 0.8, 0.7)
    assert progress.level_index == 1
    _feed(progress, BallKind.NEAR, 5000, 0.8, 0.8)
    assert progress.level_index == 2


def test_speed_cap_rises_only_on_shots_near_the_cap() -> None:
    """속도 상한은 상한 근처의 슛 2000개로 판단하고, 그 종류의 상한만 0.5 m/s 오른다."""
    progress = KeeperProgress(KeeperProgressCfg())
    progress.level_index = 2
    progress.caps[BallKind.GROUND] = 5.0
    # 상한보다 1.5 넘게 느린 슛은 세지 않는다
    _feed(progress, BallKind.GROUND, 4000, 0.9, 0.9, speed=2.0)
    assert progress.caps[BallKind.GROUND] == 5.0
    _feed(progress, BallKind.GROUND, 2000, 0.9, 0.9, speed=4.0)
    assert progress.caps[BallKind.GROUND] == 5.5 and progress.caps[BallKind.MID] == 3.5


def test_levels_follow_the_caps_and_stop_at_8() -> None:
    """3 → 4, 4 → 5단계는 속도 상한을, 5 → 6단계는 성공률을 따르고, 상한은 8.0 m/s에서 멈춘다."""
    progress = KeeperProgress(KeeperProgressCfg())
    progress.level_index = 2
    for _ in range(40):
        _feed(progress, BallKind.GROUND, 2000, 0.9, 0.9, speed=progress.caps[BallKind.GROUND] - 0.1)
    assert progress.caps[BallKind.GROUND] == 8.0
    assert progress.level_index == 3  # 4.5 m/s에서 4단계. MID가 6.0이 안 돼 5단계는 아니다
    for _ in range(5):
        _feed(progress, BallKind.MID, 2000, 0.9, 0.9, speed=progress.caps[BallKind.MID] - 0.1)
    # 둘 다 6.0 이상이면 5단계
    assert progress.level_index == 4 and progress.caps[BallKind.MID] == 6.0
    _feed(progress, BallKind.GROUND, 5000, 0.9, 0.9, speed=7.9)
    assert progress.level_index == 5  # 5단계 이벤트 5000개
    for _ in range(40):
        _feed(progress, BallKind.MID, 2000, 0.9, 0.9, speed=progress.caps[BallKind.MID] - 0.1)
    # 마지막 단계에 머물고 상한은 8.0에서 멈춘다
    assert progress.level_index == 5 and progress.caps[BallKind.MID] == 8.0


def test_level_follows_caps_that_are_already_high() -> None:
    """되살린 상한이 이미 조건에 맞으면, 상한이 오르지 않는 호출 한 번에 3단계에서 5단계로 간다."""
    progress = KeeperProgress(KeeperProgressCfg())
    progress.load_state_dict({"level_index": 2, "caps": {"ground": 8.0, "mid": 6.0, "high": 3.5}})
    assert progress.level_index == 2  # 불러오기만 해서는 넘어가지 않는다
    _feed(progress, BallKind.NEAR, 2, 1.0, 1.0)
    assert progress.level_index == 4


def test_level_stops_at_four_when_only_the_ground_cap_is_high() -> None:
    """땅볼 상한만 높으면 호출 한 번에 4단계까지만 간다. 중간 슛 상한이 6.0이 안 돼서이다."""
    progress = KeeperProgress(KeeperProgressCfg())
    progress.load_state_dict({"level_index": 2, "caps": {"ground": 8.0, "mid": 3.5, "high": 3.5}})
    assert progress.level_index == 2
    _feed(progress, BallKind.NEAR, 2, 1.0, 1.0)
    assert progress.level_index == 3


def test_all_speeds_near_the_cap_when_the_cap_is_low() -> None:
    """상한이 낮아 느린 구간이 없으면 모든 속도를 가장 느린 슛과 상한 사이에서 고르게 뽑는다."""
    torch.manual_seed(0)
    # 땅볼 상한 1.5: 상한 - 1.5가 가장 느린 슛(0.5)보다 작다
    progress = KeeperProgress(KeeperProgressCfg())
    speed = progress.sample_speed(torch.full((4000,), int(BallKind.GROUND)))
    assert speed.min() >= 0.5 and speed.max() <= 1.5
    assert (speed == 0.5).float().mean().item() < 0.01
    assert speed.mean().item() == pytest.approx(1.0, abs=0.05)


def test_sampled_speeds_and_kinds() -> None:
    """뽑은 속도는 가장 느린 슛과 상한 사이이고 60%가 상한 근처이다. 종류는 단계의 비율을 따른다."""
    torch.manual_seed(0)
    progress = KeeperProgress(KeeperProgressCfg())
    progress.level_index = 2
    progress.caps[BallKind.GROUND] = 5.0
    speed = progress.sample_speed(torch.full((4000,), int(BallKind.GROUND)))
    assert speed.min() >= 0.5 and speed.max() <= 5.0
    assert (speed >= 3.5).float().mean().item() == pytest.approx(0.6, abs=0.04)
    kind = progress.sample_kind(4000, "cpu")
    assert (kind == BallKind.GROUND).float().mean().item() == pytest.approx(0.7, abs=0.04)
    assert not (kind == BallKind.MID).any()


def test_state_round_trip() -> None:
    """저장한 단계와 속도 상한이 불러온 뒤에도 그대로이다(Review Focus 1)."""
    progress = KeeperProgress(KeeperProgressCfg())
    progress.level_index = 3
    progress.caps[BallKind.GROUND] = 6.5
    progress.caps[BallKind.MID] = 4.0
    other = KeeperProgress(KeeperProgressCfg())
    other.load_state_dict(progress.state_dict())
    assert other.level_index == 3 and other.caps == progress.caps


def test_pin_holds_the_level_and_caps_until_unpin() -> None:
    """고정하면 성공한 이벤트가 많이 들어와도 단계와 상한은 그대로이고, 성공률은 계속 적힌다."""
    progress = KeeperProgress(KeeperProgressCfg())
    progress.pin(2, {BallKind.GROUND: 8.0, BallKind.MID: 6.0})
    caps = {BallKind.GROUND: 8.0, BallKind.MID: 6.0, BallKind.HIGH: 3.5}
    assert progress.level_index == 2 and progress.caps == caps
    for _ in range(3):
        _feed(progress, BallKind.NEAR, 5000, 1.0, 0.75)
        _feed(progress, BallKind.GROUND, 2000, 0.75, 1.0, speed=7.9)
        _feed(progress, BallKind.MID, 2000, 1.0, 1.0, speed=5.9)
        _feed(progress, BallKind.HIGH, 2000, 1.0, 1.0, speed=3.4)
    assert progress.level_index == 2 and progress.caps == caps
    rates = progress.success_rates()
    assert (rates["near_left"], rates["near_right"]) == (1.0, 0.75)
    assert (rates["ground_left"], rates["ground_right"]) == (0.75, 1.0)
    progress.unpin()
    _feed(progress, BallKind.NEAR, 2, 1.0, 1.0)
    # 고정을 풀면 다음 호출에서, 이미 맞아 있던 조건을 따라 5단계까지 간다
    assert progress.level_index == 4


def test_pin_holds_levels_that_move_by_success_rate() -> None:
    """성공률로 넘어가는 단계(1, 5단계)도 고정하면 이벤트 5000개가 성공해도 넘어가지 않는다."""
    for index in (0, 4):
        progress = KeeperProgress(KeeperProgressCfg())
        progress.pin(index)
        _feed(progress, BallKind.NEAR, 5000, 0.9, 0.9)
        assert progress.level_index == index
        assert progress.success_rates()["near_right"] == 0.9
        progress.unpin()
        _feed(progress, BallKind.NEAR, 5000, 0.9, 0.9)
        assert progress.level_index == index + 1  # 고정을 풀면 다음 5000개로 넘어간다


def test_pin_sets_the_level_and_only_the_given_caps() -> None:
    """고정할 단계는 0~5로 자르고, 주지 않은 종류의 상한은 지금 값 그대로 둔다."""
    progress = KeeperProgress(KeeperProgressCfg())
    progress.pin(9, {BallKind.GROUND: 7.0, BallKind.HIGH: 4.0})
    assert progress.level_index == 5
    assert progress.caps == {BallKind.GROUND: 7.0, BallKind.MID: 3.5, BallKind.HIGH: 4.0}
    # 처음 값(1.5, 3.5, 3.5)으로 돌아가지 않고 앞에서 넣은 7.0과 4.0이 남는다
    progress.pin(-1, {BallKind.MID: 5.0})
    assert progress.level_index == 0
    assert progress.caps == {BallKind.GROUND: 7.0, BallKind.MID: 5.0, BallKind.HIGH: 4.0}
    progress.pin(3)
    assert progress.level_index == 3
    assert progress.caps == {BallKind.GROUND: 7.0, BallKind.MID: 5.0, BallKind.HIGH: 4.0}


def test_pin_clears_the_event_counters() -> None:
    """고정하면 세고 있던 이벤트를 버려, 고정을 푼 뒤에는 처음부터 다시 센다."""
    progress = KeeperProgress(KeeperProgressCfg())
    _feed(progress, BallKind.NEAR, 4998, 0.9, 0.9)
    progress.pin(0)
    progress.unpin()
    _feed(progress, BallKind.NEAR, 2, 1.0, 1.0)
    assert progress.level_index == 0  # 버리지 않았다면 5000개가 모여 2단계가 된다

    progress = KeeperProgress(KeeperProgressCfg())
    progress.level_index = 2
    _feed(progress, BallKind.GROUND, 1998, 0.9, 0.9, speed=1.4)
    progress.pin(2)
    progress.unpin()
    _feed(progress, BallKind.GROUND, 2, 1.0, 1.0, speed=1.4)
    assert progress.caps[BallKind.GROUND] == 1.5  # 버리지 않았다면 2000개가 모여 2.0이 된다


def test_pin_is_not_saved_and_loading_unpins() -> None:
    """고정 여부는 저장하지 않고, 불러오면 고정이 풀린다."""
    progress = KeeperProgress(KeeperProgressCfg())
    progress.pin(2, {BallKind.GROUND: 8.0, BallKind.MID: 6.0})
    state = progress.state_dict()
    assert state == {"level_index": 2, "caps": {"ground": 8.0, "mid": 6.0, "high": 3.5}}
    progress.load_state_dict(state)
    _feed(progress, BallKind.NEAR, 2, 1.0, 1.0)
    assert progress.level_index == 4  # 고정이 풀려, 이미 맞아 있던 조건을 따라 5단계로 간다
