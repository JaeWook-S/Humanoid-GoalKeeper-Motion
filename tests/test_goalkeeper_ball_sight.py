"""goalkeeper 공 좌표 검사: 정책이 보는 공의 지연, 카메라 주기, 잡음, 놓침, 6 m 자르기."""

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSight, BallSightCfg


def _clean(**changes) -> BallSightCfg:
    """잡음, 지연, 놓침이 없고 매 step 검출되는 설정."""
    base = dict(
        scale_range=(0.0, 0.0),
        period_s=(0.02, 0.02),
        period_jitter_s=0.0,
        random_phase=False,
        delay_s=(0.0, 0.0),
        miss_share=0.0,
        gap_share=0.0,
        lost_share=0.0,
        freeze_share=0.0,
        outlier_share=0.0,
    )
    return BallSightCfg(**{**base, **changes})


def _run(sight, steps, speed=-1.0, start=(3.0, 0.2, 0.1), real_match=False):
    """공이 x로 speed m/s로 움직이는 동안 steps번 갱신하고 진짜 위치들을 돌려준다."""
    n = len(sight.seen)
    everyone = torch.arange(n)
    path = [
        torch.tensor([start]).repeat(n, 1) + torch.tensor([speed * 0.02 * k, 0.0, 0.0])
        for k in range(steps + 1)
    ]
    sight.reset(everyone)
    sight.start(everyone, path[0], real_match=real_match)
    for position in path[1:]:
        sight.update(position, torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool))
    return path


def test_clean_sight_returns_true_positions() -> None:
    """잡음과 지연이 없으면 최근 10 step과 옛 시점 5개가 그 시각의 진짜 위치이다."""
    sight = BallSight(2, "cpu", _clean())
    path = _run(sight, 60)
    assert torch.allclose(sight.frames()[:, -3:], path[-1])
    assert torch.allclose(sight.frames()[:, :3], path[-10])  # 9 step 전
    assert torch.allclose(sight.old()[:, :3], path[-51])  # 50 step 전
    assert torch.allclose(sight.old()[:, -3:], path[-16])  # 15 step 전
    assert torch.all(sight.age == 0.0) and not sight.lost.any()


def test_delay_and_camera_period() -> None:
    """좌표는 지연만큼 늦고, 카메라 주기 사이에는 같은 값을 들고 있다."""
    sight = BallSight(1, "cpu", _clean(delay_s=(0.06, 0.06)))
    path = _run(sight, 30)
    assert torch.allclose(sight.seen, path[-4])  # 3 step 늦다
    sight = BallSight(1, "cpu", _clean(period_s=(0.06, 0.06)))
    _run(sight, 30)
    values = sight.frames().view(1, 10, 3)[0, :, 0]
    assert len(values.unique()) in (3, 4)  # 0.2초 동안 새 값은 3~4개뿐


def test_history_is_filled_with_first_value_at_start() -> None:
    """새 공을 보기 시작하면 기록 전체가 첫 값이다."""
    sight = BallSight(1, "cpu", _clean())
    sight.reset(torch.tensor([0]))
    sight.start(torch.tensor([0]), torch.tensor([[2.0, -0.5, 0.3]]))
    first = torch.tensor([2.0, -0.5, 0.3])
    assert torch.allclose(sight.frames().view(10, 3), first.expand(10, 3))
    assert torch.allclose(sight.old().view(5, 3), first.expand(5, 3))


def test_noise_grows_with_distance() -> None:
    """3 m에서 거리 방향 6.5 cm, 좌우와 높이 4 cm의 잡음이 들어간다."""
    torch.manual_seed(0)
    cfg = _clean(scale_range=(1.0, 1.0), range_bias=0.0, angle_bias=0.0)
    sight = BallSight(4000, "cpu", cfg)
    _run(sight, 5, speed=0.0, start=(3.0, 0.0, 0.1))
    error = sight.seen - torch.tensor([3.0, 0.0, 0.1])
    assert error[:, 0].std().item() == pytest.approx(0.02 + 0.005 * 9, rel=0.15)  # 거리 방향 6.5 cm
    assert error[:, 1].std().item() == pytest.approx(0.01 + 0.01 * 3, rel=0.15)  # 좌우 4 cm
    assert error[:, 2].std().item() == pytest.approx(0.01 + 0.01 * 3, rel=0.15)  # 높이 4 cm


def test_gap_holds_value_and_lost_after_half_second() -> None:
    """잠깐 놓치면 직전 값을 들고 있고, 0.5초 넘게 못 보면 잃은 것이다."""
    cfg = _clean(gap_share=1.0, gap_s=(0.2, 0.2), gap_start_s=(0.5, 0.5))
    sight = BallSight(1, "cpu", cfg)
    path = _run(sight, 32)  # 0.64초
    index = 32 - round(sight.age.item() / 0.02)
    assert index in (24, 25) and torch.allclose(sight.seen, path[index])  # 놓치기 직전의 값
    _run(sight, 80)
    assert not sight.lost.any()  # 0.2초 놓침은 잃은 것이 아니다
    sight = BallSight(1, "cpu", _clean(lost_share=1.0, lost_start_s=(0.0, 0.0)))
    _run(sight, 80)
    assert not sight.lost.any()  # 잃음은 real_match에서만 뽑는다
    _run(sight, 80, real_match=True)
    assert sight.lost.all() and sight.age.item() == pytest.approx(1.0)  # max_age_s에서 자른다


def test_inputs_stay_finite_and_within_6_m() -> None:
    """공이 로봇과 같은 자리이거나 치워 둔 자리(9.4 m)에 있어도 입력은 유한하고 6 m 이하이다."""
    sight = BallSight(2, "cpu", _clean())
    for start in ((0.0, 0.0, 0.1), (9.4, 9.4, 0.1)):
        _run(sight, 12, speed=0.0, start=start)
        frames = sight.frames().view(2, 10, 3)
        assert torch.isfinite(frames).all()
        assert (torch.linalg.vector_norm(frames[..., :2], dim=-1) <= 6.0 + 1e-5).all()


def test_other_envs_do_not_change_on_partial_start() -> None:
    """일부 환경만 새 공을 받고 갱신해도 나머지 환경의 기록은 그대로이다."""
    sight = BallSight(2, "cpu", _clean())
    _run(sight, 20)
    before = sight.frames()[1].clone()
    sight.start(torch.tensor([0]), torch.tensor([[1.0, 0.0, 0.1]]))
    sight.update(torch.zeros(2, 3), torch.zeros(2, dtype=torch.bool), torch.tensor([True, False]))
    assert torch.equal(sight.frames()[1], before)


def test_one_event_in_five_freezes_the_ball_when_the_robot_touches_it() -> None:
    """이벤트의 20%는 로봇이 공에 닿는 순간부터 좌표가 멈추고, 다음 공에서는 다시 보인다 [B]."""
    torch.manual_seed(0)
    count = 5000
    assert BallSightCfg().freeze_share == 0.2
    sight = BallSight(count, "cpu", _clean(freeze_share=0.2))
    everyone = torch.arange(count)
    live, touched = torch.ones(count, dtype=torch.bool), torch.ones(count, dtype=torch.bool)

    def at(x: float) -> torch.Tensor:
        """모든 환경의 공을 로봇 앞 ``x``(m)에 둔다."""
        return torch.tensor([[x, 0.0, 0.1]]).repeat(count, 1)

    sight.reset(everyone)
    sight.start(everyone, at(0.0))
    sight.update(at(1.0), ~touched, live)
    assert torch.all(sight.seen[:, 0] == 1.0)
    sight.update(at(2.0), touched, live)
    frozen = sight.seen[:, 0] == 1.0
    assert frozen.float().mean().item() == pytest.approx(0.2, abs=0.02)
    assert torch.all(sight.seen[~frozen, 0] == 2.0)
    sight.update(at(3.0), ~touched, live)
    assert torch.all(sight.seen[frozen, 0] == 1.0) and torch.all(sight.seen[~frozen, 0] == 3.0)
    # 멈춘 좌표는 마지막으로 본 뒤 지난 시간이 늘어난다. 그대로 0.5초를 넘기면 잃은 것이 된다.
    assert torch.all(sight.age[frozen] > 0.0) and torch.all(sight.age[~frozen] == 0.0)
    sight.start(everyone, at(0.0))
    sight.update(at(1.0), ~touched, live)
    assert torch.all(sight.seen[:, 0] == 1.0), "다음 공에서는 다시 보인다"
