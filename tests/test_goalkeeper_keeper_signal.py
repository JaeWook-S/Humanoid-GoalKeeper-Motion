"""goalkeeper 신호 검사: 켜지고 꺼지는 때, 공 입력, 성공 세기, 이벤트 뽑기."""

import math

import pytest
import torch
from goalkeeper_world import DT, QUIET, World, same_events

from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSightCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import (
    BallKind,
    KeeperProgress,
    KeeperProgressCfg,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_sampling import (
    KeeperSamplingCfg,
    SampledEvents,
    goal_near_ball,
    sample_events,
    sample_goal_mouth,
    sample_home_goals,
    sample_passing_balls,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_signal import (
    KeeperCfg,
    KeeperSignal,
    no_threat,
    should_turn_on,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_success import judge_ending
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_tracking import SaveJudgeCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.shots import (
    GoalMouth,
    on_target,
    predict_crossing,
    reach,
    time_to_goal_line,
)

RADIUS = 0.103

# 모든 이벤트에서 공을 완전히 잃는다(5단계부터).
_LOST = BallSightCfg(**{**QUIET, "lost_share": 1})


def _signal(
    world: World, sight: BallSightCfg | None = None, *, patch: bool = False, **sampling_changes
) -> KeeperSignal:
    """``KeeperSignal``을 직접 만든다. ``sight``를 주지 않으면 공 좌표에 잡음이 없다.

    골문은 골라인 중앙이 (-0.5, 0)이고 경기장이 +x 쪽이다. 홈은 로봇이 선 원점이다. ``patch``는
    지형 칸이 있는 학습 지형인지를 뜻한다. ``progress.record``가 받은 값은 ``world``에 모은다.
    """
    cfg = KeeperCfg(
        sight=sight or BallSightCfg(**QUIET), sampling=KeeperSamplingCfg(**sampling_changes)
    )
    signal = KeeperSignal(world.env, world.robot_entity, cfg, bumpy=patch)
    count = world.count
    signal.goal = GoalMouth(
        torch.tensor([[-0.5, 0.0]]).repeat(count, 1),
        torch.zeros(count),
        torch.full((count,), 2.4),
        torch.full((count,), 1.6),
    )
    record = signal.progress.record

    def spy(kind, side, speed, success) -> None:
        """끝난 이벤트를 ``world``에 적고 원래 함수를 부른다."""
        world.calls.append((kind, side, speed, success))
        world.recorded += [
            (BallKind(k), s) for k, s in zip(kind.tolist(), success.tolist(), strict=True)
        ]
        record(kind, side, speed, success)

    signal.progress.record = spy
    return signal


def _start(world: World, signal: KeeperSignal, **event) -> None:
    """모든 로봇에 같은 이벤트를 시작한다."""
    signal.start(torch.arange(world.count), same_events(world.count, **event), world.pose())


def _anywhere(events: SampledEvents, goal: GoalMouth, cfg: KeeperSamplingCfg) -> torch.Tensor:
    """슛의 예측 통과점이 막을 수 있는 좌우 범위(``reach``)를 넘는가. 로봇은 원점에 서 있다.

    남은 시간은 ``sample_shots``처럼 ``min(t_on - 로봇 면과 골라인 사이의 시간, 로봇 면까지의
    시간)``이다. 난이도 배율은 5단계의 1.0이다.
    """
    count = len(events.kind)
    crossing = predict_crossing(
        events.ball_position,
        events.ball_velocity,
        torch.zeros(count, 2),
        torch.full((count,), RADIUS),
    )
    to_goal = time_to_goal_line(events.ball_position, events.ball_velocity, goal)
    time_left = torch.minimum(events.t_on - (to_goal - crossing.time), crossing.time)
    return crossing.lateral.abs() > reach(events.kind, time_left.clamp_min(0.0), cfg.shot) + 1e-4


# --- brief의 검사 ---------------------------------------------------------------------------


def test_rule_functions() -> None:
    """켜는 규칙과 위협 없음 규칙(DESIGN.md 5.3절)."""
    on = should_turn_on(
        torch.tensor([1.2, 1.2, 3.0, 9.0]),
        torch.tensor([True, False, True, False]),
        torch.tensor([4.0, 4.0, 4.0, 1.0]),
        torch.full((4,), 1.5),
        1.5,
    )
    # 곧 닿는 슛, 빗나가는 공, 아직 먼 슛, 홈 근처의 공
    assert on.tolist() == [True, False, False, True]
    quiet = no_threat(torch.tensor([2.5, 2.5, 1.0]), torch.tensor([-1.0, 1.0, -1.0]), 1.5)
    assert quiet.tolist() == [True, False, False]


def test_shot_turns_signal_on_late_and_inputs_show_earlier_history() -> None:
    """슛은 골라인까지 ``t_on``초가 남았을 때 켜지고, 켜지기 전의 공 기록도 입력에 들어 있다."""
    world = World()
    signal = _signal(world)
    signal.start(
        torch.tensor([0]),
        same_events(
            kind=BallKind.GROUND, position=(6.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0), t_on=1.5
        ),
        world.pose(),
    )
    world.run(signal, seconds=0.3)
    assert signal.pending.all() and not signal.active.any()
    assert torch.all(signal.ball_input() == 0)
    world.run(signal, until=lambda: signal.active.any(), limit_s=3.0)
    time_left = time_to_goal_line(signal.ball.position, signal.ball.velocity, signal.goal)
    assert time_left.item() == pytest.approx(1.5, abs=0.05)
    frames = signal.ball_input()[:, :30].view(10, 3)
    # 구르는 저항으로 3.0보다 느리다
    speed_now = torch.linalg.vector_norm(signal.ball.velocity[0, :2]).item()
    # 켜지기 전 0.18초의 움직임이 보인다
    assert (frames[0, 0] - frames[-1, 0]).item() == pytest.approx(speed_now * 0.18, abs=0.04)


def test_near_ball_turns_on_at_once_and_goal_is_behind_ball() -> None:
    """가까운 공은 놓자마자 신호가 켜지고, 목표는 공 뒤 0.35 m이다."""
    world = World()
    signal = _signal(world)
    signal.start(
        torch.tensor([0]),
        same_events(
            kind=BallKind.NEAR, position=(0.8, 0.2, 0.1), direction=0.0, goal_offset=(0.35, 0.0)
        ),
        world.pose(),
    )
    world.run(signal, seconds=0.04)
    assert signal.active.all()
    assert torch.allclose(signal.true_goal(), torch.tensor([[0.45, 0.2, 0.0]]), atol=1e-3)


def test_signal_off_cases() -> None:
    """실점, 빗나감, 공을 잃음, 취소: 신호가 꺼지고 공 입력 46개가 모두 0이다(Review Focus 3)."""
    for name, sight, setup in (
        ("conceded", None, dict(position=(0.5, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0))),
        ("wide", None, dict(position=(3.0, 0.0, 0.1), velocity=(-3.0, 2.5, 0.0))),
        ("lost", _LOST, dict(position=(4.0, 0.0, 0.1), velocity=(-2.0, 0.0, 0.0))),
        (
            "cancel",
            None,
            dict(position=(4.0, 0.0, 0.1), velocity=(-2.0, 0.0, 0.0), cancel_after_s=0.3),
        ),
    ):
        world = World()
        signal = _signal(world, sight=sight)
        signal.progress.level_index = 4  # 5단계: 잃음을 뽑는다
        signal.start(
            torch.tensor([0]), same_events(kind=BallKind.GROUND, t_on=2.0, **setup), world.pose()
        )
        # 기본값으로 묶어 두어야 반복문 안의 lambda가 이번 반복의 world를 본다.
        ended = world.run(signal, until=lambda world=world: world.last_ended.any(), limit_s=4.0)
        assert ended, name
        assert not signal.active.any() and torch.all(signal.ball_input() == 0), name
    # 실점은 conceded로 한 번 표시된다
    world = World()
    signal = _signal(world)
    signal.start(
        torch.tensor([0]),
        same_events(
            kind=BallKind.GROUND, position=(0.5, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0), t_on=2.0
        ),
        world.pose(),
    )
    assert world.count_steps(signal, lambda: signal.conceded, seconds=1.0) == 1


def test_far_still_ball_turns_off_after_idle_time_and_counts_success_if_robot_stayed() -> None:
    """멈춘 먼 공은 2~4초 뒤 신호가 꺼지고, 로봇이 나가지 않았으면 성공이다."""
    world = World()
    signal = _signal(world, idle_off_s=(2.0, 2.0))
    signal.progress.level_index = 1
    signal.start(
        torch.tensor([0]), same_events(kind=BallKind.FAR, position=(2.5, 0.0, 0.1)), world.pose()
    )
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=3.0)
    assert world.elapsed == pytest.approx(2.0, abs=0.05)
    assert world.recorded == [(BallKind.FAR, True)]


def test_partial_reset_keeps_other_envs() -> None:
    """한 로봇의 신호를 끄고 시간이 흐르지 않은 갱신을 해도 다른 로봇은 그대로이다(Review Focus 2)."""
    world = World(count=2)
    signal = _signal(world)
    signal.start(
        torch.arange(2),
        same_events(count=2, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1)),
        world.pose(),
    )
    world.run(signal, seconds=0.1)
    before = signal.ball_input()[1].clone()
    signal.stop(torch.tensor([0]))
    signal.update(world.pose(), torch.tensor([0.0, 0.0]))
    assert torch.equal(signal.ball_input()[1], before)
    assert signal.active.tolist() == [False, True]


def test_sampled_events_respect_level_and_keep_distance() -> None:
    """1단계는 바로 앞의 공만, 5단계의 슛은 골문 안으로 가고 10%만 범위 밖이다(Review Focus 5)."""
    torch.manual_seed(0)
    n = 3000
    pose = torch.zeros(n, 3)
    cfg = KeeperSamplingCfg()
    goal, home = sample_goal_mouth(pose, cfg)
    progress = KeeperProgress(KeeperProgressCfg())
    events = sample_events(pose, home, goal, progress, torch.full((n,), 0.103), cfg)
    assert (events.kind == BallKind.NEAR).all()  # 1단계
    distance = torch.linalg.vector_norm(events.ball_position[:, :2], dim=-1)
    assert distance.min() >= 0.4 - 1e-4 and distance.max() <= 0.8 + 1e-4
    assert (goal.width == 3.0).float().mean().item() == pytest.approx(0.3, abs=0.04)
    progress.level_index = 4
    events = sample_events(pose, home, goal, progress, torch.full((n,), 0.103), cfg)
    gap = torch.linalg.vector_norm(events.ball_position[:, :2], dim=-1).min()
    assert gap >= cfg.min_ball_gap
    shots = (events.kind == BallKind.GROUND) | (events.kind == BallKind.MID)
    reachable = shots & ~_anywhere(events, goal, cfg)  # 10%는 골문 안 아무 곳이다
    assert on_target(
        events.ball_position[shots],
        events.ball_velocity[shots],
        GoalMouth(*(v[shots] for v in goal)),
    ).all()
    assert reachable.float().sum() / shots.float().sum() == pytest.approx(0.9, abs=0.04)


# --- 끄는 규칙과 성공 세기 ------------------------------------------------------------------


def test_a_cleared_ball_turns_the_signal_off_soon_and_counts_by_speed() -> None:
    """걷어낸 것을 확인하고 0~0.3초 뒤에 꺼진다. 가까운 공은 2 m/s 넘게 나가야 성공이다."""
    for speed, success in ((3.5, True), (1.5, False)):
        torch.manual_seed(0)
        world = World(200)
        signal = _signal(world)
        _start(world, signal, kind=BallKind.NEAR, position=(0.5, 0.0, 0.1))
        world.run(signal, seconds=0.1)
        world.strike(signal, speed)
        world.run(signal, seconds=8 * DT)
        assert signal.active.all() and not signal.clear.kicked.any()
        world.run(signal, seconds=DT)
        assert signal.clear.good.all() and signal.active.float().mean() > 0.8
        world.run(signal, seconds=16 * DT)
        assert not signal.active.any(), "걷어낸 뒤에도 신호가 남아 있다"
        assert (signal.kind == BallKind.NONE).all()
        assert world.recorded == [(BallKind.NEAR, success)] * 200, speed


def test_record_gets_long_kinds_bool_success_signed_sides_and_the_sampled_speed() -> None:
    """``progress.record``에는 종류를 long, 성공을 bool, 좌우를 +1/-1, 뽑은 도착 속도로 넘긴다."""
    world = World()
    signal = _signal(world)
    event = same_events(
        kind=BallKind.GROUND, position=(0.5, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0), side=-1.0
    )
    signal.start(torch.tensor([0]), event._replace(speed=torch.tensor([3.7])), world.pose())
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=1.0)
    ((kind, side, speed, success),) = world.calls
    assert kind.dtype == torch.long and kind.tolist() == [int(BallKind.GROUND)]
    assert success.dtype == torch.bool and success.tolist() == [False]
    assert side.tolist() == [-1.0] and speed.tolist() == pytest.approx([3.7])


def test_a_ball_left_alone_for_eight_seconds_is_a_failure() -> None:
    """신호가 켜진 뒤 8초 안에 끝내지 못하면 신호를 끄고 실패로 센다."""
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1))
    world.run(signal, seconds=7.9)
    assert signal.active.all() and world.recorded == []
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=0.2)
    assert world.elapsed == pytest.approx(8.0, abs=0.03)
    assert not signal.active.any() and world.recorded == [(BallKind.NEAR, False)]


def test_the_time_limit_starts_when_the_signal_turns_on() -> None:
    """슛의 8초는 공을 놓은 때가 아니라 신호가 켜진 때부터 잰다."""
    world = World()
    signal = _signal(world)
    # 골라인에 닿지 못하는 느린 땅볼: 2초 뒤 홈 1.5 m 안에 들어와 켜지고, 홈 앞 0.7 m에 멈춘다.
    _start(world, signal, kind=BallKind.GROUND, position=(3.5, 0.3, 0.1), velocity=(-1.3, 0.0, 0.0))
    world.run(signal, until=lambda: signal.active.any(), limit_s=5.0)
    turned_on = world.elapsed
    assert turned_on > 1.5
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=9.0)
    assert world.elapsed - turned_on == pytest.approx(8.0, abs=0.05)
    assert world.recorded == [(BallKind.GROUND, False)]


def test_a_blocked_shot_that_bounces_away_ends_as_no_threat_and_counts_success() -> None:
    """막은 공이 홈 1.5 m 밖으로 나가면 0~0.3초 뒤 꺼지고, 막음 한 번과 성공으로 센다."""
    torch.manual_seed(0)
    world = World(100)
    signal = _signal(world)
    _start(world, signal, kind=BallKind.GROUND, position=(4.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0))
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.3, limit_s=3.0)
    assert signal.active.all()
    # 로봇에 맞고 +x로 튕겨 나간다.
    world.ball.root_link_lin_vel_w[:] = torch.tensor([2.0, 0.0, 0.0])
    world.touch()
    saved = world.count_steps(signal, lambda: signal.save.saved, seconds=DT)
    world.touch(False)
    saved += world.count_steps(signal, lambda: signal.save.saved, seconds=0.5)
    assert saved == 100 and signal.active.all()  # 아직 홈 1.5 m 안이다.
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] > 1.5, limit_s=1.0)
    world.run(signal, seconds=0.34)
    assert not signal.active.any()
    assert world.recorded == [(BallKind.GROUND, True)] * 100
    assert not signal.clear.kicked.any()


def test_a_shot_turned_wide_by_the_robot_counts_like_a_ball_that_is_no_threat() -> None:
    """로봇에 맞고 골문을 0.3 m 넘게 벗어나는 길로 바뀐 슛은 꺼지고, 막음과 성공으로 센다."""
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.GROUND, position=(3.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0))
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.25, limit_s=2.0)
    # 맞고 나간 공의 길은 골라인을 y = 2 m에서 지난다.
    world.ball.root_link_lin_vel_w[:] = torch.tensor([-1.0, 3.0, 0.0])
    world.touch()
    saved = world.count_steps(signal, lambda: signal.save.saved, seconds=DT)
    world.touch(False)
    assert signal.active.all()  # 아직 홈 1.5 m 안이어서 켜져 있다.
    steps = round(1.0 / DT)
    saved += sum(world.count_steps(signal, lambda: signal.save.saved, DT) for _ in range(steps))
    assert not signal.active.any() and world.recorded == [(BallKind.GROUND, True)]
    assert saved == 1


@pytest.mark.parametrize(
    ("rule", "deflected"),
    (
        ("기둥 옆으로 골라인을 넘어감", (-4.0, 3.0)),
        ("골문을 벗어난 길로 홈 1.5 m 밖에 나감", (-1.0, 4.0)),
        ("위협 없음", (0.0, 4.0)),
    ),
    ids=("out_beside_the_post", "wide", "no_threat"),
)
def test_a_shot_deflected_away_in_under_a_fifth_of_a_second_is_still_a_save(
    rule: str, deflected: tuple[float, float]
) -> None:
    """막은 공이 0.2초 안에 끄는 규칙에 맞아도, 막음을 판정하는 step까지는 이벤트를 끝내지 않는다.

    기둥(y = 1.2 m) 옆으로 골라인을 넘어간 공, 골문을 벗어난 길로 홈 1.5 m 밖에 나간 공(빗나감), 홈
    1.5 m 밖으로 튕겨 나간 공(위협 없음) 모두 닿은 지 10 step째에 막음을 한 번 내고 그 step에 끝난다.
    """
    world = World()
    signal = _signal(world, signal_off_s=(0.0, 0.0))  # 닿은 공은 위협이 없어지면 곧바로 꺼진다.
    _start(world, signal, kind=BallKind.GROUND, position=(3.0, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0))
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.1, limit_s=2.0)
    assert signal.active.all()
    world.ball.root_link_lin_vel_w[:] = torch.tensor([*deflected, 0.0])
    world.touch()
    saved = world.count_steps(signal, lambda: signal.save.saved, seconds=DT)
    world.touch(False)
    met = 0  # 끄는 규칙의 조건(골라인 뒤이거나 홈 1.5 m 밖)이 맞은 채로 이어진 step 수
    for _ in range(signal.cfg.save.watch_steps - 2):
        saved += world.count_steps(signal, lambda: signal.save.saved, seconds=DT)
        assert not world.last_ended.any() and signal.active.all(), f"{rule}: 판정 전에 끝났다"
        x, y = world.ball.root_link_pos_w[0, :2].tolist()
        met += x < -0.5 or math.hypot(x, y) > 1.5
    assert saved == 0 and met >= 2, f"{rule}: 끄는 규칙이 판정보다 먼저 맞아야 하는 검사이다"
    saved += world.count_steps(signal, lambda: signal.save.saved, seconds=DT)  # 닿은 지 10 step째
    assert saved == 1 and world.last_ended.all(), f"{rule}: 판정한 step에 끝나야 한다"
    assert not signal.active.any() and torch.all(signal.ball_input() == 0)
    assert world.recorded == [(BallKind.GROUND, True)]
    # 끝난 뒤에는 막음도 기록도 더 나오지 않는다.
    assert world.count_steps(signal, lambda: signal.save.saved, seconds=0.5) == 0
    assert world.recorded == [(BallKind.GROUND, True)]


def test_a_save_watched_after_the_clearing_kick_is_judged_before_the_event_ends() -> None:
    """걷어냄 판정이 먼저 나도, 막음을 지켜보는 중이면 그 판정이 나는 step까지 이벤트를 끝내지 않는다.

    공에 세 번 닿는다. 1번째 step에 골문으로 가던 공이 정강이에 맞고도 골문으로 간다. 6번째 step에 발이
    공 쪽으로 움직이며 닿아 걷어냄 지켜보기가 시작된다. 12번째 step에 다시 닿아 공을 걷어낸다. 처음의
    막음 지켜보기는 10번째 step에 "아직 골문으로 감"으로 끝나고 12번째 step에 새로 시작된다. 그래서
    걷어냄 판정은 15번째 step, 막음 판정은 21번째 step이다.
    """
    world = World()
    signal = _signal(world, signal_off_s=(0.0, 0.0))  # 걷어낸 것을 확인하면 곧바로 꺼진다.
    _start(world, signal, kind=BallKind.GROUND, position=(3.0, 0.0, 0.1), velocity=(-4.0, 0.0, 0.0))
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.45, limit_s=2.0)
    assert signal.active.all()
    # 닿는 step: (닿은 뒤의 공 속도, 발이 +x로 움직이는 속도). 공 속도가 None이면 그대로 둔다.
    touches = {1: ((-1.0, 0.0), 0.0), 6: (None, 1.0), 12: ((3.0, 0.0), 1.0)}
    seen: dict[str, list[int]] = {"good": [], "saved": [], "ended": []}
    for step in range(1, 47):
        velocity, swing = touches.get(step, (None, 0.0))
        if velocity is not None:
            world.ball.root_link_lin_vel_w[:] = torch.tensor([*velocity, 0.0])
        world.robot.body_link_lin_vel_w[:] = torch.tensor([swing, 0.0, 0.0])
        world.touch(step in touches)
        world.run(signal, seconds=DT)
        flags = {"good": signal.clear.good, "saved": signal.save.saved, "ended": world.last_ended}
        for name, flag in flags.items():
            seen[name] += [step] * int(flag.sum())
    # 막음은 한 번, 이벤트가 끝나는 step에 나온다. 그 뒤 0.5초 동안 더 나오지 않는다.
    assert seen == {"good": [15], "saved": [21], "ended": [21]}
    assert not signal.active.any() and world.recorded == [(BallKind.GROUND, True)]


def test_a_shot_that_was_never_on_target_is_not_counted() -> None:
    """처음부터 골문을 벗어난 슛은 신호를 켜지 않고 끝내며, 성공률에 넣지 않는다."""
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.GROUND, position=(3.0, 0.0, 0.1), velocity=(-3.0, 2.5, 0.0))
    world.run(signal, seconds=DT)
    assert world.last_ended.all() and not signal.pending.any() and not signal.active.any()
    assert (signal.kind == BallKind.NONE).all() and world.recorded == []


def test_a_ball_unseen_for_half_a_second_turns_the_signal_off_uncounted() -> None:
    """검출이 끊기면 마지막으로 본 뒤 지난 시간이 입력에 보이고, 0.5초를 넘기면 신호가 꺼진다."""
    world = World()
    signal = _signal(world, sight=BallSightCfg(**{**QUIET, "miss_share": 1}))
    _start(world, signal, kind=BallKind.NEAR, position=(0.8, 0.2, 0.1))
    world.run(signal, seconds=0.1)
    seen = signal.ball_input()
    assert seen.shape == (1, 46) and signal.active.all()
    assert seen[0, 27:30].tolist() == pytest.approx([0.8, 0.2, 0.1])  # 처음 본 값 그대로
    assert seen[0, 45].item() == pytest.approx(0.1)
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=1.0)
    assert world.elapsed == pytest.approx(0.52, abs=1e-6)
    assert not signal.active.any() and torch.all(signal.ball_input() == 0)
    assert world.recorded == []


def test_a_ball_that_goes_in_off_the_robot_is_not_a_save() -> None:
    """로봇에 맞고 들어간 공은 실점이고, 0.2초 뒤에도 막음이 되지 않는다."""
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.GROUND, position=(2.0, 0.3, 0.1), velocity=(-4.0, 0.0, 0.0))
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.1, limit_s=1.0)
    world.touch()
    world.run(signal, seconds=DT)
    world.touch(False)
    flags = {"conceded": 0, "saved": 0}

    def note() -> torch.Tensor:
        """실점과 막음이 나온 step을 센다."""
        flags["conceded"] += int(signal.conceded.sum())
        flags["saved"] += int(signal.save.saved.sum())
        return signal.conceded

    world.count_steps(signal, note, seconds=0.6)
    assert flags == {"conceded": 1, "saved": 0}
    assert world.recorded == [(BallKind.GROUND, False)] and not signal.active.any()


_TRAP_SPEED = SaveJudgeCfg().trap_speed_in  # 이보다 빨리 도착한 땅볼만 "발 앞에 멈춤"으로 센다.


@pytest.mark.parametrize(
    ("kind", "launch", "arrival", "trapped"),
    (
        (BallKind.GROUND, _TRAP_SPEED + 1.0, None, 1),
        (BallKind.GROUND, _TRAP_SPEED - 1.0, None, 0),
        (BallKind.GROUND, _TRAP_SPEED + 0.5, _TRAP_SPEED - 0.1, 0),
        (BallKind.MID, _TRAP_SPEED + 1.0, None, 0),
    ),
    ids=("fast_ground_shot", "slow_ground_shot", "ground_shot_that_arrives_slow", "mid_shot"),
)
def test_only_a_fast_ground_shot_stopped_in_front_of_the_robot_is_a_trap(
    kind: BallKind, launch: float, arrival: float | None, trapped: int
) -> None:
    """발 앞에 멈춤(``save.trapped``)은 ``trap_speed_in``보다 빨리 도착한 땅볼 슛에서만, 한 번 나온다.

    네 경우 모두 공은 같은 순서로 움직인다. 로봇에 닿아 2 m/s로 느려지고, 닿은 지 5 step째에 로봇 앞
    0.3 m쯤에서 0.3 m/s가 된다(``trap_steps`` 안, ``trap_distance`` 안, ``trap_speed_out`` 아래).
    ``arrival``은 이벤트에 적힌 도착 속도이고 주지 않으면 출발 속도와 같다. 빠르게 출발했어도 느리게
    도착하는 슛은 세지 않는다.
    """
    world = World()
    signal = _signal(world)
    cfg = signal.cfg.save
    event = same_events(kind=kind, position=(3.0, 0.0, 0.1), velocity=(-launch, 0.0, 0.0))
    if arrival is not None:
        event = event._replace(speed=torch.tensor([arrival]))
    signal.start(torch.tensor([0]), event, world.pose())
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.5, limit_s=2.0)
    assert signal.active.all()
    count = 0
    for step in range(1, 51):
        if step == 1:
            world.ball.root_link_lin_vel_w[:] = torch.tensor([-2.0, 0.0, 0.0])
        if step == 5:
            world.ball.root_link_lin_vel_w[:] = torch.tensor([-0.3, 0.0, 0.0])
        world.touch(step == 1)
        count += world.count_steps(signal, lambda: signal.save.trapped, seconds=DT)
        if step == 5:
            # 종류와 도착 속도만 빼면 멈춤의 조건이 모두 맞은 step이다.
            ball_x, ball_y = signal.ball_b[0, :2].tolist()
            assert 0.0 < ball_x < cfg.trap_distance and ball_y == pytest.approx(0.0)
            assert signal.ball.velocity[0, :2].norm().item() < cfg.trap_speed_out
            assert step <= cfg.trap_steps and signal.save.touched_ever.all()
            assert count == trapped, "멈춤은 느려진 step에 나온다"
    assert count == trapped


def test_only_a_clearing_contact_hides_the_ball_from_the_policy() -> None:
    """발밑 가림(10.2절)은 걷어내기에서만 생긴다. 막은 공은 계속 보이고 신호가 꺼지지 않는다."""
    hiding = BallSightCfg(**{**QUIET, "freeze_share": 1.0})

    def block(closing: float) -> tuple[World, KeeperSignal]:
        """3 m/s 땅볼을 발 앞에 멈춘다. ``closing``은 발이 공 쪽으로 움직이는 속도(m/s)이다."""
        world = World()
        signal = _signal(world, hiding)
        shot = {"position": (2.0, 0.0, 0.1), "velocity": (-3.0, 0.0, 0.0)}
        _start(world, signal, kind=BallKind.GROUND, **shot)
        world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.3, limit_s=1.0)
        world.ball.root_link_lin_vel_w[:] = 0.0
        world.robot.body_link_lin_vel_w[:, :, 0] = closing
        world.touch()
        world.run(signal, seconds=DT)
        world.touch(False)
        world.robot.body_link_lin_vel_w[:, :, 0] = 0.0
        return world, signal

    # 걷어냈다: 닿은 순간부터 이벤트가 끝날 때까지 가려진다. 끝나기 전의 마지막 step까지 본다.
    world = World()
    signal = _signal(world, hiding)
    _start(world, signal, kind=BallKind.NEAR, position=(0.5, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    signal._off_after[:] = 0.2
    world.strike(signal, 3.0)
    world.run(signal, seconds=17 * DT)
    assert signal.active.all() and signal.clear.kicked.all() and torch.all(signal.sight.age > 0.3)

    # 가만히 선 다리로 막았다: 한 step도 가려지지 않고, 0.5초가 지나도 신호가 켜져 있다.
    world, signal = block(closing=0.0)
    assert not (signal.clear.steps > 0).any() and signal.save.touched_ever.all()
    world.run(signal, seconds=1.0)
    assert signal.active.all() and torch.all(signal.sight.age < 0.1)

    # 발을 내밀며 막았다: 걷어냈는지 지켜보는 0.2초만 가려지고, 걷어내지 못했으면 다시 보인다.
    world, signal = block(closing=1.0)
    world.run(signal, seconds=5 * DT)
    assert (signal.clear.steps > 0).all() and torch.all(signal.sight.age >= 0.1)
    world.run(signal, seconds=1.0)
    assert signal.active.all() and torch.all(signal.sight.age < 0.1)


def test_a_blocked_ball_resting_at_the_foot_is_not_a_wrong_touch() -> None:
    """막은 공이 발에 닿아 멈춰 있는 것은 잘못 건드린 것이 아니다. 멈춘 공을 건드린 것은 벌점이다."""
    # 오던 공을 막았다: 공이 발 앞에 멈춰 계속 닿아 있다.
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.GROUND, position=(2.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0))
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.25, limit_s=1.0)
    world.ball.root_link_lin_vel_w[:] = 0.0
    world.touch()
    flags = {"wrong": 0, "charged": 0}

    def note() -> torch.Tensor:
        """판정이 낸 잘못 건드림과, 그 가운데 벌점을 주는 것을 센다."""
        flags["wrong"] += int(signal.clear.wrong.sum())
        flags["charged"] += int(signal.wrong_touch.sum())
        return signal.wrong_touch

    world.count_steps(signal, note, seconds=1.0)
    assert flags == {"wrong": 1, "charged": 0}

    # 멈춰 있던 공을 건드리기만 했다.
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.25, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    world.touch()
    flags = {"wrong": 0, "charged": 0}
    world.count_steps(signal, note, seconds=1.0)
    assert flags == {"wrong": 1, "charged": 1}


def test_a_weakly_cleared_ball_that_stops_near_home_turns_the_signal_on_again() -> None:
    """약하게 걷어낸 공이 홈 1.5 m 안에 멈추면 공을 옮기지 않고 새 가까운 공으로 다시 켠다."""
    world = World()
    signal = _signal(world, signal_off_s=(0.1, 0.1))
    # 공을 +y로 1.1 m/s로 걷어낸다. 2 m를 굴러 홈에서 0.85 m인 곳에 멈춘다.
    _start(world, signal, kind=BallKind.NEAR, position=(0.3, -1.2, 0.1), direction=math.pi / 2)
    world.run(signal, seconds=0.1)
    world.strike(signal, 1.1, angle=math.pi / 2)
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=1.0)
    assert not signal.active.any() and world.recorded == [(BallKind.NEAR, False)]
    assert torch.all(signal.ball_input() == 0)
    signal.stop(torch.tensor([0]))  # 끝난 로봇에 걷기 목표를 주면서 불러도 공은 계속 지켜본다.
    rearmed = world.count_steps(signal, lambda: signal.rearmed, seconds=4.0)
    assert rearmed == 1 and signal.active.all() and (signal.kind == BallKind.NEAR).all()
    ball = world.ball.root_link_pos_w[0]
    assert ball[1].item() == pytest.approx(-1.2 + 1.1**2 / 0.6, abs=0.05)  # 공은 멈춘 자리 그대로
    assert signal.ball_input()[0, 27:29].tolist() == pytest.approx(ball[:2].tolist(), abs=1e-3)
    assert signal.true_goal()[0, 2].item() == pytest.approx(math.pi / 2)  # 걷어낼 방향도 그대로
    # 새 이벤트도 8초 안에 걷어내야 한다.
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=9.0)
    assert world.recorded == [(BallKind.NEAR, False), (BallKind.NEAR, False)]


def test_a_strongly_cleared_ball_does_not_turn_the_signal_on_again() -> None:
    """걷어낸 공이 홈 1.5 m 밖에 멈추면 신호는 꺼진 채로 있다."""
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.5, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    world.strike(signal, 2.5)
    assert world.count_steps(signal, lambda: signal.rearmed, seconds=12.0) == 0
    assert not signal.active.any() and world.recorded == [(BallKind.NEAR, True)]
    assert torch.count_nonzero(world.ball.root_link_lin_vel_w) == 0


@pytest.mark.parametrize(
    ("start_x", "ahead", "rearms"),
    [(1.9, 0.37, 1), (1.68, 0.15, 1), (1.58, 0.05, 0), (1.4, -0.13, 0)],
    ids=["in_front_of_the_line", "just_in_front", "on_the_line", "behind_the_line"],
)
def test_a_weakly_cleared_ball_turns_the_signal_on_again_only_in_front_of_the_goal_line(
    start_x: float, ahead: float, rearms: int
) -> None:
    """약하게 걷어낸 공이 홈 1.5 m 안에 멈춰도, 골라인 앞에 있어야 신호를 다시 켠다(DESIGN.md 5.3절).

    골라인 앞은 가까운 공을 놓을 때와 같이, 공 중심이 골라인에서 반지름 이상 앞이라는 뜻이다. 기둥
    (y = 1.2 m) 바깥 y = 1.25 m에서 골라인(x = -0.5 m) 쪽으로 1.1 m/s로 걷어낸 공이 2 m를 굴러 멈춘다.
    걷어낸 것은 네 경우가 같고 공이 있던 자리(``start_x``)만 다르다. 멈춘 자리가 골라인에서 앞으로
    ``ahead``(m)이다: 0.37 m나 0.15 m 앞이면 한 번 다시 켜고, 골라인에 걸쳐 있거나(중심이 0.05 m 앞,
    반지름 0.103 m보다 가깝다) 0.13 m 뒤이면 죽은 공이어서 다시 켜지 않는다. 그 공을 지켜보는 것도
    끝난다.
    """
    world = World()
    signal = _signal(world, signal_off_s=(0.1, 0.1))
    _start(world, signal, kind=BallKind.NEAR, position=(start_x, 1.25, 0.1), direction=math.pi)
    world.run(signal, seconds=0.1)
    world.strike(signal, 1.1, angle=math.pi)
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=1.0)
    assert not signal.active.any() and world.recorded == [(BallKind.NEAR, False)]

    rearmed = world.count_steps(signal, lambda: signal.rearmed, seconds=4.0)
    ball = world.ball.root_link_pos_w[0]
    assert torch.count_nonzero(world.ball.root_link_lin_vel_w) == 0  # 공은 멈췄다.
    assert ball[0].item() + 0.5 == pytest.approx(ahead, abs=0.02)  # 골라인은 x = -0.5 m이다.
    assert ball[:2].norm().item() < signal.cfg.sampling.near_radius - 0.05  # 홈은 원점이다.
    assert (ahead >= RADIUS) == bool(rearms)
    assert rearmed == rearms
    if rearms:
        assert signal.active.all() and (signal.kind == BallKind.NEAR).all()
        return
    assert not signal.active.any() and (signal.kind == BallKind.NONE).all()
    # 지켜보기가 끝났으므로, 나중에 공이 골라인 앞 홈 근처에 멈춰 있어도 다시 켜지 않는다.
    signal.ball.place(torch.tensor([0]), torch.tensor([[0.5, 0.3, 0.1]]), torch.zeros(1, 3))
    assert world.count_steps(signal, lambda: signal.rearmed, seconds=1.0) == 0
    assert not signal.active.any() and len(world.recorded) == 1


def test_reset_ends_the_resting_watch_and_parks_the_ball() -> None:
    """``reset``(episode reset)은 ``stop``에 더해 멈추는 공 지켜보기를 끝내고 공을 치운다.

    지난 episode에서 약하게 걷어낸 공이 홈 근처에 멈춰도 reset한 로봇의 신호는 다시 켜지지 않는다.
    reset하지 않은 로봇은 그대로이다.
    """
    world = World(3)
    signal = _signal(world, signal_off_s=(0.1, 0.1))
    # 세 로봇 모두 공을 +y로 1.1 m/s로 걷어낸다. 2 m를 굴러 홈에서 0.85 m인 곳에 멈출 공이다.
    _start(world, signal, kind=BallKind.NEAR, position=(0.3, -1.2, 0.1), direction=math.pi / 2)
    world.run(signal, seconds=0.1)
    world.strike(signal, 1.1, angle=math.pi / 2)
    world.run(signal, until=lambda: world.last_ended.all(), limit_s=1.0)
    assert not signal.active.any() and world.recorded == [(BallKind.NEAR, False)] * 3
    rolling = world.ball.root_link_pos_w[1].clone()

    signal.reset(torch.tensor([0, 2]))
    assert signal.ball.parked.tolist() == [True, False, True]
    assert world.ball.root_link_pos_w[[0, 2], :2].flatten().tolist() == pytest.approx([9.4] * 4)
    assert torch.count_nonzero(world.ball.root_link_lin_vel_w[[0, 2]]) == 0
    assert torch.equal(world.ball.root_link_pos_w[1], rolling)
    # reset한 직후에 신호 없이 놓인 공(지나가는 공)이 홈 근처에 멈춰 있어도, 지난 공을 지켜보던 것은 끝났다.
    signal.ball.place(torch.tensor([2]), torch.tensor([[0.5, 0.3, 0.1]]), torch.zeros(1, 3))

    rearmed = torch.zeros(3, dtype=torch.long)
    for _ in range(round(4.0 / DT)):
        world.run(signal, seconds=DT)
        rearmed += signal.rearmed
    assert rearmed.tolist() == [0, 1, 0]
    assert signal.active.tolist() == [False, True, False]
    assert signal.kind.tolist() == [int(BallKind.NONE), int(BallKind.NEAR), int(BallKind.NONE)]
    assert world.ball.root_link_pos_w[0, :2].tolist() == pytest.approx([9.4, 9.4])
    assert world.ball.root_link_pos_w[1, 1].item() == pytest.approx(-1.2 + 1.1**2 / 0.6, abs=0.05)
    assert len(world.recorded) == 3

    # 진행 중인 이벤트는 stop처럼 세지 않고 끝낸다. 치워진 공 때문에 끝난 것으로 표시되지도 않는다.
    world = World(2)
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    before = signal.ball_input()[0].clone()
    signal.reset(torch.tensor([1]))
    assert signal.active.tolist() == [True, False] and signal.ball.parked.tolist() == [False, True]
    assert signal.kind.tolist() == [int(BallKind.NEAR), int(BallKind.NONE)]
    assert torch.equal(signal.ball_input()[0], before)
    ended = world.count_steps(signal, lambda: world.last_ended | signal.ball_left, seconds=1.0)
    assert ended == 0 and world.recorded == []
    assert signal.active.tolist() == [True, False]
    assert world.ball.root_link_pos_w[0].tolist() == pytest.approx([0.8, 0.0, 0.1])


def test_a_passing_ball_is_placed_without_an_event_and_cannot_turn_the_signal_on() -> None:
    """``pass_by``는 이벤트 없이 공만 놓는다. 그 공이 홈 근처에 멈춰도 신호는 켜지지 않는다.

    걷어낸 공이 어디에 멈추는지 지켜보던 것도 끝낸다. 높이는 ``start``처럼 발밑 땅에서 잰 값으로
    받는다. 고르지 않은 로봇은 그대로이다.
    """
    world = World(2)
    world.ground[..., 2] = 0.3  # 로봇이 선 평지 칸과 발밑 땅이 world 0.3 m에 있다.
    world.env.scene.env_origins[:, 2] = 0.3
    signal = _signal(world, signal_off_s=(0.1, 0.1))
    # 두 로봇 모두 공을 +y로 1.1 m/s로 걷어낸다. 2 m를 굴러 홈에서 0.85 m인 곳에 멈출 공이다.
    _start(world, signal, kind=BallKind.NEAR, position=(0.3, -1.2, 0.1), direction=math.pi / 2)
    world.run(signal, seconds=0.1)
    world.strike(signal, 1.1, angle=math.pi / 2)
    world.run(signal, until=lambda: world.last_ended.all(), limit_s=1.0)
    rolling = world.ball.root_link_pos_w[1].clone()

    # 로봇 0에 홈에서 0.94 m인 곳으로 천천히 굴러와 멈추는 공을 놓는다.
    passing = torch.tensor([[1.0, 0.5, 0.1]]), torch.tensor([[-0.2, 0.0, 0.0]])
    signal.pass_by(torch.tensor([0]), *passing)
    assert world.ball.root_link_pos_w[0].tolist() == pytest.approx([1.0, 0.5, 0.4])
    assert world.ball.root_link_lin_vel_w[0].tolist() == pytest.approx([-0.2, 0.0, 0.0])
    assert not signal.ball.parked.any() and torch.equal(world.ball.root_link_pos_w[1], rolling)
    rearmed = torch.zeros(2, dtype=torch.long)
    for _ in range(round(4.0 / DT)):
        world.run(signal, seconds=DT)
        rearmed += signal.rearmed
    assert rearmed.tolist() == [0, 1], "지나가는 공은 신호를 다시 켜지 않는다"
    assert signal.active.tolist() == [False, True] and not signal.pending.any()
    assert signal.kind.tolist() == [int(BallKind.NONE), int(BallKind.NEAR)]
    assert torch.count_nonzero(signal.ball_input()[0]) == 0
    assert world.recorded == [(BallKind.NEAR, False)] * 2

    # 진행 중인 이벤트에 놓으면 그 이벤트는 세지 않고 끝난다.
    signal.pass_by(torch.tensor([1]), *passing)
    world.run(signal, seconds=1.0)
    assert not signal.active.any() and len(world.recorded) == 2


@pytest.mark.parametrize(
    ("walk", "success"), (((0.4, 0.0), False), ((0.2, 0.0), True), ((0.0, 0.4), True))
)
def test_walking_out_to_a_far_ball_is_a_failure(walk, success) -> None:
    """먼 공이 1.5 m 밖에 있는 동안 공 쪽으로 0.5 m 넘게 다가가면 실패이다. 옆걸음은 괜찮다."""
    world = World()
    signal = _signal(world, idle_off_s=(2.0, 2.0))
    signal.progress.level_index = 1
    _start(world, signal, kind=BallKind.FAR, position=(2.5, 0.0, 0.1))
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=3.0, walk=walk)
    assert world.recorded == [(BallKind.FAR, success)]


@pytest.mark.parametrize(("speed", "success"), ((3.0, True), (None, False)))
def test_a_far_ball_that_rolls_in_has_to_be_cleared(speed, success) -> None:
    """먼 공이 홈 1.5 m 안으로 들어오면 가까운 공과 같다: 걷어내야 성공이다."""
    world = World()
    signal = _signal(world)
    signal.progress.level_index = 1
    _start(world, signal, kind=BallKind.FAR, position=(2.5, 0.2, 0.1), velocity=(-1.0, 0.0, 0.0))
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 1.0, limit_s=4.0)
    assert signal.active.all() and world.recorded == []
    if speed is not None:
        world.strike(signal, speed, swing=2.0)  # 구르는 공이어서 발이 공 쪽으로 움직여야 한다
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=9.0)
    assert world.recorded == [(BallKind.FAR, success)]


def test_give_up_counts_a_running_signal_once_and_ignores_waiting_shots() -> None:
    """신호가 켜진 채 포기한 이벤트는 실패로 한 번만 센다. 아직 켜지지 않은 슛은 세지 않는다."""
    world = World(2)
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    signal.give_up(torch.tensor([1]))
    signal.give_up(torch.tensor([0, 1]))
    assert world.recorded == [(BallKind.NEAR, False)] * 2
    # 포기한 뒤에 걷어내도 다시 세지 않는다.
    world.strike(signal, 3.5)
    world.run(signal, seconds=1.0)
    assert not signal.active.any() and len(world.recorded) == 2

    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.GROUND, position=(6.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0))
    world.run(signal, seconds=0.1)
    signal.give_up(torch.tensor([0]))
    assert signal.pending.all() and world.recorded == []


def test_time_stands_still_for_robots_whose_dt_is_zero() -> None:
    """``dt``가 0인 로봇은 시간 제한, 꺼지는 시각, 공 기록이 멈춰 있다(Review Focus 2)."""
    world = World(2)
    signal = _signal(world, idle_off_s=(2.0, 2.0))
    signal.progress.level_index = 1
    _start(world, signal, kind=BallKind.FAR, position=(2.5, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    before = signal.ball_input()[1].clone()
    only_first = torch.tensor([DT, 0.0])
    ended = torch.zeros(2, dtype=torch.bool)
    for _ in range(round(9.0 / DT)):
        ended |= signal.update(world.pose(), only_first)
    assert ended.tolist() == [True, False] and signal.active.tolist() == [False, True]
    assert torch.equal(signal.ball_input()[1], before)
    assert world.recorded == [(BallKind.FAR, True)]
    # 다시 시간이 흐르면 남은 1.9초 뒤에 꺼진다.
    world.elapsed = 0.0
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=3.0)
    assert world.elapsed == pytest.approx(1.9, abs=0.03)
    assert world.recorded == [(BallKind.FAR, True)] * 2


def _conceded(world: World) -> KeeperSignal:
    """골문 구석으로 굴러 들어간 땅볼 슛: ``conceded``가 방금 켜졌다."""
    signal = _signal(world)
    shot = dict(position=(0.5, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0), t_on=2.0)
    _start(world, signal, kind=BallKind.GROUND, **shot)
    assert world.run(signal, until=lambda: signal.conceded.any(), limit_s=1.0)
    return signal


def _cancelled(world: World) -> KeeperSignal:
    """신호가 켜지고 0.3초 뒤에 취소된 슛: ``cancelled``가 방금 켜졌다."""
    signal = _signal(world)
    shot = dict(position=(4.0, 0.0, 0.1), velocity=(-2.0, 0.0, 0.0), t_on=2.0, cancel_after_s=0.3)
    _start(world, signal, kind=BallKind.GROUND, **shot)
    assert world.run(signal, until=lambda: signal.cancelled.any(), limit_s=4.0)
    return signal


def _ball_left(world: World) -> KeeperSignal:
    """공이 지형 칸 밖으로 나갔다: ``ball_left``가 방금 켜졌다."""
    signal = _signal(world, patch=True)
    _start(world, signal, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    world.ball.root_link_pos_w[:, 1] = 10.5
    assert world.run(signal, until=lambda: signal.ball_left.any(), limit_s=2 * DT)
    return signal


def _rearmed(world: World) -> KeeperSignal:
    """약하게 걷어낸 공이 홈 근처에 멈췄다: ``rearmed``가 방금 켜지고 새 가까운 공 이벤트가 열렸다."""
    signal = _signal(world, signal_off_s=(0.1, 0.1))
    _start(world, signal, kind=BallKind.NEAR, position=(0.3, -1.2, 0.1), direction=math.pi / 2)
    world.run(signal, seconds=0.1)
    world.strike(signal, 1.1, angle=math.pi / 2)
    assert world.run(signal, until=lambda: world.last_ended.all(), limit_s=1.0)
    assert world.run(signal, until=lambda: signal.rearmed.any(), limit_s=4.0)
    return signal


def _wrong_touch(world: World) -> KeeperSignal:
    """멈춰 있던 공을 건드리기만 했다: ``wrong_touch``(``clear.wrong``)가 방금 켜졌다."""
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.25, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    world.touch()
    assert world.run(signal, until=lambda: signal.wrong_touch.any(), limit_s=0.5)
    return signal


def _good(world: World) -> KeeperSignal:
    """가까운 공을 3.5 m/s로 걷어냈다: ``clear.good``, ``clear.succeeded``와 그 step의 점수가 방금 나왔다."""
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.5, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    world.strike(signal, 3.5)
    assert world.run(signal, until=lambda: signal.clear.good.any(), limit_s=0.5)
    assert (signal.clear.direction_score > 0.5).all() and signal.clear.succeeded.all()
    return signal


def _saved(world: World) -> KeeperSignal:
    """골문으로 오던 슛이 로봇에 맞고 튕겨 나갔다: ``save.saved``가 방금 켜졌다."""
    signal = _signal(world)
    shot = dict(position=(4.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0))
    _start(world, signal, kind=BallKind.GROUND, **shot)
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.3, limit_s=3.0)
    world.ball.root_link_lin_vel_w[:] = torch.tensor([2.0, 0.0, 0.0])
    world.touch()
    world.run(signal, seconds=DT)
    world.touch(False)
    assert world.run(signal, until=lambda: signal.save.saved.any(), limit_s=0.5)
    return signal


def _trapped(world: World) -> KeeperSignal:
    """5 m/s로 오던 땅볼이 발 앞에서 멈췄다: ``save.trapped``가 방금 켜졌다."""
    signal = _signal(world)
    shot = dict(position=(3.0, 0.0, 0.1), velocity=(-_TRAP_SPEED - 1.0, 0.0, 0.0))
    _start(world, signal, kind=BallKind.GROUND, **shot)
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.5, limit_s=2.0)
    world.ball.root_link_lin_vel_w[:] = torch.tensor([-0.3, 0.0, 0.0])
    world.touch()
    assert world.run(signal, until=lambda: signal.save.trapped.any(), limit_s=0.1)
    return signal


def _verdicts(signal: KeeperSignal) -> dict[str, torch.Tensor]:
    """보상과 지표가 읽는 한 step짜리 판정과 점수."""
    clear, save = signal.clear, signal.save
    return {
        "conceded": signal.conceded,
        "cancelled": signal.cancelled,
        "ball_left": signal.ball_left,
        "rearmed": signal.rearmed,
        "wrong_touch": signal.wrong_touch,
        "saved": save.saved,
        "trapped": save.trapped,
        "good": clear.good,
        "wrong": clear.wrong,
        "succeeded": clear.succeeded,
        "direction_score": clear.direction_score,
        "speed_score": clear.speed_score,
        "strong_score": clear.strong_score,
    }


@pytest.mark.parametrize(
    "scene", (_conceded, _cancelled, _ball_left, _rearmed, _wrong_touch, _good, _saved, _trapped)
)
def test_an_update_without_time_keeps_the_verdicts_and_reset_clears_them(scene) -> None:
    """``dt``가 0인 갱신은 아직 읽지 않은 한 step짜리 판정을 지우지 않고, ``reset``한 로봇의 판정만 지워진다.

    환경의 ``reset(env_ids=...)``는 모든 로봇의 dt를 0으로 두고 갱신한다. 판정은 다음 step의 보상이
    읽으므로, 그 갱신이 reset하지 않은 로봇의 판정을 지우면 보상이 빠진다. 그 갱신에서 끝난 이벤트가
    다시 끝나거나, 다시 켜진 이벤트가 한 번 더 열려도 안 된다. 시간이 흐르는 다음 갱신에서는 전처럼
    없어진다.
    """
    name = scene.__name__.removeprefix("_")
    world = World(2)
    signal = scene(world)
    fired = {key: value.clone() for key, value in _verdicts(signal).items()}
    assert fired[name].all(), "두 로봇 모두 방금 판정이 났다"
    state = [value.clone() for value in (signal.active, signal.kind, signal.ball_input())]
    recorded, opened = list(world.recorded), []
    start = signal.sight.start
    signal.sight.start = lambda *args, **kwargs: opened.append(args) or start(*args, **kwargs)
    for _ in range(2):
        ended = signal.update(world.pose(), torch.zeros(2))
        assert not ended.any(), "끝난 이벤트는 한 번만 끝난다"
        for key, value in _verdicts(signal).items():
            assert torch.equal(value, fired[key]), key
    assert world.recorded == recorded and opened == []
    now = (signal.active, signal.kind, signal.ball_input())
    assert all(torch.equal(value, before) for value, before in zip(now, state, strict=True))

    signal.reset(torch.tensor([0]))
    for key, value in _verdicts(signal).items():
        assert torch.count_nonzero(value[0]) == 0, key
        assert torch.equal(value[1], fired[key][1]), key
    signal.update(world.pose(), torch.zeros(2))  # reset한 로봇의 첫 갱신도 dt가 0이다.
    assert not _verdicts(signal)[name][0] and _verdicts(signal)[name][1]

    world.run(signal, seconds=DT)
    for key, value in _verdicts(signal).items():
        assert torch.count_nonzero(value) == 0, key


def test_starting_an_event_for_one_robot_leaves_the_others() -> None:
    """한 로봇에 새 이벤트를 줘도 다른 로봇의 공, 공 기록, 시간 제한은 그대로이다(Review Focus 2)."""
    world = World(2)
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1))
    world.run(signal, seconds=2.0)
    before = signal.ball_input()[1].clone()
    shot = same_events(kind=BallKind.GROUND, position=(6.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0))
    signal.start(torch.tensor([0]), shot, world.pose())
    assert torch.equal(signal.ball_input()[1], before)
    assert signal.active.tolist() == [False, True] and signal.pending.tolist() == [True, False]
    assert world.ball.root_link_pos_w[1].tolist() == pytest.approx([0.8, 0.0, 0.1])
    # 다른 로봇의 8초는 그 로봇의 공을 놓은 때부터 그대로 흐른다.
    world.run(signal, until=lambda: world.last_ended[1].item(), limit_s=7.0)
    assert world.elapsed == pytest.approx(8.0, abs=0.03)
    assert world.recorded[-1] == (BallKind.NEAR, False)


def test_stopping_ends_the_event_without_counting_it() -> None:
    """``stop``은 켜진 신호도 기다리는 슛도 끝내고, 성공률에는 넣지 않는다."""
    world = World(2)
    signal = _signal(world)
    signal.start(
        torch.tensor([0]), same_events(kind=BallKind.NEAR, position=(0.8, 0.0, 0.1)), world.pose()
    )
    signal.start(
        torch.tensor([1]),
        same_events(kind=BallKind.GROUND, position=(6.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0)),
        world.pose(),
    )
    world.run(signal, seconds=0.1)
    assert signal.active.tolist() == [True, False] and signal.pending.tolist() == [False, True]
    signal.stop(torch.arange(2))
    world.run(signal, seconds=3.0)
    assert not signal.active.any() and not signal.pending.any()
    assert (signal.kind == BallKind.NONE).all() and world.recorded == []


def test_the_event_ends_when_the_ball_leaves_the_terrain_patch() -> None:
    """공이 지형 칸 밖으로 나가면 켜진 신호도 기다리는 슛도 끝내고 세지 않는다. 평지에는 칸이 없다."""
    for patch in (True, False):
        world = World(3)
        signal = _signal(world, patch=patch)
        near = same_events(2, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1))
        signal.start(torch.tensor([0, 1]), near, world.pose())
        shot = same_events(kind=BallKind.GROUND, position=(6.0, 0.0, 0.1), velocity=(-0.5, 0.0, 0.0))
        signal.start(torch.tensor([2]), shot, world.pose())
        world.run(signal, seconds=0.1)
        world.ball.root_link_pos_w[1, 1] = -10.1
        world.ball.root_link_pos_w[2, 0] = 10.5
        world.run(signal, seconds=DT)
        assert signal.ball_left.tolist() == [False, patch, patch]
        assert signal.active.tolist() == [True, not patch, False]
        assert signal.pending.tolist() == [False, False, not patch]
        assert world.recorded == []


def test_a_shot_that_never_turns_the_signal_on_ends_uncounted_after_the_time_limit() -> None:
    """신호가 켜지지 않은 채 놓인 뒤 8초가 지난 슛은 끝내고, 성공률에 넣지 않는다."""
    world = World()
    signal = _signal(world)
    # 골라인에 닿지 못하는 느린 땅볼: 1.67 m를 굴러 홈에서 2.33 m인 곳에 멈춘다. 켜는 규칙이 맞지 않는다.
    _start(world, signal, kind=BallKind.GROUND, position=(4.0, 0.0, 0.1), velocity=(-1.0, 0.0, 0.0))
    world.run(signal, seconds=7.9)
    assert signal.pending.all() and not signal.active.any()
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=0.2)
    assert world.elapsed == pytest.approx(8.0, abs=0.03)
    assert not signal.pending.any() and not signal.active.any()
    assert (signal.kind == BallKind.NONE).all() and world.recorded == []
    assert world.ball.root_link_pos_w[0, 0].item() == pytest.approx(4.0 - 1.0 / 0.6, abs=0.03)


def test_a_ball_that_goes_out_beside_the_goal_ends_the_event_like_a_wide_ball() -> None:
    """골문 밖으로 골라인을 넘어간 공은 빗나간 공처럼 끝낸다: 닿았으면 성공, 안 닿았으면 세지 않는다."""
    # 공은 기둥(y = 1.2 m) 밖 y = 1.31 m에서 골라인을 넘는다. 길이 골문을 0.3 m 안으로 벗어나고 공이
    # 줄곧 홈 1.5 m 안이어서, 빗나감 규칙과 위협 없음 규칙은 맞지 않는다.
    for touched, recorded in ((True, [(BallKind.GROUND, True)]), (False, [])):
        world = World()
        signal = _signal(world)
        _start(
            world, signal, kind=BallKind.GROUND, position=(3.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0)
        )
        world.run(
            signal, until=lambda world=world: world.ball.root_link_pos_w[0, 0] < 0.25, limit_s=2.0
        )
        world.ball.root_link_lin_vel_w[:] = torch.tensor([-2.0, 3.5, 0.0])
        world.touch(touched)
        conceded = world.count_steps(signal, lambda signal=signal: signal.conceded, seconds=DT)
        world.touch(False)
        assert signal.active.all()
        steps = 0
        while world.ball.root_link_pos_w[0, 0] >= -0.5:  # 골라인은 x = -0.5 m이다
            assert not world.last_ended.any(), "골라인을 넘기 전에 끝났다"
            conceded += world.count_steps(signal, lambda signal=signal: signal.conceded, seconds=DT)
            steps += 1
        assert 0 < steps < 30
        assert world.ball.root_link_pos_w[0, 1].item() == pytest.approx(1.31, abs=0.07)
        assert world.last_ended.all(), "골라인을 넘은 step에 끝나야 한다"
        assert not signal.active.any() and torch.all(signal.ball_input() == 0)
        assert conceded == 0 and world.recorded == recorded, touched

    # 이벤트가 시작할 때부터 골라인 뒤에 있던 공은 넘어간 공이 아니다. 뽑은 가까운 공과 다시 켠 공은
    # 늘 골라인 앞이어서, 이 검사처럼 그런 자리를 ``start``에 직접 넘긴 이벤트만 그럴 수 있다.
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(-0.8, 0.3, 0.1))
    world.run(signal, seconds=1.0)
    assert signal.active.all() and world.recorded == []


def test_no_verdict_comes_out_after_the_event_has_ended() -> None:
    """이벤트가 끝난 뒤에는, 지켜보던 접촉에서 막음도 걷어냄도 잘못 건드림도 나오지 않는다."""
    # 막음: 골문으로 오던 공에 닿고 0.2초가 되기 전에 이벤트가 끝난다. 공은 옆으로 튕겨 나간다.
    # 밖에서 끝내든(stop) 끄는 규칙으로 끝나든(공이 지형 칸 밖으로 나감) 같다. 칸 밖으로 옮긴 step에
    # 위협 없음 규칙이 함께 맞지 않도록, 닿은 공이 꺼지기까지의 시간을 0.3초로 고정한다.
    for by_rule in (False, True):
        world = World()
        signal = _signal(world, patch=True, signal_off_s=(0.3, 0.3))
        _start(
            world, signal, kind=BallKind.GROUND, position=(3.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0)
        )
        world.run(
            signal, until=lambda world=world: world.ball.root_link_pos_w[0, 0] < 0.25, limit_s=2.0
        )
        world.ball.root_link_lin_vel_w[:] = torch.tensor([0.0, 3.0, 0.0])
        world.touch()
        world.run(signal, seconds=DT)
        world.touch(False)
        world.run(signal, seconds=3 * DT)
        assert signal.active.all() and signal.save.watching.all()
        if by_rule:
            world.ball.root_link_pos_w[0, 1] = 10.5
            world.run(signal, seconds=DT)
            assert world.last_ended.all() and signal.ball_left.all()
        else:
            signal.stop(torch.tensor([0]))
        assert not signal.active.any() and not signal.following_through.any()
        saved = world.count_steps(signal, lambda signal=signal: signal.save.saved, seconds=0.5)
        assert saved == 0 and world.recorded == [], by_rule

    # 걷어냄: 가까운 공을 차고 0.2초가 되기 전에 이벤트가 끝난다.
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(0.5, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    world.strike(signal, 3.5)
    world.run(signal, seconds=3 * DT)
    assert signal.following_through.all() and signal.clear.direction_score.item() > 0.5
    signal.stop(torch.tensor([0]))
    assert not signal.following_through.any()
    seen = {"verdicts": 0, "score": 0.0}

    def note() -> torch.Tensor:
        """걷어냄 판정이 낸 결과와 점수를 모은다."""
        clear = signal.clear
        seen["verdicts"] += int((clear.good | clear.wrong | clear.succeeded).sum())
        seen["verdicts"] += int(signal.wrong_touch.sum() + signal.rearmed.sum())
        seen["score"] += float(clear.direction_score.abs() + clear.speed_score.abs())
        seen["score"] += float(clear.strong_score.abs())
        return signal.following_through

    assert world.count_steps(signal, note, seconds=12.0) == 0
    assert seen == {"verdicts": 0, "score": 0.0}
    assert world.recorded == [] and not signal.active.any()


def test_a_parked_ball_ends_the_event_without_a_goal_or_a_save() -> None:
    """공이 치워지면(지형 밖으로 떨어진 공도) 이벤트를 세지 않고 끝내고, 실점도 막음도 내지 않는다."""
    for fell in (False, True):
        # 막음을 지켜보는 중에 공이 치워진다. 치워진 공은 골문으로 가지 않는다.
        world = World()
        signal = _signal(world)
        _start(
            world, signal, kind=BallKind.GROUND, position=(3.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0)
        )
        world.run(
            signal, until=lambda world=world: world.ball.root_link_pos_w[0, 0] < 0.25, limit_s=2.0
        )
        world.touch()
        world.run(signal, seconds=DT)
        world.touch(False)
        if fell:
            world.ball.root_link_pos_w[:, 2] = -1.5  # 지형 밖으로 떨어졌다. roll이 치운다.
        else:
            signal.ball.park(torch.tensor([0]))
        seen = {"saved": 0, "conceded": 0}

        def note(signal=signal, seen=seen) -> torch.Tensor:
            """막음과 실점이 나온 step을 센다."""
            seen["saved"] += int(signal.save.saved.sum())
            seen["conceded"] += int(signal.conceded.sum())
            return signal.ball_left

        assert world.count_steps(signal, note, seconds=DT) == 1  # 치워진 다음 step에 끝난다
        assert world.last_ended.all() and not signal.active.any()
        assert world.count_steps(signal, note, seconds=0.5) == 0
        assert seen == {"saved": 0, "conceded": 0} and world.recorded == [], fell
        assert world.ball.root_link_pos_w[0, :2].tolist() == pytest.approx([9.4, 9.4])

    # 치우는 자리가 골문 뒤여도, 공이 그리로 옮겨진 것은 실점이 아니다.
    world = World()
    signal = _signal(world)
    signal.goal = GoalMouth(
        torch.tensor([[9.0, 9.4]]),
        torch.tensor([math.pi]),
        torch.tensor([2.4]),
        torch.tensor([1.6]),
    )
    _start(world, signal, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1))
    world.run(signal, seconds=0.1)
    signal.ball.park(torch.tensor([0]))
    assert world.count_steps(signal, lambda: signal.conceded, seconds=0.5) == 0
    assert not signal.active.any() and world.recorded == []


def test_success_table() -> None:
    """11.6절의 표: 끝난 방법과 종류로 성공을 정한다. 실점은 늘 실패이고, 세지 않는 끝도 있다."""
    kinds = (BallKind.NEAR, BallKind.FAR, BallKind.GROUND, BallKind.MID, BallKind.HIGH)

    def judge(**given: bool) -> tuple[list[bool], list[bool]]:
        """다섯 종류의 이벤트가 같은 방법으로 끝났을 때 (세는가, 성공인가)."""
        names = ("kicked", "safe", "timed_out", "conceded", "cleared_well", "went_out", "entered")
        flags = {name: torch.full((5,), given.get(name, False)) for name in names}
        counted, success = judge_ending(torch.tensor([int(kind) for kind in kinds]), **flags)
        return counted.tolist(), success.tolist()

    everything = [True] * 5
    # 걷어냄: 높은 슛이 아니면 2 m/s, 45도 기준까지 통과해야 하고, 먼 공은 나가지 않았어야 한다.
    assert judge(kicked=True, cleared_well=True) == (everything, everything)
    assert judge(kicked=True) == (everything, [False, False, False, False, True])
    walked_out = [True, False, True, True, True]
    assert judge(kicked=True, cleared_well=True, went_out=True)[1] == walked_out
    # 위협 없음: 가까운 공은 실패, 먼 공은 나가지 않았고 공이 들어온 적이 없어야 한다.
    assert judge(safe=True) == (everything, [False, True, True, True, True])
    assert judge(safe=True, went_out=True)[1] == [False, False, True, True, True]
    assert judge(safe=True, entered=True)[1] == [False, False, True, True, True]
    # 8초 초과: 높은 슛만 성공이다.
    assert judge(timed_out=True) == (everything, [False, False, False, False, True])
    # 실점은 어떻게 끝났든 실패이다.
    assert judge(conceded=True) == (everything, [False] * 5)
    assert judge(conceded=True, kicked=True, cleared_well=True)[1] == [False] * 5
    assert judge(conceded=True, timed_out=True)[1] == [False] * 5
    # 취소, 잃음, 지형 칸 밖, 닿지 않은 빗나감, 켜지지 못한 슛은 세지 않는다.
    assert judge()[0] == [False] * 5


# --- 다른 곳에서 읽는 값 --------------------------------------------------------------------


def test_ball_height_is_measured_from_the_ground_under_the_robot() -> None:
    """공은 발밑 땅 높이를 더해 놓고, 로봇 기준 공의 z는 그 땅에서 공 중심까지의 높이이다."""
    world = World()
    world.ground[..., 2] = 0.2
    world.env.scene.env_origins[:, 2] = 0.2
    signal = _signal(world)
    _start(world, signal, kind=BallKind.MID, position=(3.0, 1.0, 0.5), velocity=(-3.0, 0.0, 1.0))
    assert world.ball.root_link_pos_w[0].tolist() == pytest.approx([3.0, 1.0, 0.7])
    assert signal.ball_b[0].tolist() == pytest.approx([3.0, 1.0, 0.5])
    world.run(signal, seconds=DT)
    assert signal.ball_b[0].tolist() == pytest.approx([2.94, 1.0, 0.52])
    # 예측 통과점도 바닥에서 잰 높이이다: 2.94 m를 0.98초에 오는 동안 중력으로 떨어져 땅볼이 된다.
    assert signal.crossing.valid.all()
    assert signal.crossing.height.item() == pytest.approx(RADIUS)
    assert signal.crossing.lateral.item() == pytest.approx(1.0)


def test_the_goal_the_bt_sends_is_behind_the_ball_the_policy_sees() -> None:
    """BT도 보이는 공으로 목표를 계산한다. 방향은 받은 값을 그대로 쓴다."""
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(1.0, 0.5, 0.1), goal_offset=(0.3, 0.05))
    signal.sight.seen[0] = torch.tensor([1.2, 0.4, 0.1])
    pose = torch.tensor([[0.5, 0.0, math.pi / 2]])
    observed = torch.tensor([[9.0, 9.0, 0.0]])
    seen_w = torch.tensor([[0.5 - 0.4, 1.2]])
    expected = goal_near_ball(seen_w, torch.zeros(1), torch.tensor([[0.3, 0.05]]))
    torch.testing.assert_close(signal.observed_goal(pose, observed), expected)
    torch.testing.assert_close(expected, torch.tensor([[0.1 - 0.3, 1.2 + 0.05, 0.0]]))


def test_approach_speed_counts_only_what_the_robot_walked_toward_a_near_ball() -> None:
    """공이 굴러와서 줄어든 거리는 세지 않고, 공이 로봇에서 1.5 m 안일 때만 센다."""
    world = World()
    signal = _signal(world)
    _start(world, signal, kind=BallKind.NEAR, position=(1.2, 0.0, 0.1), velocity=(-0.4, 0.0, 0.0))
    world.run(signal, seconds=DT)
    world.ball.root_link_pos_w[0, 0] -= 0.02
    robot = world.robot.root_link_pos_w[:, :2]
    assert signal.ball_near.all() and signal.waiting.all()
    assert signal.approach_speed(robot).item() == pytest.approx(0.0)
    nearer = robot + torch.tensor([[0.03, 0.0]])
    assert signal.approach_speed(nearer).item() == pytest.approx(1.5, abs=1e-3)
    # 먼 공으로 가는 것은 세지 않는다.
    _start(world, signal, kind=BallKind.FAR, position=(2.5, 0.0, 0.1))
    world.run(signal, seconds=DT)
    assert not signal.ball_near.any() and signal.approach_speed(nearer).item() == 0.0


def test_far_ball_approach_is_the_speed_toward_a_ball_beyond_1_5_m() -> None:
    """공이 로봇에서 1.5 m보다 멀 때 공 쪽으로 다가가는 속도만 센다. 2 m부터 전부이다."""
    for ball_x, velocity, expected in (
        (2.5, (1.0, 0.0), 1.0),
        (2.5, (0.0, 1.0), 0.0),
        (2.5, (-1.0, 0.0), 0.0),
        (1.2, (1.0, 0.0), 0.0),
        (1.75, (1.0, 0.0), 0.5),
    ):
        world = World()
        signal = _signal(world)
        _start(world, signal, kind=BallKind.FAR, position=(ball_x, 0.0, 0.1))
        world.run(signal, seconds=DT)
        speed = signal.far_ball_approach(torch.tensor([velocity]))
        assert speed.item() == pytest.approx(expected, abs=1e-3), (ball_x, velocity)
    signal.stop(torch.tensor([0]))
    assert signal.far_ball_approach(torch.tensor([[1.0, 0.0]])).item() == 0.0


def test_following_through_covers_a_clearing_kick_and_not_a_block() -> None:
    """몸 기울기 벌점이 두 배가 되는 구간은 v3와 같다: 걷어내려고 닿은 뒤 0.2초와, 걷어낸 뒤 신호가 꺼질 때까지.

    오는 공을 막기만 한 접촉(걷어냄 지켜보기가 시작되지 않는다)으로는 켜지지 않는다.
    """
    world = World()
    # 걷어낸 것을 확인하고 0.3초(15 step) 뒤에 꺼진다.
    signal = _signal(world, signal_off_s=(0.3, 0.3))
    _start(world, signal, kind=BallKind.GROUND, position=(2.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0))
    world.run(signal, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.3, limit_s=1.0)
    assert signal.active.all() and not signal.following_through.any()

    # 막음: 발을 움직이지 않은 채 맞고 공이 앞에 멈춘다. 그 뒤로도 신호는 1이고, 구간은 켜지지 않는다.
    world.ball.root_link_lin_vel_w[:] = torch.tensor([0.4, 0.0, 0.0])
    world.touch()
    following = world.count_steps(signal, lambda: signal.following_through, seconds=DT)
    world.touch(False)
    following += world.count_steps(signal, lambda: signal.following_through, seconds=0.5)
    assert signal.active.all() and signal.save.touched_ever.all()
    assert following == 0 and (signal.clear.steps == 0).all()

    # 걷어냄: 발을 휘둘러 차면 지켜보는 0.2초(10 step) 동안 True이다.
    world.strike(signal, 3.5, swing=2.0)
    assert signal.following_through.all() and (signal.clear.steps == 1).all()
    world.run(signal, seconds=8 * DT)
    assert signal.following_through.all() and not signal.clear.kicked.any()
    world.run(signal, seconds=DT)
    assert signal.clear.good.all() and (signal.clear.steps == 0).all()

    # 걷어낸 뒤에는 신호가 꺼질 때까지 True이고, 꺼진 step부터 False이다.
    steps = 0
    while signal.active.any():
        assert signal.following_through.all(), steps
        world.run(signal, seconds=DT)
        steps += 1
    assert steps == 15 and world.last_ended.all() and not signal.following_through.any()
    assert world.count_steps(signal, lambda: signal.following_through, seconds=1.0) == 0


def test_place_goal_gives_the_chosen_robots_a_goal_mouth_behind_them() -> None:
    """고른 로봇만 새 골문과 홈을 받는다. 홈은 로봇이 선 자리이다."""
    torch.manual_seed(0)
    world = World(3)
    signal = _signal(world)
    pose = torch.tensor([[2.0, 1.0, 0.0], [5.0, -3.0, 1.0], [0.0, 0.0, 0.0]])
    signal.place_goal(torch.tensor([0, 1]), pose)
    torch.testing.assert_close(signal.home, torch.tensor([[2.0, 1.0], [5.0, -3.0], [0.0, 0.0]]))
    behind = torch.linalg.vector_norm(signal.goal.center - signal.home, dim=-1)
    assert (behind[:2] >= 0.3).all() and (behind[:2] <= 1.0).all()
    assert (signal.goal.outward_yaw[:2] - pose[:2, 2]).abs().max() <= 0.35
    assert signal.goal.center[2].tolist() == [-0.5, 0.0]  # 고르지 않은 로봇의 골문은 그대로


# --- 이벤트 뽑기 ----------------------------------------------------------------------------


def _sample(level_index: int, n: int = 4000, yaw: float = 0.0):
    """원점에 선 로봇 ``n``대에 골문을 주고 그 단계의 이벤트를 뽑는다."""
    torch.manual_seed(0)
    pose = torch.tensor([[0.0, 0.0, yaw]]).repeat(n, 1)
    cfg = KeeperSamplingCfg()
    goal, home = sample_goal_mouth(pose, cfg)
    progress = KeeperProgress(KeeperProgressCfg())
    progress.level_index = level_index
    radius = torch.full((n,), RADIUS)
    return sample_events(pose, home, goal, progress, radius, cfg), goal, home, cfg


def _outward(goal: GoalMouth) -> torch.Tensor:
    """골대에서 경기장 쪽을 보는 단위 벡터 ``(N, 2)``."""
    return torch.stack((goal.outward_yaw.cos(), goal.outward_yaw.sin()), dim=-1)


def test_the_goal_mouth_is_behind_the_robot_and_home_is_where_it_stands() -> None:
    """홈은 로봇 자리, 골라인 중앙은 그 뒤 0.3~1.0 m, 골대 바깥 방향은 로봇이 보는 쪽 ±0.35 rad이다."""
    torch.manual_seed(0)
    n = 4000
    pose = torch.cat((torch.empty(n, 2).uniform_(-5, 5), torch.empty(n, 1).uniform_(-3, 3)), -1)
    goal, home = sample_goal_mouth(pose, KeeperSamplingCfg())
    torch.testing.assert_close(home, pose[:, :2])
    turn = torch.atan2(
        torch.sin(goal.outward_yaw - pose[:, 2]), torch.cos(goal.outward_yaw - pose[:, 2])
    )
    assert turn.abs().max() <= 0.35 + 1e-5 and turn.std() > 0.15
    ahead = ((home - goal.center) * _outward(goal)).sum(dim=-1)  # 골라인에서 홈까지 앞으로
    across = home - goal.center - ahead.unsqueeze(-1) * _outward(goal)
    assert ahead.min() >= 0.3 - 1e-4 and ahead.max() <= 1.0 + 1e-4
    assert across.abs().max() < 1e-4
    large = goal.width == 3.0
    assert large.float().mean().item() == pytest.approx(0.3, abs=0.03)
    assert (goal.height[large] == 2.0).all()
    assert (goal.width[~large] == 2.4).all() and (goal.height[~large] == 1.6).all()


def test_first_level_balls_are_still_and_later_near_balls_roll_slowly() -> None:
    """1단계의 공은 정면 ±30도에 멈춰 있다. 2단계부터는 둘레(골라인 앞)이고 절반이 0.5 m/s 아래로 구른다."""
    events, *_ = _sample(0, yaw=1.0)
    offset = events.ball_position[:, :2]
    bearing = torch.atan2(offset[:, 1], offset[:, 0]) - 1.0
    assert bearing.abs().max() <= math.radians(30) + 1e-4
    assert torch.count_nonzero(events.ball_velocity) == 0
    assert (events.ball_position[:, 2] == RADIUS).all()
    # 좌우는 공이 놓인 쪽이다.
    assert torch.equal(events.side > 0, bearing >= 0) and (events.side.abs() == 1).all()

    events, *_ = _sample(1)
    near = events.kind == BallKind.NEAR
    assert near.float().mean().item() == pytest.approx(0.8, abs=0.03)
    offset = events.ball_position[near, :2]
    distance = offset.norm(dim=-1)
    assert distance.min() >= 0.4 - 1e-4 and distance.max() <= 1.5 + 1e-4
    # 로봇 뒤에도 놓인다. 골라인 뒤의 자리는 빠지므로 절반보다 적다.
    assert 0.2 < (offset[:, 0] < 0).float().mean().item() < 0.5
    speed = events.ball_velocity[near].norm(dim=-1)
    assert (speed > 0).float().mean().item() == pytest.approx(0.5, abs=0.04)
    assert speed.max() <= 0.5 and torch.count_nonzero(events.ball_velocity[:, 2]) == 0
    torch.testing.assert_close(events.speed[near], speed)
    assert torch.equal(events.side[near] > 0, offset[:, 1] >= 0)


def test_far_balls_sit_two_to_three_metres_out_and_half_roll_at_the_goal() -> None:
    """먼 공은 홈에서 골대 바깥 방향 ±35도로 2~3 m에 있고, 절반은 0.5~1.5 m/s로 골대 쪽으로 구른다."""
    events, goal, home, _ = _sample(1)
    far = events.kind == BallKind.FAR
    assert far.float().mean().item() == pytest.approx(0.2, abs=0.03)
    offset = (events.ball_position[:, :2] - home)[far]
    distance = offset.norm(dim=-1)
    assert distance.min() >= 2.0 - 1e-4 and distance.max() <= 3.0 + 1e-4
    cos = (offset * _outward(goal)[far]).sum(dim=-1) / distance
    assert cos.min() >= math.cos(math.radians(35)) - 1e-4
    velocity = events.ball_velocity[far, :2]
    speed = velocity.norm(dim=-1)
    rolling = speed > 0
    assert rolling.float().mean().item() == pytest.approx(0.5, abs=0.07)
    assert speed[rolling].min() >= 0.5 - 1e-4 and speed[rolling].max() <= 1.5 + 1e-4
    to_goal = torch.nn.functional.normalize(
        goal.center[far] - events.ball_position[far, :2], dim=-1
    )
    heading = velocity[rolling] / speed[rolling].unsqueeze(-1)
    torch.testing.assert_close(heading, to_goal[rolling], atol=1e-4, rtol=0)
    # 신호를 켜고 끄는 시각, 걷어낼 방향, 목표는 종류와 상관없이 뽑는다.
    assert events.t_on.min() >= 1.0 and events.t_on.max() <= 2.0
    spread = torch.atan2(
        torch.sin(events.direction - goal.outward_yaw),
        torch.cos(events.direction - goal.outward_yaw),
    )
    assert spread.abs().max() <= math.radians(60) + 1e-4 and spread.std() > 0.5
    cancelled = events.cancel_after_s.isfinite()
    assert cancelled.float().mean().item() == pytest.approx(0.1, abs=0.02)
    assert events.cancel_after_s[cancelled].min() >= 0.2
    assert events.cancel_after_s[cancelled].max() <= 4.0
    behind, side = events.goal_offset.unbind(-1)
    assert behind.min() >= 0.25 and behind.max() <= 0.45 and side.abs().max() <= 0.05


def test_shots_before_the_real_match_level_are_plain_and_within_reach() -> None:
    """4단계의 슛은 늦게 켜지지 않고, 튀지 않고, 좌우가 배율 0.75를 곱한 범위 안이다."""
    events, goal, _, cfg = _sample(3)
    shots = (events.kind == BallKind.GROUND) | (events.kind == BallKind.MID)
    assert shots.float().mean().item() == pytest.approx(0.8, abs=0.03)
    assert events.t_on.min() >= 1.0
    # 느린 땅볼의 1% 미만만 범위를 조금 넘는다(``sample_shots``가 남은 시간을 로봇 중심을 지나는
    # 길로 재기 때문이다). 골문 안 아무 곳으로 오는 슛이 있으면 10%쯤이 넘는다.
    outside = _anywhere(events, goal, cfg)
    assert outside[shots].float().mean() < 0.01 and not outside[events.kind == BallKind.MID].any()
    n = len(events.kind)
    crossing = predict_crossing(
        events.ball_position, events.ball_velocity, torch.zeros(n, 2), torch.full((n,), RADIUS)
    )
    mid = events.kind == BallKind.MID
    assert crossing.valid[shots].all()
    assert crossing.height[mid].min() >= 0.3 - 1e-3 and crossing.height[mid].max() <= 0.9 + 1e-3
    # 좌우는 통과점의 부호이고 반반이다. 도착 속도는 그 종류의 상한 안이다.
    assert torch.equal(events.side[shots] > 0, crossing.lateral[shots] >= 0)
    assert (events.side[shots] > 0).float().mean().item() == pytest.approx(0.5, abs=0.04)
    ground = events.kind == BallKind.GROUND
    assert events.speed[ground].min() >= 0.5 and events.speed[ground].max() <= 1.5
    assert events.speed[mid].min() >= 3.0 and events.speed[mid].max() <= 3.5


def test_the_real_match_level_adds_late_signals_and_shots_that_bounce_once() -> None:
    """5단계: 10%는 0.4~1.0초 전에야 켜지고, 중간 슛의 15%는 로봇 앞 0.5~2 m의 바닥에 떨어진다."""
    events, goal, _, cfg = _sample(4, n=8000)
    late = events.t_on < 1.0
    assert late.float().mean().item() == pytest.approx(0.1, abs=0.02)
    assert events.t_on[late].min() >= 0.4 and events.t_on.max() <= 2.0

    mid = events.kind == BallKind.MID
    position, velocity = events.ball_position[mid], events.ball_velocity[mid]
    n = len(position)
    crossing = predict_crossing(position, velocity, torch.zeros(n, 2), torch.full((n,), RADIUS))
    bounced = crossing.height < 0.3 - 1e-3  # 나머지는 0.3~0.9 m를 떠서 지난다
    assert bounced.float().mean().item() == pytest.approx(0.15, abs=0.03)
    # 떠서 출발해, 땅에 닿는 곳이 로봇 면의 0.5~2 m 앞이다.
    radius = torch.full((n,), RADIUS)
    height, climb = position[:, 2], velocity[:, 2]
    air_time = (climb + (climb.square() + 2 * 9.81 * (height - radius)).sqrt()) / 9.81
    speed = velocity[:, :2].norm(dim=-1)
    heading = velocity[:, :2] / speed.unsqueeze(-1)
    to_plane = -(position[:, :2] * heading).sum(dim=-1)
    landing = to_plane - speed * air_time  # 땅에 닿는 곳에서 로봇 면까지
    assert air_time[bounced].min() >= 0.4 - 1e-3 and air_time[bounced].max() <= 0.9 + 1e-3
    assert landing[bounced].min() >= 0.5 - 1e-3 and landing[bounced].max() <= 2.0 + 1e-3
    assert speed[bounced].min() >= 3.0 - 1e-4
    # 튀는 슛도 골문 안으로 가고 좌우는 범위 안이다(골문 안 아무 곳 10%만 빼고).
    assert on_target(position, velocity, GoalMouth(*(v[mid] for v in goal))).all()
    outside = _anywhere(events, goal, cfg)[mid]
    assert outside[bounced].float().mean().item() == pytest.approx(0.075, abs=0.05)
    # 높은 슛은 튀는 슛으로 바꾸지 않는다.
    events, *_ = _sample(5)
    high = events.kind == BallKind.HIGH
    n = int(high.sum())
    crossing = predict_crossing(
        events.ball_position[high],
        events.ball_velocity[high],
        torch.zeros(n, 2),
        torch.full((n,), RADIUS),
    )
    assert high.float().mean().item() == pytest.approx(0.6, abs=0.03)
    assert crossing.height.min() >= 0.9 - 1e-3 and crossing.height.max() <= 1.2 + 1e-3


def test_every_ball_keeps_its_distance_from_the_robot() -> None:
    """로봇이 홈에서 멀리 나와 있어도 공을 로봇 중심에서 0.3 m 안에 놓지 않는다."""
    torch.manual_seed(0)
    n = 4000
    cfg = KeeperSamplingCfg()
    home = torch.zeros(n, 2)
    goal = GoalMouth(
        torch.tensor([[-0.5, 0.0]]).repeat(n, 1),
        torch.zeros(n),
        torch.full((n,), 2.4),
        torch.full((n,), 1.6),
    )
    pose = torch.tensor([[2.5, 0.0, 0.0]]).repeat(n, 1)  # 먼 공이 놓이는 곳에 서 있다
    progress = KeeperProgress(KeeperProgressCfg())
    progress.level_index = 1
    events = sample_events(pose, home, goal, progress, torch.full((n,), RADIUS), cfg)
    gap = (events.ball_position[:, :2] - pose[:, :2]).norm(dim=-1)
    far = events.kind == BallKind.FAR
    assert (gap[far] < 0.31).any() and gap.min() >= cfg.min_ball_gap - 1e-5
    # 홈에서 2.5 m 떨어진 로봇의 둘레는 대부분 홈 1.5 m 밖이다. 후보가 모두 밖이면 홈 쪽으로 당겨 넣는다.
    from_home = events.ball_position[~far, :2].norm(dim=-1)
    assert from_home.max() <= cfg.near_radius
    assert (from_home > cfg.near_radius - 0.01).float().mean() > 0.3


def test_near_balls_lie_within_the_near_radius_of_home() -> None:
    """로봇이 홈에서 0.5 m 떨어져 있어도 가까운 공은 모두 홈 1.5 m 안에 놓인다(1단계와 5단계)."""
    for level_index in (0, 4):
        torch.manual_seed(0)
        n = 4000
        cfg = KeeperSamplingCfg()
        standing = torch.cat(
            (torch.empty(n, 2).uniform_(-5, 5), torch.empty(n, 1).uniform_(-3, 3)), dim=-1
        )
        goal, home = sample_goal_mouth(standing, cfg)
        away = torch.empty(n).uniform_(-math.pi, math.pi)
        pose = standing.clone()
        pose[:, :2] += 0.5 * torch.stack((away.cos(), away.sin()), dim=-1)
        progress = KeeperProgress(KeeperProgressCfg())
        progress.level_index = level_index
        events = sample_events(pose, home, goal, progress, torch.full((n,), RADIUS), cfg)
        near = events.kind == BallKind.NEAR
        assert near.sum() > 500, level_index
        from_home = (events.ball_position[near, :2] - home[near]).norm(dim=-1)
        assert from_home.max() <= cfg.near_radius, level_index
        # 로봇에서의 거리는 그 단계의 범위 그대로이다(후보 가운데 하나를 고른 것이다).
        from_robot = (events.ball_position[near, :2] - pose[near, :2]).norm(dim=-1)
        low, high = progress.level.near_distance
        assert from_robot.min() >= low - 1e-4 and from_robot.max() <= high + 1e-4


def test_near_balls_are_placed_in_front_of_the_goal_line() -> None:
    """가까운 공은 공 전체가 골라인 앞에 있고 홈 1.5 m 안이다. 홈이 골라인 앞 0.3~1.0 m 어디든 같다.

    2단계와 5단계에서 본다. 로봇은 이벤트가 시작되는 곳(홈 0.6 m 안)에 아무 방향으로 서 있다.
    """
    for level_index in (1, 4):
        torch.manual_seed(0)
        n = 20000
        cfg = KeeperSamplingCfg()
        standing = torch.cat(
            (torch.empty(n, 2).uniform_(-5, 5), torch.empty(n, 1).uniform_(-3, 3)), dim=-1
        )
        goal, home = sample_goal_mouth(standing, cfg)
        depth = ((home - goal.center) * _outward(goal)).sum(dim=-1)  # 골라인에서 홈까지 앞으로
        assert depth.min() < 0.31 and depth.max() > 0.99, "홈의 깊이 범위 전체를 봐야 한다"
        away = torch.empty(n).uniform_(-math.pi, math.pi)
        walked = cfg.home_radius * torch.rand(n).sqrt()
        robot_xy = home + walked.unsqueeze(-1) * torch.stack((away.cos(), away.sin()), dim=-1)
        pose = torch.cat((robot_xy, torch.empty(n, 1).uniform_(-math.pi, math.pi)), dim=-1)
        progress = KeeperProgress(KeeperProgressCfg())
        progress.level_index = level_index
        events = sample_events(pose, home, goal, progress, torch.full((n,), RADIUS), cfg)
        near = events.kind == BallKind.NEAR
        assert near.sum() > 2000, level_index
        ball = events.ball_position[near, :2]
        ahead = ((ball - goal.center[near]) * _outward(goal)[near]).sum(dim=-1)
        assert ahead.min() >= RADIUS - 1e-6, level_index  # 공 중심이 골라인에서 반지름 이상 앞
        assert (ball - home[near]).norm(dim=-1).max() <= cfg.near_radius, level_index
        assert (ball - robot_xy[near]).norm(dim=-1).min() >= cfg.min_ball_gap - 1e-5, level_index
        # 골라인 바로 앞부터 멀리까지 놓인다. 로봇 뒤(골대 쪽)에도 놓인다.
        assert ahead.min() < RADIUS + 0.02 and ahead.max() > 2.0, level_index
        behind_robot = ((ball - robot_xy[near]) * _outward(goal)[near]).sum(dim=-1) < 0
        assert behind_robot.float().mean() > 0.2, level_index


def test_a_near_ball_pulled_toward_home_stays_in_front_of_the_goal_line() -> None:
    """후보가 모두 골라인 뒤여서 홈 쪽으로 당겨 넣은 공도, 로봇과 겹쳐서 밀어낸 공도 골라인 앞이다.

    1단계의 공은 로봇 앞 0.4~0.8 m, 정면 ±30도에 놓는다. 로봇이 골라인에서 0.4 m 안쪽에 골대를 보고
    서 있으면 후보가 모두 골라인 뒤이다(0.4 m - 0.4 m x cos 30도 = 0.054 m < 반지름).
    """
    torch.manual_seed(0)
    n = 4000
    cfg = KeeperSamplingCfg()
    home = torch.zeros(n, 2)  # 홈은 골라인 앞 0.3 m
    goal = GoalMouth(
        torch.tensor([[-0.3, 0.0]]).repeat(n, 1),
        torch.zeros(n),
        torch.full((n,), 2.4),
        torch.full((n,), 1.6),
    )
    # 로봇은 홈 0.6 m 안에서 골대(-x)를 본다. 골라인(x = -0.3 m)의 뒤 0.25 m부터 앞 0.4 m까지이다.
    robot_xy = torch.stack(
        (torch.empty(n).uniform_(-0.55, 0.1), torch.empty(n).uniform_(-0.2, 0.2)), dim=-1
    )
    assert robot_xy.norm(dim=-1).max() <= cfg.home_radius
    pose = torch.cat((robot_xy, torch.full((n, 1), math.pi)), dim=-1)
    progress = KeeperProgress(KeeperProgressCfg())
    events = sample_events(pose, home, goal, progress, torch.full((n,), RADIUS), cfg)
    assert (events.kind == BallKind.NEAR).all()
    ball = events.ball_position[:, :2]
    ahead = ball[:, 0] + 0.3
    gap = (ball - robot_xy).norm(dim=-1)
    assert ahead.min() >= RADIUS - 1e-6
    assert ball.norm(dim=-1).max() <= cfg.near_radius
    assert gap.min() >= cfg.min_ball_gap - 1e-5
    # 당겨 넣은 공은 골라인 바로 앞(반지름 + 1 mm)에 있다. 로봇과 겹친 공만 로봇에서 0.3 m로 밀려나 있다.
    at_the_line = (ahead - RADIUS - 1e-3).abs() < 1e-5
    pushed = (gap - cfg.min_ball_gap).abs() < 1e-5
    assert (at_the_line | pushed).all()
    assert at_the_line.float().mean() > 0.05 and pushed.float().mean() > 0.5
    assert (ahead[pushed] > RADIUS + 0.01).any()  # 밀어낸 공은 골대 바깥쪽으로 나간다.


def test_side_is_the_side_the_placed_ball_is_on() -> None:
    """가까운 공과 먼 공의 좌우(``side``)는 공을 실제로 놓은 자리로 정한다: 로봇이 볼 때 왼쪽이 +1이다.

    로봇과 겹친 가까운 공은 골대 바깥 방향으로 밀려나므로 로봇의 반대쪽 옆으로 넘어갈 수 있다. 좌우는
    민 뒤의 자리로 정해야 한다. 로봇은 홈 0.6 m 안에 아무 방향으로 서 있다. 1단계는 모두 가까운
    공이고 약 5%가 밀려난다(골대를 보고 선 로봇의 공). 2단계에는 먼 공이 섞인다.
    """
    for level_index in (0, 1):
        torch.manual_seed(0)
        n = 20000
        cfg = KeeperSamplingCfg()
        standing = torch.cat(
            (torch.empty(n, 2).uniform_(-5, 5), torch.empty(n, 1).uniform_(-3, 3)), dim=-1
        )
        goal, home = sample_goal_mouth(standing, cfg)
        away = torch.empty(n).uniform_(-math.pi, math.pi)
        walked = cfg.home_radius * torch.rand(n).sqrt()
        robot_xy = home + walked.unsqueeze(-1) * torch.stack((away.cos(), away.sin()), dim=-1)
        yaw = torch.empty(n).uniform_(-math.pi, math.pi)
        pose = torch.cat((robot_xy, yaw.unsqueeze(-1)), dim=-1)
        progress = KeeperProgress(KeeperProgressCfg())
        progress.level_index = level_index
        events = sample_events(pose, home, goal, progress, torch.full((n,), RADIUS), cfg)
        near = events.kind == BallKind.NEAR
        offset = events.ball_position[:, :2] - robot_xy
        left = -yaw.sin() * offset[:, 0] + yaw.cos() * offset[:, 1]  # 로봇이 볼 때 왼쪽이 +
        on_a_side = left.abs() > 1e-6  # 로봇의 정면이나 바로 뒤에 놓인 공은 어느 쪽도 아니다.
        assert on_a_side.float().mean() > 0.999, level_index
        expected = torch.where(left >= 0.0, 1.0, -1.0)
        wrong = on_a_side & (events.side != expected)
        assert wrong.sum() == 0, (level_index, wrong.float().mean().item())
        assert events.side.abs().eq(1.0).all()
        if level_index == 0:
            # 밀려난 공(로봇에서 딱 0.3 m)이 양쪽에 다 있어야 이 검사가 뜻이 있다.
            pushed = (offset.norm(dim=-1) - cfg.min_ball_gap).abs() < 1e-5
            assert near.all()
            assert (pushed & (left > 0.01)).sum() > 300 and (pushed & (left < -0.01)).sum() > 300
        else:
            assert (near | (events.kind == BallKind.FAR)).all()
            assert (~near).sum() > 2000, "먼 공도 봐야 한다"


def test_home_goals_are_near_home_and_face_out_of_the_goal() -> None:
    """이벤트 사이의 걷기 목표는 홈 0.6 m 안이고, 골대 바깥 방향에서 0.3 rad 안을 본다."""
    torch.manual_seed(0)
    n = 4000
    pose = torch.cat((torch.empty(n, 2).uniform_(-5, 5), torch.empty(n, 1).uniform_(-3, 3)), -1)
    cfg = KeeperSamplingCfg()
    goal, home = sample_goal_mouth(pose, cfg)
    walked = pose + torch.tensor([1.0, -0.5, 2.0])  # 로봇이 어디에 있든 홈 기준이다
    goals = sample_home_goals(walked, home, goal, cfg)
    assert goals.shape == (n, 3)
    distance = (goals[:, :2] - home).norm(dim=-1)
    assert distance.max() <= 0.6 + 1e-5 and (distance > 0.3).float().mean() > 0.6
    turn = torch.atan2(
        torch.sin(goals[:, 2] - goal.outward_yaw), torch.cos(goals[:, 2] - goal.outward_yaw)
    )
    assert turn.abs().max() <= 0.3 + 1e-5 and turn.std() > 0.1
    assert goals[:, 2].abs().max() <= math.pi


def test_passing_balls_roll_past_within_a_metre_of_the_robot() -> None:
    """지나가는 공은 땅볼 슛처럼 굴러와 로봇 면을 로봇의 좌우 1 m 안에서 지난다(DESIGN.md 7.3절).

    골대 바깥 방향에서 ±35도 안의 방향에서 오고, 로봇 면에서 3~7 m 앞에서 출발하며, 로봇 면에서의
    속도는 땅볼 슛의 속도 상한으로 뽑은 값이다. 좌우는 막을 수 있는 범위와 관계가 없다.
    """
    torch.manual_seed(0)
    n = 4000
    pose = torch.cat((torch.empty(n, 2).uniform_(-5, 5), torch.empty(n, 1).uniform_(-3, 3)), -1)
    cfg = KeeperSamplingCfg()
    assert cfg.passing_reach == 1.0
    goal, _ = sample_goal_mouth(pose, cfg)
    progress = KeeperProgress(KeeperProgressCfg())
    progress.pin(4, {BallKind.GROUND: 6.0})
    radius = torch.full((n,), RADIUS)
    position, velocity = sample_passing_balls(pose, goal, progress, radius, cfg)
    assert position.shape == velocity.shape == (n, 3)
    assert torch.equal(position[:, 2], radius) and torch.count_nonzero(velocity[:, 2]) == 0

    crossing = predict_crossing(position, velocity, pose[:, :2], radius)
    assert crossing.valid.all()
    assert crossing.lateral.abs().max() <= 1.0 + 1e-4 and crossing.lateral.abs().max() > 0.95
    assert (crossing.lateral > 0).float().mean().item() == pytest.approx(0.5, abs=0.03)
    # 막을 수 있는 범위(서서 0.15 m)보다 넓게 지난다.
    assert (crossing.lateral.abs() > 0.5).float().mean().item() == pytest.approx(0.5, abs=0.03)
    travelled = torch.linalg.vector_norm(crossing.point_w[:, :2] - position[:, :2], dim=-1)
    assert travelled.min() >= 3.0 - 1e-4 and travelled.max() <= 7.0 + 1e-4
    launch = torch.linalg.vector_norm(velocity[:, :2], dim=-1)
    arrival = torch.sqrt(launch.square() - 2.0 * 0.3 * travelled)
    assert arrival.min() >= 0.5 - 1e-3 and arrival.max() <= 6.0 + 1e-3
    heading = torch.atan2(-velocity[:, 1], -velocity[:, 0])  # 공이 오는 쪽
    off = torch.atan2(torch.sin(heading - goal.outward_yaw), torch.cos(heading - goal.outward_yaw))
    assert off.abs().max() <= math.radians(35) + 1e-4 and off.abs().max() > math.radians(33)
