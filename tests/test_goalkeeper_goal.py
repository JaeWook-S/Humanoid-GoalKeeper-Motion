"""goalkeeper 목표 검사: 목표 뽑기, 도착 판단, 걷는 중 교체, 정지, 걸음 박자, 골키퍼 이벤트의 차례."""

import contextlib
import math
import os
import sys

import pytest
import torch
from goalkeeper_world import DT, QUIET, Drawing, World, quat_from_yaw, same_events

from goalkeeper_mjlab.tasks.goalkeeper.mdp import keeper_episode, keeper_typed
from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSightCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.curriculum import TrainingScheduleCfg, training_stage
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_input import (
    TerminalGoalInput,
    TypedBall,
    TypedShot,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_sampling import (
    GoalKind,
    GoalSamplingCfg,
    sample_goals,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_tracking import (
    ArrivalCfg,
    ArrivalSwitch,
    GoalFilter,
    GoalNoise,
    GoalNoiseCfg,
    body_error,
    desired_velocity,
    limit_distance,
    wrap_to_pi,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import KEEPER_LEVELS, BallKind
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_sampling import KeeperSamplingCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_signal import KeeperCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.rewards_keeper import ball_saved, goal_conceded
from goalkeeper_mjlab.tasks.goalkeeper.mdp.shots import (
    on_target,
    predict_crossing,
    reach,
    sample_shots,
)

FULL_TURN = math.pi


# --- 단계 -----------------------------------------------------------------------------------


def test_schedule_walks_first_and_then_adds_keeper_episodes() -> None:
    """처음 1500번은 걷기만, 3000번부터는 episode의 절반이 키퍼 episode이다. 걷기 값은 처음부터 최종값이다."""
    cfg = TrainingScheduleCfg()
    assert (cfg.keeper_window, cfg.keeper_share) == ((1500, 3000), 0.5)
    shares = [training_stage(i, cfg).keeper_share for i in (0, 1500, 2250, 3000, 30_000)]
    assert shares == pytest.approx([0.0, 0.0, 0.25, 0.5, 0.5])
    for iteration in (0, 30_000):
        stage = training_stage(iteration, cfg)
        assert stage.max_turn == pytest.approx(math.pi) and stage.swing_reduction == 1.0


# --- 목표 뽑기 ------------------------------------------------------------------------------


def _sample(count=20_000, *, position=(0.0, 0.0), direction=None, max_turn=FULL_TURN, center=None):
    """같은 자리에 있는 로봇 ``count``대의 목표를 뽑는다. ``direction``이 있으면 걷는 중이다."""
    torch.manual_seed(0)
    pose = torch.tensor([[*position, 0.3]]).repeat(count, 1)
    moving = torch.full((count,), direction is not None)
    heading = torch.full((count,), direction or 0.0)
    return sample_goals(pose, heading, moving, max_turn, center, GoalSamplingCfg())


def test_goal_kinds_follow_the_agreed_shares() -> None:
    """도착해서 멈춤 35%, 걷다가 바뀜 25%, 걷다가 정지 15%, 제자리 25%(DESIGN.md 11.2절)."""
    kind = _sample().kind
    shares = {k: (kind == k).float().mean().item() for k in GoalKind}
    assert shares[GoalKind.KEEPER] == 0.0, "신호 1의 목표는 명령이 이벤트를 시작할 때 준다"
    assert shares[GoalKind.SETTLE] == pytest.approx(0.35, abs=0.02)
    assert shares[GoalKind.SWITCH] == pytest.approx(0.25, abs=0.02)
    assert shares[GoalKind.STOP] == pytest.approx(0.15, abs=0.01)
    assert shares[GoalKind.HOLD] == pytest.approx(0.25, abs=0.02)


def test_short_trips_are_the_most_common_and_standing_lasts_five_to_fifteen_seconds() -> None:
    """도착 목표의 거리 구간은 50 / 35 / 15%이고, 제자리 목표는 5~15초이다(DESIGN.md 11.2절)."""
    goals = _sample()
    distance = goals.displacement[goals.kind == GoalKind.SETTLE, :2].norm(dim=-1)
    shares = [((distance >= low) & (distance < high)).float().mean().item() for low, high in
              ((0.1, 1.0), (1.0, 5.0), (5.0, 12.0))]  # fmt: skip
    assert shares == pytest.approx([0.5, 0.35, 0.15], abs=0.02)
    hold = goals.duration[goals.kind == GoalKind.HOLD]
    assert hold.min() >= 5.0 and hold.max() <= 15.0
    assert hold.mean().item() == pytest.approx(10.0, abs=0.3) and hold.std() > 2.0


def test_interrupted_goals_are_too_far_to_reach_in_time() -> None:
    """중간에 바뀌는 목표는 그 시간 안에 도착할 수 없을 만큼 멀어야 걷는 중에 바뀐다."""
    goals = _sample()
    distance = goals.displacement[:, :2].norm(dim=-1)
    interrupted = (goals.kind == GoalKind.SWITCH) | (goals.kind == GoalKind.STOP)
    assert goals.duration[interrupted].min() >= 1.0 and goals.duration[interrupted].max() <= 2.5
    # 29999 실측: 도착 시간 = 1.1 s + 거리 / 1.5 m/s
    assert torch.all(1.1 + distance[interrupted] / 1.5 > goals.duration[interrupted])
    settle = goals.kind == GoalKind.SETTLE
    assert torch.all(goals.duration[settle] > 1.1 + distance[settle] / 1.5 + 3.0)
    assert torch.count_nonzero(goals.displacement[goals.kind == GoalKind.HOLD]) == 0


@pytest.mark.parametrize("max_turn", (math.radians(60), math.radians(120)))
def test_turns_stay_inside_the_limit_only_while_walking(max_turn) -> None:
    """걷는 중이면 진행 방향에서 제한 각도 안으로, 서 있으면 모든 방향으로 뽑는다."""
    walking = _sample(direction=1.0, max_turn=max_turn)
    moved = walking.kind != GoalKind.HOLD
    xy = walking.displacement[moved]
    turn = torch.atan2(xy[:, 1], xy[:, 0]) - 1.0
    turn = torch.atan2(turn.sin(), turn.cos()).abs()
    assert turn.max() <= max_turn + 1e-5 and turn.max() > 0.9 * max_turn
    assert xy[:, 2].abs().max() <= max_turn + 1e-5
    standing = _sample(max_turn=max_turn)
    xy = standing.displacement[standing.kind != GoalKind.HOLD]
    assert torch.atan2(xy[:, 1], xy[:, 0]).abs().max() > 3.0


@pytest.mark.parametrize("position", ((0.0, 0.0), (8.0, -8.0), (12.0, 0.0)))
def test_goals_never_leave_the_terrain_patch(position) -> None:
    """모서리나 지형 밖에 있어도 목표는 지형 한 칸의 안쪽에만 생긴다."""
    center = torch.tensor([[100.0, -40.0]]).repeat(20_000, 1)
    goals = _sample(
        position=(100.0 + position[0], -40.0 + position[1]),
        direction=0.0,
        max_turn=math.radians(60),
        center=center,
    )
    moved = goals.kind != GoalKind.HOLD
    goal = torch.tensor([100.0 + position[0], -40.0 + position[1]]) + goals.displacement[:, :2]
    offset = (goal - center).abs()[moved]
    assert offset.max() <= GoalSamplingCfg().region_half_size + 1e-4


# --- 오차, 필터, 도착 -----------------------------------------------------------------------


def test_body_error_uses_the_robot_frame() -> None:
    """로봇이 왼쪽(+y)을 보고 있으면 world의 +y 목표는 로봇 앞쪽(+x)이다."""
    pose = torch.tensor([[1.0, 2.0, math.pi / 2]])
    goal = torch.tensor([[1.0, 5.0, math.pi]])
    torch.testing.assert_close(body_error(goal, pose), torch.tensor([[3.0, 0.0, math.pi / 2]]))
    far = limit_distance(torch.tensor([[8.0, 6.0, 1.0]]), 3.0)
    torch.testing.assert_close(far, torch.tensor([[2.4, 1.8, 1.0]]))


def test_desired_velocity_is_zero_on_arrival_and_limited_when_far() -> None:
    """보상이 쓰는 기준 속도. 가까우면 느려지고 도착하면 0이다."""
    error = torch.tensor([[3.0, 0.0, 0.0], [0.1, -0.05, 0.0], [0.1, 0.0, 0.0]])
    arrived = torch.tensor([False, False, True])
    torch.testing.assert_close(
        desired_velocity(error, arrived),
        torch.tensor([[1.5, 0.0, 0.0], [0.4, -0.2, 0.0], [0.0, 0.0, 0.0]]),
    )


def test_noise_is_zero_without_scale_and_bias_can_be_cleared() -> None:
    """0 0 0은 로봇이 있는 자리가 목표이므로 치우침이 없어야 한다."""
    cfg = GoalNoiseCfg(scale_range=(1.0, 1.0), jitter=(0.0, 0.0), sway=(0.0, 0.0), heading_jitter=0)
    noise = GoalNoise(2, "cpu", cfg)
    everyone = torch.arange(2)
    noise.resample(everyone)
    noise.clear_bias(torch.tensor([1]))
    goal, zeros = torch.zeros((2, 3)), torch.zeros(2)
    fresh = torch.ones(2, dtype=torch.bool)
    seen = noise.observe(goal, zeros, zeros, fresh, zeros, fresh)
    assert torch.count_nonzero(seen[0]) == 3 and torch.count_nonzero(seen[1]) == 0


def test_filter_and_arrival_keep_the_deployed_rule() -> None:
    """배포 코드(booster_deploy position_walk)와 같은 시정수와 도착 기준을 쓴다."""
    goal_filter, new = GoalFilter(1, "cpu"), torch.tensor([True])
    dt, old = torch.tensor([DT]), torch.tensor([False])
    goal_filter.update(torch.zeros((1, 3)), dt, new)
    moved = goal_filter.update(torch.tensor([[0.1, 0.0, 0.0]]), dt, old)
    assert moved[0, 0].item() == pytest.approx(0.1 * DT / (0.2 + DT))
    assert (ArrivalCfg().enter_distance, ArrivalCfg().exit_distance) == (0.05, 0.15)
    switch = ArrivalSwitch(1, "cpu", ArrivalCfg())
    assert not switch.update(torch.tensor([[0.06, 0.0, 0.0]]), dt, new)
    assert switch.update(torch.tensor([[0.04, 0.0, 0.0]]), dt, old)
    states = [bool(switch.update(torch.tensor([[0.2, 0.0, 0.0]]), dt, old)) for _ in range(15)]
    assert states[:14] == [True] * 14 and states[14] is False


# --- 명령 -----------------------------------------------------------------------------------


def _command(num_envs=2, *, play=False, frequency=1.5, **overrides):
    """시뮬레이터 없이 로봇 위치를 손으로 옮길 수 있는 목표 명령을 만든다. 키퍼 episode는 없다."""
    world = World(num_envs)
    world.gait.frequency[:] = float(frequency)
    term = world.command(play=play, **overrides)
    return term, world.robot, world.gait


def _advance(term, data, velocity, steps):
    """로봇을 world x 방향으로 ``velocity``로 움직이며 명령을 갱신한다."""
    for _ in range(steps):
        data.root_com_lin_vel_w[:, 0] = velocity
        data.root_link_pos_w[:, 0] += velocity * DT
        term.compute(DT)


def test_goal_error_shrinks_as_the_robot_walks_and_gait_stops_on_arrival() -> None:
    """앞으로 3 m 목표로 걸어가면 오차가 줄고, 도착하면 오차와 걸음 박자가 0이 된다."""
    term, data, _ = _command(1)
    term.set_goal_error(torch.tensor([[3.0, 0.0, 0.0]]))
    torch.testing.assert_close(term.policy_error, torch.tensor([[3.0, 0.0, 0.0]]))
    assert term.gait_frequency.item() == 1.5
    _advance(term, data, 1.5, 50)
    assert term.policy_error[0, 0].item() == pytest.approx(1.5, abs=1e-4)
    _advance(term, data, 1.5, 49)
    assert term.arrived.item() and torch.count_nonzero(term.policy_error) == 0
    assert term.gait_frequency.item() == 0.0 and term.gait_process.item() == 0.0


def test_policy_chooses_the_step_frequency_while_walking() -> None:
    """걷는 동안의 박자는 정책이 고른 값이고, 위상도 그 속도로 나아간다."""
    term, data, gait = _command(1)
    term.set_goal_error(torch.tensor([[3.0, 0.0, 0.0]]))
    gait.frequency[:] = 2.0
    start = term.gait_process.item()
    _advance(term, data, 0.0, 5)
    assert term.gait_frequency.item() == 2.0
    assert term.gait_process.item() == pytest.approx((start + 5 * DT * 2.0) % 1.0)


def test_zero_goal_stops_where_the_robot_ends_up_instead_of_walking_back() -> None:
    """걷는 중 0 0 0: 밀려난 거리를 되돌아가지 않고 멈춘 자리에 서야 한다."""
    term, data, _ = _command(1)
    term.set_goal_error(torch.tensor([[3.0, 0.0, 0.0]]))
    _advance(term, data, 1.5, 40)
    term.set_goal_error(torch.zeros((1, 3)))
    assert term.arrived.item() and term.stopping.item()
    _advance(term, data, 1.0, 45)  # 멈추는 동안 0.9 m 밀린다.
    assert term.arrived.item() and torch.count_nonzero(term.policy_error) == 0
    _advance(term, data, 0.0, 60)
    assert term.arrived.item(), "멈춘 뒤 되돌아가려고 한다"
    torch.testing.assert_close(term.goal_w[:, :2], data.root_link_pos_w[:, :2])
    # 멈춘 뒤에 밀리면 그때는 제자리로 돌아온다.
    data.root_link_pos_w[:, 0] += 0.3
    _advance(term, data, 0.0, 20)
    assert not term.arrived.item()


def test_stop_kind_commands_zero_after_walking_and_then_gives_a_new_goal() -> None:
    """걷는 중 정지 목표는 시간이 되면 0 0 0으로 바뀌고, 3초 뒤 새 목표를 받는다."""
    only_stop = GoalSamplingCfg(settle=0.0, switch=0.0, stop=1.0, hold=0.0)
    term, data, _ = _command(1, sampling=only_stop)
    assert term.kind.item() == GoalKind.STOP and not term.stopping.item()
    walking = math.ceil(term.time_left.item() / DT) + 1
    _advance(term, data, 1.0, walking)
    assert term.stopping.item() and term.arrived.item()
    assert term.time_left.item() == pytest.approx(3.0, abs=2 * DT)
    goals = term.metrics["goals"].item()
    _advance(term, data, 0.0, 152)
    assert not term.stopping.item() and term.metrics["goals"].item() == goals + 1


def test_switch_kind_replaces_the_goal_while_still_walking() -> None:
    """걷는 중 교체 목표는 도착하기 전에 새 목표로 바뀌고 기록된다."""
    only_switch = GoalSamplingCfg(settle=0.0, switch=1.0, stop=0.0, hold=0.0)
    term, data, _ = _command(1, sampling=only_switch)
    first = term.goal_w.clone()
    _advance(term, data, 0.5, math.ceil(term.time_left.item() / DT) + 1)
    assert not torch.equal(term.goal_w, first)
    assert term.metrics["switched_while_walking"].item() == 1.0
    assert not term.arrived.item()


def test_reset_gives_a_goal_around_the_new_position_only_to_reset_robots() -> None:
    """일부만 reset해도 나머지 로봇의 목표, 위상, 정지 상태는 바뀌지 않는다."""
    torch.manual_seed(3)
    term, data, _ = _command(2)
    term.set_goal_error(torch.tensor([[3.0, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    _advance(term, data, 0.5, 10)
    goal, phase, stopping = term.goal_w.clone(), term.gait_process.clone(), term.stopping.clone()
    data.root_link_pos_w[0] = torch.tensor([5.0, 5.0, 0.0])
    ids = torch.tensor([0])
    term.reset(ids)
    term.compute(0.0, ids)
    assert torch.equal(term.goal_w[1], goal[1]) and term.gait_process[1] == phase[1]
    assert term.stopping[1] == stopping[1]
    assert not torch.equal(term.goal_w[0], goal[0])


def test_play_waits_for_input_and_keeps_the_typed_goal(monkeypatch) -> None:
    """Play는 제자리에 서서 기다리고, 입력한 목표를 시간이 지나도 유지한다."""
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "r", encoding="utf-8") as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        term, data, _ = _command(1, play=True, play_terminal_input=True)
        assert term.arrived.item() and torch.count_nonzero(term.goal_w) == 0
        os.write(write_fd, b"2 0 3.14\n")
        term.compute(DT)
        torch.testing.assert_close(term.goal_w, torch.tensor([[2.0, 0.0, 3.14]]))
        _advance(term, data, 0.0, 400)
        torch.testing.assert_close(term.goal_w, torch.tensor([[2.0, 0.0, 3.14]]))
        os.write(write_fd, b"0 0 0\n")
        term.compute(DT)
        assert term.stopping.item() and term.arrived.item()
        with contextlib.suppress(OSError):
            os.close(write_fd)


def test_pinned_schedule_ignores_the_step_counter() -> None:
    """평가와 Play는 학습이 끝난 단계로 고정할 수 있어야 한다."""
    world = World()
    term = world.command(schedule=TrainingScheduleCfg())
    assert term.stage.keeper_share == 0.0
    term.pin_schedule(30_000)
    world.step(term)
    assert term.stage.keeper_share == 0.5


# --- 골키퍼 신호와 명령 ---------------------------------------------------------------------


def _keeper_cfg(**sampling) -> KeeperCfg:
    """잡음 없는 공 좌표와, 로봇 바로 뒤 0.5 m에 정면으로 놓이는 중형 골문. 나머지는 ``sampling``으로 바꾼다.

    로봇이 원점에서 +x를 보면 골라인 중앙이 (-0.5, 0)이고 경기장이 +x 쪽이다.
    """
    fixed = dict(goal_yaw_spread=0.0, home_distance=(0.5, 0.5), large_goal_share=0.0)
    return KeeperCfg(
        sight=BallSightCfg(**QUIET), sampling=KeeperSamplingCfg(**{**fixed, **sampling})
    )


def _clear(world: World, command, speed: float = 3.5) -> None:
    """모든 로봇이 멈춘 공을 자기 걷어낼 방향으로 ``speed``(m/s)로 찬 한 step을 만든다."""
    direction = command.keeper.direction
    world.ball.root_link_lin_vel_w[:, 0] = speed * torch.cos(direction)
    world.ball.root_link_lin_vel_w[:, 1] = speed * torch.sin(direction)
    world.touch()
    world.step(command)
    world.touch(False)


def _successes(command) -> list[list[bool]]:
    """``progress.record``가 불릴 때마다 받은 성공 여부를 모으는 목록을 돌려준다."""
    calls: list[list[bool]] = []
    record = command.keeper.progress.record

    def spy(kind, side, speed, success) -> None:
        """성공 여부를 적고 원래 함수를 부른다."""
        calls.append(success.tolist())
        record(kind, side, speed, success)

    command.keeper.progress.record = spy
    return calls


def test_signal_off_gives_zero_ball_and_new_goal() -> None:
    """막는 도중 신호가 꺼지면 공 입력 46개가 곧바로 0이 되고 목표가 바뀐다(Review Focus 3)."""
    world = World()
    command = world.command(keeper_share=1.0)
    command.set_ball(torch.tensor([[0.8, 0.0]]), torch.zeros(1))
    world.step(command, seconds=0.1)
    assert command.keeper.active.all() and command.keeper.ball_input().abs().sum() > 0
    command.keeper.stop(torch.tensor([0]))
    world.step(command, seconds=0.02)
    assert torch.all(command.keeper.ball_input() == 0)
    # 직접 준 공이었으므로 0 0 0을 받은 것처럼 그 자리에 선다.
    assert command.kind.item() == GoalKind.HOLD and command.stopping.all() and command.arrived.all()
    assert torch.all(command.policy_error == 0)


def test_shot_makes_robot_hold_until_signal() -> None:
    """슛을 쏘면 신호가 켜질 때까지 로봇은 0 0 0을 받은 채 서 있는다."""
    world = World()
    command = world.command(keeper_share=1.0)
    command.set_shot(
        torch.tensor([0.1]), torch.tensor([0.1]), torch.tensor([3.0]), torch.tensor([6.0])
    )
    world.step(command, seconds=0.1)
    assert command.keeper.pending.all() and command.arrived.all()
    assert torch.all(command.policy_error == 0)


def test_a_shot_that_turns_the_signal_on_moves_the_goal_behind_the_ball() -> None:
    """기다리던 슛의 신호가 켜지면 0 0 0이 풀리고, 목표가 공 뒤(공과 골대 사이)로 잡혀 공을 따라간다."""
    world = World()
    command = world.command(keeper=_keeper_cfg())
    command.set_shot(
        torch.tensor([0.1]), torch.tensor([0.1]), torch.tensor([3.0]), torch.tensor([6.0])
    )
    keeper = command.keeper
    assert (keeper.kind == BallKind.GROUND).all() and command.kind.item() == GoalKind.HOLD
    torch.testing.assert_close(world.ball.root_link_pos_w, torch.tensor([[6.0, 0.1, 0.103]]))
    # 6 m를 굴러 3 m/s로 도착하려면 sqrt(3^2 + 2 x 0.3 x 6)로 출발한다.
    assert world.ball.root_link_lin_vel_w[0, 0].item() == pytest.approx(-math.sqrt(12.6), abs=1e-4)
    assert world.step(command, until=lambda: keeper.active.all(), limit_s=3.0)
    assert command.kind.item() == GoalKind.KEEPER
    assert not command.arrived.any() and not command.stopping.any()
    ball = world.ball.root_link_pos_w[0]
    expected = torch.tensor([[ball[0] - 0.35, ball[1], 0.0]])
    torch.testing.assert_close(command.goal_w, expected, atol=1e-4, rtol=0)
    # 정책이 보는 오차는 그 목표 쪽이고, 3 m에서 잘린다.
    assert command.policy_error[0, :2].norm().item() == pytest.approx(3.0, abs=1e-3)
    assert command.policy_error[0, 0] > 2.9 and command.policy_error[0, 2] == 0
    # 켜지기 전의 공 기록도 입력에 들어 있다.
    frames = keeper.ball_input()[0, :30].view(10, 3)
    assert frames[0, 0] > frames[-1, 0] > 0
    world.step(command, seconds=0.2)
    assert command.goal_w[0, 0].item() == pytest.approx(ball[0].item() - 0.35, abs=1e-4)


def test_a_typed_ball_far_from_the_robot_is_a_far_ball() -> None:
    """직접 준 공은 지금 선 자리가 홈이다. 1.5 m 안이면 가까운 공, 밖이면 먼 공이고 둘 다 신호가 바로 켜진다."""
    world = World(2)
    command = world.command(keeper=_keeper_cfg())
    assert not command.guarding.any()
    command.set_ball(torch.tensor([[1.4, 0.0], [1.6, 0.0]]), torch.zeros(2))
    keeper = command.keeper
    assert keeper.kind.tolist() == [BallKind.NEAR, BallKind.FAR] and keeper.active.all()
    assert command.guarding.all() and torch.equal(keeper.home, torch.zeros((2, 2)))
    assert (command.kind == GoalKind.KEEPER).all() and command.metrics["events"].tolist() == [1, 1]


def test_a_second_typed_ball_gives_the_same_inputs_as_a_first_ball() -> None:
    """신호가 이미 1인 로봇에 공을 다시 주면, 그 공만 받은 로봇과 같은 목표 오차를 곧바로 본다.

    직접 준 공은 언제나 새 목표이다. 새 목표로 다루지 않으면 목표 필터가 옛 공의 목표에서 새 공의
    목표로 0.2초쯤 미끄러지고, 그동안 정책은 어디에도 없는 목표를 본다 [v3의 ``set_kick``]. 두 공은
    0.36 m 떨어져 있다. 0.5 m보다 멀면 필터가 스스로 건너뛰어서(``jump_distance``) 차이가 보이지 않는다.
    """
    first, second = torch.tensor([[0.8, 0.3]]), torch.tensor([[0.6, 0.0]])

    def inputs(*balls: torch.Tensor) -> dict[str, torch.Tensor]:
        """공을 차례로 주고(사이에 한 step), 마지막 공을 준 직후와 그다음 갱신 뒤의 명령을 돌려준다."""
        world = World()
        command = world.command(keeper=_keeper_cfg())
        for ball in balls[:-1]:
            command.set_ball(ball, torch.zeros(1))
            world.step(command)
        command.set_ball(balls[-1], torch.zeros(1))
        at_once = command.policy_error.clone()
        world.step(command)
        return {
            "next update, goal error": command.policy_error.clone(),
            "next update, command": command.command.clone(),
            "next update, goal": command.goal_w.clone(),
            "at once, goal error": at_once,
        }

    fresh, again = inputs(second), inputs(first, second)
    # 로봇은 원점에 서 있다. 목표는 새 공의 0.35 m 뒤이다.
    torch.testing.assert_close(fresh["next update, goal"], torch.tensor([[0.25, 0.0, 0.0]]))
    torch.testing.assert_close(fresh["next update, goal error"], torch.tensor([[0.25, 0.0, 0.0]]))
    for name, expected in fresh.items():
        torch.testing.assert_close(
            again[name], expected, atol=1e-6, rtol=0, msg=lambda text, name=name: f"{name}: {text}"
        )


def test_a_typed_ball_on_one_robot_leaves_an_event_ended_from_outside_on_another() -> None:
    """한 로봇에 공을 직접 줘도, 그 전에 밖에서 끝낸 다른 로봇의 이벤트는 다음 갱신에서 끝난 이벤트이다.

    직접 주는 공이 모든 로봇의 "지난 갱신의 상태"를 새로 적으면, ``keeper.stop``으로 끝낸 로봇이 끝난
    이벤트로 보이지 않는다. 그 로봇은 신호 0인 채로 신호 1의 목표(시간 무한)를 계속 들고 있게 된다.
    """
    world = World(2)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg())
    keeper = command.keeper
    world.step(command, seconds=0.1)
    assert keeper.active.all() and torch.all(command.kind == GoalKind.KEEPER)
    assert command.time_left.isinf().all()
    goals = command.metrics["goals"].clone()
    keeper.stop(torch.tensor([1]))  # 로봇 1의 이벤트를 밖에서 끝낸다(평가의 cancel 시험).
    command.set_ball(torch.tensor([[0.8, 0.0]]), torch.zeros(1), env_ids=torch.tensor([0]))
    world.step(command)
    assert keeper.active.tolist() == [True, False]
    assert command.kind[0] == GoalKind.KEEPER, "공을 받은 로봇은 그 공의 목표를 갖는다"
    # 로봇 1은 끝난 이벤트로 다뤄져 이벤트 사이의 걷기 목표를 받았다.
    assert command.kind[1] in (GoalKind.HOLD, GoalKind.SETTLE)
    assert command.time_left[1].isfinite() and command.metrics["goals"][1] == goals[1] + 1
    assert torch.all(command.keeper.ball_input()[1] == 0)


def test_a_keeper_episode_alternates_events_and_short_walks() -> None:
    """걷어내면 신호가 꺼지고 절반은 0 0 0, 절반은 홈 근처의 목표를 받는다. 그 걷기 뒤에 다음 이벤트가 온다."""
    torch.manual_seed(0)
    world = World(200)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg(cancel_share=0.0))
    keeper = command.keeper
    # 키퍼 episode는 이벤트로 시작한다. 1단계의 가까운 공은 놓자마자 신호가 켜진다.
    assert command.guarding.all() and keeper.active.all()
    assert torch.all(command.kind == GoalKind.KEEPER) and not command.arrived.any()
    assert torch.all(command.metrics["events"] == 1)
    world.step(command, seconds=0.2)
    _clear(world, command)
    world.step(command, seconds=8 * DT)
    assert keeper.active.all() and not keeper.clear.kicked.any()
    world.step(command, seconds=17 * DT)
    assert not keeper.active.any(), "걷어낸 뒤에도 신호가 남아 있다"
    assert torch.count_nonzero(keeper.ball_input()) == 0
    assert torch.all(command.metrics["clears"] == 1)
    # 이벤트 사이의 걷기: 0 0 0이거나 홈에서 0.6 m 안의 목표이다.
    stopped = command.kind == GoalKind.HOLD
    assert stopped.float().mean().item() == pytest.approx(0.5, abs=0.1)
    assert torch.all(command.kind[~stopped] == GoalKind.SETTLE)
    from_home = torch.linalg.vector_norm(command.goal_w[:, :2] - keeper.home, dim=-1)
    assert from_home[~stopped].max() <= 0.6 + 1e-5 and from_home[~stopped].max() > 0.5
    assert torch.all(command.time_left <= 0.6 / 1.2 + 2.0)  # 짧은 걷기
    world.step(command, seconds=4.0)
    assert torch.all(command.metrics["events"] >= 2), "걷기 뒤에 다음 이벤트가 오지 않는다"


def test_a_save_judged_as_the_event_ends_is_paid_once_and_the_next_event_starts_later(
    monkeypatch,
) -> None:
    """막음 판정이 난 step 다음의 보상 계산에서 ``ball_saved``가 한 번 나온다.

    빠르게 튕겨 낸 공의 막음은 이벤트가 끝나는 갱신에서 판정된다. 보상은 그다음 step에 명령보다 먼저
    계산되므로, 명령이 그 갱신에서 새 이벤트를 시작하면(``keeper.start``) 판정이 읽히기 전에 지워진다.
    그 갱신에서는 걷기 목표만 주고, 다음 이벤트는 그 걷기가 끝난 뒤에 시작해야 한다.
    """
    world = World()
    shot = same_events(kind=BallKind.GROUND, position=(3.0, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0))
    monkeypatch.setattr(keeper_episode, "sample_events", lambda *_: shot)
    # 닿은 공은 위협이 없어지면 곧바로 꺼진다.
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg(signal_off_s=(0.0, 0.0)))
    keeper = command.keeper
    paid: list[int] = []  # step마다, 환경이 하듯 명령보다 먼저 계산한 ball_saved(한 번이 1)

    def read() -> None:
        """이번 step의 보상을 읽는다."""
        paid.append(round(ball_saved(world.env, "motion").item() * DT))

    reached = world.step(
        command, until=lambda: world.ball.root_link_pos_w[0, 0] < 0.1, limit_s=2.0, before=read
    )
    assert reached and keeper.active.all() and command.kind.item() == GoalKind.KEEPER
    # 로봇에 맞고 옆으로 튕겨 나간다. 닿은 지 10 step째에 막음 판정이 나고 그 step에 이벤트가 끝난다.
    world.ball.root_link_lin_vel_w[:] = torch.tensor([0.0, 4.0, 0.0])
    world.touch()
    world.step(command, before=read)
    world.touch(False)
    world.step(command, seconds=8 * DT, before=read)
    assert keeper.active.all() and sum(paid) == 0
    world.step(command, before=read)
    assert keeper.save.saved.all(), "막음 판정이 이벤트가 끝나는 갱신에서 나와야 하는 검사이다"
    assert not keeper.active.any() and (keeper.kind == BallKind.NONE).all()
    # 그 갱신에서 명령은 걷기 목표만 주었고, 판정은 신호가 꺼졌어도 세었다.
    assert command.kind.item() in (GoalKind.HOLD, GoalKind.SETTLE)
    assert command.metrics["saves"].item() == 1 and command.metrics["events"].item() == 1
    assert sum(paid) == 0, "판정은 다음 step의 보상이 읽는다"
    world.step(command, before=read)
    assert paid[-1] == 1
    world.step(command, seconds=6.0, before=read)
    assert command.metrics["events"].item() >= 2, "걷기 뒤에 다음 이벤트가 온다"
    assert sum(paid) == 1


def test_a_goal_conceded_is_counted_and_charged_once(monkeypatch) -> None:
    """실점은 신호가 꺼지는 갱신에서 판정된다. 지표에 한 번 세고, 다음 step의 보상이 한 번 읽는다."""
    world = World()
    shot = same_events(kind=BallKind.GROUND, position=(2.0, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0))
    monkeypatch.setattr(keeper_episode, "sample_events", lambda *_: shot)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg())
    charged: list[int] = []
    world.step(
        command,
        seconds=1.0,
        before=lambda: charged.append(round(goal_conceded(world.env, "motion").item() * DT)),
    )
    assert sum(charged) == 1 and command.metrics["conceded"].item() == 1
    assert not command.keeper.active.any() and torch.all(command.keeper.ball_input() == 0)
    assert command.kind.item() in (GoalKind.HOLD, GoalKind.SETTLE)


def test_an_update_without_time_keeps_an_unread_verdict_and_counts_it_once(monkeypatch) -> None:
    """시간이 흐르지 않은 갱신은 아직 보상이 읽지 않은 판정을 지우지 않고, 지표에 두 번 세지도 않는다.

    환경의 ``reset(env_ids=...)``는 ``command.reset(ids)`` 뒤에 ``command.compute(0.0, ids)``를 부른다.
    이때 모든 로봇의 dt가 0이다. reset한 로봇의 판정만 지워지고(``keeper.reset``), 나머지 로봇의 판정은
    다음 step의 보상이 읽을 때까지 남아 있어야 한다.
    """

    def shots(pose: torch.Tensor, *_) -> object:
        """이벤트를 시작하는 로봇 수만큼, 골문 구석으로 굴러 들어가는 같은 땅볼 슛을 돌려준다."""
        return same_events(
            len(pose), kind=BallKind.GROUND, position=(2.0, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0)
        )

    world = World(2)
    monkeypatch.setattr(keeper_episode, "sample_events", shots)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg())
    keeper = command.keeper

    def charged() -> list[int]:
        """지금 보상을 계산하면 실점 벌점을 받는 횟수(로봇마다). 환경은 명령보다 먼저 계산한다."""
        return (goal_conceded(world.env, "motion") * DT).round().int().tolist()

    assert world.step(command, until=lambda: keeper.conceded.any(), limit_s=1.0)
    assert keeper.conceded.all() and command.metrics["conceded"].tolist() == [1, 1]
    assert not keeper.active.any(), "실점한 갱신에서 이벤트가 끝났다"

    def walk_goal() -> tuple[torch.Tensor, ...]:
        """로봇 1이 이벤트가 끝나면서 받은 걷기 목표와 그 기록."""
        return tuple(
            value[1].clone()
            for value in (command.goal_w, command.kind, command.time_left, command.metrics["goals"])
        )

    before = walk_goal()
    # 모든 로봇의 dt가 0인 갱신: 판정이 그대로 있고, 지표는 다시 세지 않으며, 끝난 이벤트를 또 다루지 않는다.
    command.compute(0.0)
    assert keeper.conceded.all() and command.metrics["conceded"].tolist() == [1, 1]
    assert charged() == [1, 1]
    # 환경의 reset(env_ids=[0])과 같은 순서. 로봇 0만 새 episode를 시작한다.
    ids = torch.tensor([0])
    command.reset(ids)
    command.compute(0.0, ids)
    assert keeper.conceded.tolist() == [False, True], "reset한 로봇의 판정만 지워진다"
    assert command.metrics["conceded"].tolist() == [0, 1]
    assert charged() == [0, 1], "로봇 1의 실점은 다음 step의 보상이 읽는다"
    assert all(torch.equal(now, then) for now, then in zip(walk_goal(), before, strict=True))
    assert keeper.pending[0] and command.metrics["events"].tolist() == [1, 1]
    # 시간이 흐르는 다음 갱신에서 판정이 지워진다. 한 번만 세었다.
    world.step(command)
    assert not keeper.conceded.any() and command.metrics["conceded"].tolist() == [0, 1]
    assert charged() == [0, 0]


def test_between_events_a_robot_away_from_home_is_sent_back_and_the_next_event_waits() -> None:
    """홈에서 0.6 m보다 멀면 이벤트 사이의 목표는 늘 홈으로 돌아가는 목표이고, 다음 이벤트는 홈 근처에 온 뒤에 시작한다."""
    torch.manual_seed(0)
    world = World(100)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg())
    keeper = command.keeper
    home = keeper.home.clone()
    world.robot.root_link_pos_w[:, 0] += 2.0  # 공을 쫓아 홈에서 2 m 나왔다.
    keeper.stop(torch.arange(100))  # 이벤트가 끝났다.
    world.step(command)
    assert torch.all(command.kind == GoalKind.SETTLE), "홈에서 멀면 0 0 0을 주지 않는다"
    from_home = torch.linalg.vector_norm(command.goal_w[:, :2] - home, dim=-1)
    assert from_home.max() <= 0.6 + 1e-5
    # 로봇이 돌아오지 않으면 걷기 시간이 지나도 이벤트를 시작하지 않고 홈 목표를 다시 준다.
    world.step(command, seconds=8.0)
    assert torch.all(command.metrics["events"] == 1)
    assert not (keeper.pending | keeper.active).any()
    assert torch.all(command.kind == GoalKind.SETTLE)
    world.robot.root_link_pos_w[:, 0] -= 1.5  # 홈에서 0.5 m: 홈 근처에 왔다.
    world.step(command)
    assert torch.all(command.metrics["events"] == 2) and keeper.active.all()
    assert torch.equal(keeper.home, home), "홈은 episode 동안 그대로이다"


def test_only_robots_on_flat_tiles_get_keeper_episodes() -> None:
    """키퍼 episode는 평지 칸의 로봇만 하고, 전체로 보면 ``keeper_share``만큼이다(DESIGN.md 12.2절)."""
    torch.manual_seed(0)
    world = World(2000, tiles=("flat",) * 1600 + ("rough",) * 400)  # 학습 지형과 같은 평지 80%
    command = world.command(keeper_share=0.5)
    flat = command.on_flat_tile
    assert flat.tolist() == [True] * 1600 + [False] * 400
    started = command.metrics["events"] > 0
    assert not started[~flat].any()
    assert torch.equal(started, command.guarding)
    assert started[flat].float().mean().item() == pytest.approx(0.5 / 0.8, abs=0.03)
    assert started.float().mean().item() == pytest.approx(0.5, abs=0.03)
    # 나머지 절반은 끝까지 걷기만 한다.
    world.step(command, seconds=6.0)
    assert torch.count_nonzero(command.metrics["events"][~started]) == 0
    assert not command.keeper.active[~started].any()
    # 직접 주는 공과 슛도 평지 칸의 로봇만 받는다.
    rough = torch.tensor([1700])
    with pytest.raises(ValueError, match="평지"):
        command.set_ball(torch.tensor([[0.8, 0.0]]), torch.zeros(1), env_ids=rough)
    with pytest.raises(ValueError, match="평지"):
        command.set_shot(torch.ones(1), torch.ones(1), torch.ones(1), torch.ones(1), rough)
    with pytest.raises(ValueError, match="평지"):
        command.set_pass(torch.ones(1), torch.ones(1), torch.ones(1), rough)
    with pytest.raises(ValueError, match="평지"):
        command.set_sampled_shot(torch.full((1,), int(BallKind.GROUND)), torch.ones(1), rough)


def test_flat_ground_without_tiles_lets_every_robot_guard() -> None:
    """Play와 평지 평가에는 지형 칸이 없다. 모든 로봇이 평지이고 키퍼 비율은 그대로 ``keeper_share``이다."""
    torch.manual_seed(0)
    world = World(2000)
    command = world.command(keeper_share=0.5)
    assert command.on_flat_tile.all()
    assert command.guarding.float().mean().item() == pytest.approx(0.5, abs=0.03)


def test_a_cancelled_event_turns_into_standing_or_walking_home() -> None:
    """취소되면 바로 신호 0이 되고 공 입력이 0이다. 절반은 0 0 0, 나머지는 홈 근처의 목표이다."""
    torch.manual_seed(0)
    world = World(2000)
    cancelled = _keeper_cfg(cancel_share=1.0, cancel_time_s=(0.1, 0.1))
    command = world.command(keeper_share=1.0, keeper=cancelled)
    keeper = command.keeper
    counted = _successes(command)
    assert keeper.active.all()
    world.step(command, seconds=0.14)
    assert not keeper.active.any() and torch.count_nonzero(keeper.ball_input()) == 0
    assert torch.all(command.metrics["events_cancelled"] == 1) and counted == []
    stopped = command.kind == GoalKind.HOLD
    assert stopped.float().mean().item() == pytest.approx(0.5, abs=0.04)
    assert command.arrived[stopped].all()
    assert torch.count_nonzero(command.policy_error[stopped]) == 0
    assert torch.all(command.kind[~stopped] == GoalKind.SETTLE)
    from_home = torch.linalg.vector_norm(command.goal_w[:, :2] - keeper.home, dim=-1)
    assert from_home[~stopped].max() <= 0.6 + 1e-5


def test_the_event_ends_when_the_ball_leaves_the_terrain_tile() -> None:
    """공이 지형 칸 밖으로 나가면 신호를 끄고 걷기 목표를 준다. 성공률에는 넣지 않는다 [v3].

    그대로 두면 로봇이 공을 쫓아 지형 끝 밖으로 걸어 나간다.
    """
    world = World(4, tiles=("flat",) * 4)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg())
    keeper = command.keeper
    counted = _successes(command)
    assert keeper.active.all()
    world.ball.root_link_pos_w[0, :2] = torch.tensor([9.9, 0.0])  # 아직 칸 안
    world.ball.root_link_pos_w[1, :2] = torch.tensor([10.1, 0.0])
    world.ball.root_link_pos_w[2, :2] = torch.tensor([3.0, -12.0])
    world.step(command)
    assert keeper.active.tolist() == [True, False, False, True]
    assert command.metrics["events_ball_out"].tolist() == [0.0, 1.0, 1.0, 0.0]
    walking = (GoalKind.HOLD, GoalKind.SETTLE)
    assert command.kind[1] in walking and command.kind[2] in walking
    assert torch.count_nonzero(keeper.ball_input()[1:3]) == 0
    # 나간 뒤에 넘어져도 성공률에 들어가지 않는다.
    world.env.termination_manager.terminated[:] = True
    world.reset(command, torch.tensor([1, 2]))
    assert counted == []


def test_a_typed_ball_ends_by_standing_still(monkeypatch) -> None:
    """Play에서 입력한 공은 걷어낸 뒤 0 0 0을 준 것처럼 멈추고 새 이벤트를 받지 않는다."""
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "r", encoding="utf-8") as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        world = World()
        command = world.command(play=True, play_terminal_input=True, keeper=_keeper_cfg())
        keeper = command.keeper
        assert not keeper.active.any() and command.arrived.all()
        os.write(write_fd, b"c 0.5 0 0\n")
        world.step(command)
        assert keeper.active.all() and command.kind.item() == GoalKind.KEEPER
        assert not command.arrived.any()
        torch.testing.assert_close(world.ball.root_link_pos_w, torch.tensor([[0.5, 0.0, 0.103]]))
        world.step(command, seconds=0.1)
        world.strike(command, 3.5)
        world.step(command, seconds=0.6)
        assert not keeper.active.item() and command.stopping.item() and command.arrived.item()
        world.step(command, seconds=5.0)
        assert command.metrics["events"].item() == 1 and command.stopping.item()
        with contextlib.suppress(OSError):
            os.close(write_fd)


def test_the_goal_follows_the_ball_and_the_robot_never_rests() -> None:
    """공이 구르면 목표도 함께 움직이고, 신호 1에서는 목표에 닿아도 도착으로 보지 않는다."""
    world = World()
    command = world.command(keeper=_keeper_cfg())
    command.set_ball(torch.tensor([[1.0, 0.0]]), torch.zeros(1), torch.tensor([[0.0, 0.4]]))
    torch.testing.assert_close(command.goal_w, torch.tensor([[0.65, 0.0, 0.0]]))
    world.step(command, seconds=1.0)
    moved = world.ball.root_link_pos_w[0, 1].item()
    assert 0.2 < moved < 0.3  # 0.4 m/s로 구르다가 구르는 저항으로 느려진다.
    expected = torch.tensor([[0.65, moved, 0.0]])
    torch.testing.assert_close(command.goal_w, expected, atol=0.01, rtol=0)
    world.ball.root_link_lin_vel_w[:] = 0.0
    world.robot.root_link_pos_w[0, :2] = command.goal_w[0, :2]
    world.step(command, seconds=0.6)
    assert command.policy_error[0, :2].norm() < 0.06
    assert not command.arrived.item() and command.gait_frequency.item() == 1.5


def test_the_policy_sees_the_ball_only_while_the_signal_is_on() -> None:
    """신호 1이면 로봇 기준 좌표가 보이고, 걷기 목표를 받아 신호가 0이 되면 바로 0이다."""
    world = World()
    world.turn_robot(math.pi / 2)
    command = world.command(keeper=_keeper_cfg())
    assert torch.count_nonzero(command.keeper.ball_input()) == 0
    command.set_ball(torch.tensor([[1.0, 0.5]]), torch.tensor([0.3]))
    seen = command.keeper.ball_input()
    assert seen.shape == (1, 46)
    assert seen[0, 27:30].tolist() == pytest.approx([1.0, 0.5, 0.103])  # 지금 프레임
    torch.testing.assert_close(world.ball.root_link_pos_w[:, :2], torch.tensor([[-0.5, 1.0]]))
    assert command.goal_w[0, 2].item() == pytest.approx(math.pi / 2 + 0.3)
    command.set_goal_error(torch.tensor([[2.0, 0.0, 0.0]]))
    assert not command.keeper.active.item()
    assert torch.count_nonzero(command.keeper.ball_input()) == 0
    world.step(command, seconds=1.0)
    assert command.kind.item() == GoalKind.SETTLE, "직접 준 걷기 목표는 그대로 남는다"


def test_the_goal_carries_the_same_error_as_the_ball_the_policy_sees() -> None:
    """BT도 보이는 공으로 목표를 계산한다. 목표로 진짜 공의 위치를 알아낼 수 있으면 안 된다."""
    torch.manual_seed(0)
    noisy = BallSightCfg(**{**QUIET, "scale_range": (1.5, 1.5)})
    world = World(500)
    command = world.command(sight=noisy)
    command.set_ball(torch.tensor([[1.2, 0.0]]).repeat(500, 1), torch.zeros(500))
    seen = command.keeper.sight.seen
    assert seen[:, 0].std() > 0.02 and seen[:, 1].std() > 0.01
    hint = torch.stack((seen[:, 0] - 0.35, seen[:, 1]), dim=-1)
    torch.testing.assert_close(command.policy_error[:, :2], hint, atol=1e-4, rtol=0)
    truth = torch.tensor([[0.85, 0.0, 0.0]]).repeat(500, 1)
    torch.testing.assert_close(command.true_error(), truth, atol=1e-5, rtol=0)


def test_a_fall_with_the_signal_on_counts_as_a_failure() -> None:
    """신호가 켜진 채 넘어지면 실패로 센다. 30초가 다 되어 끝난 episode의 이벤트는 세지 않는다."""
    world = World(4)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg())
    counted = _successes(command)
    world.step(command, seconds=0.2)
    assert command.keeper.active.all() and counted == []
    world.env.termination_manager.terminated[:2] = True
    world.reset(command, torch.arange(4))
    assert counted == [[False, False]]


def test_resetting_one_robot_leaves_the_event_of_the_other() -> None:
    """한 로봇만 reset해도 다른 로봇의 공, 공 입력, 신호, 목표는 그대로이다(Review Focus 2)."""
    world = World(2)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg())
    keeper = command.keeper
    world.step(command, seconds=0.1)

    def other() -> tuple[torch.Tensor, ...]:
        """reset하지 않는 로봇 1의 상태."""
        return (
            keeper.ball_input()[1].clone(),
            world.ball.root_link_pos_w[1].clone(),
            command.goal_w[1].clone(),
            command.policy_error[1].clone(),
            command.gait_process[1].clone(),
            keeper.home[1].clone(),
        )

    before, old_ball = other(), world.ball.root_link_pos_w[0].clone()
    world.robot.root_link_pos_w[0, :2] = torch.tensor([5.0, 5.0])
    ids = torch.tensor([0])
    command.reset(ids)  # 환경의 reset(env_ids=...)와 같은 순서이다.
    assert not keeper.active[0] and keeper.ball.parked[0], "지난 episode의 공은 치운다"
    command.compute(0.0, ids)
    assert all(torch.equal(now, then) for now, then in zip(other(), before, strict=True))
    # 로봇 0은 새 자리에서 새 키퍼 episode를 시작했다.
    assert keeper.active.tolist() == [True, True]
    assert keeper.home[0].tolist() == [5.0, 5.0] and command.metrics["events"].tolist() == [1, 1]
    assert not torch.equal(world.ball.root_link_pos_w[0], old_ball)
    near = torch.linalg.vector_norm(world.ball.root_link_pos_w[0, :2] - keeper.home[0])
    assert 0.4 - 1e-4 <= near <= 0.8 + 1e-4


def test_a_waiting_robot_does_not_start_its_event_while_another_robot_is_reset() -> None:
    """시간이 흐르지 않은 로봇은 다른 로봇만 reset하는 갱신에서 이벤트를 시작하지 않는다."""
    world = World(2)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg())
    keeper = command.keeper
    world.robot.root_link_pos_w[1, 0] += 2.0  # 로봇 1은 홈에서 2 m 나와 있다.
    keeper.stop(torch.tensor([1]))
    world.step(command, seconds=5.0)  # 걷기 시간이 지났지만 홈에서 멀어 이벤트를 기다린다.
    assert not keeper.active[1] and command.metrics["events"][1] == 1
    world.robot.root_link_pos_w[1, 0] -= 2.0  # 홈에 왔지만 이 로봇의 시간은 아직 흐르지 않았다.
    ids = torch.tensor([0])
    command.reset(ids)
    command.compute(0.0, ids)
    assert keeper.active[0], "reset한 로봇은 새 이벤트를 받는다"
    assert not (keeper.pending | keeper.active)[1] and command.metrics["events"][1] == 1
    world.step(command)
    assert keeper.active[1] and command.metrics["events"][1] == 2


def test_a_ball_that_stops_near_home_again_gets_the_signal_goal_back() -> None:
    """약하게 걷어낸 공이 홈 근처에 멈춰 신호가 다시 켜지면, 서 있던 로봇의 목표도 다시 공 뒤로 잡힌다."""
    world = World()
    command = world.command(keeper=_keeper_cfg(signal_off_s=(0.1, 0.1)))
    keeper = command.keeper
    # 공을 +y로 1.1 m/s로 걷어낸다. 2 m를 굴러 홈에서 0.85 m인 곳에 멈춘다.
    command.set_ball(torch.tensor([[0.3, -1.2]]), torch.tensor([math.pi / 2]))
    world.step(command, seconds=0.1)
    world.strike(command, 1.1, angle=math.pi / 2)
    assert world.step(command, until=lambda: not keeper.active.any(), limit_s=1.0)
    assert command.kind.item() == GoalKind.HOLD and command.arrived.all()
    assert world.step(command, until=lambda: keeper.rearmed.any(), limit_s=4.0)
    assert keeper.active.all() and command.kind.item() == GoalKind.KEEPER
    assert not command.arrived.any() and not command.stopping.any()
    ball = world.ball.root_link_pos_w[0]
    expected = torch.tensor([[ball[0], ball[1] - 0.35, math.pi / 2]])
    torch.testing.assert_close(command.goal_w, expected, atol=1e-4, rtol=0)
    assert command.metrics["events"].item() == 2


def test_from_level_five_the_next_ball_comes_one_to_three_seconds_after_the_last() -> None:
    """5단계부터는 앞 공을 처리하고 1~3초 뒤에 다음 공이 온다(연속 슛, DESIGN.md 11.4절)."""
    torch.manual_seed(0)
    world = World(300)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg(passing_share=0.0))
    keeper = command.keeper
    keeper.progress.pin(4)
    keeper.stop(torch.arange(300))
    world.step(command)  # 이벤트가 끝났다.
    started = torch.full((300,), math.inf)
    for step in range(1, round(3.2 / DT) + 1):
        world.step(command)
        new = (command.metrics["events"] == 2) & started.isinf()
        started[new] = step * DT
    assert started.min() >= 1.0 - 1e-6 and started.max() <= 3.0 + 2 * DT
    assert started.std() > 0.4


def test_from_level_five_some_balls_just_pass_by_with_the_signal_off() -> None:
    """5단계부터 이벤트 사이에 신호 0인 채로 지나가는 공이 놓인다. 이벤트가 아니고 공 입력도 0이다."""
    torch.manual_seed(0)
    world = World(300)
    command = world.command(keeper_share=1.0, keeper=_keeper_cfg(passing_share=1.0))
    keeper = command.keeper
    keeper.progress.pin(4)
    keeper.stop(torch.arange(300))
    world.step(command)
    # 공이 구른 적이 있는가. 지난 이벤트의 공은 멈춰 있으므로, 구르면 새로 놓인 공이다.
    rolled = torch.zeros(300, dtype=torch.bool)
    for _ in range(round(3.1 / DT)):
        world.step(command)
        rolled |= torch.linalg.vector_norm(keeper.ball.velocity[:, :2], dim=-1) > 0.4
        assert not (keeper.pending | keeper.active).any()
        assert torch.count_nonzero(keeper.ball_input()) == 0
    assert rolled.all(), "1~3초 뒤에 지나가는 공이 놓인다"
    assert not keeper.ball.parked.any() and (keeper.kind == BallKind.NONE).all()
    assert torch.all(command.metrics["events"] == 1)
    # 로봇은 이벤트 사이의 걷기를 계속한다.
    assert torch.all((command.kind == GoalKind.HOLD) | (command.kind == GoalKind.SETTLE))
    # 5단계 전에는 지나가는 공이 없다. 걷기가 끝나면 이벤트가 온다.
    keeper.progress.pin(3)
    world.step(command, seconds=4.0)
    assert torch.all(command.metrics["events"] >= 2)


@pytest.mark.parametrize(
    ("level_index", "walking"), ((4, True), (3, False)), ids=("level_5", "level_4")
)
def test_from_level_five_some_shots_come_while_the_robot_keeps_a_walking_goal(
    monkeypatch, level_index: int, walking: bool
) -> None:
    """5단계부터 ``walking_share``의 슛은 0 0 0을 주지 않고 걷는 목표를 둔다. 그 전에는 늘 서서 받는다."""
    world = World(50)

    def shots(pose: torch.Tensor, *_) -> object:
        """이벤트를 시작하는 로봇 수만큼 같은 땅볼 슛을 돌려준다. 신호는 1초쯤 뒤에 켜진다."""
        return same_events(
            len(pose), kind=BallKind.GROUND, position=(6.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0)
        )

    command = world.command(
        keeper_share=1.0, keeper=_keeper_cfg(walking_share=1.0, passing_share=0.0)
    )
    keeper = command.keeper
    keeper.progress.pin(level_index)
    monkeypatch.setattr(keeper_episode, "sample_events", shots)
    keeper.stop(torch.arange(50))
    world.step(command)
    # 이벤트 사이의 걷기가 끝나는 때는 로봇마다 다르다. 슛을 받은 그 갱신의 목표를 로봇마다 적는다.
    kind = torch.full((50,), -1)
    stopping = torch.zeros(50, dtype=torch.bool)
    from_home = torch.zeros(50)
    for _ in range(round(4.0 / DT)):
        world.step(command)
        new = keeper.pending & (kind < 0)
        kind[new], stopping[new] = command.kind[new], command.stopping[new]
        goal = command.goal_w[new, :2] - keeper.home[new]
        from_home[new] = torch.linalg.vector_norm(goal, dim=-1)
    assert (kind >= 0).all(), "모든 로봇이 슛을 받았다"
    if walking:
        assert torch.all(kind == GoalKind.SETTLE) and not stopping.any()
        assert from_home.max() <= 0.6 + 1e-5
    else:
        assert torch.all(kind == GoalKind.HOLD) and stopping.all()


@pytest.mark.parametrize(
    ("line", "expected"),
    (
        (b"1 2 0.5", (1.0, 2.0, 0.5)),
        (b"c 1 0.2 1.57", TypedBall((1.0, 0.2), 1.57, (0.0, 0.0))),
        (b"C 2 0 0 -0.5 0", TypedBall((2.0, 0.0), 0.0, (-0.5, 0.0))),
        (b"c 1 2", None),
        (b"c 1 2 3 4", None),
        (b"1 2", None),
        (b"c a b c", None),
        (b"1 2 nan", None),
        (b"", None),
    ),
)
def test_play_reads_goals_and_balls(line, expected) -> None:
    """숫자 세 개는 목표, c로 시작하면 공이다. 잘못된 줄은 무시한다."""
    assert TerminalGoalInput._parse(line) == expected


def test_terminal_lines() -> None:
    """Play의 세 가지 입력: 걷기 목표, c로 시작하는 공, s로 시작하는 슛. 지금은 없는 k는 무시한다."""
    parse = TerminalGoalInput._parse
    assert parse(b"1 0 0") == (1.0, 0.0, 0.0)
    assert parse(b"c 0.8 0.2 0") == TypedBall((0.8, 0.2), 0.0)
    assert parse(b"C 2 0 0 -0.5 0") == TypedBall((2.0, 0.0), 0.0, (-0.5, 0.0))
    assert parse(b"s 0.2 0.6 5") == TypedShot(0.2, 0.6, 5.0, 4.0)
    assert parse(b"s 0.2 0.6 5 6") == TypedShot(0.2, 0.6, 5.0, 6.0)
    assert parse(b"s 1 2") is None and parse(b"k 1 0 0") is None


@pytest.mark.parametrize(
    "line", (b"s 0.2 0.6 0", b"s 0.2 0.6 -3", b"s 0.2 0.6 5 0", b"s 0.2 0.6 5 -4", b"S 1 2 3 4 5")
)
def test_a_typed_shot_needs_a_speed_and_a_distance_above_zero(line) -> None:
    """도착 속도나 거리가 0 이하인 슛은 만들 수 없으므로 무시한다. 값이 다섯 개인 줄도 슛이 아니다."""
    assert TerminalGoalInput._parse(line) is None


def test_play_takes_a_typed_shot_and_the_robot_waits_for_the_signal(monkeypatch) -> None:
    """Play에서 입력한 슛은 로봇 앞에서 굴러오거나 날아오고, 신호가 켜질 때까지 로봇은 서 있는다."""
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "r", encoding="utf-8") as stream:
        monkeypatch.setattr(sys, "stdin", stream)
        world = World()
        command = world.command(play=True, play_terminal_input=True, keeper=_keeper_cfg())
        keeper = command.keeper
        # 땅볼: 좌우 0.2 m, 도착 속도 2 m/s. 거리를 적지 않으면 4 m 앞에서 출발한다.
        os.write(write_fd, b"s 0.2 0 2\n")
        world.step(command)
        assert keeper.pending.all() and (keeper.kind == BallKind.GROUND).all()
        assert command.kind.item() == GoalKind.HOLD and command.arrived.all()
        torch.testing.assert_close(world.ball.root_link_pos_w, torch.tensor([[4.0, 0.2, 0.103]]))
        # 4 m를 굴러 2 m/s로 도착하려면 sqrt(2^2 + 2 x 0.3 x 4)로 출발한다.
        launch = world.ball.root_link_lin_vel_w[0]
        assert launch[0].item() == pytest.approx(-math.sqrt(6.4), abs=1e-4)
        assert launch[1:].tolist() == [0.0, 0.0]
        assert world.step(command, until=lambda: keeper.active.all(), limit_s=3.0)
        assert command.kind.item() == GoalKind.KEEPER and not command.arrived.any()
        assert 0.0 < world.ball.root_link_pos_w[0, 0].item() < 4.0, "공이 로봇 쪽으로 굴러왔다"
        # 중간 슛: 오른쪽 0.3 m, 높이 0.6 m, 5 m/s. 4 m를 0.8초에 날아온다.
        os.write(write_fd, b"s -0.3 0.6 5\n")
        world.step(command)
        assert (keeper.kind == BallKind.MID).all()
        torch.testing.assert_close(world.ball.root_link_pos_w, torch.tensor([[4.0, -0.3, 0.25]]))
        climb = (0.6 - 0.25) / 0.8 + 0.5 * 9.81 * 0.8
        torch.testing.assert_close(
            world.ball.root_link_lin_vel_w, torch.tensor([[-5.0, 0.0, climb]]), atol=1e-4, rtol=0
        )
        with contextlib.suppress(OSError):
            os.close(write_fd)


def test_passing_ball_keeps_the_signal_off() -> None:
    """set_pass로 준 공은 로봇 옆을 지나가고 신호는 켜지지 않는다. 로봇은 0 0 0을 받은 채 서 있다."""
    world = World(2)
    command = world.command(keeper=_keeper_cfg())
    keeper = command.keeper
    # 신호가 1이던 로봇에 줘도 된다. 진행 중이던 이벤트는 끝난다.
    command.set_ball(torch.tensor([[0.8, 0.0]]), torch.zeros(1), env_ids=torch.tensor([1]))
    assert keeper.active.tolist() == [False, True]
    events = command.metrics["events"].clone()
    command.set_pass(torch.tensor([0.5, -0.5]), torch.tensor([2.0, 2.0]), torch.tensor([4.0, 4.0]))
    assert not (keeper.pending | keeper.active).any()
    assert command.guarding.all(), "골문과 홈은 set_shot처럼 로봇 뒤에 새로 둔다"
    # set_shot의 땅볼과 같은 자리와 속도이다: 4 m 앞, 좌우 0.5 m, sqrt(2^2 + 2 x 0.3 x 4)로 출발한다.
    torch.testing.assert_close(
        world.ball.root_link_pos_w, torch.tensor([[4.0, 0.5, 0.103], [4.0, -0.5, 0.103]])
    )
    torch.testing.assert_close(
        world.ball.root_link_lin_vel_w[:, 0], torch.full((2,), -math.sqrt(6.4)), atol=1e-4, rtol=0
    )
    assert torch.all(command.kind == GoalKind.HOLD) and command.stopping.all()
    passed = torch.zeros(2, dtype=torch.bool)
    for _ in range(round(4.0 / DT)):
        world.step(command)
        assert not (keeper.pending | keeper.active).any(), "지나가는 공은 이벤트가 아니다"
        assert torch.count_nonzero(keeper.ball_input()) == 0
        passed |= world.ball.root_link_pos_w[:, 0] < 0.0
    assert passed.all(), "공이 로봇 옆을 지나갔다"
    torch.testing.assert_close(world.ball.root_link_pos_w[:, 1], torch.tensor([0.5, -0.5]))
    # 로봇은 끝까지 0 0 0을 받은 채 서 있고, 뽑아 주는 이벤트나 걷기 목표가 오지 않는다.
    assert torch.all(command.kind == GoalKind.HOLD) and command.arrived.all()
    assert torch.all(command.policy_error == 0)
    assert torch.equal(command.metrics["events"], events), "이벤트로 세지 않는다"


def _spy_on_the_sampler(monkeypatch) -> list:
    """``keeper_typed``가 부르는 ``sample_shots``의 인자와 돌려준 슛을 모으는 목록을 돌려준다."""
    drawn: list = []

    def spy(*arguments):
        """받은 인자 그대로 진짜 함수를 부르고, 인자와 결과를 적는다."""
        shots = sample_shots(*arguments)
        drawn.append((arguments, shots))
        return shots

    monkeypatch.setattr(keeper_typed, "sample_shots", spy)
    return drawn


@pytest.mark.parametrize(
    ("kind", "speed", "level"),
    (
        (BallKind.GROUND, (0.5, 2.5), 3),
        (BallKind.GROUND, (2.5, 4.5), 5),
        (BallKind.GROUND, (6.5, 8.0), 5),
        (BallKind.MID, (3.0, 4.5), 4),
        (BallKind.MID, (4.5, 6.5), 5),
        (BallKind.HIGH, (4.5, 6.5), 6),
    ),
    ids=lambda value: value.name.lower() if isinstance(value, BallKind) else str(value),
)
def test_a_sampled_shot_is_drawn_like_a_training_shot(monkeypatch, kind, speed, level) -> None:
    """``set_sampled_shot``은 학습과 같은 함수로 슛을 뽑는다(Review Focus 5).

    그래서 모든 슛이 그 로봇의 골문으로 향하고, 좌우가 신호가 켜진 뒤 남는 시간으로 계산한 막을 수 있는
    범위(DESIGN.md 7.4절)에 그 단계의 배율을 곱한 것 안이다. 남는 시간은 뽑는 함수가 돌려준 값
    (``time_left``)을, 좌우는 놓인 공의 예측 통과점(``predict_crossing``)을 쓴다.
    """
    torch.manual_seed(0)
    count = 2000
    world = World(count)
    # 로봇은 저마다 다른 자리에서 다른 쪽을 본다.
    world.robot.root_link_pos_w[:, :2] = torch.empty(count, 2).uniform_(-1.0, 1.0)
    world.robot.root_link_quat_w[:] = quat_from_yaw(torch.empty(count).uniform_(-math.pi, math.pi))
    command = world.command()  # 학습과 같이 골문의 방향, 거리, 크기를 무작위로 놓는다.
    keeper, sampling = command.keeper, command.cfg.keeper.sampling
    keeper.progress.pin(level - 1)
    scale = KEEPER_LEVELS[level - 1].reach_scale
    drawn = _spy_on_the_sampler(monkeypatch)
    started: list = []
    start = keeper.start

    def spy_start(env_ids, events, pose) -> None:
        """시작하는 이벤트를 적고 원래 함수를 부른다."""
        started.append(events)
        start(env_ids, events, pose)

    keeper.start = spy_start
    kinds = torch.full((count,), int(kind))
    arrival = torch.empty(count).uniform_(*speed)
    robot_xy = world.pose()[:, :2]

    lateral = command.set_sampled_shot(kinds, arrival)

    # 학습이 부르는 것과 같은 인자로 한 번 불렀다.
    ((arguments, shots),) = drawn
    robots, goal, drawn_kind, drawn_speed, t_on, reach_scale, anywhere, radius, cfg = arguments
    assert torch.equal(robots, robot_xy), "슛을 쏘는 순간 로봇이 서 있는 자리"
    for given, placed in zip(goal, keeper.goal, strict=True):
        assert torch.equal(given, placed), "방금 놓은 골문"
    assert {round(width, 3) for width in keeper.goal.width.tolist()} == {2.4, 3.0}
    assert torch.equal(drawn_kind, kinds) and torch.equal(drawn_speed, arrival)
    assert torch.all(t_on == sum(sampling.t_on_s) / 2.0), "직접 준 슛의 t_on(가운데 값)"
    assert reach_scale == scale, "고정한 단계의 좌우 범위 배율"
    assert anywhere.dtype == torch.bool and not anywhere.any()
    assert torch.equal(radius, keeper.ball.radius) and cfg is sampling.shot

    # 뽑은 슛 그대로 놓았다(한 번 튀는 슛으로 바꾸지 않는다). 돌려준 좌우는 뽑힌 좌우이다.
    torch.testing.assert_close(keeper.ball.position, shots.position)
    torch.testing.assert_close(keeper.ball.velocity, shots.velocity)
    assert torch.equal(lateral, shots.lateral)

    # 모두 그 로봇의 골문으로 향하고, 좌우가 막을 수 있는 범위 안이다.
    assert on_target(keeper.ball.position, keeper.ball.velocity, keeper.goal).all()
    crossing = predict_crossing(keeper.ball.position, keeper.ball.velocity, robot_xy, radius)
    assert crossing.valid.all()
    torch.testing.assert_close(crossing.lateral, lateral, atol=1e-3, rtol=0)
    limit = scale * reach(kinds, shots.time_left, sampling.shot)
    assert torch.all(crossing.lateral.abs() <= limit + 1e-3)
    # 남는 시간은 t_on을 넘지 않는다.
    assert shots.time_left.max() <= sum(sampling.t_on_s) / 2.0 + 1e-6
    if kind == BallKind.HIGH:
        assert crossing.lateral.abs().max() <= sampling.shot.high_lateral + 1e-3
        low, high = sampling.shot.high_height
        assert crossing.height.min() >= low - 1e-3 and crossing.height.max() <= high + 1e-3
    if kind == BallKind.MID:
        low, high = sampling.shot.mid_height
        assert crossing.height.min() >= low - 1e-3 and crossing.height.max() <= high + 1e-3
    assert (lateral > 0).float().mean().item() == pytest.approx(0.5, abs=0.05), "좌우 반반"
    assert crossing.lateral.abs().max() > 0.5 * limit.max(), "범위를 고르게 쓴다"
    # 학습이 만드는 속도의 슛은 로봇에서 멀리 출발한다. 학습의 밀어내기(min_ball_gap)가 필요 없다.
    gap = torch.linalg.vector_norm(keeper.ball.position[:, :2] - robot_xy, dim=-1)
    assert gap.min() >= 1.2 - 1e-4 > sampling.min_ball_gap

    # 이벤트는 set_shot처럼 시작한다: 걷어낼 방향은 골대 바깥, 목표는 공 뒤 가운데 거리, 취소 없음.
    (events,) = started
    assert torch.equal(events.kind, kinds) and torch.equal(events.speed, arrival)
    assert torch.equal(events.direction, keeper.goal.outward_yaw)
    behind = sum(sampling.goal_behind) / 2.0
    torch.testing.assert_close(events.goal_offset, torch.tensor([[behind, 0.0]]).repeat(count, 1))
    assert torch.equal(events.t_on, t_on) and events.cancel_after_s.isinf().all()
    assert torch.equal(events.side > 0, lateral >= 0)
    # 신호가 켜질 때까지 로봇은 0 0 0을 받은 채 서 있고, 뽑아 주는 이벤트는 더 오지 않는다.
    assert keeper.pending.all() and not keeper.active.any()
    assert torch.all(keeper.kind == int(kind))
    assert torch.all(command.kind == GoalKind.HOLD) and torch.all(command.policy_error == 0)
    assert command.guarding.all()


@pytest.mark.parametrize("ball_speed", (0.0, 0.4), ids=("still", "rolling"))
def test_a_sampled_ball_is_placed_like_a_training_near_ball(ball_speed) -> None:
    """``set_sampled_ball``은 학습의 가까운 공을 준다: 홈 1.5 m 안, 골라인 앞, 골대 바깥 60도 안.

    먼 공(정책이 기다리도록 배우는 공)이나 골라인 뒤의 죽은 공, 골대 쪽으로 걷어내라는 지시는 없다.
    """
    torch.manual_seed(0)
    count = 2000
    world = World(count)
    world.robot.root_link_pos_w[:, :2] = torch.empty(count, 2).uniform_(-1.0, 1.0)
    world.robot.root_link_quat_w[:] = quat_from_yaw(torch.empty(count).uniform_(-math.pi, math.pi))
    command = world.command()  # 학습과 같이 골문의 방향, 거리, 크기를 무작위로 놓는다.
    keeper, sampling = command.keeper, command.cfg.keeper.sampling
    keeper.progress.pin(5)
    low, high = KEEPER_LEVELS[5].near_distance

    command.set_sampled_ball(ball_speed)

    assert torch.all(keeper.kind == int(BallKind.NEAR)) and keeper.active.all()
    goal, ball = keeper.goal, keeper.ball.position
    offset = ball[:, :2] - world.pose()[:, :2]
    distance = torch.linalg.vector_norm(offset, dim=-1)
    assert low - 1e-4 <= distance.min() < 0.5 and 1.4 < distance.max() <= high + 1e-4
    outward = torch.stack((goal.outward_yaw.cos(), goal.outward_yaw.sin()), dim=-1)
    ahead = ((ball[:, :2] - goal.center) * outward).sum(dim=-1)
    assert torch.all(ahead >= keeper.ball.radius - 1e-4), "공 전체가 골라인 앞에 있다"
    assert (offset * outward).sum(dim=-1).min() < 0.0, "로봇 옆과 뒤의 공도 있다"
    turn = wrap_to_pi(keeper.direction - goal.outward_yaw).abs()
    assert 0.9 * sampling.clear_spread < turn.max() <= sampling.clear_spread + 1e-5
    speed = torch.linalg.vector_norm(keeper.ball.velocity[:, :2], dim=-1)
    torch.testing.assert_close(speed, torch.full((count,), ball_speed))
    assert torch.all(command.kind == GoalKind.KEEPER), "공 뒤의 목표를 바로 받는다"

    # 일부 로봇에만 줄 수 있고(cancel 시험), 나머지 로봇의 공은 그대로이다.
    before, some = ball.clone(), torch.tensor([1, 3])
    command.set_sampled_ball(ball_speed, some)
    rest = torch.ones(count, dtype=torch.bool)
    rest[some] = False
    assert torch.equal(keeper.ball.position[rest], before[rest])
    assert not torch.equal(keeper.ball.position[some], before[some])


def test_a_sampled_shot_turns_the_signal_on_and_then_ends_by_standing_still() -> None:
    """뽑아서 준 슛도 직접 준 슛이다: 켜는 규칙으로 신호가 켜지고, 이벤트가 끝나면 그 자리에 멈춘다."""
    torch.manual_seed(0)
    world = World(4)
    command = world.command(keeper=_keeper_cfg())
    keeper = command.keeper
    keeper.progress.pin(4)
    kinds = torch.full((4,), int(BallKind.GROUND))
    command.set_sampled_shot(kinds, torch.full((4,), 4.5))
    assert keeper.pending.all()
    assert world.step(command, until=lambda: keeper.active.all(), limit_s=3.0)
    assert torch.all(command.kind == GoalKind.KEEPER)
    # 아무도 막지 않으면 공이 골문에 들어가 이벤트가 끝나고, 로봇은 0 0 0을 받은 것처럼 선다.

    def over() -> bool:
        """모든 로봇의 이벤트가 끝났는가."""
        return not (keeper.pending | keeper.active).any()

    assert world.step(command, until=over, limit_s=4.0)
    assert torch.all(command.metrics["conceded"] == 1)
    world.step(command, seconds=1.0)
    assert torch.all(command.kind == GoalKind.HOLD) and command.stopping.all()
    assert torch.all(command.metrics["events"] == 1), "뽑아 주는 이벤트는 더 오지 않는다"


def test_typed_shots_do_not_go_through_the_sampler(monkeypatch) -> None:
    """``set_sampled_shot``이 생겨도 ``set_shot``과 Play의 ``s`` 입력은 그대로이다: 받은 값으로만 공을 놓는다."""
    world = World(2)
    command = world.command(play=True, keeper=_keeper_cfg())
    keeper = command.keeper
    drawn = _spy_on_the_sampler(monkeypatch)
    # set_shot: 6 m 앞, 왼쪽 0.1 m에서 sqrt(3^2 + 2 x 0.3 x 6)로 굴러온다.
    one = torch.tensor([0])
    command.set_shot(
        torch.tensor([0.1]), torch.tensor([0.1]), torch.tensor([3.0]), torch.tensor([6.0]), one
    )
    torch.testing.assert_close(world.ball.root_link_pos_w[0], torch.tensor([6.0, 0.1, 0.103]))
    rolling = torch.tensor([-math.sqrt(12.6), 0.0, 0.0])
    torch.testing.assert_close(world.ball.root_link_lin_vel_w[0], rolling)
    assert not drawn, "직접 준 슛은 뽑지 않는다"

    # 다른 로봇에 뽑은 슛을 줘도 먼저 준 슛은 그대로이다.
    other = torch.tensor([1])
    command.set_sampled_shot(torch.full((1,), int(BallKind.MID)), torch.tensor([5.0]), other)
    assert len(drawn) == 1 and keeper.kind.tolist() == [BallKind.GROUND, BallKind.MID]
    torch.testing.assert_close(world.ball.root_link_pos_w[0], torch.tensor([6.0, 0.1, 0.103]))
    torch.testing.assert_close(world.ball.root_link_lin_vel_w[0], rolling)
    assert keeper.pending.all()

    # Play의 입력 s: 4 m 앞, 오른쪽 0.3 m, 높이 0.6 m를 5 m/s로 지나는 중간 슛. 모든 로봇이 받는다.
    command._apply_typed(TerminalGoalInput._parse(b"s -0.3 0.6 5"))
    assert len(drawn) == 1, "입력한 슛은 뽑지 않는다"
    assert (keeper.kind == BallKind.MID).all()
    spot = torch.tensor([[4.0, -0.3, 0.25]]).repeat(2, 1)
    torch.testing.assert_close(world.ball.root_link_pos_w, spot)
    climb = (0.6 - 0.25) / 0.8 + 0.5 * 9.81 * 0.8
    flying = torch.tensor([[-5.0, 0.0, climb]]).repeat(2, 1)
    torch.testing.assert_close(world.ball.root_link_lin_vel_w, flying, atol=1e-4, rtol=0)


@pytest.mark.parametrize(
    ("yaw", "left_post", "right_post"),
    (
        # 로봇이 +x를 보면 골라인 중앙은 (-0.5, 0)이고 왼쪽 기둥이 +y 쪽이다.
        (0.0, (-0.5, 1.2), (-0.5, -1.2)),
        # 로봇이 +y를 보면 골라인 중앙은 (0, -0.5)이고 왼쪽 기둥이 -x 쪽이다.
        (math.pi / 2, (-1.2, -0.5), (1.2, -0.5)),
    ),
    ids=("facing_x", "facing_y"),
)
def test_play_draws_the_goal_mouth_as_two_posts_and_a_crossbar(yaw, left_post, right_post) -> None:
    """Play 화면에 골문을 선으로 그린다: 바닥에서 골문 높이까지의 두 기둥과 그 위의 가로대(DESIGN.md 7.2절)."""
    world = World()
    world.turn_robot(yaw)
    command = world.command(play=True, keeper=_keeper_cfg())
    before = Drawing()
    command._debug_vis_impl(before)
    # 골문이 놓이기 전에는 목표만 그린다.
    assert set(before.spheres) == {"goal_position_0"}
    assert set(before.arrows) == {"goal_heading_0"}
    # 슛을 주면 로봇 뒤 0.5 m에 중형 골문(폭 2.4 m, 높이 1.6 m)이 놓인다.
    command.set_shot(
        torch.tensor([0.1]), torch.tensor([0.1]), torch.tensor([3.0]), torch.tensor([6.0])
    )
    drawing = Drawing()
    command._debug_vis_impl(drawing)
    assert set(drawing.arrows) == {
        "goal_heading_0", "goal_post_left_0", "goal_post_right_0", "goal_crossbar_0"
    }  # fmt: skip
    posts = {"left": left_post, "right": right_post}
    for side, (x, y) in posts.items():
        foot, top = drawing.arrows[f"goal_post_{side}_0"]
        assert foot == pytest.approx([x, y, 0.0], abs=1e-6), "기둥은 바닥에서 시작한다"
        assert top == pytest.approx([x, y, 1.6], abs=1e-6), "기둥은 골문 높이에서 끝난다"
    start, end = drawing.arrows["goal_crossbar_0"]
    assert start == pytest.approx([*left_post, 1.6], abs=1e-6)
    assert end == pytest.approx([*right_post, 1.6], abs=1e-6)
