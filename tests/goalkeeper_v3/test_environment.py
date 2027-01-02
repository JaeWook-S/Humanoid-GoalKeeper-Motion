"""진짜 환경에서 25600을 돌려 이벤트가 이어지는지 본다(docs/PLAN_V3.md 5장, 9장)."""

import collections
import math

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1 import policy_contract as io
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.keeper import Phase
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import BallKind


def test_events_start_end_and_restart_with_the_start_policy(make_env, start_policy) -> None:
    """5초 동안 공이 나가고, 이벤트가 끝나고, 다음 공이나 새 episode가 이어진다. 모든 값이 유한하다."""
    env = make_env(32)
    act, world = start_policy(env), env.unwrapped
    keeper = world.command_manager.get_term("keeper").keeper
    counts, logs, rewards = collections.Counter(), collections.defaultdict(list), []
    obs = env.get_observations()
    before = keeper.phase.clone()
    with torch.inference_mode():
        for _ in range(260):
            obs, reward, done, extras = env.step(act(obs))
            rewards.append(reward)
            assert all(torch.isfinite(value).all() for value in (*obs.values(), reward))
            counts["launched"] += int(((before == 1) & (keeper.phase == Phase.FLYING)).sum())
            counts["ended"] += int(keeper.ended.sum())
            counts["settled"] += int(keeper.settled.sum())
            counts["next ball"] += int((keeper.settled & keeper.event_running).sum())
            counts["over"] += int(world.termination_manager.get_term("episode_over").sum())
            counts["done"] += int(done.sum())
            counts["walked"] += int((world.event_manager.get_term_cfg("walk_start").func.picked >= 0).sum())
            before = keeper.phase.clone()
            for name, value in extras["log"].items():
                logs[name].append(float(value))
            # 정책이 보는 공은 진짜 공에서 잡음과 지연만큼만 벗어난다.
            seen = obs["actor"][:, io.newest_frame(io.BALL_FRAMES)]
            slow = keeper.ball.velocity.norm(dim=-1) < 0.2
            close = keeper.ball_b[:, :2].norm(dim=-1) < 2.5
            old = obs["actor"][:, io.BALL_AGE.start] < 0.1
            turning = world.scene["robot"].data.root_link_ang_vel_b[:, 2].abs() < 0.5
            fresh = keeper.event_s > 0.3
            rows = slow & close & old & turning & fresh & (keeper.phase != Phase.SETTLING)
            gap = (seen - keeper.ball_b)[rows].norm(dim=-1)
            counts["seen"] += len(gap)
            counts["seen far"] += int((gap > 0.35).sum())
    assert min(counts[name] for name in ("launched", "ended", "settled", "next ball", "over")) > 5
    assert counts["over"] <= counts["done"] and counts["walked"] > 0
    assert counts["seen"] > 100 and counts["seen far"] <= 0.02 * counts["seen"]
    assert torch.stack(rewards).abs().max() < 20.0

    names = {name.removeprefix("Metrics/keeper/") for name in logs if name.startswith("Metrics")}
    assert {"stage", "lunge_G_m", "arm_A_m", "cap_ground", "cap_mid", "cap_high"} <= names
    assert {"landing_speed", "settle_fall", "kick_toe", "lunge_foot_gap_m"} <= names
    assert not any(name.startswith("success/") for name in names), "2000개가 모이기 전이다"
    assert all(math.isfinite(value) for values in logs.values() for value in values)
    assert 0.1 < sum(logs["Metrics/keeper/lunge_foot_gap_m"]) / len(
        logs["Metrics/keeper/lunge_foot_gap_m"]
    ) < 0.6


def test_our_reset_works_outside_the_inference_mode_of_a_rollout(make_env) -> None:
    """rollout이 inference mode 안에서 바꿔 둔 상태도 밖에서 reset할 수 있다(명령, action, 보상)."""
    env = make_env(3).unwrapped
    with torch.inference_mode():
        for _ in range(3):
            env.step(torch.zeros(3, 21))
    ids = torch.tensor([0, 2])
    for manager in (env.command_manager, env.action_manager, env.reward_manager):
        manager.reset(ids)
    term = env.command_manager.get_term("keeper")
    term.compute(0.0, ids)
    assert (term.keeper.phase == Phase.WAITING).all() and (term.keeper.event_s[ids] == 0).all()
    assert term.keeper.event_s[1] > 0


def test_play_waits_for_a_ball_and_takes_shots_and_balls(make_env, start_policy) -> None:
    """Play는 공을 뽑지 않고 기다리다가, 준 슛과 공으로 이벤트를 한 번씩 한다. 잡음이 없다."""
    env = make_env(1, play=True)
    act, world = start_policy(env), env.unwrapped
    term = world.command_manager.get_term("keeper")
    keeper = term.keeper
    obs = env.get_observations()

    def run(seconds: float) -> set[int]:
        """정책으로 움직이고 지나간 차례들을 돌려준다."""
        nonlocal obs
        seen = set()
        for _ in range(round(seconds / 0.02)):
            obs, _, done, _ = env.step(act(obs))
            assert not done.any()
            seen.add(int(keeper.phase))
        return seen

    assert run(1.0) == {Phase.IDLE} and keeper.ball_b[0, :2].norm() > 6.0
    term.give_shot(0.1, 0.0, 3.0, 1.0)
    assert keeper.kind.item() == BallKind.GROUND and keeper.front_fast.item()
    assert keeper.ball_b[0, 0].item() == pytest.approx(3.15, abs=1e-3)
    assert keeper.ball_b[0, 1].item() == pytest.approx(0.1, abs=1e-3)
    run(0.4)
    seen = obs["actor"][0, io.newest_frame(io.BALL_FRAMES)]
    torch.testing.assert_close(seen, keeper.ball_b[0], atol=1e-4, rtol=0)
    assert run(6.0) >= {Phase.FLYING, Phase.SETTLING, Phase.IDLE}
    term.give_ball(0.5, -0.1)
    assert keeper.kind.item() == BallKind.NEAR
    assert run(4.0) >= {Phase.FLYING, Phase.SETTLING}
