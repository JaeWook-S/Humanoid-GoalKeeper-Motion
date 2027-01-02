"""입력 배치와 시작 정책 옮기기 검사(docs/PLAN_V3.md 3장, 4장)."""

import math

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1 import policy_contract as io
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.start_policy import (
    START_POLICY,
    load_start_actor,
)
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import BallKind

# 3.1절의 표: 이름, 자리, 개수
ACTOR = [
    ("gait_frequency", io.GAIT_FREQUENCY, 0, 1),
    ("gait_phase", io.GAIT_PHASE, 1, 2),
    ("projected_gravity", io.PROJECTED_GRAVITY, 3, 30),
    ("base_ang_vel", io.BASE_ANG_VEL, 33, 30),
    ("joint_pos", io.JOINT_POS, 63, 200),
    ("joint_vel", io.JOINT_VEL, 263, 20),
    ("last_action", io.LAST_ACTION, 283, 200),
    ("kick_direction", io.KICK_DIRECTION, 483, 1),
    ("ball_frames", io.BALL_FRAMES, 484, 30),
    ("ball_old", io.BALL_OLD, 514, 15),
    ("ball_age", io.BALL_AGE, 529, 1),
]


def _layout(env, group: str) -> dict[str, slice]:
    """환경이 실제로 만든 입력의 이름과 자리."""
    manager, start, layout = env.unwrapped.observation_manager, 0, {}
    names, dims = manager.active_terms[group], manager.group_obs_term_dim[group]
    for name, dim in zip(names, dims, strict=True):
        layout[name] = slice(start, start + math.prod(dim))
        start = layout[name].stop
    return layout


def test_the_layout_of_the_plan(make_env) -> None:
    """정책 입력 530개와 critic 입력 106개의 차례가 계획과 같고, 환경이 만든 것과도 같다."""
    env = make_env(2)
    actor, critic = _layout(env, "actor"), _layout(env, "critic")
    assert list(actor) == [name for name, *_ in ACTOR]
    for name, block, start, size in ACTOR:
        assert actor[name] == block == slice(start, start + size), name
    assert io.POLICY_OBS_DIM == 530 and io.CRITIC_OBS_DIM == 106 and io.ACTION_DIM == 21
    assert critic["true_ball"] == io.CRITIC_TRUE_BALL == slice(84, 90)
    assert critic["keeper_state"] == io.CRITIC_KEEPER == slice(90, 106)
    assert io.ACTOR_UNSCALED == slice(484, 530) and io.CRITIC_UNSCALED == slice(84, 106)


def test_the_values_of_the_critic(make_env) -> None:
    """이벤트의 상태 16개가 표의 차례대로 들어 있다."""
    env = make_env(1, play=True)
    term = env.unwrapped.command_manager.get_term("keeper")
    term.keeper.progress.pin(1)
    term.give_shot(0.3, 0.5, 4.0, 0.8)
    hold = torch.zeros(1, 21)
    for _ in range(40):
        obs, *_ = env.step(hold)
    state, keeper = obs["critic"][0, io.CRITIC_KEEPER], term.keeper
    assert state[0].item() == pytest.approx(1 / 3)
    assert state[1:5].tolist() == [0, 1, 0, 0] and keeper.kind.item() == BallKind.MID
    assert state[5].item() == pytest.approx(0.3, abs=0.05)
    assert state[6].item() == pytest.approx(0.5, abs=0.05)
    assert 0.1 < state[7].item() < 0.8
    assert state[8].item() == pytest.approx(-0.65, abs=0.15) and abs(state[9].item()) < 0.1
    assert state[10].item() == pytest.approx(keeper.goal.width.item() / 2)
    assert state[11:13].tolist() == [0, 1]
    assert state[13].item() == pytest.approx(0.8 / 8, abs=0.005)
    assert state[14].item() == 0 and state[15].item() == pytest.approx(keeper.theta.item())
    ball = obs["critic"][0, io.CRITIC_TRUE_BALL]
    torch.testing.assert_close(ball[:3], keeper.ball_b[0])
    assert ball[3].item() == pytest.approx(-4.0, abs=0.1) and abs(ball[4].item()) < 0.2


# --- 시작 정책 ------------------------------------------------------------------------------


def _old_output(old: dict, values: torch.Tensor) -> torch.Tensor:
    """입력 542개인 원래 25600의 관절 출력. RSL-RL을 쓰지 않고 가중치로 직접 계산한다."""
    mean, std = old["obs_normalizer._mean"], old["obs_normalizer._std"]
    hidden = (values - mean) / (std + 1e-2)
    for layer in (0, 2, 4):
        hidden = hidden @ old[f"mlp.{layer}.weight"].T + old[f"mlp.{layer}.bias"]
        hidden = torch.nn.functional.elu(hidden)
    return (hidden @ old["mlp.6.weight"].T + old["mlp.6.bias"])[:, :20]


def _old_inputs(new: torch.Tensor) -> torch.Tensor:
    """이 정책의 입력 530개로 옛 입력 542개를 만든다. 목표는 공 뒤 0.35 m, 신호는 1이다."""
    theta, ball = new[:, io.KICK_DIRECTION], new[:, io.newest_frame(io.BALL_FRAMES)]
    goal = ball[:, :2] - 0.35 * torch.cat((theta.cos(), theta.sin()), dim=-1)
    signal = torch.ones(len(new), 10)
    body = new[:, : io.LAST_ACTION.stop]
    return torch.cat((body, goal, theta, signal, new[:, io.BALL_FRAMES.start :]), dim=-1)


def test_the_converted_policy_acts_like_25600_while_a_shot_comes(
    make_env, make_runner, start_policy
) -> None:
    """슛이 오는 상황에서 옮긴 정책과 원래 25600의 관절 출력 차이가 RMS 0.04 rad보다 작다."""
    env = make_env(48)
    act, keeper = start_policy(env), env.unwrapped.command_manager.get_term("keeper").keeper
    obs, states = env.get_observations(), []
    for _ in range(130):
        obs, *_ = env.step(act(obs))
        shot = keeper.launched & keeper.incoming & (keeper.kind <= BallKind.MID)
        states.append(obs["actor"][shot].clone())
    states = torch.cat(states)
    assert len(states) > 500
    old = torch.load(START_POLICY, map_location="cpu", weights_only=False)["actor_state_dict"]
    want = _old_output(old, _old_inputs(states))
    got = act({"actor": states})[:, :20]
    gap = (got - want).square().mean().sqrt().item()
    assert gap < 0.04 < 0.2 < want.square().mean().sqrt().item(), gap


def test_the_action_std_and_the_ball_scale_are_kept(make_env, make_runner) -> None:
    """action std는 25600의 값이고, 공 입력은 평균 0, 폭 1로 크기를 바꾸지 않는다."""
    runner = make_runner(make_env(1))
    fresh = runner.alg.get_policy().state_dict()
    old = torch.load(START_POLICY, map_location="cpu", weights_only=False)["actor_state_dict"]
    new = load_start_actor(START_POLICY, fresh)
    torch.testing.assert_close(new["distribution.std_param"], old["distribution.std_param"])
    assert (new["obs_normalizer._mean"][:, io.ACTOR_UNSCALED] == 0).all()
    assert (new["obs_normalizer._std"][:, io.ACTOR_UNSCALED] == 1).all()
    with pytest.raises(ValueError, match="크기"):
        load_start_actor(START_POLICY, {**fresh, "mlp.0.bias": torch.zeros(3)})
