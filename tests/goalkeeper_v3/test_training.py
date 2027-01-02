"""학습 연결 검사: 시작, 저장과 이어하기, 단계별 checkpoint(docs/PLAN_V3.md 8장)."""

import os
import re
from dataclasses import asdict

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1 import policy_contract as io
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1 import symmetry
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.rl_cfg import inha_k1_goalkeeper_ppo_runner_cfg
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.start_policy import (
    START_POLICY,
    load_start_actor,
)
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import BallKind


def _keeper(env):
    """환경의 ``Keeper``."""
    return env.unwrapped.command_manager.get_term("keeper").keeper


def test_the_ppo_values_of_the_plan() -> None:
    """critic만 100번, mirror 0.005, 출력 벌점은 자르는 값 2부터이다."""
    cfg = asdict(inha_k1_goalkeeper_ppo_runner_cfg())
    ppo = cfg["algorithm"]
    assert ppo["critic_warmup_updates"] == 100
    assert ppo["symmetry_cfg"]["use_data_augmentation"] and ppo["symmetry_cfg"]["use_mirror_loss"]
    assert ppo["symmetry_cfg"]["mirror_loss_coeff"] == 0.005
    assert ppo["output_limit"] == cfg["clip_actions"] == 2.0 and ppo["output_limit_coeff"] == 1.0
    assert cfg["init_policy"] is None


def test_resume_picks_only_numbered_checkpoints(tmp_path) -> None:
    """단계가 바뀌기 전에 남긴 checkpoint는 이어하기에서 저절로 골라지지 않는다."""
    from mjlab.utils.os import get_checkpoint_path

    run = tmp_path / "2027-01-02_00-00-00"
    run.mkdir()
    for name in ("model_900.pt", "model_1000.pt", "model_before_stage_2.pt"):
        (run / name).touch()
    pattern = inha_k1_goalkeeper_ppo_runner_cfg().load_checkpoint
    assert re.fullmatch(pattern, "model_1000.pt")
    assert get_checkpoint_path(tmp_path, ".*", pattern).name == "model_1000.pt"


def test_training_starts_from_25600_and_warms_up_the_critic_first(make_env, make_runner) -> None:
    """처음에는 actor가 옮긴 25600 그대로이고 critic만 바뀐다. 그다음부터 actor도 바뀐다."""
    runner = make_runner(make_env(4))
    policy, critic = runner.alg.get_policy(), runner.alg.critic
    start = load_start_actor(START_POLICY, policy.state_dict())
    before = critic.state_dict()["mlp.0.weight"].clone()
    runner.learn(1)
    torch.testing.assert_close(policy.state_dict()["mlp.0.weight"], start["mlp.0.weight"])
    assert not torch.equal(critic.state_dict()["mlp.0.weight"], before)
    runner.learn(1)
    now = policy.state_dict()
    assert not torch.equal(now["mlp.0.weight"], start["mlp.0.weight"])
    assert (now["obs_normalizer._std"][:, io.ACTOR_UNSCALED] == 1).all()
    assert (critic.state_dict()["obs_normalizer._std"][:, io.CRITIC_UNSCALED] == 1).all()


def test_augmented_experience_is_the_mirrored_one() -> None:
    """RSL-RL에 넘기는 경험의 뒤쪽 절반은 앞쪽을 뒤집은 것이다."""
    from tensordict import TensorDict

    obs = TensorDict({"actor": torch.randn(3, 530), "critic": torch.randn(3, 106)}, batch_size=[3])
    both, actions = symmetry.augment(None, obs, torch.randn(3, 21))
    torch.testing.assert_close(both["actor"][3:], symmetry.mirror_actor(obs["actor"]))
    torch.testing.assert_close(both["critic"][3:], symmetry.mirror_critic(obs["critic"]))
    torch.testing.assert_close(actions[3:], symmetry.mirror_action(actions[:3]))


def test_the_stage_survives_save_and_load_and_each_stage_leaves_one_checkpoint(
    make_env, make_runner, tmp_path
) -> None:
    """저장하고 불러오면 단계, G, A, 상한이 같고, 이어서 학습한 첫 공도 그 단계에서 뽑는다."""
    env = make_env(4)
    runner, progress = make_runner(env), _keeper(env).progress
    runner.load_start_policy(START_POLICY)
    runner.save(str(tmp_path / "model_0.pt"))
    assert sorted(os.listdir(tmp_path)) == ["model_0.pt"]
    progress.load_state_dict(
        {"index": 1, "lunge": 0.35, "arm": 0.1, "caps": {"ground": 6.5, "mid": 8.0, "high": 3.5}}
    )
    runner.save(str(tmp_path / "model_100.pt"))
    kept = tmp_path / "model_before_stage_2.pt"
    written = kept.stat().st_mtime_ns
    runner.save(str(tmp_path / "model_200.pt"))
    assert kept.stat().st_mtime_ns == written, "한 번만 남긴다"

    progress.pin(0, lunge=0.05, arm=0.0, caps={BallKind.GROUND: 4.5})
    other = make_runner(env)
    other.load(str(tmp_path / "model_200.pt"))
    assert (progress.index, progress.lunge, progress.arm) == (1, 0.35, 0.1)
    assert progress.caps[BallKind.GROUND] == 6.5
    other.save(str(tmp_path / "model_300.pt"))
    assert kept.stat().st_mtime_ns == written, "이미 들어간 단계의 것은 다시 남기지 않는다"
    version = progress.version
    other.learn(1)
    assert (_keeper(env)._version == version).all()


def test_a_policy_of_this_task_can_start_a_new_training(make_env, make_runner, tmp_path) -> None:
    """입력 530개인 checkpoint에서도 시작한다. critic과 단계는 새로 시작한다."""
    env = make_env(4)
    runner = make_runner(env)
    runner.load_start_policy(START_POLICY)
    with torch.no_grad():
        runner.alg.get_policy().state_dict()["mlp.0.bias"].add_(1.0)
    path = str(tmp_path / "model_5.pt")
    runner.save(path)
    fresh = make_runner(env, init_policy=path)
    critic = fresh.alg.critic.state_dict()["mlp.0.weight"].clone()
    fresh.load_start_policy(path)
    want = runner.alg.get_policy().state_dict()
    for name, value in fresh.alg.get_policy().state_dict().items():
        torch.testing.assert_close(value, want[name])
    assert torch.equal(fresh.alg.critic.state_dict()["mlp.0.weight"], critic)
    assert fresh.current_learning_iteration == 0 and _keeper(env).progress.index == 0
    fresh.learn(1)


def test_outputs_beyond_the_clip_are_logged_and_pulled_back(make_env, make_runner) -> None:
    """한 출력이 ±2를 크게 넘으면 로그에 보이고, 학습하면 줄어든다."""
    runner = make_runner(make_env(4))
    runner.load_start_policy(START_POLICY)
    alg = runner.alg
    alg.completed_updates, alg.schedule = 1, "fixed"
    logs, update = [], alg.update

    def recorded() -> dict[str, float]:
        """update의 로그를 모은다."""
        logs.append(update())
        return logs[-1]

    alg.update = recorded
    last = [m for m in alg.get_policy().modules() if isinstance(m, torch.nn.Linear)][-1]
    with torch.no_grad():
        last.bias[3] += 6.0
    alg._set_learning_rate(1e-3)
    runner.learn(12)
    assert logs[0]["output_max"] > 4.0 and logs[0]["output_over_limit"] == 1.0
    assert logs[-1]["output_excess"] < 0.9 * logs[0]["output_excess"]


@pytest.mark.parametrize("index", range(4))
def test_every_stage_can_be_learned(make_env, make_runner, index) -> None:
    """네 단계의 공으로 모두 학습이 돈다."""
    env = make_env(8)
    runner = make_runner(env)
    _keeper(env).progress.pin(index)
    runner.learn(2)
    kinds = set(_keeper(env).kind.tolist())
    assert kinds <= {-1, 0, 1, 2, 3} and runner.alg.completed_updates == 2
