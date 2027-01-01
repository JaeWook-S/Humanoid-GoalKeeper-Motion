"""goalkeeper_v2 검사: 좌우로 뒤집는 표, 대칭 학습의 연결, v1 checkpoint 이어받기."""

import math
from dataclasses import asdict

import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.rl_cfg import inha_k1_goalkeeper_ppo_runner_cfg
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.runner import START_POLICY, GoalkeeperRunner
from goalkeeper_mjlab.tasks.goalkeeper_v2.config.k1 import symmetry
from goalkeeper_mjlab.tasks.goalkeeper_v2.config.k1.env_cfgs import inha_k1_goalkeeper_v2_env_cfg
from goalkeeper_mjlab.tasks.goalkeeper_v2.config.k1.rl_cfg import (
    inha_k1_goalkeeper_v2_ppo_runner_cfg,
)
from goalkeeper_mjlab.tasks.goalkeeper_v2.config.k1.runner import GoalkeeperV2Runner


@pytest.mark.parametrize(
    ("mirror", "size"),
    ((symmetry.mirror_actor, 542), (symmetry.mirror_critic, 113), (symmetry.mirror_action, 21)),
)
def test_mirroring_twice_gives_the_original(mirror, size) -> None:
    """두 번 뒤집으면 제자리이고, 크기가 다른 값은 받지 않는다."""
    values = torch.randn(50, size)
    assert not torch.allclose(mirror(values), values)
    torch.testing.assert_close(mirror(mirror(values)), values)
    with pytest.raises(ValueError, match="좌우 표"):
        mirror(torch.zeros(1, size + 1))


def test_two_mirrored_robots_stay_mirrored() -> None:
    """거울상으로 놓은 두 로봇에 거울상 action을 주면, 실제 시뮬레이터의 모든 입력이 계속 거울상이다.

    로봇 1은 로봇 0을 뒤집은 것이다. 관절, 몸통 속도, 미는 힘, 공, 걷어낼 방향을 모두 좌우가 다르게 준다.
    """
    cfg = inha_k1_goalkeeper_v2_env_cfg(play=True)
    cfg.scene.num_envs = 2
    cfg.commands["motion"].play_terminal_input = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        torch.manual_seed(0)
        env.reset(seed=0)
        robot, command = env.scene["robot"], env.command_manager.get_term("motion")
        flip = torch.tensor([1.0, -1.0, 1.0])
        joints = [robot.joint_names.index(name) for name in WALK_JOINT_ORDER]
        offset = 0.15 * torch.randn(1, 21)
        offset = torch.cat((offset, symmetry.mirror_action(offset)))[:, :20]
        position = robot.data.default_joint_pos.clone()
        position[:, joints] += offset
        robot.write_joint_state_to_sim(position, torch.zeros_like(position))
        velocity = torch.tensor([0.4, 0.3, 0.0, 0.5, 0.3, 0.6])
        both = torch.stack((velocity, velocity * torch.tensor([1.0, -1, 1, -1, 1, -1])))
        robot.write_root_link_velocity_to_sim(both)
        ball = torch.tensor([[1.0, 0.4], [1.0, -0.4]])
        rolling = torch.tensor([[-0.2, 0.1], [-0.2, -0.1]])
        command.set_ball(ball, torch.tensor([0.3, -0.3]), rolling)
        keeper = command.keeper
        keeper.goal.center[1] = keeper.goal.center[0] * flip[:2] + (
            env.scene.env_origins[1, :2] - env.scene.env_origins[0, :2] * flip[:2]
        )
        keeper.goal.width[1] = keeper.goal.width[0]
        env.base_mass_scaled = torch.tensor([[0.01, 0.02, 0.03, 1.1], [0.01, -0.02, 0.03, 1.1]])
        command.gait_process[:] = torch.tensor([0.1, 0.6])

        for step in range(5):  # 6번째 step에 발이 닿고, 그 뒤에는 접촉 계산의 작은 차이가 커진다.
            action = 0.2 * torch.randn(1, 21)
            obs, *_ = env.step(torch.cat((action, symmetry.mirror_action(action))))
            for name, mirror in (
                ("actor", symmetry.mirror_actor), ("critic", symmetry.mirror_critic)
            ):  # fmt: skip
                gap = (obs[name][1:] - mirror(obs[name][:1])).abs()
                assert gap.max() < 0.05, (step, name, int(gap.argmax()), gap.max().item())
        assert keeper.active.all() and (command.gait_frequency > 0).all()
        assert obs["critic"][0, 75].abs() > 0.05, "옆으로 움직이고 있어 부호를 가릴 수 있다"
        assert obs["critic"][0, 89].abs() > 0.1 and obs["critic"][0, 109].abs() > 0.05
    finally:
        env.close()


def _runner(env, runner=GoalkeeperV2Runner, cfg=None, **changes):
    """CPU로 빨리 도는 크기의 runner를 만든다."""
    cfg = cfg or inha_k1_goalkeeper_v2_ppo_runner_cfg()
    cfg.num_steps_per_env, cfg.algorithm.num_mini_batches = 4, 1
    cfg.algorithm.critic_warmup_updates = 1
    for name, value in changes.items():
        setattr(cfg, name, value)
    return runner(env, asdict(cfg), device="cpu")


def test_v2_only_changes_symmetry_and_two_weights() -> None:
    """PPO의 나머지 값은 v1과 같고, 환경은 정지 회전 벌점을 끄고 높이 벌점은 -40이다."""
    old, new = (
        asdict(make())
        for make in (inha_k1_goalkeeper_ppo_runner_cfg, inha_k1_goalkeeper_v2_ppo_runner_cfg)
    )
    given = new["algorithm"].pop("symmetry_cfg")
    assert given["use_data_augmentation"] and given["use_mirror_loss"]
    assert given["mirror_loss_coeff"] == 0.005
    assert new["algorithm"].pop("output_limit") == new["clip_actions"], "자르는 값부터 벌점"
    assert new["algorithm"].pop("output_limit_coeff") == 1.0
    assert new["algorithm"].pop("class_name").endswith("v2.config.k1.ppo:GoalkeeperV2PPO")
    old["algorithm"].pop("class_name")
    assert new.pop("init_goalkeeper") is None
    assert new.pop("experiment_name") == "inha_k1_goalkeeper_v2"
    old.pop("experiment_name")
    assert new == old
    rewards = inha_k1_goalkeeper_v2_env_cfg(num_envs=1).rewards
    assert rewards["standing_yaw_hold"].weight == 0.0 and rewards["base_height"].weight == -40.0


def test_training_pulls_the_two_sides_together_and_continues_a_v1_checkpoint(tmp_path) -> None:
    """v1 checkpoint의 단계와 iteration을 이어받고, 학습하면 좌우 동작의 차이가 줄어든다."""
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(inha_k1_goalkeeper_v2_env_cfg(num_envs=4), device="cpu"),
        clip_actions=2.0,
    )
    try:
        old = _runner(env, GoalkeeperRunner, inha_k1_goalkeeper_ppo_runner_cfg())
        old.load_start_policy(START_POLICY)
        progress = env.unwrapped.command_manager.get_term("motion").keeper.progress
        progress.load_state_dict({**progress.state_dict(), "level_index": 1})
        old.alg.completed_updates, old.current_learning_iteration = 200, 7500
        path = str(tmp_path / "model_7500.pt")
        old.save(path)
        progress.load_state_dict({**progress.state_dict(), "level_index": 0})

        cfg = inha_k1_goalkeeper_v2_ppo_runner_cfg()
        cfg.algorithm.symmetry_cfg.mirror_loss_coeff = 10.0  # 20번 안에 차이가 보이게 세게 준다.
        runner = _runner(env, cfg=cfg, init_goalkeeper=path)
        with torch.inference_mode():
            obs = env.get_observations().clone()
        policy = runner.alg.get_policy()

        def gap() -> float:
            """같은 상황에서 뒤집은 동작과의 차이(rad)."""
            with torch.no_grad():
                both, _ = symmetry.augment(None, obs)
                left, right = policy(both).chunk(2)
                return (right - symmetry.mirror_action(left)).square().mean().sqrt().item()

        runner.alg.schedule, runner.alg.learning_rate = "fixed", 1e-4
        runner.learn(1)
        assert progress.level_index == 1 and runner.current_learning_iteration >= 7500
        before = gap()
        runner.alg._set_learning_rate(1e-4)
        runner.learn(20)
        assert math.isfinite(before) and gap() < 0.9 * before
    finally:
        env.close()


def test_outputs_beyond_the_clip_are_logged_and_pulled_back() -> None:
    """한 출력이 ±2를 크게 넘으면 로그에 보이고, 학습하면 줄어든다. 넘지 않으면 벌점은 0이다."""
    env = RslRlVecEnvWrapper(
        ManagerBasedRlEnv(inha_k1_goalkeeper_v2_env_cfg(num_envs=4), device="cpu"),
        clip_actions=2.0,
    )
    try:
        runner = _runner(env)
        runner.load_start_policy(START_POLICY)
        alg = runner.alg
        alg.completed_updates, alg.schedule = 1, "fixed"
        logs, update = [], alg.update

        def recorded() -> dict[str, float]:
            """update의 로그를 모은다."""
            logs.append(update())
            return logs[-1]

        alg.update = recorded
        alg._set_learning_rate(1e-5)
        runner.learn(1)
        assert logs[0]["output_max"] < 2.0
        assert logs[0]["output_excess"] == logs[0]["output_over_limit"] == 0.0
        last = [m for m in alg.get_policy().modules() if isinstance(m, torch.nn.Linear)][-1]
        with torch.no_grad():
            last.bias[3] += 6.0
        alg._set_learning_rate(1e-3)
        logs.clear()
        runner.learn(15)
        assert logs[0]["output_max"] > 4.0 and logs[0]["output_over_limit"] == 1.0
        assert logs[0]["output_excess"] > 2.0
        assert logs[-1]["output_excess"] < 0.8 * logs[0]["output_excess"]
    finally:
        env.close()
