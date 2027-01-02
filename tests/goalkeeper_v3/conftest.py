"""이 폴더의 테스트가 함께 쓰는 fixture: 학습 설정 그대로인 작은 환경과, 25600으로 움직이는 환경."""

import os
import tempfile
from dataclasses import asdict

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.env_cfgs import inha_k1_goalkeeper_env_cfg
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.rl_cfg import inha_k1_goalkeeper_ppo_runner_cfg
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.runner import GoalkeeperRunner


@pytest.fixture(autouse=True)
def _warp_cache():
    """시뮬레이터가 컴파일한 파일을 임시 폴더에 둔다."""
    import warp as wp

    wp.config.kernel_cache_dir = os.path.join(
        tempfile.gettempdir(), "goalkeeper_mjlab_warp_test_cache"
    )


@pytest.fixture
def make_env():
    """환경을 만드는 함수. 만든 환경은 테스트가 끝나면 닫는다."""
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    made = []

    def make(num_envs: int = 4, *, play: bool = False, seed: int = 0):
        """학습(``play``면 Play) 설정의 환경을 로봇 ``num_envs``대로 만든다."""
        cfg = inha_k1_goalkeeper_env_cfg(play=play, num_envs=num_envs)
        cfg.scene.num_envs, cfg.seed = num_envs, seed
        made.append(ManagerBasedRlEnv(cfg, device="cpu"))
        return RslRlVecEnvWrapper(made[-1], clip_actions=2.0)

    yield make
    for env in made:
        env.close()


@pytest.fixture
def make_runner():
    """CPU로 빨리 도는 크기의 runner를 만드는 함수."""

    def make(env, log_dir=None, **changes) -> GoalkeeperRunner:
        """4 step씩 모으고 critic만 1번 학습하는 runner. ``changes``로 설정을 바꾼다."""
        cfg = inha_k1_goalkeeper_ppo_runner_cfg()
        cfg.num_steps_per_env, cfg.algorithm.num_mini_batches = 4, 1
        cfg.algorithm.critic_warmup_updates = 1
        for name, value in changes.items():
            setattr(cfg, name, value)
        return GoalkeeperRunner(env, asdict(cfg), log_dir=log_dir, device="cpu")

    return make


@pytest.fixture
def start_policy(make_runner):
    """환경에서 잡음 없이 움직이는 시작 정책(25600)을 돌려주는 함수."""
    from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.start_policy import START_POLICY

    def make(env):
        """관측을 받아 action을 내는 함수."""
        runner = make_runner(env)
        runner.load_start_policy(START_POLICY)
        policy = runner.get_inference_policy(device="cpu")

        def act(obs) -> torch.Tensor:
            """정책의 평균 출력."""
            with torch.inference_mode():
                return policy(obs)

        return act

    return make
