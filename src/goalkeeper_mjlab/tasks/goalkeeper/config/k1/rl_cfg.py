"""PPO 설정. 아래 셋을 빼면 v3와 같다(DESIGN.md 14.2절).

시작 정책, 로그 폴더 이름, 이어하기에서 고르는 checkpoint 이름(``load_checkpoint``).
"""

from dataclasses import dataclass, field

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@dataclass
class GoalkeeperPpoCfg(RslRlPpoAlgorithmCfg):
    """PPO 설정에 critic warm-up을 더한다."""

    # 새 critic의 부정확한 평가가 시작 정책을 망가뜨리지 않도록 처음에는 critic만 학습한다.
    critic_warmup_updates: int = 100
    critic_warmup_learning_rate: float = 1e-3
    class_name: str = "goalkeeper_mjlab.tasks.goalkeeper.config.k1.runner:WarmupPPO"


@dataclass
class GoalkeeperRunnerCfg(RslRlOnPolicyRunnerCfg):
    """runner 설정에 시작 정책 경로를 더하고, 이어하기에서 고르는 checkpoint 이름을 좁힌다."""

    algorithm: GoalkeeperPpoCfg = field(default_factory=GoalkeeperPpoCfg)
    init_walk_policy: str | None = None
    """새 학습을 시작할 때 불러올 position_walk의 model_*.pt(입력 75개).

    주지 않으면 패키지에 들어 있는 ``checkpoints/model_29999.pt``를 쓴다. resume에서는 쓰지 않는다.
    """
    load_checkpoint: str = r"model_\d+\.pt"
    """이어하기(``--agent.resume True``)에서 불러올 checkpoint 이름의 정규식. 번호가 붙은 것만 고른다.

    MJLab의 기본값 ``model_.*.pt``는 runner가 6단계 전에 남기는 ``model_before_jump.pt``에도 맞고, MJLab이
    고르는 순서에서 그 파일이 늘 마지막이다. 그대로 두면 가장 최근 정책 대신 6단계 전의 정책에서 이어
    하게 된다. 그 정책에서 이어 하려면 ``--agent.load-checkpoint model_before_jump.pt``로 직접 준다.
    """


def inha_k1_goalkeeper_ppo_runner_cfg() -> GoalkeeperRunnerCfg:
    """학습 설정을 만든다."""
    return GoalkeeperRunnerCfg(
        seed=42,
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),  # 29999와 같아야 가중치를 옮길 수 있다.
            activation="elu",
            obs_normalization=True,
            distribution_cfg={
                "class_name": "GaussianDistribution",
                # 시작 정책에 학습된 값이 있으면 그 값을 쓴다.
                "init_std": 0.1,
                "std_type": "scalar",
            },
        ),
        critic=RslRlModelCfg(
            hidden_dims=(512, 256, 128),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=GoalkeeperPpoCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1e-5,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
            normalize_advantage_per_mini_batch=False,
        ),
        experiment_name="inha_k1_goalkeeper",
        logger="tensorboard",
        upload_model=False,
        clip_actions=2.0,
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=30_000,
    )
