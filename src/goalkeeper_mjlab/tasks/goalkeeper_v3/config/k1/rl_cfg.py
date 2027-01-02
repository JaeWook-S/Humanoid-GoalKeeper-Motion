"""PPO 설정: critic 먼저 학습, 좌우 대칭 학습, 출력 초과 벌점(docs/PLAN_V3.md 8장).

클래스와 함수의 경로는 ``__package__``로 만든다. 폴더 이름을 적으면 이름을 바꿀 때 깨진다.
"""

from dataclasses import dataclass, field

from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

from .names import EXPERIMENT_NAME


@dataclass
class SymmetryCfg:
    """RSL-RL ``Symmetry``의 설정."""

    data_augmentation_func: str = f"{__package__}.symmetry:augment"
    use_data_augmentation: bool = True  # 겪은 경험을 좌우로 뒤집은 것도 함께 학습한다.
    use_mirror_loss: bool = True  # 뒤집은 상황에서 뒤집은 동작을 내도록 맞춘다.
    mirror_loss_coeff: float = 0.005  # 10으로 한 첫 v2 학습은 18000번 무렵 무너졌다.


@dataclass
class GoalkeeperPpoCfg(RslRlPpoAlgorithmCfg):
    """PPO 설정에 critic warm-up, 좌우 대칭 학습, 출력 초과 벌점을 더한다."""

    # 새 critic의 부정확한 평가가 시작 정책을 망가뜨리지 않도록 처음에는 critic만 학습한다.
    critic_warmup_updates: int = 100
    critic_warmup_learning_rate: float = 1e-3
    symmetry_cfg: SymmetryCfg = field(default_factory=SymmetryCfg)
    output_limit: float = 2.0  # 벌점이 시작되는 출력 크기. 환경이 자르는 값(clip_actions)과 같다.
    output_limit_coeff: float = 1.0  # [제안] 한계를 넘은 양(21개 출력의 합)에 곱하는 값
    class_name: str = f"{__package__}.ppo:GoalkeeperPPO"


@dataclass
class GoalkeeperRunnerCfg(RslRlOnPolicyRunnerCfg):
    """runner 설정에 시작 정책 경로를 더하고, 이어하기에서 고르는 checkpoint 이름을 좁힌다."""

    algorithm: GoalkeeperPpoCfg = field(default_factory=GoalkeeperPpoCfg)
    init_policy: str | None = None
    """새 학습을 시작할 때 actor를 가져올 checkpoint. 입력이 542개(25600)나 530개(이 task)여야 한다.

    주지 않으면 이 폴더의 ``checkpoints/model_25600.pt``를 쓴다. resume에서는 쓰지 않는다.
    """
    load_checkpoint: str = r"model_\d+\.pt"
    """이어하기(``--agent.resume True``)에서 불러올 checkpoint 이름의 정규식. 번호가 붙은 것만 고른다.

    MJLab의 기본값 ``model_.*.pt``는 runner가 단계마다 남기는 ``model_before_stage_<번호>.pt``에도 맞고,
    MJLab이 고르는 순서에서 그 파일이 늘 마지막이다. 그대로 두면 가장 최근 정책 대신 단계가 바뀌기 전의
    정책에서 이어 하게 된다. 그 정책에서 이어 하려면 파일 이름을 직접 준다.
    """


def inha_k1_goalkeeper_ppo_runner_cfg() -> GoalkeeperRunnerCfg:
    """학습 설정을 만든다."""
    return GoalkeeperRunnerCfg(
        seed=42,
        actor=RslRlModelCfg(
            hidden_dims=(512, 256, 128),  # 25600과 같아야 가중치를 옮길 수 있다.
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
        experiment_name=EXPERIMENT_NAME,
        logger="tensorboard",
        upload_model=False,
        clip_actions=2.0,
        save_interval=100,
        num_steps_per_env=24,
        max_iterations=30_000,
    )
