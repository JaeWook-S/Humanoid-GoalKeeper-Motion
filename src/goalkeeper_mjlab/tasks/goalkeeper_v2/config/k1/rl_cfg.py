"""v2의 PPO 설정. 좌우 대칭 학습과 로그 폴더 이름을 빼면 goalkeeper와 같다."""

from dataclasses import dataclass, field, fields

from goalkeeper_mjlab.tasks.goalkeeper.config.k1.rl_cfg import (
    GoalkeeperPpoCfg,
    GoalkeeperRunnerCfg,
    inha_k1_goalkeeper_ppo_runner_cfg,
)


@dataclass
class SymmetryCfg:
    """RSL-RL ``Symmetry``의 설정."""

    data_augmentation_func: str = (
        "goalkeeper_mjlab.tasks.goalkeeper_v2.config.k1.symmetry:augment"
    )
    # 겪은 경험을 뒤집은 것도 함께 학습한다. 정책이 이미 대칭에 가까울 때 듣는다.
    use_data_augmentation: bool = True
    # 뒤집은 상황에서 뒤집은 동작을 내도록 직접 맞춘다. 한쪽 발로 굳은 정책에서 시작할 때 필요하다.
    use_mirror_loss: bool = True
    # [제안] 동작 차이(rad)의 제곱 평균에 곱하는 값. v1의 7500번에서 24번 학습했을 때(로봇 96대) 신호 1의
    # 좌우 차이는 0에서 0.193→0.187, 1에서 0.193→0.181, 10에서 0.179→0.141, 50에서 0.182→0.122 rad였다.
    mirror_loss_coeff: float = 10.0


@dataclass
class GoalkeeperV2PpoCfg(GoalkeeperPpoCfg):
    """PPO 설정에 좌우 대칭 학습을 더한다."""

    symmetry_cfg: SymmetryCfg = field(default_factory=SymmetryCfg)


@dataclass
class GoalkeeperV2RunnerCfg(GoalkeeperRunnerCfg):
    """runner 설정에 이어받을 goalkeeper checkpoint를 더한다."""

    algorithm: GoalkeeperV2PpoCfg = field(default_factory=GoalkeeperV2PpoCfg)
    init_goalkeeper: str | None = None
    """새 학습을 시작할 때 이어받을 goalkeeper(v1)의 model_*.pt.

    정책, critic, 단계, 속도 상한, iteration을 모두 이어받는다. 주지 않으면 v1처럼 29999에서 시작한다.
    v2의 run을 이어 할 때는 ``--agent.resume True``를 쓴다.
    """


def inha_k1_goalkeeper_v2_ppo_runner_cfg() -> GoalkeeperV2RunnerCfg:
    """goalkeeper의 학습 설정에 v2의 값을 더한다."""
    base = inha_k1_goalkeeper_ppo_runner_cfg()
    values = {item.name: getattr(base, item.name) for item in fields(base)}
    ppo = {item.name: getattr(base.algorithm, item.name) for item in fields(base.algorithm)}
    values["algorithm"] = GoalkeeperV2PpoCfg(**ppo)
    values["experiment_name"] = "inha_k1_goalkeeper_v2"
    return GoalkeeperV2RunnerCfg(**values)
