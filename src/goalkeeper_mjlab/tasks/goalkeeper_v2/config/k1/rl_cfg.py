"""v2의 PPO 설정. 좌우 대칭 학습, 출력 초과 벌점, 로그 폴더 이름을 빼면 goalkeeper와 같다."""

from dataclasses import dataclass, field, fields

from goalkeeper_mjlab.tasks.goalkeeper.config.k1.rl_cfg import (
    GoalkeeperPpoCfg,
    GoalkeeperRunnerCfg,
    inha_k1_goalkeeper_ppo_runner_cfg,
)


@dataclass
class SymmetryCfg:
    """RSL-RL ``Symmetry``의 설정."""

    data_augmentation_func: str = "goalkeeper_mjlab.tasks.goalkeeper_v2.config.k1.symmetry:augment"
    # 겪은 경험을 뒤집은 것도 함께 학습한다. 정책이 이미 대칭에 가까울 때 듣는다.
    use_data_augmentation: bool = True
    # 뒤집은 상황에서 뒤집은 동작을 내도록 직접 맞춘다. 한쪽 발로 굳은 정책에서 시작할 때 필요하다.
    use_mirror_loss: bool = True
    # JY_train의 걷기에서 문제없이 쓴 값이다. 10으로 한 첫 v2 학습은 18000번 무렵 무너졌다.
    # 한쪽 발로 굳은 정책(v1의 7500번)을 빨리 바로잡는 데는 약하다.
    mirror_loss_coeff: float = 0.005


@dataclass
class GoalkeeperV2PpoCfg(GoalkeeperPpoCfg):
    """PPO 설정에 좌우 대칭 학습과 출력 초과 벌점을 더한다."""

    symmetry_cfg: SymmetryCfg = field(default_factory=SymmetryCfg)
    # 벌점이 시작되는 출력 크기. 환경이 출력을 자르는 값(clip_actions)과 같아야 한다.
    output_limit: float = 2.0
    # [제안] 한계를 넘은 양(21개 출력의 합)에 곱하는 값.
    output_limit_coeff: float = 1.0
    class_name: str = "goalkeeper_mjlab.tasks.goalkeeper_v2.config.k1.ppo:GoalkeeperV2PPO"


@dataclass
class GoalkeeperV2RunnerCfg(GoalkeeperRunnerCfg):
    """runner 설정에 이어받을 goalkeeper checkpoint를 더한다."""

    algorithm: GoalkeeperV2PpoCfg = field(default_factory=GoalkeeperV2PpoCfg)
    init_goalkeeper: str | None = None
    """새 학습을 시작할 때 이어받을 goalkeeper(v1 또는 v2)의 model_*.pt.

    정책, critic, 단계, 속도 상한, iteration을 모두 이어받는다. 주지 않으면 v1처럼 29999에서 시작한다.
    v2의 run을 이어 할 때는 ``--agent.resume True``를 쓴다.
    """


def inha_k1_goalkeeper_v2_ppo_runner_cfg() -> GoalkeeperV2RunnerCfg:
    """goalkeeper의 학습 설정에 v2의 값을 더한다."""
    base = inha_k1_goalkeeper_ppo_runner_cfg()
    values = {item.name: getattr(base, item.name) for item in fields(base)}
    ppo = {item.name: getattr(base.algorithm, item.name) for item in fields(base.algorithm)}
    del ppo["class_name"]  # v2의 PPO를 쓴다.
    values["algorithm"] = GoalkeeperV2PpoCfg(**ppo)
    values["experiment_name"] = "inha_k1_goalkeeper_v2"
    return GoalkeeperV2RunnerCfg(**values)
