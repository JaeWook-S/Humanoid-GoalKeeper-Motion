"""v2의 PPO. 정책 출력이 잘리는 범위를 넘으면 벌점을 주고, 출력의 최댓값을 로그에 남긴다.

환경은 정책 출력을 ±2에서 자른 뒤에 보므로, 보상만으로는 출력이 5든 900이든 구별하지 못한다. 첫 v2 학습은
18000번 무렵 출력이 수백까지 커지며 무너졌다.
"""

import torch
from rsl_rl.extensions import Symmetry

from goalkeeper_mjlab.tasks.goalkeeper.config.k1.runner import WarmupPPO


class SymmetryWithOutputLimit(Symmetry):
    """mirror loss에 출력 초과 벌점을 함께 얹는 ``Symmetry``.

    PPO의 update에서 loss를 더할 수 있는 곳이 여기뿐이라 이 자리를 쓴다. 두 loss의 세기는 여기서 이미
    곱하므로, PPO가 다시 곱하는 ``mirror_loss_coeff``는 1로 둔다.
    """

    def __init__(self, output_limit: float, output_limit_coeff: float, **kwargs) -> None:
        """출력 한계와 벌점 세기를 저장한다. 나머지는 ``Symmetry``의 설정이다."""
        super().__init__(**kwargs)
        self.mirror_coeff = self.mirror_loss_coeff if self.use_mirror_loss else 0.0
        self.use_mirror_loss, self.mirror_loss_coeff = True, 1.0
        self.output_limit = output_limit
        self.output_limit_coeff = output_limit_coeff
        self.logged: list[torch.Tensor] = []

    def compute_loss(self, actor, batch, original_batch_size: int) -> torch.Tensor:
        """세기를 곱한 mirror loss와 출력 초과 벌점의 합. 세기를 곱하기 전의 두 값은 ``logged``에 남긴다."""
        mirror = super().compute_loss(actor, batch, original_batch_size)
        # 넘은 만큼에 비례하게 준다. 제곱하면 크게 튄 몇 개가 전체 학습을 좌우한다.
        excess = (actor.output_mean.abs() - self.output_limit).clamp(min=0.0).sum(-1).mean()
        self.logged.append(torch.stack((mirror, excess)).detach())
        return self.mirror_coeff * mirror + self.output_limit_coeff * excess


class GoalkeeperV2PPO(WarmupPPO):
    """v1의 PPO에 출력 초과 벌점과 출력 로그를 더한다."""

    def __init__(
        self, *args, output_limit: float, output_limit_coeff: float, symmetry_cfg: dict, **kwargs
    ) -> None:
        """``Symmetry``를 출력 벌점이 있는 것으로 바꾼다."""
        super().__init__(*args, symmetry_cfg=symmetry_cfg, **kwargs)
        self.symmetry = SymmetryWithOutputLimit(output_limit, output_limit_coeff, **symmetry_cfg)

    def update(self) -> dict[str, float]:
        """PPO update를 하고, 좌우 차이와 출력 크기를 로그에 더한다.

        ``output_max``는 이번 경험에서 정책이 낸 평균 출력의 최댓값, ``output_over_limit``은 한 출력이라도
        한계를 넘은 순간의 비율이다. 둘 다 자르기 전의 값이다.
        """
        largest = self.storage.distribution_params[0].abs().amax(-1)
        sizes = {
            "output_max": largest.max().item(),
            "output_over_limit": (largest > self.symmetry.output_limit).float().mean().item(),
        }
        self.symmetry.logged.clear()
        losses = super().update()
        mirror, excess = torch.stack(self.symmetry.logged).mean(0).tolist()
        return {**losses, "symmetry": mirror, "output_excess": excess, **sizes}
