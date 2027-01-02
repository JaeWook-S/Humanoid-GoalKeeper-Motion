"""골키퍼의 PPO: critic 먼저 학습, 좌우 대칭 학습, 출력 초과 벌점.

정책 출력이 잘리는 범위를 넘으면 벌점을 주고, 출력의 최댓값을 로그에 남긴다.

환경은 정책 출력을 ±2에서 자른 뒤에 보므로, 보상만으로는 출력이 5든 900이든 구별하지 못한다. 첫 v2 학습은
18000번 무렵 출력이 수백까지 커지며 무너졌다.
"""

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.extensions import Symmetry

from . import policy_contract as io


class WarmupPPO(PPO):
    """처음 몇 번의 update 동안 critic만 학습하고, 공과 이벤트 입력은 정규화하지 않는 PPO."""

    def __init__(
        self,
        *args,
        critic_warmup_updates: int = 0,
        critic_warmup_learning_rate: float = 1e-3,
        **kwargs,
    ) -> None:
        """warm-up 횟수와 그동안 쓸 learning rate를 저장한다."""
        super().__init__(*args, **kwargs)
        self.critic_warmup_updates = critic_warmup_updates
        self.critic_warmup_learning_rate = critic_warmup_learning_rate
        self.completed_updates = 0

    def _set_learning_rate(self, learning_rate: float) -> None:
        """PPO가 기억하는 값과 optimizer가 실제로 쓰는 learning rate를 함께 바꾼다."""
        self.learning_rate = learning_rate
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def _keep_keeper_inputs_unscaled(self) -> None:
        """방금 갱신된 정규화 값 가운데 공과 이벤트 입력(``policy_contract.py``)만 평균 0, 폭 1로 되돌린다."""
        for model, unscaled in (
            (self.actor, io.ACTOR_UNSCALED), (self.critic, io.CRITIC_UNSCALED)
        ):  # fmt: skip
            normalizer = model.obs_normalizer
            normalizer._mean[:, unscaled] = 0.0
            normalizer._var[:, unscaled] = 1.0
            normalizer._std[:, unscaled] = 1.0

    def update(self) -> dict[str, float]:
        """PPO update를 한 번 한다. warm-up 중에는 actor를 고정하고 critic만 바꾼다.

        actor가 고정돼도 KL은 부동소수 오차만큼 0보다 크게 계산될 수 있다. adaptive
        schedule이 그 값을 보고 learning rate를 계속 올리지 않도록 warm-up 동안에는 끈다.
        """
        warming_up = self.completed_updates < self.critic_warmup_updates
        schedule, learning_rate = self.schedule, self.learning_rate
        self.actor.requires_grad_(not warming_up)
        if warming_up:
            self.schedule = "fixed"
            self._set_learning_rate(self.critic_warmup_learning_rate)
        losses = super().update()
        self._keep_keeper_inputs_unscaled()
        if warming_up:
            self.schedule = schedule
            self._set_learning_rate(learning_rate)
        self.completed_updates += 1
        return losses

    def save(self) -> dict:
        """checkpoint에 완료한 update 횟수를 함께 저장한다."""
        return {**super().save(), "completed_updates": self.completed_updates}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """checkpoint를 불러온다. 학습을 이어갈 때는 warm-up을 반복하지 않게 횟수도 복원한다."""
        resumes_training = super().load(loaded_dict, load_cfg, strict)
        if resumes_training:
            self.completed_updates = loaded_dict.get("completed_updates", 0)
        return resumes_training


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


class GoalkeeperPPO(WarmupPPO):
    """``WarmupPPO``에 출력 초과 벌점과 출력 로그를 더한다."""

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
