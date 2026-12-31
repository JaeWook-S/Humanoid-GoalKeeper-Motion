"""걸을 때와 서 있을 때 크기가 다른 센서 잡음."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.utils.noise import NoiseCfg


@dataclass
class SensorNoise:
    """센서 하나의 잡음 설정.

    B-Human은 서 있을 때 잡음을 더 크게 준다. 서 있을 때 작은 흔들림에 반응해 몸이 천천히
    흔들리는 것을 막기 위해서다.
    """

    walking: NoiseCfg
    standing: NoiseCfg

    def apply(self, values: torch.Tensor, standing: torch.Tensor) -> torch.Tensor:
        """``standing``인 로봇에는 서 있을 때, 나머지에는 걸을 때의 잡음을 더한다."""
        return torch.where(
            standing.unsqueeze(-1), self.standing.apply(values), self.walking.apply(values)
        )
