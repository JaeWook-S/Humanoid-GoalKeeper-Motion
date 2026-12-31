"""걷기 학습용 요철 지형.

MJLab의 ``HfRandomUniformTerrainCfg``를 쓰지 않는 이유는 두 가지이다.

1. 가장 낮은 곳을 높이 0에 두면서 시작 높이도 0으로 정해, 로봇이 땅에 묻힌 채 시작한다.
2. 점 사이를 곡선으로 이어 정한 높이보다 더 솟는다. B-Human은 직선으로 잇는다.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import mujoco
import numpy as np
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput


@dataclass(kw_only=True)
class RoughTerrainCfg(SubTerrainCfg):
    """무작위 높이의 점을 직선으로 이은 요철. 평균 높이는 0이다."""

    max_height: float = 0.05  # 가장 어려운 단계의 높이(m). 실제 범위는 ±max_height
    point_spacing: float = 0.2  # 높이를 뽑는 점 사이의 거리(m)
    height_step: float = 0.005  # 높이는 이 값의 배수로 뽑는다.
    horizontal_scale: float = 0.1  # 시뮬레이터에 넣는 격자 간격(m)
    spawn_size: float = 1.0  # 로봇이 시작하는 가운데 평평한 정사각형의 한 변(m). [제안]

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        """``difficulty``(0~1)에 비례하는 높이로 지형 한 칸을 만든다."""
        heights = self._sample_heights(difficulty * self.max_height, rng)
        low, span = float(heights.min()), float(np.ptp(heights))
        field = spec.add_hfield(
            name=f"rough_{uuid.uuid4().hex}",
            # [x 반지름, y 반지름, 높이 폭, 아래로 채울 두께]. MuJoCo는 높이를 0~1로 받는다.
            size=[self.size[0] / 2, self.size[1] / 2, max(span, 1e-4), 0.1],
            nrow=heights.shape[0],
            ncol=heights.shape[1],
            userdata=((heights - low) / max(span, 1e-4)).flatten().tolist(),
        )
        geom = spec.body("terrain").add_geom(
            type=mujoco.mjtGeom.mjGEOM_HFIELD,
            hfieldname=field.name,
            pos=[self.size[0] / 2, self.size[1] / 2, low],
            rgba=[0.35, 0.55, 0.35, 1.0],
        )
        origin = np.array([self.size[0] / 2, self.size[1] / 2, 0.0])
        return TerrainOutput(origin=origin, geometries=[TerrainGeometry(geom=geom, hfield=field)])

    def _sample_heights(self, amplitude: float, rng: np.random.Generator) -> np.ndarray:
        """±``amplitude`` 안에서 점의 높이를 뽑고 촘촘한 격자로 잇는다. 가운데는 0으로 둔다."""
        steps = round(amplitude / self.height_step)
        coarse = self.height_step * rng.integers(
            -steps, steps + 1, size=[round(length / self.point_spacing) + 1 for length in self.size]
        )
        axes = [
            np.linspace(0.0, length, round(length / self.horizontal_scale) + 1)
            for length in self.size
        ]
        for axis, positions in enumerate(axes):
            points = np.linspace(0.0, self.size[axis], coarse.shape[axis])
            coarse = np.apply_along_axis(
                lambda line, x=positions, xp=points: np.interp(x, xp, line), axis, coarse
            )
        x_flat, y_flat = (
            np.abs(positions - length / 2) <= self.spawn_size / 2 + 1e-9
            for positions, length in zip(axes, self.size, strict=True)
        )
        coarse[np.ix_(x_flat, y_flat)] = 0.0
        return coarse
