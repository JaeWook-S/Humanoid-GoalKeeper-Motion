"""Play 화면에 골문, 킥 방향, 공의 예측 통과점을 그린다. 학습에서는 불리지 않는다.

화면에만 그리므로 로봇이나 공과 부딪히지 않는다.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .keeper import Keeper, Phase

if TYPE_CHECKING:
    from mjlab.viewer.debug_visualizer import DebugVisualizer

_GOAL_COLOR = (1.0, 1.0, 1.0, 1.0)
_KICK_COLOR = (1.0, 0.0, 0.0, 1.0)
_CROSSING_COLOR = (1.0, 0.8, 0.0, 1.0)
_KICK_LENGTH = 0.6  # 킥 방향 화살표의 길이(m)
_CROSSING_RADIUS = 0.05  # m


def draw_keeper(visualizer: DebugVisualizer, keeper: Keeper, index: int) -> None:
    """로봇 ``index``의 골문을 늘 그리고, 공이 있으면 킥 방향과 예측 통과점을 그린다.

    - 킥 방향: 공에서 걷어낼 방향으로 나가는 빨간 화살표. 마무리가 끝날 때까지 그린다.
    - 예측 통과점: 공이 로봇 면을 지날 자리의 노란 점. 공이 0.5 m/s 이상으로 로봇 쪽으로 올 때만
      있다.
    """
    _draw_goal_mouth(visualizer, keeper, index)
    if keeper.phase[index] == Phase.IDLE:
        return
    ball, yaw = keeper.ball.position[index].cpu().numpy(), keeper.direction[index].item()
    visualizer.add_arrow(
        start=ball,
        end=ball + _KICK_LENGTH * np.array([math.cos(yaw), math.sin(yaw), 0.0]),
        color=_KICK_COLOR,
        label=f"kick_direction_{index}",
    )
    if keeper.crossing.valid[index]:
        visualizer.add_sphere(
            center=keeper.crossing.point_w[index].cpu().numpy(),
            radius=_CROSSING_RADIUS,
            color=_CROSSING_COLOR,
            label=f"crossing_{index}",
        )


def _draw_goal_mouth(visualizer: DebugVisualizer, keeper: Keeper, index: int) -> None:
    """골문을 선 세 개(두 기둥과 가로대)로 그린다. 왼쪽은 골대에서 경기장을 볼 때의 왼쪽이다."""
    center, yaw, width, height = (value[index].cpu().numpy() for value in keeper.goal)
    middle = np.array([center[0], center[1], 0.0])
    side = width / 2.0 * np.array([-math.sin(yaw), math.cos(yaw), 0.0])
    top = np.array([0.0, 0.0, height])
    left, right = middle + side, middle - side
    lines = {
        "post_left": (left, left + top),
        "post_right": (right, right + top),
        "crossbar": (left + top, right + top),
    }
    for name, (start, end) in lines.items():
        visualizer.add_arrow(start=start, end=end, color=_GOAL_COLOR, label=f"goal_{name}_{index}")
