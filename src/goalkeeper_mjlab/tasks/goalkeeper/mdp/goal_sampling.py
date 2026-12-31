"""학습에서 줄 목표를 뽑는다: 목표의 종류, 거리, 방향, 유지 시간.

목표 종류는 "이 목표가 어떻게 끝나는가"로 나눈다. 걷는 중에 끝나는 목표가 있어야 정책이
멈추지 않고 방향을 바꾸는 법과 급히 멈추는 법을 배운다. position_walk는 항상 도착한 뒤
평균 4.7초를 서 있다가 새 목표를 받아서 이 경험이 없었다.

비율과 시간은 DESIGN.md 11.2절의 값이다. 골키퍼는 서 있는 시간이 가장 길고 짧은 이동이 많아서,
v3보다 제자리 목표와 짧은 거리의 비율이 높다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch

_DIRECTION_TRIES = 16  # 지형 밖으로 나가지 않는 방향을 찾을 때 한 번에 시도하는 수


class GoalKind(IntEnum):
    """목표가 끝나는 방식."""

    SETTLE = 0  # 도착해서 멈춰 있다가 새 목표를 받는다.
    SWITCH = 1  # 걷는 중에 새 목표로 바뀐다.
    STOP = 2  # 걷는 중에 0 0 0을 받아 멈춘다.
    HOLD = 3  # 지금 자리에 그대로 서 있는다.
    KEEPER = 4  # 신호 1. 이벤트가 끝날 때까지 목표가 공을 따라간다(keeper_sampling.py).


@dataclass
class GoalSamplingCfg:
    """목표 종류의 비율과 거리, 시간. [제안]이며 속도와 여유 시간은 position_walk와 같다.

    v3는 종류가 45 / 35 / 10 / 10%, 제자리 시간이 5초, 거리 구간이 같은 비율이었다.
    """

    settle: float = 0.35  # 도착해서 멈춤
    switch: float = 0.25  # 걷다가 바뀜
    stop: float = 0.15  # 걷다가 정지
    hold: float = 0.25  # 제자리

    # 도착까지 가는 목표의 거리 구간(m)과, 구간마다 뽑는 비율. 짧은 이동이 많다.
    settle_ranges: tuple[tuple[float, float], ...] = ((0.1, 1.0), (1.0, 5.0), (5.0, 12.0))
    settle_weights: tuple[float, ...] = (0.5, 0.35, 0.15)
    goal_speed: float = 1.2  # 유지 시간 = 거리 / goal_speed + goal_margin_s
    goal_margin_s: float = 5.0

    # 걷는 중에 끝나는 목표는 그 시간 안에 도착할 수 없을 만큼 멀어야 한다.
    interrupted_range: tuple[float, float] = (2.5, 5.0)
    interrupted_time_s: tuple[float, float] = (1.0, 2.5)

    stop_time_s: float = 3.0  # 0 0 0을 받은 뒤 새 목표까지의 시간
    # 제자리 목표의 시간(초). 이 범위에서 고르게 뽑는다. 긴 정지에서 떨림과 회전을 본다.
    hold_time_s: tuple[float, float] = (5.0, 15.0)

    # 지형 한 칸(20 x 20 m)의 중심에서 이 거리(m) 안에만 목표를 둔다.
    region_half_size: float = 8.5


class SampledGoals(NamedTuple):
    """뽑은 목표. 이동량은 world 기준 ``[dx, dy, dtheta]``이다."""

    kind: torch.Tensor
    displacement: torch.Tensor
    duration: torch.Tensor


def sample_goals(
    pose: torch.Tensor,
    walking_direction: torch.Tensor,
    is_walking: torch.Tensor,
    max_turn: float,
    region_center: torch.Tensor | None,
    cfg: GoalSamplingCfg,
) -> SampledGoals:
    """로봇마다 목표 하나를 뽑는다.

    ``pose``는 ``[x, y, yaw]``, ``walking_direction``은 지금 움직이는 방향(rad)이다. 걷는 중인
    로봇의 새 목표는 진행 방향과 현재 yaw에서 ``max_turn`` 안으로 뽑는다. 서 있는 로봇은 모든
    방향에서 뽑는다. ``region_center``가 있으면 목표를 그 지형 칸 안에 둔다.
    """
    count, device = len(pose), pose.device

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
        """``[low, high)``에서 균일하게 뽑는다."""
        return torch.empty(shape or (count,), device=device).uniform_(low, high)

    shares = torch.tensor((cfg.settle, cfg.switch, cfg.stop, cfg.hold), device=device)
    kind = torch.multinomial(shares, count, replacement=True)
    interrupted = (kind == GoalKind.SWITCH) | (kind == GoalKind.STOP)

    ranges = torch.tensor(cfg.settle_ranges, device=device)
    weights = torch.tensor(cfg.settle_weights, device=device)
    low, high = ranges[torch.multinomial(weights, count, replacement=True)].unbind(-1)
    distance = torch.where(
        interrupted, uniform(*cfg.interrupted_range), low + (high - low) * uniform(0.0, 1.0)
    )

    # 여러 방향을 한 번에 뽑아 지형 안에 들어오는 첫 방향을 쓴다.
    turn_limit = torch.where(is_walking, max_turn, math.pi)
    bearing = walking_direction.unsqueeze(-1) + turn_limit.unsqueeze(-1) * uniform(
        -1.0, 1.0, count, _DIRECTION_TRIES
    )
    candidates = distance[:, None, None] * torch.stack((bearing.cos(), bearing.sin()), dim=-1)
    if region_center is None:
        xy = candidates[:, 0]
    else:
        limit = cfg.region_half_size
        offset = pose[:, None, :2] + candidates - region_center[:, None]
        choice = (offset.abs() <= limit).all(dim=-1).float().argmax(dim=-1)
        everyone = torch.arange(count, device=device)
        # 모든 방향이 밖이면 첫 방향을 지형 경계로 당긴다.
        goal = offset[everyone, choice].clamp(-limit, limit) + region_center
        xy = goal - pose[:, :2]
    heading = turn_limit * uniform(-1.0, 1.0)
    displacement = torch.cat((xy, heading.unsqueeze(-1)), dim=-1)
    displacement[kind == GoalKind.HOLD] = 0.0

    travel = torch.linalg.vector_norm(displacement[:, :2], dim=-1) / cfg.goal_speed
    duration = torch.where(interrupted, uniform(*cfg.interrupted_time_s), travel + cfg.goal_margin_s)
    duration = torch.where(kind == GoalKind.HOLD, uniform(*cfg.hold_time_s), duration)
    return SampledGoals(kind, displacement, duration)
