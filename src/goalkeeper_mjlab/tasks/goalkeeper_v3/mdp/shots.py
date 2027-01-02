"""슛의 물리와 예측 통과점: 공이 언제 어디로 오는지, 골문에 들어갔는지를 계산한다.

시뮬레이터가 필요 없는 계산이다. 줄 공을 뽑는 것은 ``sampling.py``가 한다.

| 이름 | 역할 |
|---|---|
| ``ground_*``, ``flight_velocity`` | 땅볼과 뜬 공을 겨눈 곳으로 보내는 거리, 시간, 출발 속도 |
| ``predict_crossing`` | 공이 로봇 면을 지나는 좌우 위치, 높이, 남은 시간. 보상과 critic이 쓴다. |
| ``time_to_goal_line``, ``on_target`` | 골라인까지 남은 시간, 골문으로 가는 길인가 |
| ``crossed_goal`` | 실점 판정 |

- 위치와 속도는 world 기준 ``[x, y, z]``이고, z는 바닥에서 공 중심까지의 높이이다(바닥이 z = 0).
- **로봇 면**은 공의 수평 진행 방향에 수직이고 로봇 중심을 지나는 수직면이다. 이 면에서의 좌우는
  공이 오는 쪽을 마주 본 로봇의 왼쪽이 +이다.
- 공의 움직임은 한 가지로 본다. 떠 있는 동안은 중력만 받아 수평 속도가 그대로이고, 공 중심이
  반지름 높이로 내려온 뒤에는 그 높이에서 ``ROLLING_DECELERATION``으로 느려지며 구른다. 튀는 높이는
  무시한다.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from goalkeeper_mjlab.robots.k1.goalkeeper import BALL_RADIUS

GRAVITY = 9.81
ROLLING_DECELERATION = 0.3  # [B] 구르는 저항(m/s^2)

_SLOWEST_INCOMING = 0.5  # 이보다 느린 공은 예측 통과점이 없다(m/s).
_TINY = 1e-6  # 0으로 나누지 않게 하는 값


class GoalMouth(NamedTuple):
    """보이지 않는 골문 면. 슛을 겨누는 곳과 실점 판정에만 쓴다."""

    center: torch.Tensor  # (N, 2) 골라인 중앙(world)
    outward_yaw: torch.Tensor  # (N,) 골대에서 경기장 쪽을 보는 방향(world)
    width: torch.Tensor  # (N,) 2.4 또는 3.0 m
    height: torch.Tensor  # (N,) 1.6 또는 2.0 m


class Crossing(NamedTuple):
    """공 중심이 로봇 면을 지날 때의 예측. ``valid``가 아닌 환경의 나머지 값은 0이다."""

    valid: torch.Tensor  # (N,) bool. 공이 0.5 m/s 이상으로 로봇 쪽으로 오고 있다
    lateral: torch.Tensor  # (N,) 로봇 면에서 로봇 중심으로부터 왼쪽으로 벗어난 거리(m)
    height: torch.Tensor  # (N,) 그때 공 중심 높이(m)
    time: torch.Tensor  # (N,) 남은 시간(초)
    point_w: torch.Tensor  # (N, 3) 그 점의 world 좌표


# --- 공의 움직임 ----------------------------------------------------------------------------


def ground_launch_speed(arrival_speed: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    """땅볼이 ``distance``(m)를 굴러간 뒤 ``arrival_speed``(m/s)가 되는 출발 속도.

    구르는 저항만큼 더 빠르게 출발한다: ``v0 = sqrt(v_a^2 + 2 x 0.3 x D)``.
    """
    return torch.sqrt(arrival_speed.square() + 2.0 * ROLLING_DECELERATION * distance)


def ground_distance(arrival_speed: torch.Tensor, time: torch.Tensor) -> torch.Tensor:
    """땅볼이 ``time``(초) 뒤에 ``arrival_speed``(m/s)가 되는 거리(m): ``v_a T + 0.15 T^2``."""
    return arrival_speed * time + 0.5 * ROLLING_DECELERATION * time.square()


def ground_time(arrival_speed: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    """땅볼이 ``distance``(m)를 굴러간 뒤 ``arrival_speed``(m/s)가 될 때까지 걸리는 시간(초).

    거리를 출발 속도와 도착 속도의 평균으로 나눈 값이고, ``ground_distance``의 역함수이다.
    """
    return 2.0 * distance / (arrival_speed + ground_launch_speed(arrival_speed, distance))


def flight_velocity(
    arrival_speed: torch.Tensor,
    flight_time: torch.Tensor,
    z_start: torch.Tensor,
    z_cross: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """뜬 공이 ``flight_time``(초) 뒤에 높이 ``z_cross``를 지나게 하는 수평 속도와 수직 속도.

    떠 있는 동안 수평 속도는 줄지 않으므로 ``arrival_speed`` 그대로이고, 수직 속도는
    ``(z_c - z_0) / T + g T / 2``이다. 튀지 않고 바로 오는 공이다.
    """
    vertical = (z_cross - z_start) / flight_time + 0.5 * GRAVITY * flight_time
    return arrival_speed, vertical


def _travel(
    distance: torch.Tensor,
    speed: torch.Tensor,
    height: torch.Tensor,
    climb: torch.Tensor,
    radius: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """공이 수평으로 ``distance``(m)를 가는 데 걸리는 시간(초)과 그때의 공 중심 높이(m).

    ``speed``는 지금의 수평 속도, ``height``는 공 중심 높이, ``climb``은 위로 올라가는 속도이다.
    떠 있는 동안은 중력만 받고, 중심이 ``radius``까지 내려온 뒤에는 구르는 저항을 받는 땅볼이다.
    다 가기 전에 멈추는 공의 시간은 inf이다.
    """
    # 떠 있는 시간: height + climb t - g t^2 / 2 = radius의 큰 해. 이미 바닥에 있으면 0이다.
    landing_sq = climb.square() + 2.0 * GRAVITY * (height - radius)  # 땅에 닿을 때 수직 속도의 제곱
    fall = (climb + landing_sq.clamp_min(0.0).sqrt()) / GRAVITY
    air_time = torch.where(landing_sq > 0.0, fall, 0.0).clamp_min(0.0)
    air_distance = speed * air_time
    in_air = distance <= air_distance
    air_arrival = distance / speed.clamp_min(_TINY)
    air_height = height + climb * air_arrival - 0.5 * GRAVITY * air_arrival.square()

    # 땅에 닿은 뒤: 남은 거리 = v t - 0.15 t^2의 작은 해. v^2 < 2 x 0.3 x 거리이면 가다가 멈춘다.
    rest = (distance - air_distance).clamp_min(0.0)
    arrival_sq = speed.square() - 2.0 * ROLLING_DECELERATION * rest  # 다 갔을 때 속도의 제곱
    rolling = 2.0 * rest / (speed + arrival_sq.clamp_min(0.0).sqrt()).clamp_min(_TINY)
    ground_arrival = torch.where(arrival_sq >= 0.0, air_time + rolling, math.inf)

    time = torch.where(in_air, air_arrival, ground_arrival)
    return time, torch.where(in_air, torch.maximum(air_height, radius), radius)


# --- 로봇 면 --------------------------------------------------------------------------------


def predict_crossing(
    ball_pos: torch.Tensor, ball_vel: torch.Tensor, robot_xy: torch.Tensor, radius: torch.Tensor
) -> Crossing:
    """공 중심이 로봇 면을 지날 때의 좌우 위치, 높이, 남은 시간을 예측한다.

    ``ball_pos``와 ``ball_vel``은 진짜 공의 ``(N, 3)``, ``robot_xy``는 로봇 중심 ``(N, 2)``,
    ``radius``는 공의 반지름 ``(N,)``이다. 구르는 공은 구르는 저항을, 뜬 공은 중력만 넣는다. 면에
    닿기 전에 땅에 떨어지는 공은 그 뒤를 땅볼로 보고 높이를 ``radius``로 둔다. 멀어지는 공,
    0.5 m/s보다 느린 공, 면에 닿기 전에 멈추는 공은 ``valid``가 False이다.
    """
    speed = torch.linalg.vector_norm(ball_vel[:, :2], dim=-1)
    heading = ball_vel[:, :2] / speed.clamp_min(_TINY).unsqueeze(-1)
    to_robot = robot_xy - ball_pos[:, :2]
    distance = (to_robot * heading).sum(dim=-1)  # 진행 방향으로 잰, 로봇 면까지 남은 거리
    time, height = _travel(distance.clamp_min(0.0), speed, ball_pos[:, 2], ball_vel[:, 2], radius)
    valid = (speed >= _SLOWEST_INCOMING) & (distance > 0.0) & time.isfinite()

    # 로봇에서 본 공의 위치를, 진행 방향을 왼쪽으로 90도 돌린 단위 벡터와 내적해 -1을 곱한 값이다.
    lateral = to_robot[:, 1] * heading[:, 0] - to_robot[:, 0] * heading[:, 1]
    flat = ball_pos[:, :2] + distance.unsqueeze(-1) * heading
    point = torch.cat((flat, height.unsqueeze(-1)), dim=-1)
    return Crossing(
        valid,
        torch.where(valid, lateral, 0.0),
        torch.where(valid, height, 0.0),
        torch.where(valid, time, 0.0),
        torch.where(valid.unsqueeze(-1), point, 0.0),
    )


# --- 골문 -----------------------------------------------------------------------------------


def _goal_axes(goal: GoalMouth) -> tuple[torch.Tensor, torch.Tensor]:
    """골대에서 경기장 쪽을 보는 단위 벡터와, 그때 왼쪽을 가리키는 단위 벡터. 각각 ``(N, 2)``."""
    cos, sin = torch.cos(goal.outward_yaw), torch.sin(goal.outward_yaw)
    return torch.stack((cos, sin), dim=-1), torch.stack((-sin, cos), dim=-1)


def _approach(
    ball_pos: torch.Tensor, ball_vel: torch.Tensor, goal: GoalMouth
) -> tuple[torch.Tensor, torch.Tensor]:
    """공이 골라인 앞으로 떨어진 거리(m)와 골라인으로 다가가는 속도(m/s).

    둘 다 0보다 커야 골대 쪽으로 오는 공이다.
    """
    outward, _ = _goal_axes(goal)
    front = ((ball_pos[:, :2] - goal.center) * outward).sum(dim=-1)
    closing = -(ball_vel[:, :2] * outward).sum(dim=-1)
    return front, closing


def time_to_goal_line(
    ball_pos: torch.Tensor, ball_vel: torch.Tensor, goal: GoalMouth
) -> torch.Tensor:
    """공이 골라인에 닿을 때까지 남은 시간(초) ``(N,)``. 못 닿으면 inf이다.

    골라인은 골문 밖으로도 이어진 직선으로 본다. 골문 안으로 가는지는 ``on_target``이 본다. 뜬 공은
    중력만, 땅에 닿은 뒤에는 구르는 저항을 넣는다. 골라인 뒤에 있거나 멀어지는 공, 닿기 전에
    멈추는 공은 inf이다. 공의 반지름은 받지 않으므로 땅에 닿는 높이는 기본 반지름
    (``BALL_RADIUS``)으로 본다.
    """
    front, closing = _approach(ball_pos, ball_vel, goal)
    speed = torch.linalg.vector_norm(ball_vel[:, :2], dim=-1)
    distance = front.clamp_min(0.0) * speed / closing.clamp_min(_TINY)  # 진행 방향으로 잰 거리
    radius = torch.full_like(front, BALL_RADIUS)
    time, _ = _travel(distance, speed, ball_pos[:, 2], ball_vel[:, 2], radius)
    return torch.where((front > 0.0) & (closing > 0.0), time, math.inf)


def on_target(ball_pos: torch.Tensor, ball_vel: torch.Tensor, goal: GoalMouth) -> torch.Tensor:
    """공이 가는 길을 골라인까지 이으면 골문 안인가 ``(N,)``.

    **길만 판정한다. 공이 실제로 골라인에 닿는지는 판정하지 않는다.** 골문으로 가는 길이면 구르다가
    골라인 앞에서 멈출 공도 True이다. 닿는지는 ``time_to_goal_line``이 inf인지로 본다.

    좌우는 지금의 수평 방향을 그대로 잇고, 높이는 중력만 넣는다(땅에 닿은 뒤 튀는 높이는 무시한다).
    골라인 뒤에 있거나 멀어지는 공은 False이다.
    """
    _, left = _goal_axes(goal)
    front, closing = _approach(ball_pos, ball_vel, goal)
    time = front / closing.clamp_min(_TINY)  # 수평 속도가 그대로일 때 골라인까지의 시간
    flat = ball_pos[:, :2] + ball_vel[:, :2] * time.unsqueeze(-1)
    side = ((flat - goal.center) * left).sum(dim=-1)
    height = ball_pos[:, 2] + ball_vel[:, 2] * time - 0.5 * GRAVITY * time.square()
    coming = (front > 0.0) & (closing > 0.0)
    return coming & (side.abs() <= goal.width / 2) & (height <= goal.height)


def crossed_goal(
    previous_pos: torch.Tensor, ball_pos: torch.Tensor, goal: GoalMouth
) -> torch.Tensor:
    """지난 step과 지금 사이에 공 중심이 골문 면을 폭과 높이 안에서 지나 들어갔는가 ``(N,)``.

    실점 판정이다. 두 위치 ``(N, 3)``를 직선으로 이어 골문 면과 만나는 점을 본다.
    골대 뒤에서 경기장 쪽으로 나오는 공은 False이다.
    """
    outward, left = _goal_axes(goal)
    before = ((previous_pos[:, :2] - goal.center) * outward).sum(dim=-1)
    after = ((ball_pos[:, :2] - goal.center) * outward).sum(dim=-1)
    share = (before / (before - after).clamp_min(_TINY)).clamp(0.0, 1.0)
    point = torch.lerp(previous_pos, ball_pos, share.unsqueeze(-1))
    side = ((point[:, :2] - goal.center) * left).sum(dim=-1)
    entered = (before > 0.0) & (after <= 0.0)
    return entered & (side.abs() <= goal.width / 2) & (point[:, 2] <= goal.height)
