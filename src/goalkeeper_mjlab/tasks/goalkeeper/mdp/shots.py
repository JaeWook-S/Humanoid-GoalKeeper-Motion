"""슛과 예측 통과점: 공이 언제 어디로 오는지 계산하고, 학습에서 줄 슛을 뽑는다.

시뮬레이터가 필요 없는 계산이다. 값과 이유는 DESIGN.md 7.2절(골대), 7.4절(슛을 만드는 방법),
8.1절(예측 통과점)에 있다.

| 이름 | 역할 |
|---|---|
| ``predict_crossing`` | 공이 로봇 면을 지나는 좌우 위치, 높이, 남은 시간. 보상과 critic이 쓴다. |
| ``time_to_goal_line``, ``on_target`` | 골라인까지 남은 시간, 골문으로 가는 길인가. 신호 규칙이 쓴다. |
| ``crossed_goal`` | 실점 판정 |
| ``reach`` | 로봇이 막을 수 있는 좌우 범위 |
| ``sample_shots`` | 골문 안으로 향하고 좌우가 막을 수 있는 범위 안인 슛을 뽑는다. |

- 위치와 속도는 world 기준 ``[x, y, z]``이고, z는 바닥에서 공 중심까지의 높이이다(바닥이 z = 0).
- **로봇 면**은 공의 수평 진행 방향에 수직이고 로봇 중심을 지나는 수직면이다. 이 면에서의 좌우는
  공이 오는 쪽을 마주 본 로봇의 왼쪽이 +이다.
- 공의 움직임은 한 가지로 본다. 떠 있는 동안은 중력만 받아 수평 속도가 그대로이고, 공 중심이
  반지름 높이로 내려온 뒤에는 그 높이에서 ``ROLLING_DECELERATION``으로 느려지며 구른다. 튀는 높이는
  무시한다(8.1절의 근사).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch

from goalkeeper_mjlab.robots.k1.goalkeeper import BALL_RADIUS

GRAVITY = 9.81
ROLLING_DECELERATION = 0.3  # [B] 구르는 저항(m/s^2)

# 공의 종류. keeper_levels의 BallKind와 같은 값이고 이 파일은 정수로만 다룬다.
# 그 밖의 값은 땅볼(GROUND = 2)로 다룬다.
_MID, _HIGH = 3, 4
_SLOWEST_INCOMING = 0.5  # 이보다 느린 공은 예측 통과점이 없다(m/s). DESIGN.md 8.1절
_TINY = 1e-6  # 0으로 나누지 않게 하는 값


class GoalMouth(NamedTuple):
    """보이지 않는 골문 면. 슛을 겨누는 곳과 실점 판정에만 쓴다(DESIGN.md 7.2절)."""

    center: torch.Tensor  # (N, 2) 골라인 중앙(world)
    outward_yaw: torch.Tensor  # (N,) 골대에서 경기장 쪽을 보는 방향(world)
    width: torch.Tensor  # (N,) 2.4 또는 3.0
    height: torch.Tensor  # (N,) 1.6 또는 2.0


class Crossing(NamedTuple):
    """공 중심이 로봇 면을 지날 때의 예측. ``valid``가 아닌 환경의 나머지 값은 0이다."""

    valid: torch.Tensor  # (N,) bool. 공이 0.5 m/s 이상으로 로봇 쪽으로 오고 있다
    lateral: torch.Tensor  # (N,) 로봇 면에서 로봇 중심으로부터 왼쪽으로 벗어난 거리(m)
    height: torch.Tensor  # (N,) 그때 공 중심 높이(m)
    time: torch.Tensor  # (N,) 남은 시간(초)
    point_w: torch.Tensor  # (N, 3) 그 점의 world 좌표


@dataclass
class ShotCfg:
    """슛을 만드는 값. 출처를 따로 적지 않은 것은 DESIGN.md 7.4절의 [제안]이다."""

    ground_distance: tuple[float, float] = (3.0, 7.0)  # 땅볼이 출발해서 로봇 면까지 가는 거리(m)
    # 뜬 공의 비행 시간(초). 0.9초를 넘기면 느린 공이 높이 솟았다가 거의 수직으로 떨어진다.
    flight_time_s: tuple[float, float] = (0.4, 0.9)
    bearing: float = math.radians(35)  # 공은 골대 정면에서 이 각도 안의 방향에서 온다
    # [제안] 뜬 공이 출발하는 높이 z_0(m). 공 반지름보다 낮게 뽑히면 반지름에서 출발한다.
    # DESIGN.md 7.4절
    launch_height: tuple[float, float] = (0.1, 0.4)
    # 서서 막는 좌우 범위 y0(m). 16.1, 16.2절 폭의 절반 [실측]
    static_reach: tuple[float, float, float] = (0.15, 0.25, 0.15)  # 땅볼, 중간, 높은 공
    side_speed: float = 0.5  # [제안, 재지 않은 값] 옆으로 움직이는 속도 v_side(m/s)
    reaction_s: float = 0.25  # 신호가 켜진 뒤 움직이기 시작할 때까지(초)
    mid_height: tuple[float, float] = (0.3, 0.9)  # 중간 슛이 로봇 면을 지나는 높이(m)
    high_height: tuple[float, float] = (0.9, 1.2)  # 높은 슛이 로봇 면을 지나는 높이(m)
    # [제안] 높은 슛의 좌우는 범위가 더 넓어도 로봇 기준으로 이 안에서 뽑는다(m).
    # DESIGN.md 11.4절
    high_lateral: float = 0.3
    tries: int = 16  # [v3] 골문 안으로 가는 슛을 찾을 때 한 번에 만드는 후보의 수


class Shots(NamedTuple):
    """뽑은 슛. 공을 놓을 위치와 속도이다."""

    position: torch.Tensor  # (N, 3) world
    velocity: torch.Tensor  # (N, 3) world
    lateral: torch.Tensor  # (N,) 겨눈 좌우. 부호가 좌우 성공률을 나눈다
    time_left: torch.Tensor  # (N,) 신호가 켜진 뒤 로봇 면까지 남는 시간


# --- 공의 움직임 ----------------------------------------------------------------------------


def ground_launch_speed(arrival_speed: torch.Tensor, distance: torch.Tensor) -> torch.Tensor:
    """땅볼이 ``distance``(m)를 굴러간 뒤 ``arrival_speed``(m/s)가 되는 출발 속도.

    구르는 저항만큼 더 빠르게 출발한다: ``v0 = sqrt(v_a^2 + 2 x 0.3 x D)``.
    """
    return torch.sqrt(arrival_speed.square() + 2.0 * ROLLING_DECELERATION * distance)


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


def reach(kind: torch.Tensor, time_left: torch.Tensor, cfg: ShotCfg) -> torch.Tensor:
    """로봇이 막을 수 있는 좌우 범위(m): ``y0 + v_side x max(0, 남은 시간 - 반응 시간)``.

    ``kind``는 공의 종류(땅볼 2, 중간 3, 높은 공 4), ``time_left``는 신호가 켜진 뒤 공이 로봇 면에
    닿을 때까지의 시간(초)이다. 난이도 배율은 곱하지 않은 값이다.
    """
    ground, mid, high = cfg.static_reach
    static = torch.where(kind == _MID, mid, torch.where(kind == _HIGH, high, ground))
    return static + cfg.side_speed * (time_left - cfg.reaction_s).clamp_min(0.0)


def predict_crossing(
    ball_pos: torch.Tensor, ball_vel: torch.Tensor, robot_xy: torch.Tensor, radius: torch.Tensor
) -> Crossing:
    """공 중심이 로봇 면을 지날 때의 좌우 위치, 높이, 남은 시간을 예측한다(DESIGN.md 8.1절).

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


def on_target(
    ball_pos: torch.Tensor, ball_vel: torch.Tensor, goal: GoalMouth, margin: float = 0.0
) -> torch.Tensor:
    """공이 가는 길을 골라인까지 이으면 골문 안인가 ``(N,)``.

    **길만 판정한다. 공이 실제로 골라인에 닿는지는 판정하지 않는다.** 골문으로 가는 길이면 구르다가
    골라인 앞에서 멈출 공도 True이다. 닿는지는 ``time_to_goal_line``이 inf인지로 본다.

    좌우는 지금의 수평 방향을 그대로 잇고, 높이는 중력만 넣는다(땅에 닿은 뒤 튀는 높이는 무시한다).
    ``margin``(m)을 주면 골문을 좌우와 위로 그만큼 넓혀서 본다. 골라인 뒤에 있거나 멀어지는 공은
    False이다.
    """
    _, left = _goal_axes(goal)
    front, closing = _approach(ball_pos, ball_vel, goal)
    time = front / closing.clamp_min(_TINY)  # 수평 속도가 그대로일 때 골라인까지의 시간
    flat = ball_pos[:, :2] + ball_vel[:, :2] * time.unsqueeze(-1)
    side = ((flat - goal.center) * left).sum(dim=-1)
    height = ball_pos[:, 2] + ball_vel[:, 2] * time - 0.5 * GRAVITY * time.square()
    coming = (front > 0.0) & (closing > 0.0)
    return coming & (side.abs() <= goal.width / 2 + margin) & (height <= goal.height + margin)


def crossed_goal(
    previous_pos: torch.Tensor, ball_pos: torch.Tensor, goal: GoalMouth
) -> torch.Tensor:
    """지난 step과 지금 사이에 공 중심이 골문 면을 폭과 높이 안에서 지나 들어갔는가 ``(N,)``.

    실점 판정이다(DESIGN.md 7.2절). 두 위치 ``(N, 3)``를 직선으로 이어 골문 면과 만나는 점을 본다.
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


# --- 슛 뽑기 --------------------------------------------------------------------------------


def sample_shots(
    robot_xy: torch.Tensor,
    goal: GoalMouth,
    kind: torch.Tensor,
    arrival_speed: torch.Tensor,
    t_on: torch.Tensor,
    reach_scale: float,
    anywhere: torch.Tensor,
    radius: torch.Tensor,
    cfg: ShotCfg,
) -> Shots:
    """로봇마다 슛 하나를 뽑는다(DESIGN.md 7.4절).

    ``robot_xy``는 슛을 쏘는 순간 로봇이 서 있는 자리 ``(N, 2)``, ``kind``는 공의 종류(땅볼 2,
    중간 3, 높은 공 4), ``arrival_speed``는 로봇 면에서의 수평 속도(m/s), ``t_on``은 신호가 켜지는
    기준인 골라인까지의 시간(초), ``reach_scale``은 좌우 범위의 난이도 배율, ``anywhere``는 골문
    안 아무 곳으로 오는 슛인가, ``radius``는 공의 반지름이다.

    1. 공은 골대 바깥 방향에서 ``±bearing`` 안의 방향에서 온다. 그 방향으로 로봇 면에서 거리
       ``D``만큼 떨어진 곳에서 출발한다. 땅볼은 ``D``를 ``ground_distance``에서 뽑고 높이
       ``radius``에서 구른다. 뜬 공은 ``D = arrival_speed x T``이고 ``launch_height``에서 뽑은
       높이에서 출발한다. 그 높이가 공의 ``radius``보다 낮으면 ``radius``에서 출발한다(공이 바닥에
       묻힌 채 출발하지 않는다).
    2. 남은 시간은 ``min(t_on - 로봇 면과 골라인 사이를 가는 시간, 로봇 면까지의 전체 시간)``이다.
       로봇 면과 골라인 사이는 로봇 중심을 지나는 길로 잰다(좌우로 벗어난 만큼의 차이는 넣지
       않는다). 골라인에 닿기 전에 멈추는 느린 땅볼은 0이다.
    3. 좌우는 ``±reach_scale x reach`` 안에서 고르게 뽑는다. 높은 공은 ``±high_lateral``을 넘지
       않는다. 왼쪽과 오른쪽은 반반이다.
    4. ``anywhere``인 슛은 3번 대신 골문을 겨눈다(DESIGN.md 11.4절). 골라인 위에서 골문 안의 한 점을
       고르게 뽑고(공 전체가 기둥 안쪽을 지나도록 양쪽 끝에서 ``radius``만큼 안쪽까지), 1번의 방향으로
       그 점을 지나는 길을 만든다. 좌우는 그 길이 로봇 면을 지나는 곳이어서 막을 수 있는 범위나
       로봇이 선 자리와 관계가 없다.
    5. 그 길을 골라인까지 이어 골문 안이 아니면 다시 뽑는다. 후보 ``tries``개를 한 번에 만들어 첫
       성공을 쓴다. 3번의 왼쪽인지 오른쪽인지는 후보마다 바꾸지 않는다. 모두 실패하면(로봇이 골문에서
       옆으로 멀리 벗어나 있을 때) 첫 후보를 쓰고, 그 슛은 골문을 벗어난다. ``anywhere``인 슛은 겨눈
       점이 기둥 안쪽이므로 로봇이 어디에 서 있든 좌우로는 골문을 벗어나지 않는다. 다시 뽑는 후보는
       로봇 면보다 먼저 골라인을 지나는 길에서만 나온다(출발 위치가 골라인 뒤가 되거나, 높이 뜬 공이
       골문 높이 위로 지난다).
    """
    count, tries, device = len(robot_xy), cfg.tries, robot_xy.device

    def uniform(low: float, high: float, *shape: int) -> torch.Tensor:
        """``[low, high)``에서 균일하게 뽑는다. 모양을 주지 않으면 후보마다 하나씩이다."""
        return torch.empty(shape or (count, tries), device=device).uniform_(low, high)

    def column(values: torch.Tensor) -> torch.Tensor:
        """로봇별 값 ``(N,)``을 후보별 값 ``(N, tries)``와 계산할 수 있게 ``(N, 1)``로 바꾼다."""
        return values.unsqueeze(-1)

    flying = column((kind == _MID) | (kind == _HIGH))
    speed = column(arrival_speed).expand(count, tries)

    # 1. 공이 오는 방향, 출발해서 로봇 면까지의 거리, 출발 속도
    offset = cfg.bearing * uniform(-1.0, 1.0)  # 골대 바깥 방향에서 벗어난 각도
    flight_time = uniform(*cfg.flight_time_s)
    distance = torch.where(flying, speed * flight_time, uniform(*cfg.ground_distance))
    # 뜬 공의 출발 높이는 공 반지름보다 낮지 않다. 낮으면 공이 바닥에 묻힌 채 출발한다.
    launch_height = torch.maximum(uniform(*cfg.launch_height), column(radius))
    z_start = torch.where(flying, launch_height, column(radius))
    z_cross = torch.where(
        column(kind == _HIGH), uniform(*cfg.high_height), uniform(*cfg.mid_height)
    )
    flat_speed, climb = flight_velocity(speed, flight_time, z_start, z_cross)
    launch_speed = torch.where(flying, flat_speed, ground_launch_speed(speed, distance))
    climb = torch.where(flying, climb, 0.0)

    # 2. 신호가 켜진 뒤 로봇 면까지 남는 시간. 골라인에 닿지 못하는 공은 0이 된다.
    outward, goal_left = _goal_axes(goal)
    front = column(((robot_xy - goal.center) * outward).sum(dim=-1))
    behind = (front / offset.cos()).clamp_min(0.0)  # 로봇 면에서 골라인까지 더 가는 거리
    to_plane, _ = _travel(distance, launch_speed, z_start, climb, column(radius))
    to_goal, _ = _travel(distance + behind, launch_speed, z_start, climb, column(radius))
    between = torch.where(to_goal.isfinite(), to_goal - to_plane, math.inf)
    time_left = torch.minimum(column(t_on) - between, to_plane).clamp_min(0.0)

    # 3. 로봇 면에서의 좌우
    limit = reach_scale * reach(column(kind), time_left, cfg)
    limit = torch.where(column(kind == _HIGH), limit.clamp_max(cfg.high_lateral), limit)
    side = torch.where(uniform(0.0, 1.0, count, 1) < 0.5, 1.0, -1.0)
    lateral = side * limit * uniform(0.0, 1.0)

    source = column(goal.outward_yaw) + offset
    heading = -torch.stack((source.cos(), source.sin()), dim=-1)  # 공이 가는 방향
    left = torch.stack((heading[..., 1], -heading[..., 0]), dim=-1)  # 공을 마주 본 로봇의 왼쪽

    # 4. ``anywhere``인 슛은 골라인 위에서 골문 안의 한 점을 고르게 뽑아 겨눈다. 공 전체가 기둥
    # 안쪽을 지나도록 양쪽 끝을 반지름만큼 줄인다. 좌우는 그 점을 지나는 길이 로봇 면을 지나는 곳이다.
    half_mouth = column((goal.width / 2 - radius).clamp_min(0.0))
    across = (half_mouth * uniform(-1.0, 1.0)).unsqueeze(-1)  # 골문 중앙에서 왼쪽으로 잰 거리
    target = goal.center.unsqueeze(1) + across * goal_left.unsqueeze(1)
    aimed = ((target - robot_xy.unsqueeze(1)) * left).sum(dim=-1)
    lateral = torch.where(column(anywhere), aimed, lateral)

    # 출발 위치: 로봇 면의 통과점에서 공이 오는 쪽으로 ``distance``만큼 되돌아간 곳
    start = robot_xy.unsqueeze(1) + lateral.unsqueeze(-1) * left - distance.unsqueeze(-1) * heading
    position = torch.cat((start, z_start.unsqueeze(-1)), dim=-1)
    velocity = torch.cat((launch_speed.unsqueeze(-1) * heading, climb.unsqueeze(-1)), dim=-1)

    # 5. 골문 안으로 가는 첫 후보를 고른다.
    goals = GoalMouth(*(value.repeat_interleave(tries, dim=0) for value in goal))
    inside = on_target(position.reshape(-1, 3), velocity.reshape(-1, 3), goals)
    choice = inside.reshape(count, tries).float().argmax(dim=-1)
    everyone = torch.arange(count, device=device)
    return Shots(
        position[everyone, choice],
        velocity[everyone, choice],
        lateral[everyone, choice],
        time_left[everyone, choice],
    )
