"""학습에서 줄 골문과 공을 뽑는다(docs/PLAN_V3.md 5장, 6장).

시뮬레이터가 필요 없는 계산이다.

| 이름 | 역할 |
|---|---|
| ``reach`` | 시작 정책이 막는 좌우 범위 ``b(T)`` |
| ``place_goal`` | episode를 시작할 때 로봇 뒤에 골문을 놓는다 |
| ``sample_balls`` | 지금 단계와 난이도로 공 하나씩을 뽑는다 |

- 위치와 방향은 world 기준이고, 공의 z는 바닥에서 공 중심까지의 높이이다.
- **로봇 면**은 로봇을 지나고 골대 바깥 방향에 수직인 수직면이다. 이 면에서의 좌우(``lateral``)는
  골대 바깥을 보고 선 로봇의 왼쪽이 +이다. ``shots.predict_crossing``의 면은 이것과 달리 공의 진행
  방향에 수직이어서, 비스듬히 오는 공의 좌우가 ``cos(공이 오는 각도)``배로 작게 나온다.
- 모든 슛은 바닥에서 출발한다. 떠나기 전에 멈춰 있어야 하기 때문이다(5장).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import NamedTuple

import torch
from mjlab.utils.lab_api.math import wrap_to_pi

from .shots import GoalMouth, flight_velocity, ground_distance, ground_launch_speed, ground_time
from .stages import Aim, BallKind, StageProgress

# b(T) = 0.18 + 0.4 x max(0, T - 0.45). 25600이 70%쯤 막는 경계이다 [실측]. 6.1절
_REACH_STANDING = 0.18  # m
_REACH_SPEED = 0.4  # m/s
_REACH_DELAY = 0.45  # 초

# ``Stage.mix``의 순서대로 공의 종류. 가까운 공은 멈춘 것과 구르는 것이 차례로 있다.
_MIX_KINDS = (BallKind.GROUND, BallKind.MID, BallKind.HIGH, BallKind.NEAR, BallKind.NEAR)
_ROLLING = 4  # 구르는 가까운 공의 자리
_EDGE_SLACK = 1e-3  # [v1] 골라인 앞으로 옮긴 공을 경계에서 이만큼 안쪽에 둔다(m).
_ROUNDING = 1e-6  # 경계에서 뽑힌 공이 반올림 오차로 빠지지 않게 하는 여유(m)


@dataclass
class SamplingCfg:
    """골문, 기다림, 공의 값. 거리는 m, 시간은 초, 속도는 m/s이다."""

    # --- 골문(5장) ---
    home_distance: tuple[float, float] = (0.3, 1.0)  # [v1] 골라인 중앙에서 로봇까지
    goal_yaw_spread: float = math.radians(20)  # [v1] 골대 바깥 방향과 로봇 방향의 차이
    goal_sizes: tuple[tuple[float, float], ...] = ((2.4, 1.6), (3.0, 2.0))  # [v1] 중형, 대형
    large_goal_share: float = 0.3  # [v1] 대형의 비율

    # --- 기다림(5장) [제안] ---
    # 공이 멈춰 있는 시간 [제안]. 길면 로봇이 그동안 움직여, 겨눈 좌우와 실제 좌우가 달라진다.
    wait_s: tuple[float, float] = (0.1, 0.5)
    walking_wait_s: tuple[float, float] = (0.1, 0.5)  # 걷던 자세로 시작한 로봇

    # --- 모든 슛(6.1, 6.2절) ---
    distance: tuple[float, float] = (1.5, 6.0)  # 출발해서 로봇 면까지 가는 거리
    bearing: float = math.radians(35)  # [v1] 공은 골대 바깥 정면에서 이 각도 안의 방향에서 온다
    goal_lateral: float = 1.0  # 골라인을 지나는 곳은 골문 중앙에서 이 안이다
    tries: int = 16  # [v1] 골문 안으로 가는 방향을 찾을 때 한 번에 만드는 후보의 수

    # --- 땅볼(6.2절) ---
    aim_mix: tuple[float, float, float] = (0.45, 0.30, 0.25)  # 발 뻗기, 걸어서 가기, 정면의 비율
    lunge_time_s: tuple[float, float] = (0.4, 0.8)  # 발 뻗기 공이 오는 시간
    other_time_s: tuple[float, float] = (0.6, 1.5)  # 걸어서 가는 공과 정면의 공이 오는 시간
    lunge_inside: float = 0.05  # 발 뻗기 공의 좌우는 b(T)에서 이만큼 안쪽부터이다
    front_lateral: float = 0.2  # 정면의 공의 좌우
    # [제안] 상한 근처, 느린 공, 그 사이의 비율. 상한 근처의 폭은 ``StageProgressCfg.cap_band``이다.
    ground_speed_mix: tuple[float, float, float] = (0.5, 0.2, 0.3)
    ground_slow: tuple[float, float] = (0.5, 2.5)  # [제안] 느린 공의 속도
    front_fast_speed: float = 3.0  # [제안] 정면의 공이 이 속도부터 "정면의 빠른 땅볼"이다(7.1절)

    # --- 뜬 공(6.4절) ---
    flight_time_s: tuple[float, float] = (0.4, 0.9)  # 높은 공의 값은 [v1]
    mid_height: tuple[float, float] = (0.3, 0.9)  # 중간 공이 로봇 면을 지나는 높이
    flying_slowest: float = 3.0  # [v1] 가장 느린 뜬 공
    flying_speed_mix: tuple[float, float] = (0.6, 0.4)  # [v1] 상한 근처와 그보다 느린 공의 비율

    # --- 가까운 공(6.3절) [제안] ---
    still_distance: tuple[float, float] = (0.3, 0.65)  # 멈춘 공: 로봇에서의 거리. 0.8 m 안
    still_bearing: float = math.radians(60)  # 멈춘 공: 로봇 정면에서 벗어나는 각도
    rolling_distance: tuple[float, float] = (0.6, 1.5)  # 구르는 공: 로봇에서의 거리
    rolling_bearing: float = math.pi  # [v1] 구르는 공을 놓는 방향. 로봇 둘레 아무 곳
    rolling_speed: tuple[float, float] = (0.5, 3.0)
    rolling_miss: float = 0.5  # [제안] 구르는 공이 로봇을 비껴가는 거리는 이보다 작다. 차거나 막을 수 있다.

    # --- 킥 방향(6.5절) [제안] ---
    kick_spread: float = math.radians(45)  # 골대 바깥 정면에서 벗어나는 각도


class BallPlan(NamedTuple):
    """뽑은 공. 로봇마다 하나이고 위치와 방향은 world 기준이다."""

    kind: torch.Tensor  # (N,) BallKind
    aim: torch.Tensor  # (N,) Aim. 땅볼이 아니면 NONE
    position: torch.Tensor  # (N, 3) 멈춰 있는 자리. z는 바닥에서의 높이
    velocity: torch.Tensor  # (N, 3) 떠날 때 주는 속도(m/s)
    wait_s: torch.Tensor  # (N,) 떠나기 전에 멈춰 있는 시간. 멈춘 가까운 공은 0
    direction: torch.Tensor  # (N,) 걷어낼 방향 [-pi, pi]
    side: torch.Tensor  # (N,) ``lateral``의 부호. 왼쪽 +1, 오른쪽 -1
    # (N,) 로봇 면을 지나는 곳(m, 왼쪽이 +). 가까운 공은 로봇 몸에서 본, 놓인 자리의 왼쪽 거리이다.
    lateral: torch.Tensor
    speed: torch.Tensor  # (N,) 로봇 면에서의 수평 속도(m/s). 가까운 공은 떠날 때의 속도
    time_s: torch.Tensor  # (N,) 떠나서 로봇 면까지의 시간. 가까운 공은 inf
    front_fast: torch.Tensor  # (N,) bool. 정면의 빠른 땅볼(7.1절)
    outer: torch.Tensor  # (N,) bool. G나 A의 바깥쪽 끝 근처. G와 A를 올릴 때 센다
    near_cap: torch.Tensor  # (N,) bool. 그 종류의 속도 상한 근처. 상한을 올릴 때 센다


def reach(time: torch.Tensor) -> torch.Tensor:
    """공이 ``time``(초) 만에 올 때 시작 정책이 70%쯤 막는 좌우 거리 ``b(T)``(m)."""
    return _REACH_STANDING + _REACH_SPEED * (time - _REACH_DELAY).clamp_min(0.0)


def place_goal(pose: torch.Tensor, cfg: SamplingCfg) -> tuple[GoalMouth, torch.Tensor]:
    """로봇마다 뒤쪽에 골문을 놓는다. 골문과 로봇의 처음 자리 ``(N, 2)``를 돌려준다.

    ``pose``는 로봇의 ``[x, y, yaw]``이다. 골대 바깥 방향은 로봇이 보는 방향에서
    ``±goal_yaw_spread`` 안이고, 골라인 중앙은 로봇에서 그 반대쪽으로 ``home_distance``만큼 떨어진
    곳이다.
    """
    count, device = len(pose), pose.device
    home = pose[:, :2].clone()
    outward_yaw = wrap_to_pi(pose[:, 2] + cfg.goal_yaw_spread * _uniform(-1.0, 1.0, home[:, 0]))
    behind = _uniform(*cfg.home_distance, outward_yaw)
    center = home - behind.unsqueeze(-1) * _unit(outward_yaw)
    large = torch.rand(count, device=device) < cfg.large_goal_share
    width, height = torch.tensor(cfg.goal_sizes, device=device)[large.long()].unbind(-1)
    return GoalMouth(center, outward_yaw, width, height), home


def sample_balls(
    pose: torch.Tensor,
    goal: GoalMouth,
    progress: StageProgress,
    radius: torch.Tensor,
    walking: torch.Tensor,
    cfg: SamplingCfg,
) -> BallPlan:
    """로봇마다 공 하나를 뽑는다(6장).

    ``pose``는 로봇의 ``[x, y, yaw]``, ``goal``은 그 로봇의 골문, ``radius``는 공의 반지름(m),
    ``walking``은 걷던 자세로 시작했는가(bool)이다. 종류의 비율과 난이도는 ``progress``의 지금
    값이다.

    1. 슛은 목적이나 종류에 맞춰 속도와 시간을 뽑고(``_ground_speed_and_time``,
       ``_flying_speed_and_time``), 그 시간으로 좌우의 범위를 정한다.
    2. 오는 방향은 골문 안으로 가는 것을 고른다. 로봇이 골문 옆으로 나가 있어서 그런 방향이 없으면
       좌우를 골대 중앙 쪽으로 자른다(``_aim_into_goal``). 그래서 골문을 벗어나는 슛은 없지만, 잘린
       공의 좌우는 목적의 범위보다 안쪽이거나 반대쪽일 수 있다. ``side``, ``outer``,
       ``front_fast``는 자른 뒤의 좌우로 정한다.
    3. 가까운 공은 로봇 둘레의 골라인 앞에 놓는다(``_near_spots``).
    """
    count, device = len(pose), pose.device
    stage, robot_xy, yaw = progress.stage, pose[:, :2], pose[:, 2]
    band, outer_band = progress.cfg.cap_band, progress.cfg.outer_band

    picked = _pick(stage.mix, count, device)
    kind = torch.tensor(_MIX_KINDS, device=device)[picked]
    ground, mid, high = (kind == shot for shot in (BallKind.GROUND, BallKind.MID, BallKind.HIGH))
    near, rolling = kind == BallKind.NEAR, picked == _ROLLING
    aim = torch.where(ground, _pick(cfg.aim_mix, count, device), int(Aim.NONE))
    lunge = aim == Aim.LUNGE

    # 1. 도착 속도, 시간, 좌우
    caps = [torch.full_like(yaw, progress.caps[shot]) for shot in _MIX_KINDS[:3]]
    cap = torch.where(ground, caps[0], torch.where(mid, caps[1], caps[2]))
    roll_speed, roll_time = _ground_speed_and_time(cap, lunge, band, cfg)
    fly_speed, fly_time = _flying_speed_and_time(cap, band, cfg)
    speed = torch.where(ground, roll_speed, fly_speed)
    time = torch.where(ground, roll_time, fly_time)

    bound = reach(time)
    edge = bound + torch.where(lunge, progress.lunge, torch.where(mid, progress.arm, 0.0))
    widest = torch.where(aim == Aim.FRONT, cfg.front_lateral, edge)
    widest = torch.where(high, stage.high_lateral, widest)
    narrowest = torch.where(lunge, bound - cfg.lunge_inside, 0.0)
    side = torch.where(torch.rand_like(yaw) < 0.5, 1.0, -1.0)
    lateral = side * _uniform(narrowest, widest, yaw)

    # 2. 오는 방향을 정하고, 겨눈 점에서 거리만큼 되돌아간 곳의 바닥에서 출발시킨다.
    bearing, lateral = _aim_into_goal(robot_xy, goal, lateral, radius, cfg)
    heading = -_unit(goal.outward_yaw + bearing)  # 공이 가는 방향
    distance = torch.where(ground, ground_distance(speed, time), speed * time)
    target = robot_xy + lateral.unsqueeze(-1) * _unit(goal.outward_yaw + math.pi / 2)
    start = target - distance.unsqueeze(-1) * heading
    z_cross = torch.where(high, _uniform(*stage.high_height, yaw), _uniform(*cfg.mid_height, yaw))
    _, climb = flight_velocity(speed, time, radius, z_cross)
    launch = torch.where(ground, ground_launch_speed(speed, distance), speed)
    climb = torch.where(ground | near, 0.0, climb)

    # 3. 가까운 공. 구르는 공은 로봇에서 ``rolling_miss`` 안을 지나간다. 아무 방향으로나 굴리면 대부분
    #    로봇에서 멀어져 버린다. 발 뻗기 공처럼 적어도 0.4초는 걸려서 온다.
    near_xy = _near_spots(pose, goal, radius, rolling, cfg)
    placed = near_xy - robot_xy
    gap = torch.linalg.vector_norm(placed, dim=-1)
    near_speed = torch.minimum(_uniform(*cfg.rolling_speed, yaw), gap / cfg.lunge_time_s[0])
    near_speed = torch.where(rolling, near_speed, 0.0)
    near_left = yaw.cos() * placed[:, 1] - yaw.sin() * placed[:, 0]
    start = torch.where(near.unsqueeze(-1), near_xy, start)
    miss = cfg.rolling_miss * _uniform(-1.0, 1.0, yaw)
    to_robot = torch.atan2(-placed[:, 1], -placed[:, 0])
    to_robot = to_robot + torch.asin((miss / gap.clamp_min(1e-6)).clamp(-1.0, 1.0))
    heading = torch.where(near.unsqueeze(-1), _unit(to_robot), heading)
    launch = torch.where(near, near_speed, launch)
    speed = torch.where(near, near_speed, speed)
    lateral = torch.where(near, near_left, lateral)

    longest = torch.where(walking, cfg.walking_wait_s[1], cfg.wait_s[1])
    shortest = torch.where(walking, cfg.walking_wait_s[0], cfg.wait_s[0])
    wait = torch.where(near & ~rolling, 0.0, _uniform(shortest, longest, yaw))
    size = lateral.abs()
    return BallPlan(
        kind=kind,
        aim=aim,
        position=torch.cat((start, radius.unsqueeze(-1)), dim=-1),
        velocity=torch.cat((launch.unsqueeze(-1) * heading, climb.unsqueeze(-1)), dim=-1),
        wait_s=wait,
        direction=wrap_to_pi(goal.outward_yaw + cfg.kick_spread * _uniform(-1.0, 1.0, yaw)),
        side=torch.where(lateral >= 0.0, 1.0, -1.0),
        lateral=lateral,
        speed=speed,
        time_s=torch.where(near, math.inf, time),
        front_fast=ground & (speed >= cfg.front_fast_speed) & (size <= cfg.front_lateral),
        outer=(lunge | mid) & (size >= edge - outer_band - _ROUNDING),
        near_cap=~near & (speed >= cap - band),
    )


# --- 뽑는 도구 ------------------------------------------------------------------------------


def _unit(angle: torch.Tensor) -> torch.Tensor:
    """각도(rad)가 가리키는 단위 벡터. 마지막 차원에 x, y를 더한 모양이다."""
    return torch.stack((angle.cos(), angle.sin()), dim=-1)


def _uniform(
    low: float | torch.Tensor, high: float | torch.Tensor, like: torch.Tensor
) -> torch.Tensor:
    """``like``와 같은 모양으로 ``low``와 ``high`` 사이를 고르게 뽑는다."""
    return low + (high - low) * torch.rand_like(like)


def _pick(shares: tuple[float, ...], count: int, device: torch.device | str) -> torch.Tensor:
    """``shares``의 비율로 0부터 센 번호를 ``(count,)`` 뽑는다. 비율이 0인 번호는 나오지 않는다."""
    edges = torch.tensor(shares, device=device).cumsum(0)[:-1]
    return torch.bucketize(torch.rand(count, device=device), edges, right=True)


def _speed_from_bands(
    shares: tuple[float, ...],
    bands: list[tuple[torch.Tensor, torch.Tensor]],
    slowest: torch.Tensor,
    cap: torch.Tensor,
) -> torch.Tensor:
    """속도 구간(아래, 위) 가운데 하나를 ``shares``의 비율로 골라 그 안에서 고르게 뽑는다(m/s).

    구간은 ``[slowest, cap]`` 안으로 자른다. 상한이 낮아 남는 것이 없는 구간이 뽑히면 ``[slowest,
    cap]`` 전체에서 뽑는다. 그래서 결과는 언제나 이 안이다.
    """
    chosen = _pick(shares, len(cap), cap.device).unsqueeze(0)
    low = torch.stack([band[0] for band in bands]).gather(0, chosen)[0]
    high = torch.stack([band[1] for band in bands]).gather(0, chosen)[0]
    low, high = low.clamp(slowest, cap), high.clamp(slowest, cap)
    empty = high <= low
    return _uniform(torch.where(empty, slowest, low), torch.where(empty, cap, high), cap)


# --- 속도와 시간 ----------------------------------------------------------------------------


def _ground_speed_and_time(
    cap: torch.Tensor, lunge: torch.Tensor, band: float, cfg: SamplingCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    """땅볼이 로봇 면에 올 때의 속도(m/s)와 떠나서 오기까지의 시간(초). 각각 ``(N,)``이다.

    속도는 상한 ``cap`` 근처(``band`` 아래까지), 느린 공, 그 사이의 세 구간에서 뽑는다. 시간은
    목적의 범위에서 뽑은 뒤, 출발 거리가 ``distance``(1.5~6 m) 안이 되도록 자른다.

    - **발 뻗기**(``lunge``)는 1.5 m를 0.8초 안에 와야 하므로 1.9 m/s(1.5 / 0.8)보다 느리지 않고,
      시간을 ``1.5 / 속도``보다 짧게 하지 않는다. 상한이 1.9 m/s보다 낮으면 그 상한으로 오고 0.8초를
      넘긴다.
    - **나머지**는 0.8 m/s보다 느리면 1.5 m를 오는 데 1.5초가 넘게 걸린다. 0.5 m/s는 1.9초이다.
    """
    nearest, farthest = (torch.full_like(cap, limit) for limit in cfg.distance)
    slow, slow_top = (torch.full_like(cap, limit) for limit in cfg.ground_slow)
    slowest = torch.where(lunge, cfg.distance[0] / cfg.lunge_time_s[1], slow)
    slowest = torch.minimum(slowest, cap)
    bands = [(cap - band, cap), (slow, slow_top), (slow_top, cap - band)]
    speed = _speed_from_bands(cfg.ground_speed_mix, bands, slowest, cap)
    time = torch.where(lunge, _uniform(*cfg.lunge_time_s, cap), _uniform(*cfg.other_time_s, cap))
    shortest = torch.where(lunge, nearest / speed, ground_time(speed, nearest))
    return speed, time.clamp(shortest, ground_time(speed, farthest))


def _flying_speed_and_time(
    cap: torch.Tensor, band: float, cfg: SamplingCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    """뜬 공의 수평 속도(m/s)와 비행 시간(초). 각각 ``(N,)``이다.

    속도는 상한 ``cap`` 근처(``band`` 아래까지)나 그보다 느린 구간에서 뽑는다. 시간은 출발 거리
    (속도 x 시간)가 ``distance`` 안이 되도록 자른다. 속도가 3~8 m/s이면 잘라도 ``flight_time_s``
    안이다.
    """
    slowest = torch.full_like(cap, cfg.flying_slowest).minimum(cap)
    bands = [(cap - band, cap), (slowest, cap - band)]
    speed = _speed_from_bands(cfg.flying_speed_mix, bands, slowest, cap)
    nearest, farthest = cfg.distance
    return speed, _uniform(*cfg.flight_time_s, cap).clamp(nearest / speed, farthest / speed)


# --- 공을 놓는 곳 ---------------------------------------------------------------------------


def _aim_into_goal(
    robot_xy: torch.Tensor,
    goal: GoalMouth,
    lateral: torch.Tensor,
    radius: torch.Tensor,
    cfg: SamplingCfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    """슛이 골문 안으로 가도록 오는 방향을 고른다. 그 방향과 (잘랐을 수 있는) 좌우를 돌려준다.

    방향은 골대 바깥 정면에서 벗어난 각도(rad) ``(N,)``이고, 좌우는 ``lateral``과 같은 로봇 면의
    값이다. 골문 안은 골라인을 지나는 곳이 골문 중앙에서 ``goal_lateral``(1.0 m) 안이고 공 전체가
    기둥 안쪽이라는 뜻이다. ``±bearing`` 안의 후보 ``tries``개를 한 번에 만들어 골문 안으로 가는
    것을 쓴다. 없으면 가장 덜 벗어나는 후보를 쓰고, 벗어난 만큼 좌우를 골대 중앙 쪽으로 당긴다.
    """
    outward = goal.outward_yaw
    offset = robot_xy - goal.center
    front = (offset * _unit(outward)).sum(dim=-1, keepdim=True)  # 로봇이 골라인 앞으로 나온 거리
    aside = (offset * _unit(outward + math.pi / 2)).sum(dim=-1)  # 골문 중앙에서 왼쪽으로 잰 자리
    bearing = cfg.bearing * _uniform(-1.0, 1.0, front.expand(-1, cfg.tries))
    # 왼쪽(+)에서 오는 공은 로봇 면을 지난 뒤 골라인까지 가는 동안 오른쪽으로 더 간다.
    landing = (aside + lateral).unsqueeze(-1) - front * bearing.tan()
    half = (goal.width / 2 - radius).clamp(0.0, cfg.goal_lateral).unsqueeze(-1)
    pull = landing.clamp(-half, half) - landing  # 골문 안이면 0
    best = pull.abs().argmin(dim=-1, keepdim=True)
    return bearing.gather(-1, best)[:, 0], lateral + pull.gather(-1, best)[:, 0]


def _near_spots(
    pose: torch.Tensor,
    goal: GoalMouth,
    radius: torch.Tensor,
    rolling: torch.Tensor,
    cfg: SamplingCfg,
) -> torch.Tensor:
    """가까운 공을 놓을 자리 ``(N, 2)``(world). ``rolling``인 공과 멈춘 공의 거리와 방향이 다르다.

    공 전체가 골라인 앞이어야 한다 [v1]. 후보 ``tries``개 가운데 그런 것을 쓴다. 하나도 없으면
    (로봇이 골대를 보고 골라인 가까이 서 있을 때) 로봇에서의 거리는 그대로 두고 로봇 면의 반대쪽, 곧
    경기장 쪽으로 뒤집는다. 로봇이 골라인에 있거나 그 뒤에 있어서 그래도 모자라면 골라인 앞까지 더
    민다.
    """
    wide = pose[:, :1].expand(-1, cfg.tries)
    rolls = rolling.unsqueeze(-1)
    gap = torch.where(
        rolls, _uniform(*cfg.rolling_distance, wide), _uniform(*cfg.still_distance, wide)
    )
    spread = torch.where(rolls, cfg.rolling_bearing, cfg.still_bearing)
    offsets = gap.unsqueeze(-1) * _unit(pose[:, 2:] + spread * _uniform(-1.0, 1.0, wide))
    outward = _unit(goal.outward_yaw)
    needed = radius - ((pose[:, :2] - goal.center) * outward).sum(dim=-1)  # 로봇에서 앞으로 이만큼
    ahead = (offsets * outward.unsqueeze(1)).sum(dim=-1)  # 로봇에서 골대 바깥 쪽으로 나온 거리
    fits = ahead >= needed.unsqueeze(-1)
    first = fits.float().argmax(dim=-1, keepdim=True)
    ahead, fits = ahead.gather(-1, first), fits.gather(-1, first)
    offset = offsets.gather(1, first.unsqueeze(-1).expand(-1, -1, 2))[:, 0]
    flipped = torch.maximum(ahead.abs(), needed.unsqueeze(-1) + _EDGE_SLACK)
    return pose[:, :2] + offset + (torch.where(fits, ahead, flipped) - ahead) * outward
