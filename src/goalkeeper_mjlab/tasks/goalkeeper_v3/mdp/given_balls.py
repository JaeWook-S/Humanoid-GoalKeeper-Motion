"""사람이 정한 값으로 공 하나를 만든다. Play의 입력과 평가가 명령의 ``give_shot``, ``give_ball``로 준다.

값은 로봇 기준(x 앞, y 왼쪽)이고, 결과는 학습이 뽑는 공과 같은 ``BallPlan``(world 기준)이다. 걷어낼
방향은 로봇이 지금 보는 방향이다.
"""

from __future__ import annotations

import math

import torch

from .sampling import BallPlan, SamplingCfg
from .shots import flight_velocity, ground_distance, ground_launch_speed
from .stages import Aim, BallKind


def given_shot(
    pose: torch.Tensor,
    radius: torch.Tensor,
    lateral: torch.Tensor,
    height: torch.Tensor,
    speed: torch.Tensor,
    time: torch.Tensor,
    cfg: SamplingCfg,
) -> BallPlan:
    """로봇의 정면에서 와서 왼쪽 ``lateral``(m), 높이 ``height``(m)를 지나는 슛. 모두 ``(N,)``이다.

    ``speed``는 로봇 면에서의 수평 속도(m/s), ``time``은 떠나서 로봇 면까지의 시간(초)이다. 높이가
    0.3 m보다 낮으면 땅볼(높이는 쓰지 않는다), 0.9 m 이상이면 높은 공, 그 사이면 중간 공이다. 떠나기
    전에 멈춰 있는 시간은 학습 범위의 가운데이다.
    """
    mid_from, high_from = cfg.mid_height
    ground = height < mid_from
    kind = torch.where(height >= high_from, int(BallKind.HIGH), int(BallKind.MID))
    kind = torch.where(ground, int(BallKind.GROUND), kind)
    distance = torch.where(ground, ground_distance(speed, time), speed * time)
    launch = torch.where(ground, ground_launch_speed(speed, distance), speed)
    climb = torch.where(ground, 0.0, flight_velocity(speed, time, radius, height)[1])
    start = _to_world(pose, torch.stack((distance, lateral), dim=-1)) + pose[:, :2]
    flat = _to_world(pose, torch.stack((-launch, torch.zeros_like(launch)), dim=-1))
    return _plan(
        pose,
        kind=kind,
        position=torch.cat((start, radius.unsqueeze(-1)), dim=-1),
        velocity=torch.cat((flat, climb.unsqueeze(-1)), dim=-1),
        wait_s=sum(cfg.wait_s) / 2.0,
        lateral=lateral,
        speed=speed,
        time_s=time,
        front_fast=ground & (speed >= cfg.front_fast_speed) & (lateral.abs() <= cfg.front_lateral),
    )


def given_ball(pose: torch.Tensor, radius: torch.Tensor, ball: torch.Tensor) -> BallPlan:
    """로봇 기준 ``[x, y, vx, vy]``(m, m/s) ``(N, 4)``인 바닥의 공. 가까운 공으로 다루고 바로 떠난다."""
    place = _to_world(pose, ball[:, :2]) + pose[:, :2]
    velocity = _to_world(pose, ball[:, 2:])
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    return _plan(
        pose,
        kind=torch.full_like(speed, int(BallKind.NEAR), dtype=torch.long),
        position=torch.cat((place, radius.unsqueeze(-1)), dim=-1),
        velocity=torch.cat((velocity, torch.zeros_like(speed).unsqueeze(-1)), dim=-1),
        wait_s=0.0,
        lateral=ball[:, 1],
        speed=speed,
        time_s=torch.full_like(speed, math.inf),
        front_fast=torch.zeros_like(speed, dtype=torch.bool),
    )


def _plan(pose: torch.Tensor, *, wait_s: float, lateral: torch.Tensor, **given) -> BallPlan:
    """나머지 칸을 채운다. 난이도의 끝에 있는 공으로는 세지 않는다."""
    never = torch.zeros_like(lateral, dtype=torch.bool)
    return BallPlan(
        aim=torch.full_like(lateral, int(Aim.NONE), dtype=torch.long),
        wait_s=torch.full_like(lateral, wait_s),
        direction=pose[:, 2],
        side=torch.where(lateral >= 0.0, 1.0, -1.0),
        lateral=lateral,
        outer=never,
        near_cap=never,
        **given,
    )


def _to_world(pose: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    """로봇 기준 수평 벡터 ``(N, 2)``를 world 방향으로 돌린다."""
    cos, sin = pose[:, 2].cos(), pose[:, 2].sin()
    x, y = vector.unbind(-1)
    return torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1)
