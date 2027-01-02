"""진짜 공: 시뮬레이터의 공을 3차원으로 놓고, 굴리고, 치운다.

보상과 critic은 이 진짜 공을 쓰고, 정책이 보는 공 좌표는 ``ball_sight.py``가 만든다. 바닥은 높이 0의
평지이다. 구르는 저항은 공이 바닥에 닿아 있을 때만 준다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from goalkeeper_mjlab.robots.k1.goalkeeper import BALL_RADIUS

from .shots import ROLLING_DECELERATION

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class BallMotionCfg:
    """공을 놓는 방법과 구르는 저항."""

    entity_name: str = "ball"
    # [B] 구르는 저항(m/s^2). 예측 통과점(``shots.py``)과 같은 값 하나를 쓴다.
    rolling_deceleration: float = ROLLING_DECELERATION
    # 공 중심이 반지름 + 이 값(m)보다 낮으면 바닥에 닿아 구르는 공이다.
    rolling_margin: float = 0.02
    # 공 중심이 이 높이(m) 이하이면 바닥의 공이다. 가장 큰 공보다 5 mm 위
    placing_height: float = BALL_RADIUS + 0.015
    parking_offset: float = 9.4  # 줄 공이 없을 때(Play) 공을 치워 두는 자리. 로봇의 시작점에서 x, y로(m)


class Ball:
    """환경마다 하나씩 있는 진짜 공."""

    def __init__(self, env: ManagerBasedRlEnv, cfg: BallMotionCfg) -> None:
        """공의 위치와 속도를 저장할 공간을 만든다."""
        self._env, self.cfg = env, cfg
        self._entity: Entity = env.scene[cfg.entity_name]
        self.position = torch.zeros((env.num_envs, 3), device=env.device)
        """World 기준 공 중심의 위치 ``[x, y, z]``."""
        self.velocity = torch.zeros((env.num_envs, 3), device=env.device)
        """World 기준 공의 속도 ``[vx, vy, vz]``(m/s)."""
        self.radius = torch.full((env.num_envs,), BALL_RADIUS, device=env.device)
        """공의 반지름(m). 기본은 4호 공이다. 공의 크기를 바꾸는 쪽이 이 값도 함께 고친다."""

    def refresh(self) -> None:
        """시뮬레이터에서 지금 위치와 속도를 읽는다."""
        self.position = self._entity.data.root_link_pos_w[:, :3].clone()
        self.velocity = self._entity.data.root_link_lin_vel_w[:, :3].clone()

    def roll(self, dt: torch.Tensor) -> None:
        """바닥에 닿아 구르는 공을 일정하게 늦춘다.

        공 중심이 ``반지름 + rolling_margin``보다 낮을 때만 늦춘다. 떠 있는 공의 속도는 줄이지 않는다.
        B-Human의 값(1초에 0.3 m/s)을 그대로 쓰려고 속도를 직접 줄인다. MuJoCo의 구름 마찰로도 할 수
        있지만, 접촉 설정에 따라 느려지는 정도가 달라진다.
        """
        data = self._entity.data
        on_floor = data.root_link_pos_w[:, 2] < self.radius + self.cfg.rolling_margin
        speed = torch.linalg.vector_norm(self.velocity[:, :2], dim=-1)
        slowed = (1.0 - self.cfg.rolling_deceleration * dt / speed.clamp_min(1e-6)).clamp(0.0, 1.0)
        keep = torch.where(on_floor, slowed, 1.0).unsqueeze(-1)
        linear = data.root_link_lin_vel_w.clone()
        linear[:, :2] *= keep
        # 미끄러지지 않고 구르려면 회전도 같은 비율로 줄어야 한다.
        velocity = torch.cat((linear, data.root_link_ang_vel_w * keep), dim=-1)
        self._entity.write_root_link_velocity_to_sim(velocity)
        self.velocity = torch.cat((self.velocity[:, :2] * keep, self.velocity[:, 2:]), dim=-1)

    def place(self, env_ids: torch.Tensor, position: torch.Tensor, velocity: torch.Tensor) -> None:
        """공 중심을 ``position``(world x, y, z)에 놓고 ``velocity``(m/s)로 보낸다. 각각 ``(n, 3)``이다.

        받은 위치에 그대로 놓는다. 중심이 ``placing_height`` 이하인 공은 바닥의 공이어서,
        미끄러지지 않게 굴러가는 방향에 맞춰 돌려 준다. 그보다 높은 공은 뜬 공이어서 돌리지 않는다.
        """
        if len(env_ids) == 0:
            return
        on_floor = position[:, 2] <= self.cfg.placing_height
        pose = torch.zeros((len(env_ids), 7), device=self._env.device)
        pose[:, :3] = position
        pose[:, 3] = 1.0
        speed = torch.zeros((len(env_ids), 6), device=self._env.device)
        speed[:, :3] = velocity
        radius = self.radius[env_ids]
        speed[:, 3] = torch.where(on_floor, -velocity[:, 1] / radius, 0.0)
        speed[:, 4] = torch.where(on_floor, velocity[:, 0] / radius, 0.0)
        self._entity.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self._entity.write_root_link_velocity_to_sim(speed, env_ids=env_ids)
        # 시뮬레이터가 계산한 위치는 다음 step에야 바뀌므로 저장한 값을 직접 고친다.
        self.position[env_ids] = position
        self.velocity[env_ids] = velocity

    def park(self, env_ids: torch.Tensor) -> None:
        """공을 로봇에서 먼 자리로 치운다. 정책에는 걷어낸 공처럼 멀리 멈춘 공으로 보인다."""
        position = self._env.scene.env_origins[env_ids] + self.cfg.parking_offset
        position[:, 2] = self.radius[env_ids]
        self.place(env_ids, position, torch.zeros_like(position))
