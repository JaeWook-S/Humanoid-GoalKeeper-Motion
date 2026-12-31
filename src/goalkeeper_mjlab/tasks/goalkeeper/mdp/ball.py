"""진짜 공: 시뮬레이터의 공을 3차원으로 놓고, 굴리고, 치운다.

walk_kick_v3의 ``BallMotionCfg``와 ``Ball``에 높이를 더한 것이다(DESIGN.md 7.1절). 보상과
critic은 이 진짜 공을 쓰고, 정책이 보는 공 좌표는 ``ball_sight.py``가 만든다.

v3와 다른 점은 세 가지이다.

- 위치와 속도가 ``[x, y, z]``이다. 슛은 떠서 오므로 공을 놓을 때 높이와 수직 속도도 받는다.
- 구르는 저항은 공이 바닥에 닿아 있을 때만 준다. v3는 떠 있는 공도 느려졌다.
- ``place``는 받은 위치에 그대로 놓는다. v3는 요철 때문에 공을 들어 올려 떨어뜨렸다. 키퍼 이벤트는
  평지 칸에서만 하고, 땅의 높이는 부르는 쪽(``keeper_signal.py``)이 더한다. 치워 두는 공(``park``)만
  v3처럼 요철 위에서 떨어뜨린다.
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
    """공을 놓는 방법과 구르는 저항. 출처를 따로 적지 않은 값은 [v3]이다."""

    entity_name: str = "ball"
    # [B] 구르는 저항(m/s^2). 예측 통과점(``shots.py``)과 같은 값 하나를 쓴다.
    rolling_deceleration: float = ROLLING_DECELERATION
    # 공 중심이 반지름 + 이 값(m)보다 낮으면 바닥에 닿아 구르는 공이다. DESIGN.md 7.1절
    rolling_margin: float = 0.02
    # 공 중심이 이 높이(m) 이하이면 바닥의 공이다. 치워 두는 공도 이 높이에 놓는다. 가장 큰 공보다 5 mm 위
    placing_height: float = BALL_RADIUS + 0.015
    bump_clearance: float = 0.04  # 요철 지형에서는 치워 두는 공을 이만큼 더 위에서 떨어뜨린다.
    parking_offset: float = 9.4  # 이벤트가 없을 때 공을 두는 자리. 지형 칸의 모서리(m)
    lost_height: float = -1.0  # 이보다 낮으면 지형 밖으로 떨어진 공이다.


class Ball:
    """환경마다 하나씩 있는 진짜 공. 높이의 기준은 로봇이 시작한 지형 칸의 높이이다."""

    def __init__(self, env: ManagerBasedRlEnv, cfg: BallMotionCfg, *, bumpy: bool) -> None:
        """공의 위치와 속도를 저장할 공간을 만든다. ``bumpy``면 치워 두는 공을 요철 위에서 떨어뜨린다."""
        self._env, self.cfg = env, cfg
        self._entity: Entity = env.scene[cfg.entity_name]
        self._parking_height = cfg.placing_height + (cfg.bump_clearance if bumpy else 0.0)
        self.position = torch.zeros((env.num_envs, 3), device=env.device)
        """World 기준 공 중심의 위치 ``[x, y, z]``."""
        self.velocity = torch.zeros((env.num_envs, 3), device=env.device)
        """World 기준 공의 속도 ``[vx, vy, vz]``(m/s)."""
        self.radius = torch.full((env.num_envs,), BALL_RADIUS, device=env.device)
        """공의 반지름(m). 기본은 4호 공이다. 공의 크기를 바꾸는 쪽이 이 값도 함께 고친다."""
        self.parked = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        """치워 둔 공인가. ``park``가 True로, ``place``가 False로 바꾼다."""

    def refresh(self) -> None:
        """시뮬레이터에서 지금 위치와 속도를 읽는다."""
        self.position = self._entity.data.root_link_pos_w[:, :3].clone()
        self.velocity = self._entity.data.root_link_lin_vel_w[:, :3].clone()

    def current_position(self) -> torch.Tensor:
        """방금 끝난 물리 step의 공 위치 ``(N, 3)``. 보상은 명령보다 먼저 계산되므로 직접 읽는다."""
        return self._entity.data.root_link_pos_w[:, :3]

    def roll(self, dt: torch.Tensor) -> None:
        """바닥에 닿아 구르는 공을 일정하게 늦추고, 지형 밖으로 떨어진 공은 치운다.

        공 중심이 ``반지름 + rolling_margin``보다 낮을 때만 늦춘다. 떠 있는 공의 속도는 줄이지 않는다.
        B-Human의 값(1초에 0.3 m/s)을 그대로 쓰려고 속도를 직접 줄인다. MuJoCo의 구름 마찰로도 할 수
        있지만, 접촉 설정에 따라 느려지는 정도가 달라진다.
        """
        data = self._entity.data
        height = data.root_link_pos_w[:, 2] - self._env.scene.env_origins[:, 2]
        on_floor = height < self.radius + self.cfg.rolling_margin
        speed = torch.linalg.vector_norm(self.velocity[:, :2], dim=-1)
        slowed = (1.0 - self.cfg.rolling_deceleration * dt / speed.clamp_min(1e-6)).clamp(0.0, 1.0)
        keep = torch.where(on_floor, slowed, 1.0).unsqueeze(-1)
        linear = data.root_link_lin_vel_w.clone()
        linear[:, :2] *= keep
        # 미끄러지지 않고 구르려면 회전도 같은 비율로 줄어야 한다.
        velocity = torch.cat((linear, data.root_link_ang_vel_w * keep), dim=-1)
        self._entity.write_root_link_velocity_to_sim(velocity)
        self.velocity = torch.cat((self.velocity[:, :2] * keep, self.velocity[:, 2:]), dim=-1)
        lost = height < self.cfg.lost_height
        self.park(lost.nonzero(as_tuple=False).flatten())

    def place(self, env_ids: torch.Tensor, position: torch.Tensor, velocity: torch.Tensor) -> None:
        """공 중심을 ``position``(world x, y, z)에 놓고 ``velocity``(m/s)로 보낸다. 각각 ``(n, 3)``이다.

        받은 위치에 그대로 놓는다. 지형 칸의 높이에서 ``placing_height`` 이하인 공은 바닥의 공이어서,
        미끄러지지 않게 굴러가는 방향에 맞춰 돌려 준다. 그보다 높은 공은 뜬 공이어서 돌리지 않는다.
        """
        if len(env_ids) == 0:
            return
        floor = self._env.scene.env_origins[env_ids, 2]
        on_floor = position[:, 2] <= floor + self.cfg.placing_height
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
        self.parked[env_ids] = False

    def park(self, env_ids: torch.Tensor) -> None:
        """공을 지형 칸의 모서리로 치우고 ``parked``로 표시한다. 요철 지형에서는 조금 위에서 떨어뜨린다."""
        if len(env_ids) == 0:
            return
        origins = self._env.scene.env_origins[env_ids]
        corner = origins[:, :2] + self.cfg.parking_offset
        position = torch.cat((corner, origins[:, 2:] + self._parking_height), dim=-1)
        self.place(env_ids, position, torch.zeros_like(position))
        self.parked[env_ids] = True
