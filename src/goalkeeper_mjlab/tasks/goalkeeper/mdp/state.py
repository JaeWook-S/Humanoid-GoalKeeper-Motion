"""발밑 땅을 읽는 공용 계산: 땅 높이, 땅에 닿은 부위, 발의 착지.

땅 높이는 몸통 높이 보상, 넘어짐 판단, critic이 함께 쓴다. 지형 전체의 바깥으로 나간 로봇은 발밑에
땅이 없다. 오류를 내면 학습 전체가 멈추므로, 높이는 시작한 칸의 높이로 두고 ``off_terrain``으로
표시한다. 종료 조건 ``left_terrain``이 그 로봇의 episode만 끝낸다.

접촉(``contact_mask``, ``feet_contact_mask``)과 착지(``FeetLanding``)는 보상 파일 ``rewards_body``,
``rewards_feet``, ``rewards_keeper``가 함께 쓴다. "이 발이 땅에 닿았다"의 기준이 파일마다 달라지지
않게 여기에 한 번만 둔다. 이 파일은 보상 파일을 import하지 않으므로 세 파일 모두 가져다 쓸 수 있다.
학습 중에 남기는 걷기 지표(``goal_command.py``가 재고 ``metrics.py``가 평균한다)도 같은 착지를 쓴다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor.raycast_sensor import GridPatternCfg

if TYPE_CHECKING:
    import mujoco
    from mjlab.envs import ManagerBasedRlEnv

# [B] 발의 위아래 속도를 부드럽게 기억할 때 새 값에 주는 비중. 걷기의 착지 벌점이 쓴다.
LANDING_NEW_WEIGHT = 0.3


@dataclass
class HeightScanPatternCfg(GridPatternCfg):
    """몸통 20 m 위에서 아래로 쏘는 높이 측정 격자."""

    height_offset: float = 20.0

    def generate_rays(
        self, mj_model: mujoco.MjModel | None, device: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """격자의 시작점을 ``height_offset``만큼 위로 올린다."""
        starts, directions = super().generate_rays(mj_model, device)
        # 센서를 몸통 위 20 m에 직접 달면 몸이 기울 때 함께 흔들린다. 시작점만 위로 올린다.
        starts[:, 2] += self.height_offset
        return starts, directions


def _ground_hits(
    env: ManagerBasedRlEnv, sensor_cfg: SceneEntityCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    """광선마다 맞은 높이와, 실제로 땅에 맞았는지를 돌려준다."""
    data = env.scene.sensors[sensor_cfg.name].data
    heights = data.hit_pos_w[..., 2]
    return heights, (data.distances >= 0) & torch.isfinite(heights)


def off_terrain(env: ManagerBasedRlEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """발밑에 땅이 전혀 없는 로봇 ``(N,)``. 지형 전체의 바깥으로 나간 경우이다."""
    _, valid = _ground_hits(env, sensor_cfg)
    return ~valid.any(dim=1)


def terrain_height(
    env: ManagerBasedRlEnv, sensor_cfg: SceneEntityCfg | None = None
) -> torch.Tensor:
    """몸통 아래 0.3 x 0.3 m 땅의 평균 높이 ``(N, 1)``. 센서가 없으면 평지로 본다.

    발밑에 땅이 없는 로봇은 시작한 지형 칸의 높이를 돌려준다.
    """
    if sensor_cfg is None:
        return torch.zeros((env.num_envs, 1), device=env.device)
    heights, valid = _ground_hits(env, sensor_cfg)
    counts = valid.sum(dim=1, keepdim=True)
    # 땅에 맞지 않은 광선은 출발점을 돌려주므로 평균에서 뺀다.
    height = torch.where(valid, heights, 0.0).sum(dim=1, keepdim=True) / counts.clamp_min(1)
    missed = counts == 0
    if torch.any(missed):
        height = torch.where(missed, env.scene.env_origins[:, 2:3], height)
    return height


# --- 접촉과 착지 ----------------------------------------------------------------------------


def contact_mask(env, sensor_name: str, threshold: float) -> torch.Tensor:
    """부위마다 최근 세 physics step 안에 ``threshold``(N)보다 세게 닿았는지 본다."""
    sensor = env.scene.sensors[sensor_name]
    history = sensor.data.force_history
    if history is None:
        raise ValueError(f"{sensor_name} requires force history and history_length=3")
    # [환경, 부위, 최근 step, xyz]에서 최근 step 중 가장 큰 힘을 본다.
    return torch.linalg.vector_norm(history, dim=-1).amax(dim=-1) > threshold


def feet_contact_mask(env, sensor_name: str, threshold: float) -> torch.Tensor:
    """``[왼발, 오른발]`` 순서로 땅에 닿았는지 본다."""
    sensor = env.scene.sensors[sensor_name]
    names = [name.rsplit("/", 1)[-1] for name in sensor.primary_names]
    wanted = ("left_foot_link", "right_foot_link")
    if len(names) != 2 or set(names) != set(wanted):
        raise ValueError(f"{sensor_name} must measure exactly the two foot bodies, got {names}")
    # 센서의 발 순서는 모델에 따라 다를 수 있으므로 이름으로 [왼발, 오른발]을 맞춘다.
    order = [names.index(name) for name in wanted]
    return contact_mask(env, sensor_name, threshold)[:, order]


class FeetLanding:
    """두 발 ``[왼발, 오른발]``의 착지를 찾는 기억. 착지 벌점들과 걷기 지표가 하나씩 가진다.

    땅에서 떨어져 있던 발이 닿은 step을 착지로 본다(``landed``). 발이 땅에 닿은 것을 아는 step에는
    발이 이미 느려져 있으므로, 착지의 세기는 매 step 적어 둔 발의 위아래 속도(``remember``)로 잰다.
    적어 둔 속도는 두 가지로 읽을 수 있다.

    - ``falling_speed``: 부드럽게 기억한 하강 속도 [v3]. 걷기의 착지 벌점이 쓴다. 자유 낙하처럼
      빨라지는 발은 약 0.5 m/s 늦게 따라간다.
    - ``last_falling_speed``: 가장 최근에 적은 step의 하강 속도 그대로. 점프 착지 벌점이 쓴다.

    매 step 두 함수를 한 번씩 부른다. 어느 쪽을 먼저 부르는지는 벌점이 정한다: ``remember``가
    먼저면 닿은 step의 속도까지 들어간 값을, ``landed``가 먼저면 닿기 직전 step까지의 값을 읽는다.

    두 함수에 ``rows``(볼 로봇 ``(N,)``)를 주면 나머지 로봇의 기억은 그대로 둔다. 시간이 흐르지 않은
    로봇이 섞인 갱신에서 부를 때 쓴다(걷기 지표, ``goal_command.py``).
    """

    def __init__(self, env: ManagerBasedRlEnv) -> None:
        """발마다 기억할 속도와 직전 접촉 여부를 준비한다. 두 발이 땅에 닿은 채로 시작한다."""
        self._velocity = torch.zeros((env.num_envs, 2), device=env.device)
        self._last_velocity = torch.zeros((env.num_envs, 2), device=env.device)
        self._was_touching = torch.ones((env.num_envs, 2), dtype=torch.bool, device=env.device)

    @property
    def falling_speed(self) -> torch.Tensor:
        """부드럽게 기억해 둔 하강 속도 ``(N, 2)``(m/s). 발이 올라가는 중이면 음수이다."""
        return -self._velocity

    @property
    def last_falling_speed(self) -> torch.Tensor:
        """가장 최근에 ``remember``로 적은 step의 하강 속도 그대로 ``(N, 2)``(m/s). 섞지 않은 값이다.

        이번 step의 ``remember``를 부르기 전에 읽으면 직전 step의 속도이다. 발이 올라가는 중이면
        음수이다.
        """
        return -self._last_velocity

    def remember(
        self,
        vertical_velocity: torch.Tensor,
        new_weight: float = LANDING_NEW_WEIGHT,
        rows: torch.Tensor | None = None,
    ) -> None:
        """이번 step의 발 위아래 속도 ``(N, 2)``(m/s, 위가 +)를 적는다.

        부드럽게 기억하는 값에는 ``new_weight``의 비중으로 섞고, 그대로의 값도 따로 적어 둔다.
        ``rows``(bool ``(N,)``)를 주면 True인 로봇의 것만 적는다.
        """
        velocity = new_weight * vertical_velocity + (1.0 - new_weight) * self._velocity
        last_velocity = vertical_velocity.clone()
        if rows is not None:
            velocity = torch.where(rows.unsqueeze(-1), velocity, self._velocity)
            last_velocity = torch.where(rows.unsqueeze(-1), last_velocity, self._last_velocity)
        self._velocity, self._last_velocity = velocity, last_velocity

    def landed(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        threshold: float,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """이번 step에 땅에 닿은 발 ``(N, 2)``. 직전 step에는 떨어져 있던 발이다.

        부를 때마다 직전 접촉을 새로 적으므로 한 step에 한 번만 부른다. ``rows``(bool ``(N,)``)를
        주면 True인 로봇만 본다. 나머지 로봇은 착지가 아니고, 적어 둔 직전 접촉도 그대로이다.
        """
        touching = feet_contact_mask(env, sensor_name, threshold)
        if rows is not None:
            touching = torch.where(rows.unsqueeze(-1), touching, self._was_touching)
        landed = touching & ~self._was_touching
        self._was_touching = touching
        return landed

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """새 episode의 첫 접촉은 착지로 세지 않는다. 기억한 속도도 지운다."""
        ids = slice(None) if env_ids is None else env_ids
        self._velocity[ids] = 0.0
        self._last_velocity[ids] = 0.0
        self._was_touching[ids] = True
