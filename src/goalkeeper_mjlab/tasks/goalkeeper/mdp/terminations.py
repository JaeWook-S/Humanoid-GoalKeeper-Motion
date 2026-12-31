"""Episode를 끝내는 조건: 시간 초과, 넘어짐(낮은 몸통, 큰 기울기), 비정상 속도, 지형 밖으로 나감."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .observations import base_height
from .state import off_terrain

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def time_out(env: ManagerBasedRlEnv) -> torch.Tensor:
    """정해진 시간(30초)을 끝까지 버틴 경우."""
    return env.episode_length_buf >= env.max_episode_length


def root_height_below_minimum(
    env: ManagerBasedRlEnv,
    minimum_height: float,
    asset_cfg: SceneEntityCfg = _ROBOT,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """몸통이 발밑 땅에서 ``minimum_height``보다 낮아지면 넘어진 것으로 본다.

    아래쪽만 본다. 점프해서 높이 뜬 로봇은 끝내지 않는다.
    """
    return base_height(env, asset_cfg, sensor_cfg).squeeze(-1) < minimum_height


def tilted(
    env: ManagerBasedRlEnv,
    max_tilt: float = math.radians(60),
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> torch.Tensor:
    """몸통이 똑바로 선 자세에서 ``max_tilt``(rad)보다 더 기울면 넘어진 것으로 본다 [제안].

    기울기는 몸통의 위쪽과 world의 위쪽 사이의 각도이다. 앞뒤와 좌우를 가리지 않는다.
    """
    gravity = env.scene[asset_cfg.name].data.projected_gravity_b
    # 몸통 기준 중력 방향의 z 성분은 -cos(기울기)이다. 반올림으로 ±1을 넘으면 acos가 NaN이 된다.
    return torch.acos((-gravity[:, 2]).clamp(-1.0, 1.0)) > max_tilt


def root_velocity_above_threshold(
    env: ManagerBasedRlEnv, max_velocity_square: float, asset_cfg: SceneEntityCfg = _ROBOT
) -> torch.Tensor:
    """시뮬레이션이 튀어 몸통이 비정상적으로 빨라진 경우."""
    asset = env.scene[asset_cfg.name]
    # 이동 속도와 회전 속도의 제곱을 모두 더해 비교한다.
    return (
        asset.data.root_com_lin_vel_b.square().sum(-1)
        + asset.data.root_com_ang_vel_b.square().sum(-1)
    ) > max_velocity_square


def robot_left_terrain(env: ManagerBasedRlEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """로봇이 지형 전체의 바깥으로 나가 발밑에 땅이 없는 경우. 넘어진 것과 같이 처리한다."""
    return off_terrain(env, sensor_cfg)
