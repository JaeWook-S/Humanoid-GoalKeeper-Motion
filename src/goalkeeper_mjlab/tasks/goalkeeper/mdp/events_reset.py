"""Episode를 시작할 때 로봇의 위치, 속도, 관절 상태와 공의 자리를 정하는 함수."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from .events_robot import all_env_ids

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")


def reset_base(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    position_range: float = 0.0,
    random_heading: bool = False,
    horizontal_speed_std: float = 0.0,
    vertical_speed_std: float = 0.0,
    angular_speed_std: float = 0.0,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """시작 자리 근처에 무작위 방향으로 놓고, 이미 움직이고 기울어지는 중인 속도를 준다.

    속도는 평균 0인 정규분포이다. 세 축으로 도는 채 시작하므로 넘어지려는 몸을 바로잡는
    경험이 많아진다(B-Human).
    """
    asset = env.scene[asset_cfg.name]
    ids = all_env_ids(env, env_ids)
    root = asset.data.default_root_state[ids].clone()
    count = len(ids)
    position = root[:, :3] + env.scene.env_origins[ids]
    position[:, :2] += position_range * (2.0 * torch.rand((count, 2), device=env.device) - 1.0)
    zero = torch.zeros(count, device=env.device)
    yaw = zero.clone().uniform_(-math.pi, math.pi) if random_heading else zero
    orientation = quat_mul(root[:, 3:7], quat_from_euler_xyz(zero, zero, yaw))
    std = root.new_tensor(
        (horizontal_speed_std,) * 2 + (vertical_speed_std,) + (angular_speed_std,) * 3
    )
    velocity = root[:, 7:13] + std * torch.randn((count, 6), device=env.device)
    asset.write_root_link_pose_to_sim(torch.cat((position, orientation), -1), env_ids=ids)
    asset.write_root_com_velocity_to_sim(velocity, env_ids=ids)


def reset_joints(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    position_std: float = 0.0,
    velocity_range: float = 0.0,
) -> None:
    """기본 자세에서 정규분포로 벗어난 관절 각도와 작은 관절 속도로 시작한다.

    각도는 관절이 실제로 움직일 수 있는 범위 안으로 자른다.
    """
    asset = env.scene[asset_cfg.name]
    ids = all_env_ids(env, env_ids)
    joint_ids = asset_cfg.joint_ids
    if isinstance(joint_ids, list):
        joint_ids = torch.tensor(joint_ids, device=env.device, dtype=torch.long)
    position = asset.data.default_joint_pos[ids][:, joint_ids]
    position = position + position_std * torch.randn_like(position)
    limits = asset.data.joint_pos_limits[ids][:, joint_ids]
    position = torch.clamp(position, limits[..., 0], limits[..., 1])
    velocity = velocity_range * (2.0 * torch.rand_like(position) - 1.0)
    asset.write_joint_state_to_sim(position, velocity, joint_ids=joint_ids, env_ids=ids)


def park_ball(
    env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, command_name: str = "motion"
) -> None:
    """공을 지형 칸의 모서리로 치운다. 이벤트를 시작할 때 ``keeper_signal.py``가 다시 놓는다.

    치워 둔 공으로 표시되므로(``Ball.parked``), 그때 진행 중이던 이벤트는 판정 없이 끝난다.
    """
    env.command_manager.get_term(command_name).keeper.ball.park(all_env_ids(env, env_ids))
