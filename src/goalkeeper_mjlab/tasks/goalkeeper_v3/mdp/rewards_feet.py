"""발과 걸음 보상(docs/PLAN_V3.md 7.2절). B-Human K1 걷기(``envs/t1.py``)의 식을 옮겼다.

"기준 속도"는 명령의 앞 세 값으로, 공까지의 거리와 킥 방향으로 정한다(``command.py``). B-Human의 속도
명령과 같은 자리에 쓴다. 발은 항상 ``[왼발, 오른발]`` 순서이고, 왼발은 위상 0.25, 오른발은 0.75를 중심으로
든다. 막는 순간(``rewards_keeper.blocking_moment``)에는 발을 드는 두 보상이 0이다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from .rewards_keeper import blocking_moment
from .state import LANDING_NEW_WEIGHT, FeetLanding, feet_contact_mask, yaw_from_quat

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg


def _feet_raw_rel(asset: Entity, foot_body_ids: list[int]) -> torch.Tensor:
    """몸통을 기준으로 두 발이 도는 각도 ``[왼발, 오른발]``."""
    foot_quat_w = asset.data.body_link_quat_w[:, foot_body_ids]
    base_yaw = yaw_from_quat(asset.data.root_link_quat_w).unsqueeze(-1)
    foot_yaw = yaw_from_quat(foot_quat_w)
    return wrap_to_pi(foot_yaw - base_yaw)


def _swing_phase(env, command_name: str, swing_period: float) -> torch.Tensor:
    """지금 들고 있어야 하는 발 ``[왼발, 오른발]``."""
    phase = env.command_manager.get_term(command_name).gait_process
    return (phase.unsqueeze(-1) - phase.new_tensor((0.25, 0.75))).abs() < 0.5 * swing_period


def feet_swing(
    env,
    command_name: str,
    sensor_name: str,
    swing_period: float,
    threshold: float,
    slow_speed: float,
    fast_speed: float,
    fast_reduction: float,
) -> torch.Tensor:
    """들 차례인 발이 실제로 땅에서 떨어져 있으면 준다. 막는 순간에는 0이다 [v1].

    기준 속도가 ``slow_speed`` 이하면 그대로, ``fast_speed`` 이상이면 ``fast_reduction``만큼 줄인다.
    기준 속도는 공까지의 거리로 정하므로, 공이 0.25 m보다 멀면 늘 줄인 값(3.0 → 0.75)이다.
    """
    airborne = ~feet_contact_mask(env, sensor_name, threshold)
    swinging = (_swing_phase(env, command_name, swing_period) & airborne).float().sum(dim=-1)
    command = env.command_manager.get_command(command_name)
    speed = torch.linalg.vector_norm(command[:, :3], dim=-1)
    fast = ((speed - slow_speed) / (fast_speed - slow_speed)).clamp(0.0, 1.0)
    reward = swinging * (1.0 - fast_reduction * fast)
    return torch.where(blocking_moment(env, command_name), 0.0, reward)


def feet_height(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    swing_period: float,
    min_height: float,
    sensitivity: float = 0.0005,
) -> torch.Tensor:
    """들 차례인 발이 다른 발보다 ``min_height``만큼 높지 않으면 준다. 막는 순간에는 0이다 [v1].

    모자란 높이 ``x``(m)에 ``1 - exp(-x^2 / sensitivity)``를 준다(3 cm 모자라면 0.83). 공을 차거나
    막을 때는 발을 높이 들어도 되므로 낮은 쪽만 본다.
    """
    height = env.scene[asset_cfg.name].data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    too_low = (min_height - (height - height.flip(-1))).clamp_min(0.0)
    penalty = 1.0 - torch.exp(-too_low.square() / sensitivity)
    penalty = (penalty * _swing_phase(env, command_name, swing_period)).sum(dim=-1)
    return torch.where(blocking_moment(env, command_name), 0.0, penalty)


class LandingSpeedPenalty:
    """발이 땅에 닿는 순간, 내려오던 속도(m/s)만큼 준다. 쿵 내딛는 것을 줄인다.

    닿은 순간의 속도는 이미 0에 가까우므로, 직전까지의 속도를 부드럽게 기억해 둔 값을 쓴다.
    속도를 기억하고 착지를 찾는 일은 ``state.FeetLanding``이 한다. 점프 착지 벌점
    (``rewards_keeper.JumpLandingPenalty``)도 같은 것을 쓴다.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        """발마다 기억할 속도와 직전 접촉 여부를 준비한다."""
        del cfg
        self._feet = FeetLanding(env)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        sensor_name: str = "feet_ground",
        threshold: float = 1.0,
        new_weight: float = LANDING_NEW_WEIGHT,
    ) -> torch.Tensor:
        """이번 step에 땅에 닿은 발의 하강 속도를 더한다. ``new_weight``는 B-Human 값이다."""
        velocity = env.scene[asset_cfg.name].data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2]
        # 이번 step의 속도를 먼저 섞고, 그 값으로 착지의 세기를 잰다.
        self._feet.remember(velocity, new_weight)
        landed = self._feet.landed(env, sensor_name, threshold)
        return (landed * self._feet.falling_speed.clamp_min(0.0)).sum(dim=-1)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """새 episode의 첫 접촉은 착지로 세지 않는다."""
        self._feet.reset(env_ids)


def feet_slip(
    env,
    asset_cfg: SceneEntityCfg,
    sensor_name: str = "feet_ground",
    threshold: float = 1.0,
):
    """땅에 닿은 발이 미끄러지는 속도의 제곱합."""
    asset: Entity = env.scene[asset_cfg.name]
    feet_contact = feet_contact_mask(env, sensor_name, threshold)
    # 속도는 발의 무게중심 기준이다(JY 걷기와 같음).
    foot_vel_xy = asset.data.body_com_lin_vel_w[:, asset_cfg.body_ids, :2]
    slip = foot_vel_xy.square().sum(dim=-1)
    return (slip * feet_contact.float()).sum(dim=1)


def feet_distance(env, asset_cfg: SceneEntityCfg, min_distance: float) -> torch.Tensor:
    """두 발의 좌우 간격이 ``min_distance``보다 좁은 만큼(m, 최대 0.1 m) 준다.

    너무 좁을 때만 있으므로 옆으로 크게 뻗는 발을 막지 않는다.
    """
    asset: Entity = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]
    yaw = yaw_from_quat(asset.data.root_link_quat_w)
    dx, dy = (feet[:, 0] - feet[:, 1]).unbind(-1)
    sideways = torch.cos(yaw) * dy - torch.sin(yaw) * dx
    return (min_distance - sideways.abs()).clamp(0.0, 0.1)


def feet_yaw_diff(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """두 발이 서로 다른 방향을 보는 정도의 제곱."""
    left, right = _feet_raw_rel(env.scene[asset_cfg.name], asset_cfg.body_ids).unbind(-1)
    return wrap_to_pi(right - left).square()


def feet_yaw_mean(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """두 발의 평균 방향이 몸통 방향과 다른 정도의 제곱."""
    left, right = _feet_raw_rel(env.scene[asset_cfg.name], asset_cfg.body_ids).unbind(-1)
    return (left + 0.5 * wrap_to_pi(right - left)).square()


def feet_roll_l2(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """두 발의 roll 각도 제곱합."""
    asset: Entity = env.scene[asset_cfg.name]
    qw, qx, qy, qz = asset.data.body_link_quat_w[:, asset_cfg.body_ids].unbind(dim=-1)
    roll = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    return roll.square().sum(dim=1)


def gait_frequency_excess(env, action_name: str = "gait_frequency") -> torch.Tensor:
    """정책이 고른 박자가 1.0~2.0 Hz를 벗어난 크기(Hz)."""
    return env.action_manager.get_term(action_name).excess
