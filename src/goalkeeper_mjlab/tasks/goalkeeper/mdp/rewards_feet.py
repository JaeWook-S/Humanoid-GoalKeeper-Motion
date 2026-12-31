"""발과 걸음 보상. B-Human K1 걷기(``envs/t1.py``)의 식을 옮겼다.

"기준 속도"는 ``goal_tracking.desired_velocity``가 남은 거리로 정한 값이다. B-Human의 속도 명령과
같은 자리에 쓴다. 발은 항상 ``[왼발, 오른발]`` 순서이고, 왼발은 위상 0.25, 오른발은 0.75를 중심으로 든다.

골키퍼 신호가 1일 때 바뀌는 항목(DESIGN.md 8.2절의 표)은 ``rewards_keeper.py``의 조건 함수로 정한다:
``feet_swing``과 ``feet_height``(막는 순간에는 0), ``feet_distance``와 ``feet_yaw_*``(0.25배).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .rewards_keeper import blocking_moment, keeper_share
from .state import LANDING_NEW_WEIGHT, FeetLanding

# 발 접촉의 기준은 ``state.py``에 한 번만 있다. 이 파일에서 쓰던 이름으로 가져온다.
from .state import feet_contact_mask as _feet_contact_mask

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """각도를 ``[-pi, pi)``로 바꾼다."""
    return (angle + torch.pi) % (2.0 * torch.pi) - torch.pi


def _yaw_from_quat_wxyz(quat: torch.Tensor) -> torch.Tensor:
    """quaternion에서 yaw를 구한다."""
    qw, qx, qy, qz = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def _roll_pitch_from_quat_wxyz(quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """quaternion에서 roll과 pitch를 구한다."""
    qw, qx, qy, qz = quat.unbind(dim=-1)
    roll = torch.atan2(2.0 * (qw * qx + qy * qz), 1.0 - 2.0 * (qx * qx + qy * qy))
    pitch = torch.asin(torch.clamp(2.0 * (qw * qy - qz * qx), -1.0, 1.0))
    return (roll, pitch)


def _feet_raw_rel(asset: Entity, foot_body_ids: list[int]) -> torch.Tensor:
    """몸통을 기준으로 두 발이 도는 각도 ``[왼발, 오른발]``."""
    foot_quat_w = asset.data.body_link_quat_w[:, foot_body_ids]
    base_yaw = _yaw_from_quat_wxyz(asset.data.root_link_quat_w).unsqueeze(-1)
    foot_yaw = _yaw_from_quat_wxyz(foot_quat_w)
    return _wrap_to_pi(foot_yaw - base_yaw)


def _desired_speed(env, command_name: str) -> torch.Tensor:
    """기준 속도 ``[vx, vy, yaw rate]``의 크기. B-Human과 같이 세 값을 그대로 합친다."""
    return torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :3], dim=-1)


def _swing_phase(env, command_name: str, swing_period: float) -> torch.Tensor:
    """지금 들고 있어야 하는 발 ``[왼발, 오른발]``. 서 있으면 둘 다 False이다."""
    term = env.command_manager.get_term(command_name)
    centers = term.gait_process.new_tensor((0.25, 0.75))
    in_window = (term.gait_process.unsqueeze(-1) - centers).abs() < 0.5 * swing_period
    return in_window & (term.gait_frequency > 1e-8).unsqueeze(-1)


def feet_swing(
    env,
    command_name: str,
    sensor_name: str = "feet_ground",
    swing_period: float = 0.2,
    threshold: float = 1.0,
    slow_speed: float = 0.2,
    fast_speed: float = 1.0,
    fast_reduction: float = 0.75,
) -> torch.Tensor:
    """들 차례인 발이 실제로 땅에서 떨어져 있으면 준다. 빨리 걸을수록 줄인다.

    기준 속도가 ``slow_speed`` 이하면 그대로, ``fast_speed`` 이상이면 ``fast_reduction``만큼
    줄인다(3.0 → 0.75). 줄이는 정도는 학습이 진행되면서 0에서 1로 커진다. 걷는 법을 익힌 뒤에는
    발을 드는 것보다 목표로 가는 것을 더 중요하게 만들기 위해서다. 신호 1에서 공을 막는 순간
    (``blocking_moment``)에는 0이다. 막는 순간에 발을 들게 하면 안 된다 [제안].
    """
    airborne = ~_feet_contact_mask(env, sensor_name, threshold)
    swinging = (_swing_phase(env, command_name, swing_period) & airborne).float().sum(dim=-1)
    speed = _desired_speed(env, command_name)
    fast = ((speed - slow_speed) / (fast_speed - slow_speed)).clamp(0.0, 1.0)
    stage = env.command_manager.get_term(command_name).stage
    reward = swinging * (1.0 - stage.swing_reduction * fast_reduction * fast)
    return torch.where(blocking_moment(env, command_name), 0.0, reward)


def feet_height(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    swing_period: float = 0.2,
    min_height: float = 0.03,
    max_height: float = 0.07,
    sensitivity: float = 0.0005,
) -> torch.Tensor:
    """들 차례인 발이 다른 발보다 ``min_height``~``max_height``만큼 높지 않으면 준다. 속도와 상관없이 본다.

    그 범위 안이면 0이고, 벗어난 양 ``x``(m)에 ``1 - exp(-x^2 / sensitivity)``를 준다(3 cm 벗어나면
    0.83). ``feet_swing``은 발이 떨어지기만 하면 점수를 주고 빨리 걸을 때는 줄어들기 때문에, 발을
    얼마나 높이 드는지는 이 벌점이 맡는다. 신호가 1이면 낮은 쪽만 본다. 공을 차거나 막을 때는 발을
    높이 들어도 된다. 3~7 cm(DESIGN.md 8.3절)와 신호 1의 규칙은 v2에서 사용자가 승인한 것이다.
    신호 1에서 공을 막는 순간(``blocking_moment``)에는 낮은 쪽도 보지 않아 0이다 [제안].
    """
    height = env.scene[asset_cfg.name].data.body_link_pos_w[:, asset_cfg.body_ids, 2]
    above_other = height - height.flip(-1)
    too_low = (min_height - above_other).clamp_min(0.0)
    too_high = (above_other - max_height).clamp_min(0.0)
    signal = env.command_manager.get_term(command_name).keeper.active
    too_high = torch.where(signal.unsqueeze(-1), 0.0, too_high)
    # 한 발이 낮으면서 높을 수는 없으므로 둘 중 하나만 0이 아니다.
    penalty = 1.0 - torch.exp(-(too_low + too_high).square() / sensitivity)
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
    feet_contact = _feet_contact_mask(env, sensor_name, threshold)
    # 속도는 발의 무게중심 기준이다(JY 걷기와 같음).
    foot_vel_xy = asset.data.body_com_lin_vel_w[:, asset_cfg.body_ids, :2]
    slip = foot_vel_xy.square().sum(dim=-1)
    return (slip * feet_contact.float()).sum(dim=1)


def _feet_gap(env, asset_cfg: SceneEntityCfg) -> tuple[torch.Tensor, torch.Tensor]:
    """몸통이 보는 방향을 기준으로 왼발이 오른발보다 ``(앞으로, 왼쪽으로)`` 떨어진 거리(m)."""
    asset: Entity = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]
    yaw = _yaw_from_quat_wxyz(asset.data.root_link_quat_w)
    dx, dy = (feet[:, 0] - feet[:, 1]).unbind(-1)
    forward = torch.cos(yaw) * dx + torch.sin(yaw) * dy
    sideways = torch.cos(yaw) * dy - torch.sin(yaw) * dx
    return forward, sideways


def feet_distance(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    min_distance: float = 0.192,
    kick_share: float = 0.25,
) -> torch.Tensor:
    """걸을 때 두 발의 좌우 간격이 ``min_distance``보다 좁은 만큼(최대 0.1 m) 준다.

    B-Human은 서 있을 때 15.4 cm보다 넓으면 벌점을 주지만, K1은 다리를 곧게 펴면 19.2 cm이다. 그
    부분은 쓰지 않고, 서 있을 때의 발 위치는 ``feet_standing_x``, ``feet_standing_y``로 맞춘다.
    신호가 1이면 ``kick_share``배이다. 발을 돌려 걷어내는 동작을 막지 않게 한다 [v3].
    """
    _, sideways = _feet_gap(env, asset_cfg)
    walking = (_desired_speed(env, command_name) / 0.1).clamp_max(1.0)
    narrow = walking * (min_distance - sideways.abs()).clamp(0.0, 0.1)
    return narrow * keeper_share(env, command_name, kick_share)


def feet_standing_x(
    env, command_name: str, asset_cfg: SceneEntityCfg, max_error: float = 0.1
) -> torch.Tensor:
    """서 있을 때 한 발이 다른 발보다 앞에 있는 거리(m). 두 발을 나란히 놓게 한다."""
    forward, _ = _feet_gap(env, asset_cfg)
    standing = env.command_manager.get_term(command_name).arrived.float()
    return standing * forward.abs().clamp_max(max_error)


def feet_standing_y(
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    target_distance: float = 0.192,
    max_error: float = 0.1,
) -> torch.Tensor:
    """서 있을 때 두 발의 좌우 간격이 ``target_distance``와 다른 거리(m).

    position_walk의 ``feet_offset_y``에서 서 있을 때만 가져왔다. 이 보상이 없으면 정책이 발을 넓게
    벌리고 좌우가 어긋난 자세로 서서, 몸이 한쪽으로 천천히 돌아간다.
    """
    _, sideways = _feet_gap(env, asset_cfg)
    standing = env.command_manager.get_term(command_name).arrived.float()
    return standing * (sideways - target_distance).abs().clamp_max(max_error)


def feet_yaw_diff(
    env, command_name: str, asset_cfg: SceneEntityCfg, kick_share: float = 0.25
) -> torch.Tensor:
    """두 발이 서로 다른 방향을 보는 정도의 제곱. 신호가 1이면 ``kick_share``배이다 [v3]."""
    left, right = _feet_raw_rel(env.scene[asset_cfg.name], asset_cfg.body_ids).unbind(-1)
    return _wrap_to_pi(right - left).square() * keeper_share(env, command_name, kick_share)


def feet_yaw_mean(
    env, command_name: str, asset_cfg: SceneEntityCfg, kick_share: float = 0.25
) -> torch.Tensor:
    """두 발의 평균 방향이 몸통 방향과 다른 정도의 제곱. 신호가 1이면 ``kick_share``배이다 [v3]."""
    left, right = _feet_raw_rel(env.scene[asset_cfg.name], asset_cfg.body_ids).unbind(-1)
    mean = left + 0.5 * _wrap_to_pi(right - left)
    return mean.square() * keeper_share(env, command_name, kick_share)


def feet_roll_l2(env, asset_cfg: SceneEntityCfg):
    """두 발의 roll 각도 제곱합."""
    asset: Entity = env.scene[asset_cfg.name]
    roll, _ = _roll_pitch_from_quat_wxyz(asset.data.body_link_quat_w[:, asset_cfg.body_ids])
    return torch.sum(torch.square(_wrap_to_pi(roll)), dim=1)


def gait_frequency_excess(env, action_name: str = "gait_frequency") -> torch.Tensor:
    """정책이 고른 박자가 1.0~2.0 Hz를 벗어난 크기(Hz)."""
    return env.action_manager.get_term(action_name).excess
