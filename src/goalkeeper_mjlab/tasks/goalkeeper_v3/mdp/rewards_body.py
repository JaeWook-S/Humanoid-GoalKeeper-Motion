"""몸통과 관절 보상: 넘어짐, 자세, 마무리, 흔들림, 힘, 관절 한계(docs/PLAN_V3.md 7.2절).

대부분 B-Human K1 걷기와 position_walk의 식이다. 관절 항목은 팔까지 20관절을 모두 더한다. 공이 올 때
꺼지는 항목은 ``rewards_keeper.py``의 조건 함수로 정한다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp as builtin_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

from .rewards_keeper import (
    front_fast_soon,
    ground_ball_soon,
    high_ball_coming,
    upper_ball_coming,
)
from .state import contact_mask

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg

_ROBOT_CFG = SceneEntityCfg("robot")


def fall(env) -> torch.Tensor:
    """넘어진 순간 한 번만 준다. 가중치가 그대로 한 번 넘어질 때의 점수가 된다.

    환경은 모든 보상에 step 시간(0.02초)을 곱한다. 넘어짐은 시간과 상관없는 한 번의 사건이므로
    미리 그 시간으로 나눈다.
    """
    return env.termination_manager.terminated.float() / env.step_dt


def base_height_l2(
    env, command_name: str, target_height: float, asset_cfg: SceneEntityCfg = _ROBOT_CFG
) -> torch.Tensor:
    """몸통 높이가 바닥에서 ``target_height``(m)와 다른 만큼의 제곱.

    땅볼이 로봇 면에 1초 안에 올 때와 높은 공이 올 때는 0이다. 무릎을 깊게 굽히거나 뛰어서 막아야
    한다 [제안].
    """
    height = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2]
    free = ground_ball_soon(env, command_name) | high_ball_coming(env, command_name)
    return torch.where(free, 0.0, torch.square(height - target_height))


def projected_gravity_l2(
    env, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT_CFG
) -> torch.Tensor:
    """몸통이 기운 정도의 제곱. 걷어내려고 공에 닿은 뒤에는 두 배로 세어 균형을 빨리 되찾게 한다 [B].

    두 배인 동안은 ``Keeper.following_through``가 정한다. 오는 공을 막은 것만으로는 켜지지 않는다.
    """
    asset: Entity = env.scene[asset_cfg.name]
    tilt = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    kicking = env.command_manager.get_term(command_name).keeper.following_through
    return tilt * (1.0 + kicking.float())


def settle(
    env, command_name: str, speed_scale: float, asset_cfg: SceneEntityCfg = _ROBOT_CFG
) -> torch.Tensor:
    """마무리 1초 동안 몸통이 멈춰 있는 정도 ``exp(-(속도 / speed_scale)^2)`` [제안].

    걷는 정책이 이어받을 수 있는 자세로 끝내게 한다. 속도는 몸통 무게중심의 세 축 이동 속도이다.
    """
    asset: Entity = env.scene[asset_cfg.name]
    speed = asset.data.root_com_lin_vel_b.square().sum(dim=-1) / speed_scale**2
    settling = env.command_manager.get_term(command_name).keeper.settling
    return torch.where(settling, torch.exp(-speed), 0.0)


def face_kick(env, command_name: str, max_angle: float) -> torch.Tensor:
    """몸이 걷어낼 방향에서 ``max_angle``(rad)보다 더 돌아간 만큼의 제곱 [제안]."""
    turned = env.command_manager.get_term(command_name).keeper.theta.abs()
    return (turned - max_angle).clamp_min(0.0).square()


class ArmPosturePenalty:
    """팔 여덟 관절이 기본 자세에서 벗어난 정도. 빨리 걸을수록 많이 움직여도 된다.

    출처: booster_mjlab ``upper_body_posture_penalty``. 팔에만 적용한다. 중간이나 높은 공이 오는
    동안은 0이다. 팔을 써서 막아야 한다 [v1].
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        """걸을 때와 빨리 걸을 때의 허용 폭을 관절 순서대로 저장한다."""
        asset_cfg = cfg.params["asset_cfg"]
        asset: Entity = env.scene[asset_cfg.name]
        self._joint_ids, joint_names = asset.find_joints(
            asset_cfg.joint_names, preserve_order=asset_cfg.preserve_order
        )
        # 관절별 허용 폭을 팔 관절 순서대로 한 번만 정리해 둔다.
        stds = []
        for regime in ("std_walking", "std_running"):
            _, _, values = resolve_matching_names_values(cfg.params[regime], joint_names)
            stds.append(torch.tensor(values, device=env.device, dtype=torch.float32))
        self._std_walking, self._std_running = stds

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        std_walking: dict[str, float],
        std_running: dict[str, float],
        running_threshold: float,
    ) -> torch.Tensor:
        """기준 속도에 맞는 허용 폭으로 나눈 오차의 제곱 평균을 돌려준다."""
        del std_walking, std_running  # 만들 때 이미 정리해 두었다.
        asset: Entity = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        # 실제 속도가 아니라 기준 속도(수평 속도 + 회전 속도)로 허용 폭을 고른다. 공이 0.25 m보다 멀면
        # 늘 빨리 걸을 때의 폭이다.
        speed = torch.linalg.vector_norm(command[:, :2], dim=1) + command[:, 2].abs()
        slow = (speed < running_threshold).unsqueeze(-1)
        std = torch.where(slow, self._std_walking, self._std_running)
        # 영점 랜덤화가 바꾼 기본 자세를 매번 읽어 action, 관측과 같은 기준을 쓴다.
        error = (
            asset.data.joint_pos[:, self._joint_ids]
            - asset.data.default_joint_pos[:, self._joint_ids]
        )
        free = upper_ball_coming(env, command_name)
        return torch.where(free, 0.0, torch.square(error / std).mean(dim=1))


def joint_torques_l2(env, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """관절 토크의 제곱합."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.qfrc_actuator[:, asset_cfg.joint_ids]), dim=1)


def torque_tiredness(env, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """토크가 모터 한계에 가까운 정도의 제곱합. 관절마다 최대 1이다."""
    asset: Entity = env.scene[asset_cfg.name]
    # 속도에 따라 줄어드는 순간 한계가 아니라 모터의 고정 한계로 나눈다. 한 번만 계산한다.
    limits = getattr(asset, "_reward_effort_limits", None)
    if limits is None:
        limits = torch.zeros(asset.num_joints, device=env.device)
        covered = torch.zeros(asset.num_joints, dtype=torch.bool, device=env.device)
        for actuator in asset.actuators:
            effort_limit = actuator.cfg.effort_limit
            if effort_limit is None or effort_limit <= 0.0:
                raise ValueError(
                    "Walking torque_tiredness requires positive actuator effort limits"
                )
            limits[actuator.target_ids] = float(effort_limit)
            covered[actuator.target_ids] = True
        if not torch.all(covered[asset_cfg.joint_ids]):
            raise ValueError("A policy joint has no actuator effort limit")
        asset._reward_effort_limits = limits
    selected_limits = limits[asset_cfg.joint_ids]
    torque_ratio = asset.data.qfrc_actuator[:, asset_cfg.joint_ids] / selected_limits.clamp_min(
        1e-6
    )
    return torch.square(torque_ratio).clamp_max(1.0).sum(dim=1)


def power_positive(env, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """모터가 밖으로 내는 일률(W)의 합."""
    asset: Entity = env.scene[asset_cfg.name]
    power = (
        asset.data.qfrc_actuator[:, asset_cfg.joint_ids]
        * asset.data.joint_vel[:, asset_cfg.joint_ids]
    )
    return torch.sum(power.clip(min=0.0), dim=1)


def lin_vel_z_l2(env, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """몸통 상하 속도의 제곱. 정면의 빠른 땅볼과 높은 공이 1초 안에 올 때는 0이다 [제안].

    그때만 빠르게 주저앉거나 뛰는 것을 허용한다.
    """
    asset: Entity = env.scene[asset_cfg.name]
    free = front_fast_soon(env, command_name) | high_ball_coming(env, command_name, within_s=1.0)
    return torch.where(free, 0.0, torch.square(asset.data.root_com_lin_vel_b[:, 2]))


def ang_vel_xy_l2(env, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """몸통이 앞뒤, 좌우로 흔들리는 속도의 제곱."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_com_ang_vel_b[:, :2]), dim=1)


def joint_vel_l2(env, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """관절 속도의 제곱합."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def joint_acc_l2(env, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """관절 가속도의 제곱합."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def root_acc_l2(
    env,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
    linear_sensor_name: str | None = None,
    angular_sensor_name: str | None = None,
):
    """몸통 가속도의 제곱. 쿵쿵 걷는 것을 줄인다."""
    # 속도 차이로 구하면 충격이 뭉개지므로, 매 physics step 재는 가속도 센서를 쓴다.
    linear_name = linear_sensor_name or f"{asset_cfg.name}/walk_trunk_lin_acc"
    angular_name = angular_sensor_name or f"{asset_cfg.name}/walk_trunk_ang_acc"
    linear = builtin_mdp.builtin_sensor(env, sensor_name=linear_name)
    angular = builtin_mdp.builtin_sensor(env, sensor_name=angular_name)
    # MuJoCo 가속도 센서는 서 있을 때 +g를 재므로 중력을 더해 실제 가속도로 바꾼다.
    linear = linear + linear.new_tensor(env.sim.mj_model.opt.gravity)
    return linear.square().sum(dim=-1) + angular.square().sum(dim=-1)


def action_rate_l2(env):
    """직전 출력과 달라진 정도의 제곱합. 박자까지 21개를 모두 본다."""
    # runner가 ±2로 자른 뒤의 정책 출력이다.
    return torch.sum(
        torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1
    )


def joint_pos_limits_count(env, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """실제 각도가 허용 범위의 90%를 벗어난 관절 수."""
    asset: Entity = env.scene[asset_cfg.name]
    joint_pos = asset.data.joint_pos[:, asset_cfg.joint_ids]
    limits = asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    lower = limits[..., 0]
    upper = limits[..., 1]
    return torch.sum(((joint_pos < lower) | (joint_pos > upper)).float(), dim=1)


def undesired_contacts(
    env,
    threshold: float,
    sensor_name: str = "nonfoot_ground",
    ball_sensor_name: str = "ball_robot",
):
    """발이 아닌 부위 중 무언가에 닿은 부위 수. 공이 로봇에 닿은 step은 세지 않는다.

    ``sensor_name``의 센서는 닿은 상대를 가리지 않아서 공과 닿은 것도 센다. 골키퍼는 정강이, 몸통,
    팔로 공을 막아야 하므로, 공이 로봇에 닿은 step은 0이다 [v1].
    """
    ball = contact_mask(env, ball_sensor_name, 0.0).any(dim=1)
    return contact_mask(env, sensor_name, threshold).sum(dim=1) * ~ball


def joint_target_limits_count(env, action_name: str = "joint_pos", asset_cfg=_ROBOT_CFG):
    """정책이 낸 목표 각도가 관절 범위의 90%(모터에 보내기 전에 자르는 범위)를 넘은 관절 수."""
    target = env.action_manager.get_term(action_name).position_target
    # [제안] 자르는 범위(90%)와 같은 기준으로 센다. 잘리는 만큼 명령하는 것에 벌점이 붙는다.
    limits = env.scene[asset_cfg.name].data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    return ((target < limits[..., 0]) | (target > limits[..., 1])).float().sum(dim=1)
