"""몸통과 관절 보상: 넘어짐, 자세, 흔들림, 힘, 관절 한계.

대부분 position_walk(JY 걷기)와 같은 식이고, B-Human에서 넘어짐, 관절 한계를 넘는 목표, 서 있을 때의
hip roll을 더했다. 관절 항목은 팔까지 20관절을 모두 더한다.

골키퍼 신호가 1일 때 바뀌는 항목(DESIGN.md 8.2절의 표)은 ``rewards_keeper.py``의 조건 함수로 정한다:
``base_height_l2``(0.25배), ``lin_vel_z_l2``(높은 공이 곧 올 때 0), ``ArmPosturePenalty``(중간이나
높은 공이 오는 동안 0), ``projected_gravity_l2``(걷어낸 뒤 두 배), ``TrunkTwistPenalty``(신호 1에서 0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp as builtin_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.string import resolve_matching_names_values

from .rewards_keeper import high_ball_soon, keeper_share, upper_ball_coming
from .state import contact_mask, terrain_height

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
    env,
    command_name: str,
    target_height: float = 0.52,
    signal_share: float = 0.25,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
    sensor_cfg: SceneEntityCfg | None = None,
):
    """몸통 높이가 발밑 땅에서 0.52 m와 다른 만큼의 제곱. 신호가 1이면 ``signal_share``배이다.

    신호 1에서는 무릎을 굽혀 막아야 하므로 0.25배로 줄인다 [제안].
    """
    asset: Entity = env.scene[asset_cfg.name]
    # 서 있을 때와 걸을 때 목표 높이가 같다. 요철에서는 발밑 땅을 기준으로 잰다.
    base_height = asset.data.root_link_pos_w[:, 2]
    base_height = base_height - terrain_height(env, sensor_cfg).squeeze(-1)
    return torch.square(base_height - target_height) * keeper_share(env, command_name, signal_share)


def projected_gravity_l2(env, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """몸통이 기운 정도의 제곱. 걷어내려고 공에 닿은 뒤에는 두 배로 세어 균형을 빨리 되찾게 한다 [v3][B].

    두 배인 동안은 ``KeeperSignal.following_through``가 정한다: 걷어내려고 공에 닿은 뒤 0.2초 동안과,
    걷어낸 뒤 신호가 꺼질 때까지이다. 오는 공을 막은 것만으로는 두 배가 되지 않는다.
    """
    asset: Entity = env.scene[asset_cfg.name]
    tilt = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    cleared = env.command_manager.get_term(command_name).keeper.following_through
    return tilt * (1.0 + cleared.float())


class ArmPosturePenalty:
    """팔 여덟 관절이 기본 자세에서 벗어난 정도. 빨리 걸을수록 많이 움직여도 된다.

    출처: booster_mjlab ``upper_body_posture_penalty``. 팔에만 적용한다. 신호 1에서 중간이나 높은 공이
    오는 동안은 0이다. 팔을 써서 막아야 한다 [제안].
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        """서 있을 때, 걸을 때, 빨리 걸을 때의 허용 폭을 관절 순서대로 저장한다."""
        asset_cfg = cfg.params["asset_cfg"]
        asset: Entity = env.scene[asset_cfg.name]
        self._joint_ids, joint_names = asset.find_joints(
            asset_cfg.joint_names, preserve_order=asset_cfg.preserve_order
        )
        # 관절별 허용 폭을 팔 관절 순서대로 한 번만 정리해 둔다.
        stds = []
        for regime in ("std_standing", "std_walking", "std_running"):
            _, _, values = resolve_matching_names_values(cfg.params[regime], joint_names)
            stds.append(torch.tensor(values, device=env.device, dtype=torch.float32))
        self._std_standing, self._std_walking, self._std_running = stds

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        command_name: str,
        std_standing: dict[str, float],
        std_walking: dict[str, float],
        std_running: dict[str, float],
        walking_threshold: float = 0.05,
        running_threshold: float = 1.0,
    ) -> torch.Tensor:
        """기준 속도에 맞는 허용 폭으로 나눈 오차의 제곱 평균을 돌려준다."""
        del std_standing, std_walking, std_running  # 만들 때 이미 정리해 두었다.
        asset: Entity = env.scene[asset_cfg.name]
        command = env.command_manager.get_command(command_name)
        # 실제 속도가 아니라 기준 속도(수평 속도 + 회전 속도)로 허용 폭을 고른다.
        speed = torch.linalg.vector_norm(command[:, :2], dim=1) + command[:, 2].abs()
        std = torch.where(
            (speed < walking_threshold).unsqueeze(-1),
            self._std_standing,
            torch.where(
                (speed < running_threshold).unsqueeze(-1),
                self._std_walking,
                self._std_running,
            ),
        )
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
    limits = getattr(asset, "_goalkeeper_reward_effort_limits", None)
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
        asset._goalkeeper_reward_effort_limits = limits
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
    """몸통 상하 속도의 제곱. 신호 1에서 높은 공이 1초 안에 올 때는 0이다. 그때만 점프를 허용한다 [제안]."""
    asset: Entity = env.scene[asset_cfg.name]
    jumping = high_ball_soon(env, command_name)
    return torch.where(jumping, 0.0, torch.square(asset.data.root_com_lin_vel_b[:, 2]))


def ang_vel_xy_l2(env, asset_cfg: SceneEntityCfg = _ROBOT_CFG):
    """몸통이 앞뒤, 좌우로 흔들리는 속도의 제곱."""
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_com_ang_vel_b[:, :2]), dim=1)


def angular_momentum(env, sensor_name: str = "robot/root_angmom") -> torch.Tensor:
    """몸 전체 각운동량 크기의 제곱. 음수 가중치로 쓴다.

    출처: booster_mjlab(whIRLwind)이 쓰는 mjlab ``angular_momentum_penalty``와 같은 식이다. 다리를 휘두르면
    몸 전체가 돌려는 힘이 생기는데, 팔을 반대로 흔들거나 몸통을 덜 비틀면 줄어든다. 서 있을 때와 신호가
    1일 때도 똑같이 센다.
    """
    momentum = builtin_mdp.builtin_sensor(env, sensor_name=sensor_name)
    return torch.sum(torch.square(momentum), dim=-1)


class TrunkTwistPenalty:
    """걸을 때 몸통이 위에서 봐서 좌우로 왔다 갔다 하는 정도 ``[0, 1)``. 음수 가중치로 쓴다.

    몸통 회전 속도에서 최근 ``window_s``초 평균을 뺀 값만 본다. 같은 빠르기로 계속 도는 회전은 평균에 남아
    빠지고, 걸음마다 왔다 갔다 하는 회전만 남는다. 목표 방향과 상관없이 모든 걸음과 서 있을 때 켜고,
    골키퍼 신호가 켜진 동안(공을 막고 걷어내는 중)은 끈다 [v3]. ``goal_yaw_rate``는 곧게 걸을 때만 켜져서
    걷는 시간의 10%만 보았기 때문에 따로 둔다.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        """로봇마다 최근 ``window_s``초의 몸통 회전 속도를 담을 칸을 준비한다."""
        size = max(1, round(cfg.params.get("window_s", 0.5) / env.step_dt))
        self._history = torch.zeros((env.num_envs, size), device=env.device)
        self._next = 0
        self._fresh = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        command_name: str,
        window_s: float = 0.5,
        tracking_sigma: float = 1.0,
        asset_cfg: SceneEntityCfg = _ROBOT_CFG,
    ) -> torch.Tensor:
        """이번 회전 속도를 기록하고, 평균에서 벗어난 만큼 ``1 - exp(-차이^2 / sigma)``를 돌려준다."""
        del window_s  # 만들 때 칸 수로 이미 바꿔 두었다.
        yaw_rate = env.scene[asset_cfg.name].data.root_com_ang_vel_b[:, 2]
        # 새 episode는 첫 값으로 기록을 채워, 지난 episode와의 차이를 비틀림으로 세지 않는다.
        self._history[self._fresh] = yaw_rate[self._fresh, None]
        self._fresh[:] = False
        self._history[:, self._next] = yaw_rate
        self._next = (self._next + 1) % self._history.shape[1]
        twist = yaw_rate - self._history.mean(dim=1)
        miss = 1.0 - torch.exp(-torch.square(twist) / tracking_sigma)
        return miss * keeper_share(env, command_name, 0.0)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """새 episode를 시작하는 로봇은 다음 회전 속도로 기록을 다시 채운다."""
        ids = slice(None) if env_ids is None else env_ids
        self._fresh[ids] = True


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
    팔로 공을 막아야 하므로, 공이 로봇에 닿은 step은 신호와 상관없이 0이다(DESIGN.md 8.2절의
    ``collision``: 공과 닿는 것은 벌점 없음). v3는 신호가 1이면 정강이로 찬 것에 벌점을 주었다.
    """
    ball = contact_mask(env, ball_sensor_name, 0.0).any(dim=1)
    return contact_mask(env, sensor_name, threshold).sum(dim=1) * ~ball


def joint_target_limits_count(env, action_name: str = "joint_pos", asset_cfg=_ROBOT_CFG):
    """정책이 낸 목표 각도가 관절 범위의 90%(모터에 보내기 전에 자르는 범위)를 넘은 관절 수.

    29999는 걷는 시간의 약 10%에서 발목 pitch 목표가 한계를 넘는다(최대 0.81 rad).
    """
    target = env.action_manager.get_term(action_name).position_target
    # [제안] 자르는 범위(90%)와 같은 기준으로 센다. 잘리는 만큼 명령하는 것에 벌점이 붙는다.
    limits = env.scene[asset_cfg.name].data.soft_joint_pos_limits[:, asset_cfg.joint_ids]
    return ((target < limits[..., 0]) | (target > limits[..., 1])).float().sum(dim=1)


def standing_hip_roll(env, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """서 있을 때 두 hip roll 각도의 크기 합. 다리를 곧게 펴고 서게 한다."""
    angle = env.scene[asset_cfg.name].data.joint_pos[:, asset_cfg.joint_ids].abs().sum(dim=1)
    return angle * env.command_manager.get_term(command_name).arrived.float()
