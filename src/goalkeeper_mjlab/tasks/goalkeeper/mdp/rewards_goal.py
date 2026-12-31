"""목표 보상: 다가가기, 가까이 가기, 각도 맞추기, 가만히 서기, 빨리 멈추기, 곧게 걸을 때 몸 방향 유지,
서서 돌지 않기.

모두 흔들림이 없는 실제 목표로 계산한다. 정책은 흔들린 목표를 보므로, 허용 오차 안에서는 더
움직일 이득이 없게 만들었다. 가중치는 ``config/k1/reward_cfgs.py``에 있다.

골키퍼 신호가 1이면 다가가기(``goal_progress``)만 남고 나머지는 0이다. 켜 두면 걷어내지 않고 목표에
서 있는 것이 이득이 된다(DESIGN.md 8.2절). 0이 되는 까닭은 항목마다 다르다.

- 거리와 각도 보상(``goal_position_coarse``, ``goal_position_fine``, ``goal_heading``)과
  ``goal_yaw_rate``는 신호를 직접 읽어 끈다.
- ``goal_hold``와 ``StandingYawHold``는 신호를 읽지 않는다. 서 있는 로봇(``arrived``)에만 주는데,
  신호가 1인 로봇은 목표에 닿아도 ``arrived``가 False이다(``goal_tracking.ArrivalSwitch.keep_walking``).
- ``stop_slide``도 신호를 읽지 않는다. ``0 0 0``을 받은 로봇(``stopping``)에만 주는데, 신호가 켜진
  로봇에는 명령이 공 근처의 새 목표를 주면서 ``stopping``을 지운다(``keeper_episode.py``의
  ``_follow_signal``). 슛을 기다리며 ``0 0 0``으로 서 있는 동안에는 이 벌점이 그대로 있다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .goal_tracking import desired_velocity
from .rewards_keeper import keeper_share

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg

_ROBOT_CFG = SceneEntityCfg("robot")


def _goal_distance_heading(env, command_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    """흔들림이 없는 실제 목표까지의 거리(m)와 각도 차이의 크기(rad)를 계산한다."""
    error = env.command_manager.get_term(command_name).true_error()
    return torch.linalg.vector_norm(error[:, :2], dim=-1), error[:, 2].abs()


def _walking(env, command_name: str) -> torch.Tensor:
    """골키퍼 신호가 0이면 1, 1이면 0이다."""
    return keeper_share(env, command_name, 0.0)


def goal_progress(env, command_name: str, max_speed: float = 2.0) -> torch.Tensor:
    """목표에 가까워지는 속도를 ``[-1, 1]``로 보상한다. 멀어지면 음수다.

    직전 command 계산 때의 거리와 지금 거리를 비교한다. 새 목표가 정해지면 기준 거리도
    새 목표로 바뀌므로 목표가 바뀌는 순간에 값이 튀지 않는다. 신호가 1이면 직선거리 대신 공을
    건드리지 않고 돌아가는 거리를 쓰고, 공이 로봇에서 1.5 m 안에 있을 때만 준다
    (``KeeperSignal.approach_speed``가 ``ball_near``를 본다). 먼 공으로 걸어 나가는 것에는 점수가 없다.
    """
    distance, _ = _goal_distance_heading(env, command_name)
    term = env.command_manager.get_term(command_name)
    speed = (term.distance_at_command - distance) / env.step_dt
    robot_xy = env.scene["robot"].data.root_link_pos_w[:, :2]
    speed = torch.where(term.keeper.active, term.keeper.approach_speed(robot_xy), speed)
    return speed.clamp(-max_speed, max_speed) / max_speed


def goal_position_coarse(env, command_name: str, scale: float = 4.0) -> torch.Tensor:
    """멀리 있을 때도 목표에 가까울수록 커지는 완만한 거리 보상."""
    distance, _ = _goal_distance_heading(env, command_name)
    return (1.0 - torch.tanh(distance / scale)) * _walking(env, command_name)


def goal_position_fine(
    env, command_name: str, tolerance: float = 0.10, scale: float = 0.15
) -> torch.Tensor:
    """목표 근처의 거리 보상. ``tolerance`` 안이면 만점이다.

    정책이 보는 목표에는 알 수 없는 오차가 있다. 0까지 맞추게 하면 근처에서 계속 움직이므로
    허용 오차 안에서는 더 움직일 이득이 없게 한다.
    """
    distance, _ = _goal_distance_heading(env, command_name)
    near = torch.exp(-torch.square((distance - tolerance).clamp_min(0.0) / scale))
    return near * _walking(env, command_name)


def goal_heading(
    env,
    command_name: str,
    tolerance: float = 0.12,
    scale: float = 0.2,
    distance_scale: float = 0.5,
) -> torch.Tensor:
    """목표 각도로 몸을 맞춘 정도를 보상한다. 목표에 가까울 때만 커진다."""
    distance, heading = _goal_distance_heading(env, command_name)
    aligned = torch.exp(-torch.square((heading - tolerance).clamp_min(0.0) / scale))
    near = torch.exp(-torch.square(distance / distance_scale))
    return aligned * near * _walking(env, command_name)


def goal_hold(
    env,
    command_name: str,
    max_distance: float = 0.25,
    speed_scale: float = 0.1,
    yaw_weight: float = 0.25,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """도착한 뒤 움찔거리지 않고 가만히 서 있는 정도를 보상한다.

    도착 상태이면서 실제로도 목표에서 ``max_distance`` 안에 있을 때만 준다.
    """
    asset: Entity = env.scene[asset_cfg.name]
    distance, _ = _goal_distance_heading(env, command_name)
    speed = torch.sum(torch.square(asset.data.root_com_lin_vel_b[:, :2]), dim=-1)
    speed = speed + yaw_weight * torch.square(asset.data.root_com_ang_vel_b[:, 2])
    holding = env.command_manager.get_term(command_name).arrived & (distance < max_distance)
    return torch.exp(-speed / speed_scale) * holding.float()


def stop_slide(
    env, command_name: str, asset_cfg: SceneEntityCfg = _ROBOT_CFG
) -> torch.Tensor:
    """0 0 0을 받은 뒤의 이동 속도(m/s). 시간으로 더하면 밀린 거리(m)가 된다.

    거리가 아니라 속도에 벌점을 주므로, 밀린 만큼 되돌아와도 이득이 없다.
    """
    asset: Entity = env.scene[asset_cfg.name]
    speed = torch.linalg.vector_norm(asset.data.root_com_lin_vel_w[:, :2], dim=-1)
    return speed * env.command_manager.get_term(command_name).stopping.float()


def goal_yaw_rate(
    env,
    command_name: str,
    max_angle: float = 0.5236,
    tracking_sigma: float = 1.0,
    asset_cfg: SceneEntityCfg = _ROBOT_CFG,
) -> torch.Tensor:
    """곧게 걸을 때와 서 있을 때 몸통 회전 속도가 기준에서 벗어난 정도 ``[0, 1)``. 음수 가중치로 쓴다.

    기준 회전 속도는 ``desired_velocity``의 값(실제 각도 오차 x 4, 1.5 rad/s 제한)이고 도착했으면
    0이다. 식은 velocity_walk의 ``tracking_ang_vel``과 같다. 목표 위치와 도착 후 각도가 둘 다
    앞쪽 ``max_angle`` 안일 때와 도착해 서 있을 때만 켜고, 골키퍼 신호가 1이면 끈다. 돌아서 가기,
    옆걸음, 뒷걸음은 정책이 고르게 둔다. 켜진 상황에 머무는 것만으로 점수를 받지 않도록 보상이
    아니라 벌점으로 준다. ``tracking_sigma`` 1.0은 v3 학습에서 쓴 값이다(DESIGN.md 8.3절).
    """
    term = env.command_manager.get_term(command_name)
    error = term.true_error()
    bearing = torch.atan2(error[:, 1], error[:, 0])
    straight = (bearing.abs() < max_angle) & (error[:, 2].abs() < max_angle)
    reference = desired_velocity(error, term.arrived)[:, 2]
    yaw_rate = env.scene[asset_cfg.name].data.root_com_ang_vel_b[:, 2]
    miss = 1.0 - torch.exp(-torch.square(yaw_rate - reference) / tracking_sigma)
    return miss * (straight | term.arrived).float() * _walking(env, command_name)


class StandingYawHold:
    """도착한 뒤 몸통이 돌아간 각도(rad)의 제곱. 서 있지 않으면 0이다. 음수 가중치로 쓴다.

    도착하면 정책이 보는 목표 오차는 ``0 0 0``이 되고, 허용 오차 안의 느린 회전에는 다른 벌점이 없다.
    그래서 서 있는 로봇이 천천히 돈다(DESIGN.md 9.2절). 도착한 순간의 방향을 기억해 두고 거기서
    벗어난 만큼을 준다. 다시 걷다가 도착하면 그때의 방향으로 새로 잰다.

    "도착"은 명령의 ``arrived``가 False에서 True로 바뀐 step이다. ``0 0 0`` 정지 명령은 받은 step부터
    ``arrived``이므로, 아직 멈추는 중이어도 그 step의 방향이 기준이 되고 멈추면서 돌아간 각도도 센다
    (DESIGN.md 9.2절).

    골키퍼 신호는 읽지 않는다. 신호가 1인 동안 이 값이 0인 것은, 그동안 명령이 ``arrived``를
    False로 두기 때문이다(``goal_tracking.ArrivalSwitch.keep_walking``). 그 규칙이 바뀌면 걷어내려고
    몸을 돌린 것에도 벌점이 붙으므로 여기에 신호 조건을 따로 넣어야 한다.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        """로봇마다 도착한 순간의 방향과 직전 도착 여부를 준비한다."""
        del cfg
        self._yaw = torch.zeros(env.num_envs, device=env.device)
        self._was_arrived = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def __call__(self, env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
        """이번 step에 도착한 로봇은 지금 방향을 기억하고, 서 있는 로봇은 거기서 돌아간 각도의 제곱을 받는다."""
        term = env.command_manager.get_term(command_name)
        arrived = term.arrived
        yaw = term.robot_pose()[:, 2]
        self._yaw = torch.where(arrived & ~self._was_arrived, yaw, self._yaw)
        self._was_arrived = arrived.clone()
        # ±pi를 넘어간 회전은 짧은 쪽으로 잰다. 한 바퀴의 배수만 빼므로 작은 각도는 값이 그대로이다.
        turned = yaw - self._yaw
        turned = turned - 2.0 * torch.pi * torch.round(turned / (2.0 * torch.pi))
        return turned.square() * arrived.float()

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """새 episode를 시작하는 로봇은 기억한 방향을 지운다. 다음에 도착할 때 새로 잡는다."""
        ids = slice(None) if env_ids is None else env_ids
        self._was_arrived[ids] = False
