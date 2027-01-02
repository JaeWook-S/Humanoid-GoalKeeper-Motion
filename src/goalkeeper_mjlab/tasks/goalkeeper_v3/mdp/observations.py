"""정책(actor)과 critic에 넣는 값(docs/PLAN_V3.md 3장).

정책은 실제 로봇에서 잴 수 있는 값만 보고, critic은 시뮬레이터만 아는 값(속도, 외력, 진짜 공, 이벤트의
상태)도 본다. 센서 잡음은 ``config/k1/observation_cfgs.py``가 정책 입력에만 더한다. 공 좌표의 잡음, 지연,
놓침은 ``ball_sight.py``가 넣는다. 중력 방향, 각속도, 관절, 직전 action은 MJLab의 함수를 그대로 쓴다.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .ball_sight import limit_distance
from .stages import STAGES, BallKind

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from .keeper import Keeper

_ROBOT = SceneEntityCfg("robot")


def _keeper(env: ManagerBasedRlEnv, command_name: str) -> Keeper:
    """공과 이벤트를 가진 객체를 찾는다."""
    return env.command_manager.get_term(command_name).keeper


# --- 걸음 -----------------------------------------------------------------------------------


def gait_frequency(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """정책이 고른 현재 걸음 박자(Hz)."""
    return env.command_manager.get_term(command_name).gait_frequency.unsqueeze(-1)


def gait_phase(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """걸음 위상을 ``[cos, sin]``으로 바꾼다. 한 걸음이 끝나고 다시 시작할 때 값이 튀지 않는다."""
    phase = env.command_manager.get_term(command_name).gait_process
    return torch.stack((torch.cos(2 * math.pi * phase), torch.sin(2 * math.pi * phase)), -1)


# --- 킥 방향과 공 ---------------------------------------------------------------------------


def kick_direction(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """몸에서 본 걷어낼 방향 θ(rad, -pi~pi) ``(N, 1)``."""
    return _keeper(env, command_name).theta.unsqueeze(-1)


def ball_frames(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """로봇 기준 공 ``[x, y, z]``의 최근 10 step ``(N, 30)``. 오래된 것이 앞이다.

    값은 미터 그대로이고 수평 거리 6 m에서 자른다. 지연과 잡음이 섞여 있다.
    """
    return _keeper(env, command_name).sight.frames()


def ball_old(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """로봇 기준 공 ``[x, y, z]``의 옛 시점 5개(1초 전까지) ``(N, 15)``."""
    return _keeper(env, command_name).sight.old()


def ball_age(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """공을 마지막으로 본 뒤 지난 시간(초, 1.0에서 자름) ``(N, 1)``."""
    return _keeper(env, command_name).sight.age.unsqueeze(-1)


# --- critic만 보는 값 -----------------------------------------------------------------------


def _to_body(vector_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World 수평 벡터 ``(N, 2)``를 로봇 기준(x 앞, y 왼쪽)으로 돌린다."""
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    x, y = vector_w.unbind(-1)
    return torch.stack((cos * x + sin * y, -sin * x + cos * y), dim=-1)


def true_ball(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """지연과 잡음이 없는 로봇 기준 공 위치 3개와 속도 3개 ``(N, 6)``.

    위치의 수평 거리는 정책 입력과 같이 6 m에서 자른다.
    """
    term = env.command_manager.get_term(command_name)
    keeper = term.keeper
    position = limit_distance(keeper.ball_b, keeper.cfg.sight.distance_limit)
    velocity = keeper.ball.velocity
    flat = _to_body(velocity[:, :2], term.robot_pose()[:, 2])
    return torch.cat((position, flat, velocity[:, 2:]), dim=-1)


def keeper_state(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """critic이 보는 이벤트의 상태 ``(N, 16)``(3.3절). 모두 잡음 없는 값이다.

    | 개수 | 값 |
    |---:|---|
    | 1 | 단계(0부터 센 번호 / 3) |
    | 4 | 공의 종류의 one-hot(땅볼, 중간, 높은, 가까운). 공이 없으면 모두 0 |
    | 3 | 예측 통과점의 좌우, 높이, 남은 시간. 통과점이 없으면 0 |
    | 2 | 골대 중심(로봇 기준) |
    | 1 | 골대 반폭 |
    | 1 | 마무리 중인가 |
    | 1 | 공이 출발했는가 |
    | 1 | 이벤트가 시작된 뒤 지난 시간(제한 시간 8초로 나눈 값) |
    | 1 | 로봇이 공에 닿은 적이 있는가 |
    | 1 | 몸에서 본 킥 방향 θ |
    """
    term = env.command_manager.get_term(command_name)
    keeper, pose, crossing = term.keeper, term.robot_pose(), term.keeper.crossing
    kinds = (BallKind.GROUND, BallKind.MID, BallKind.HIGH, BallKind.NEAR)
    return torch.cat(
        (
            torch.full_like(pose[:, :1], keeper.progress.index / (len(STAGES) - 1)),
            torch.stack([keeper.kind == kind for kind in kinds], dim=-1),
            torch.stack((crossing.lateral, crossing.height, crossing.time), dim=-1),
            _to_body(keeper.goal.center - pose[:, :2], pose[:, 2]),
            torch.stack(
                (
                    keeper.goal.width / 2.0,
                    keeper.settling,
                    keeper.launched,
                    keeper.event_s / keeper.cfg.time_limit_s,
                    keeper.save.touched_ever,
                    keeper.theta,
                ),
                dim=-1,
            ),
        ),
        dim=-1,
    )


def base_mass_scaled(env: ManagerBasedRlEnv) -> torch.Tensor:
    """몸통 무게중심을 옮긴 양 3개와 질량 배율 1개. 바꾸지 않았으면(Play) 0이다."""
    value = getattr(env, "base_mass_scaled", None)
    return torch.zeros((env.num_envs, 4), device=env.device) if value is None else value


def base_height(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """바닥에서 몸통까지의 높이(m) ``(N, 1)``. 바닥은 높이 0의 평지이다."""
    return env.scene[asset_cfg.name].data.root_link_pos_w[:, 2:3]


def base_lin_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """몸통 기준 이동 속도 3개(m/s). 실제 로봇은 잴 수 없어 critic만 본다."""
    return env.scene[asset_cfg.name].data.root_com_lin_vel_b


def push_force(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """지금 몸통(``asset_cfg``의 부위 하나)을 미는 힘 3개. B-Human과 같이 0.1을 곱한다."""
    return _push(env, "pushing_forces", asset_cfg) * 0.1


def push_torque(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """지금 몸통을 비트는 힘 3개. B-Human과 같이 0.5를 곱한다."""
    return _push(env, "pushing_torques", asset_cfg) * 0.5


def _push(env: ManagerBasedRlEnv, name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """``events_push.LongPush``가 적어 둔 힘이나 토크 ``(N, 3)``. 외란이 없으면(Play) 0이다."""
    values = getattr(env, name, None)
    if values is None:
        return torch.zeros((env.num_envs, 3), device=env.device)
    return values[:, asset_cfg.body_ids].reshape(env.num_envs, 3)
