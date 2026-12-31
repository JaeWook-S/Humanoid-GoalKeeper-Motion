"""정책(actor)과 critic에 넣는 값(DESIGN.md 4장).

정책은 실제 로봇에서 잴 수 있는 값만 보고, critic은 시뮬레이터만 아는 값(속도, 외력, 실제
목표 오차, 진짜 공)도 본다. 센서 잡음은 정책 입력에만 더한다. 공 좌표의 잡음, 지연, 놓침은
``ball_sight.py``가 넣는다.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp as builtin_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .goal_tracking import limit_distance
from .keeper_levels import KEEPER_LEVELS, BallKind
from .sensor_noise import SensorNoise
from .state import terrain_height

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from .keeper_signal import KeeperSignal

_ROBOT = SceneEntityCfg("robot")


def _with_noise(
    env: ManagerBasedRlEnv, values: torch.Tensor, noise: SensorNoise | None, command_name: str
) -> torch.Tensor:
    """센서 잡음을 더한다. ``noise``가 ``None``이면(critic, Play) 그대로 돌려준다."""
    if noise is None:
        return values
    return noise.apply(values, env.command_manager.get_term(command_name).arrived)


# --- 로봇 상태 ------------------------------------------------------------------------------


def projected_gravity(
    env: ManagerBasedRlEnv, noise: SensorNoise | None = None, command_name: str = "motion"
) -> torch.Tensor:
    """몸통 기준 중력 방향. 몸이 얼마나 기울었는지 알려 준다."""
    return _with_noise(env, builtin_mdp.projected_gravity(env), noise, command_name)


def base_ang_vel(
    env: ManagerBasedRlEnv, noise: SensorNoise | None = None, command_name: str = "motion"
) -> torch.Tensor:
    """몸통의 각속도(rad/s)."""
    return _with_noise(env, builtin_mdp.base_ang_vel(env), noise, command_name)


def joint_pos(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    noise: SensorNoise | None = None,
    command_name: str = "motion",
) -> torch.Tensor:
    """기본 자세에서 벗어난 관절 각도(rad)."""
    values = builtin_mdp.joint_pos_rel(env, asset_cfg=asset_cfg)
    return _with_noise(env, values, noise, command_name)


def joint_vel(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg,
    noise: SensorNoise | None = None,
    command_name: str = "motion",
) -> torch.Tensor:
    """관절 속도(rad/s)."""
    values = builtin_mdp.joint_vel_rel(env, asset_cfg=asset_cfg)
    return _with_noise(env, values, noise, command_name)


def last_joint_action(env: ManagerBasedRlEnv, action_name: str = "joint_pos") -> torch.Tensor:
    """직전에 낸 관절 action 20개. 박자는 ``gait_frequency``로 따로 들어간다."""
    return builtin_mdp.last_action(env, action_name=action_name)


# --- 걸음과 목표 ----------------------------------------------------------------------------


def gait_frequency(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """현재 걸음 박자(Hz). 정책이 고른 값이며 도착하면 0이다."""
    return env.command_manager.get_term(command_name).gait_frequency.unsqueeze(-1)


def gait_phase(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """걸음 위상을 ``[cos, sin]``으로 바꾼다. 한 걸음이 끝나고 다시 시작할 때 값이 튀지 않는다."""
    phase = env.command_manager.get_term(command_name).gait_process
    return torch.stack((torch.cos(2 * math.pi * phase), torch.sin(2 * math.pi * phase)), -1)


def goal_error(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """정책이 보는 목표 오차 ``[ex, ey, e_theta]``. 흔들림이 섞여 있고 도착하면 0이다."""
    return env.command_manager.get_term(command_name).policy_error


def _keeper(env: ManagerBasedRlEnv, command_name: str) -> KeeperSignal:
    """골키퍼 신호와 공을 가진 객체를 찾는다."""
    return env.command_manager.get_term(command_name).keeper


def keeper_signal(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """골키퍼 신호(0 또는 1) ``(N, 1)``. 1이면 공을 막고 걷어낸다. 목표 각도는 걷어낼 방향이 된다."""
    return _keeper(env, command_name).active.float().unsqueeze(-1)


def _ball_input(env: ManagerBasedRlEnv, command_name: str) -> tuple[torch.Tensor, ...]:
    """정책이 보는 공 입력 46개를 ``(최근 10 step 30개, 옛 시점 15개, 지난 시간 1개)``로 나눈다.

    한 곳(``KeeperSignal.ball_input``)에서 만든 값을 자르기만 한다. 신호가 0이면 셋 다 0이다.
    """
    keeper = _keeper(env, command_name)
    sight = keeper.sight.cfg
    recent, old = 3 * sight.frames, 3 * len(sight.old_steps)
    return torch.split(keeper.ball_input(), (recent, old, 1), dim=-1)


def ball_frames(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """로봇 기준 공 ``[x, y, z]``의 최근 10 step ``(N, 30)``. 오래된 것이 앞이다.

    값은 미터 그대로이고 수평 거리 6 m에서 자른다. 지연과 잡음이 섞여 있고, 신호가 0이면 모두 0이다.
    """
    return _ball_input(env, command_name)[0]


def ball_old(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """로봇 기준 공 ``[x, y, z]``의 옛 시점 5개(1초 전까지) ``(N, 15)``. 신호가 0이면 모두 0이다."""
    return _ball_input(env, command_name)[1]


def ball_age(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """공을 마지막으로 본 뒤 지난 시간(초, 1.0에서 자름) ``(N, 1)``. 신호가 0이면 0이다."""
    return _ball_input(env, command_name)[2]


# --- critic만 보는 값 -----------------------------------------------------------------------


def last_action(env: ManagerBasedRlEnv) -> torch.Tensor:
    """박자까지 포함한 직전 action 21개."""
    return env.action_manager.action


def true_goal_error(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """흔들림이 없는 실제 목표 오차."""
    return env.command_manager.get_term(command_name).true_error()


def goal_time_left(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """현재 목표가 바뀌기까지 남은 시간(10초 단위).

    목표가 바뀌면 앞으로 받을 보상이 크게 달라진다. 이 값이 없으면 critic이 그 변화를 예상하지
    못해 학습 신호에 잡음이 생긴다. Play에서는 목표가 바뀌지 않으므로 30초로 자른다.
    """
    time_left = env.command_manager.get_term(command_name).time_left
    return time_left.clamp(0.0, 30.0).unsqueeze(-1) / 10.0


def _to_body(vector_w: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """World 수평 벡터 ``(N, 2)``를 로봇 기준(x 앞, y 왼쪽)으로 돌린다."""
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    x, y = vector_w.unbind(-1)
    return torch.stack((cos * x + sin * y, -sin * x + cos * y), dim=-1)


def true_ball(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """지연과 잡음이 없는 로봇 기준 공 위치 3개와 속도 3개 ``(N, 6)``.

    위치의 수평 거리는 정책 입력과 같이 6 m에서 자른다(치워 둔 공은 9.4 m 모서리에 있다). 높이는
    발밑 땅에서 공 중심까지이다. 신호가 0일 때도 넣는다. 걷다가 공에 걸리는 것을 critic이 예상할 수
    있어야 한다 [v3].
    """
    term = env.command_manager.get_term(command_name)
    keeper = term.keeper
    position = limit_distance(keeper.ball_b, keeper.cfg.sight.distance_limit)
    velocity = keeper.ball.velocity
    flat = _to_body(velocity[:, :2], term.robot_pose()[:, 2])
    return torch.cat((position, flat, velocity[:, 2:]), dim=-1)


def keeper_state(env: ManagerBasedRlEnv, command_name: str = "motion") -> torch.Tensor:
    """critic이 보는 골키퍼 상태 ``(N, 19)``(DESIGN.md 4.3절). 모두 잡음 없는 값이다.

    | 개수 | 값 |
    |---:|---|
    | 1 | 신호 |
    | 1 | 단계(0부터 센 번호 / 5) |
    | 3 | 슛의 속도 상한(땅볼, 중간, 높은 공). 최대 8 m/s로 나눈 값 |
    | 6 | 이벤트 종류의 one-hot(가까운 공, 먼 공, 땅볼 슛, 중간 슛, 높은 슛, 이벤트 없음) |
    | 3 | 예측 통과점의 좌우, 높이, 남은 시간. 통과점이 없으면 0 |
    | 2 | 걷어낼 방향(로봇 기준)의 cos, sin. 이벤트가 없으면 0 |
    | 2 | 골대 중심(로봇 기준) |
    | 1 | 골대 반폭 |

    단계와 상한이 오르면 같은 상황의 점수가 달라지므로 critic에 알려 준다. 골대는 이번 episode에
    골문이 놓인 로봇(``guarding``)에만 넣고, 걷기만 하는 로봇은 0이다.
    """
    term = env.command_manager.get_term(command_name)
    keeper, pose = term.keeper, term.robot_pose()
    progress, crossing = keeper.progress, keeper.crossing
    ones = torch.ones((env.num_envs, 1), device=env.device)
    caps = [progress.caps[kind] for kind in (BallKind.GROUND, BallKind.MID, BallKind.HIGH)]
    in_event = (keeper.kind != BallKind.NONE).unsqueeze(-1)
    turn = keeper.direction - pose[:, 2]
    direction = torch.stack((torch.cos(turn), torch.sin(turn)), dim=-1)
    guarding = term.guarding.unsqueeze(-1)
    goal_center = _to_body(keeper.goal.center - pose[:, :2], pose[:, 2])
    return torch.cat(
        (
            keeper.active.float().unsqueeze(-1),
            ones * progress.level_index / (len(KEEPER_LEVELS) - 1),
            ones * ones.new_tensor(caps) / progress.cfg.cap_max,
            torch.nn.functional.one_hot(keeper.kind, len(BallKind)).float(),
            torch.stack((crossing.lateral, crossing.height, crossing.time), dim=-1),
            direction * in_event,
            goal_center * guarding,
            keeper.goal.width.unsqueeze(-1) / 2.0 * guarding,
        ),
        dim=-1,
    )


def base_mass_scaled(env: ManagerBasedRlEnv) -> torch.Tensor:
    """몸통 무게중심을 옮긴 양 3개와 질량 배율 1개."""
    value = getattr(env, "base_mass_scaled", None)
    if value is None:
        return torch.zeros((env.num_envs, 4), device=env.device)
    return value


def base_height(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = _ROBOT,
    sensor_cfg: SceneEntityCfg | None = None,
) -> torch.Tensor:
    """발밑 땅에서 몸통까지의 높이(m)."""
    asset = env.scene[asset_cfg.name]
    return asset.data.root_link_pos_w[:, 2:3] - terrain_height(env, sensor_cfg)


def base_lin_vel(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """몸통 기준 이동 속도(m/s). 실제 로봇은 잴 수 없어 critic만 본다."""
    return env.scene[asset_cfg.name].data.root_com_lin_vel_b


def _single_body_id(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> int:
    """외력을 받는 몸통의 번호를 찾는다. 부위가 하나가 아니면 오류를 낸다."""
    ids = asset_cfg.body_ids
    if isinstance(ids, slice):
        ids = list(range(env.scene[asset_cfg.name].num_bodies))[ids]
    elif isinstance(ids, int):
        return ids
    if len(ids) != 1:
        raise ValueError(f"Push observations require exactly one body, got {ids}")
    return int(ids[0])


def push_force(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """지금 몸통을 미는 힘. B-Human과 같이 0.1을 곱한다."""
    values = getattr(env, "pushing_forces", None)
    if values is None:
        return torch.zeros((env.num_envs, 3), device=env.device)
    return values[:, _single_body_id(env, asset_cfg)] * 0.1


def push_torque(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _ROBOT) -> torch.Tensor:
    """지금 몸통을 비트는 힘. B-Human과 같이 0.5를 곱한다."""
    values = getattr(env, "pushing_torques", None)
    if values is None:
        return torch.zeros((env.num_envs, 3), device=env.device)
    return values[:, _single_body_id(env, asset_cfg)] * 0.5
