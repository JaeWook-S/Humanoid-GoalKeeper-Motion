"""정책과 critic 입력의 구성과 센서 잡음 크기.

항목을 적은 순서가 곧 입력 순서이다. 순서를 바꾸면 ``policy_contract.py``와 ``symmetry.py``도 같이 바꿔야
한다.
"""

from __future__ import annotations

from mjlab.envs import mdp as builtin_mdp
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER

from ...mdp import observations as obs
from .policy_contract import HISTORY_LENGTH

# [v1] 움직일 때의 잡음. [B] B-Human K1 걷기의 값이고 각속도만 position_walk의 값이다.
GRAVITY_NOISE = GaussianNoiseCfg(std=0.01)
ANG_VEL_NOISE = UniformNoiseCfg(n_min=-0.2, n_max=0.2)
JOINT_POS_NOISE = GaussianNoiseCfg(std=0.01)
JOINT_VEL_NOISE = GaussianNoiseCfg(std=0.5)

_KEEPER = {"command_name": "keeper"}


def _joints() -> dict[str, SceneEntityCfg]:
    """정책이 쓰는 20관절을 정해진 순서로 고른다."""
    return {"asset_cfg": SceneEntityCfg("robot", joint_names=WALK_JOINT_ORDER, preserve_order=True)}


def keeper_observation_cfgs(*, play: bool) -> dict[str, ObservationGroupCfg]:
    """정책(actor)과 critic의 입력 설정을 만든다. Play에서는 센서 잡음을 넣지 않는다."""
    return {
        "actor": ObservationGroupCfg(
            terms=_actor_terms(), enable_corruption=not play, nan_policy="error"
        ),
        "critic": ObservationGroupCfg(terms=_critic_terms(), nan_policy="error"),
    }


def _actor_terms() -> dict[str, ObservationTermCfg]:
    """실제 로봇에서도 알 수 있는 값만 넣는다.

    ``history_length``가 있는 항목은 최근 10프레임을 담는다. 정책은 자기 이동 속도를 잴 수 없어서,
    지난 프레임으로 얼마나 빨리 움직이는지와 밀렸는지를 짐작한다.
    """
    return {
        "gait_frequency": ObservationTermCfg(func=obs.gait_frequency, params=dict(_KEEPER)),
        "gait_phase": ObservationTermCfg(func=obs.gait_phase, params=dict(_KEEPER)),
        "projected_gravity": ObservationTermCfg(
            func=builtin_mdp.projected_gravity,
            noise=GRAVITY_NOISE,
            history_length=HISTORY_LENGTH,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=builtin_mdp.base_ang_vel, noise=ANG_VEL_NOISE, history_length=HISTORY_LENGTH
        ),
        # 기본 자세에서 벗어난 관절 각도
        "joint_pos": ObservationTermCfg(
            func=builtin_mdp.joint_pos_rel,
            params=_joints(),
            noise=JOINT_POS_NOISE,
            history_length=HISTORY_LENGTH,
        ),
        # B-Human과 같이 관절 속도는 지금 값만 넣는다.
        "joint_vel": ObservationTermCfg(
            func=builtin_mdp.joint_vel_rel, params=_joints(), noise=JOINT_VEL_NOISE
        ),
        # 직전에 낸 관절 action 20개. 박자는 gait_frequency로 따로 들어간다.
        "last_action": ObservationTermCfg(
            func=builtin_mdp.last_action,
            params={"action_name": "joint_pos"},
            history_length=HISTORY_LENGTH,
        ),
        "kick_direction": ObservationTermCfg(func=obs.kick_direction, params=dict(_KEEPER)),
        # 공의 기록, 잡음, 지연, 놓침은 모두 ball_sight.py가 만든다. 그래서 여기서는 history도 잡음도
        # 넣지 않는다.
        "ball_frames": ObservationTermCfg(func=obs.ball_frames, params=dict(_KEEPER)),
        "ball_old": ObservationTermCfg(func=obs.ball_old, params=dict(_KEEPER)),
        "ball_age": ObservationTermCfg(func=obs.ball_age, params=dict(_KEEPER)),
    }


def _critic_terms() -> dict[str, ObservationTermCfg]:
    """잡음 없는 현재 값과 시뮬레이터만 아는 값. critic은 학습에서만 쓴다."""
    trunk = {"asset_cfg": SceneEntityCfg("robot", body_names=("Trunk",))}
    return {
        "gait_frequency": ObservationTermCfg(func=obs.gait_frequency, params=dict(_KEEPER)),
        "gait_phase": ObservationTermCfg(func=obs.gait_phase, params=dict(_KEEPER)),
        "projected_gravity": ObservationTermCfg(func=builtin_mdp.projected_gravity),
        "base_ang_vel": ObservationTermCfg(func=builtin_mdp.base_ang_vel),
        "joint_pos": ObservationTermCfg(func=builtin_mdp.joint_pos_rel, params=_joints()),
        "joint_vel": ObservationTermCfg(func=builtin_mdp.joint_vel_rel, params=_joints()),
        "last_action": ObservationTermCfg(func=builtin_mdp.last_action),  # 박자까지 21개
        "base_mass_scaled": ObservationTermCfg(func=obs.base_mass_scaled),
        "base_lin_vel": ObservationTermCfg(func=obs.base_lin_vel),
        "base_height": ObservationTermCfg(func=obs.base_height),
        "push_force": ObservationTermCfg(func=obs.push_force, params=dict(trunk)),
        "push_torque": ObservationTermCfg(func=obs.push_torque, params=dict(trunk)),
        "true_ball": ObservationTermCfg(func=obs.true_ball, params=dict(_KEEPER)),
        "keeper_state": ObservationTermCfg(func=obs.keeper_state, params=dict(_KEEPER)),
    }
