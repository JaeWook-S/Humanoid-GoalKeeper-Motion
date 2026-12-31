"""정책과 critic 입력의 구성과 센서 잡음 크기.

항목을 적은 순서가 곧 입력 순서이다. 순서를 바꾸면 ``policy_contract.py``도 같이 바꿔야 한다.
"""

from __future__ import annotations

from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER
from goalkeeper_mjlab.tasks.goalkeeper.mdp import observations as obs
from goalkeeper_mjlab.tasks.goalkeeper.mdp.sensor_noise import SensorNoise

from .policy_contract import HISTORY_LENGTH

# [B] B-Human K1 걷기의 noise. 걸을 때의 각속도만 position_walk 값을 유지한다.
GRAVITY_NOISE = SensorNoise(
    walking=GaussianNoiseCfg(std=0.01), standing=GaussianNoiseCfg(std=0.02)
)
ANG_VEL_NOISE = SensorNoise(
    walking=UniformNoiseCfg(n_min=-0.2, n_max=0.2), standing=GaussianNoiseCfg(std=0.15)
)
JOINT_POS_NOISE = SensorNoise(
    walking=GaussianNoiseCfg(std=0.01), standing=GaussianNoiseCfg(std=0.02)
)
JOINT_VEL_NOISE = SensorNoise(
    walking=GaussianNoiseCfg(std=0.5), standing=GaussianNoiseCfg(std=0.5)
)


def _joints() -> SceneEntityCfg:
    """정책이 쓰는 20관절을 정해진 순서로 고른다."""
    return SceneEntityCfg("robot", joint_names=WALK_JOINT_ORDER, preserve_order=True)


def walk_observation_cfgs(*, play: bool) -> dict[str, ObservationGroupCfg]:
    """정책(actor)과 critic의 입력 설정을 만든다. Play에서는 센서 잡음을 넣지 않는다."""
    actor = _actor_terms(noisy=not play)
    return {
        "actor": ObservationGroupCfg(terms=actor, nan_policy="error"),
        "critic": ObservationGroupCfg(terms=_critic_terms(), nan_policy="error"),
    }


def _actor_terms(*, noisy: bool) -> dict[str, ObservationTermCfg]:
    """실제 로봇에서도 알 수 있는 값만 넣는다.

    ``history_length``가 있는 항목은 최근 10프레임을 담는다. 정책은 자기 이동 속도를 잴 수 없어서,
    지난 프레임으로 얼마나 빨리 움직이는지와 밀렸는지를 짐작한다.
    """

    def noise(sensor_noise: SensorNoise) -> SensorNoise | None:
        """학습에서만 잡음을 넣는다."""
        return sensor_noise if noisy else None

    return {
        "gait_frequency": ObservationTermCfg(func=obs.gait_frequency),
        "gait_phase": ObservationTermCfg(func=obs.gait_phase),
        "projected_gravity": ObservationTermCfg(
            func=obs.projected_gravity,
            params={"noise": noise(GRAVITY_NOISE)},
            history_length=HISTORY_LENGTH,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=obs.base_ang_vel,
            params={"noise": noise(ANG_VEL_NOISE)},
            history_length=HISTORY_LENGTH,
        ),
        "joint_pos": ObservationTermCfg(
            func=obs.joint_pos,
            params={"asset_cfg": _joints(), "noise": noise(JOINT_POS_NOISE)},
            history_length=HISTORY_LENGTH,
        ),
        # B-Human과 같이 관절 속도는 지금 값만 넣는다.
        "joint_vel": ObservationTermCfg(
            func=obs.joint_vel,
            params={"asset_cfg": _joints(), "noise": noise(JOINT_VEL_NOISE)},
        ),
        "last_action": ObservationTermCfg(
            func=obs.last_joint_action, history_length=HISTORY_LENGTH
        ),
        # 목표 흔들림은 goal_command가 만들므로 여기서 잡음을 더하지 않는다.
        "goal_error": ObservationTermCfg(func=obs.goal_error),
        # 신호만 10프레임을 쌓는다. 방금까지 신호가 1이었는지를 지난 프레임으로 안다.
        "keeper_signal": ObservationTermCfg(func=obs.keeper_signal, history_length=HISTORY_LENGTH),
        # 공 46개(DESIGN.md 4.1절). 최근 10 step과 옛 시점 5개의 기록, 잡음, 지연, 놓침은 모두
        # ball_sight.py가 만든다. 그래서 여기서는 history도 잡음도 넣지 않는다.
        "ball_frames": ObservationTermCfg(func=obs.ball_frames),
        "ball_old": ObservationTermCfg(func=obs.ball_old),
        "ball_age": ObservationTermCfg(func=obs.ball_age),
    }


def _critic_terms() -> dict[str, ObservationTermCfg]:
    """잡음 없는 현재 값과 시뮬레이터만 아는 값. critic은 학습에서만 쓴다."""
    trunk = SceneEntityCfg("robot", body_names=("Trunk",))
    return {
        "gait_frequency": ObservationTermCfg(func=obs.gait_frequency),
        "gait_phase": ObservationTermCfg(func=obs.gait_phase),
        "projected_gravity": ObservationTermCfg(func=obs.projected_gravity),
        "base_ang_vel": ObservationTermCfg(func=obs.base_ang_vel),
        "joint_pos": ObservationTermCfg(func=obs.joint_pos, params={"asset_cfg": _joints()}),
        "joint_vel": ObservationTermCfg(func=obs.joint_vel, params={"asset_cfg": _joints()}),
        "last_action": ObservationTermCfg(func=obs.last_action),
        "base_mass_scaled": ObservationTermCfg(func=obs.base_mass_scaled),
        "base_lin_vel": ObservationTermCfg(func=obs.base_lin_vel),
        "base_height": ObservationTermCfg(
            func=obs.base_height, params={"sensor_cfg": SceneEntityCfg("height_scanner")}
        ),
        "push_force": ObservationTermCfg(func=obs.push_force, params={"asset_cfg": trunk}),
        "push_torque": ObservationTermCfg(func=obs.push_torque, params={"asset_cfg": trunk}),
        "true_goal_error": ObservationTermCfg(func=obs.true_goal_error),
        "goal_time_left": ObservationTermCfg(func=obs.goal_time_left),
        # 골키퍼 값 25개(DESIGN.md 4.3절): 진짜 공 6개와 신호, 단계, 상한, 종류, 통과점, 방향, 골대 19개
        "true_ball": ObservationTermCfg(func=obs.true_ball),
        "keeper_state": ObservationTermCfg(func=obs.keeper_state),
    }
