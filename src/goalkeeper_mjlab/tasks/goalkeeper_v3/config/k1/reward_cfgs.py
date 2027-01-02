"""보상의 종류와 가중치(docs/PLAN_V3.md 7장). 이 파일만 보면 무엇에 점수를 주는지 알 수 있다.

가중치는 초당 점수이다(환경이 step 시간 0.02초를 곱한다). "한 번"이라고 적은 것은 일이 일어난 순간의
점수이다. 출처 표시는 계획과 같다: [사용자], [v1], [B], [제안].

상태를 가진 보상(``jump_landing``, ``feet_landing_speed``)은 가중치를 0으로 두지 않는다. 보상 manager는
가중치가 0인 항목을 부르지 않아서, 나중에 켜면 기억한 값이 어긋난다.
"""

from __future__ import annotations

import math

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_ARM_JOINTS, WALK_JOINT_ORDER

from ...mdp import rewards_body, rewards_feet, rewards_keeper

COMMAND = {"command_name": "keeper"}


def _joints(names: tuple[str, ...] = WALK_JOINT_ORDER) -> SceneEntityCfg:
    """관절을 이름 순서 그대로 고른다."""
    return SceneEntityCfg("robot", joint_names=names, preserve_order=True)


def _feet() -> SceneEntityCfg:
    """``[왼발, 오른발]``을 고른다."""
    names = ("left_foot_link", "right_foot_link")
    return SceneEntityCfg("robot", body_names=names, preserve_order=True)


def keeper_reward_cfgs() -> dict[str, RewardTermCfg]:
    """모든 보상 설정을 만든다."""
    return {**_keeper_rewards(), **_body_rewards(), **_feet_rewards()}


def _keeper_rewards() -> dict[str, RewardTermCfg]:
    """막기, 멈추기, 걷어내기(7.1절). 판정은 ``mdp/keeper.py``와 ``mdp/judges.py``가 한다."""
    return {
        "goal_conceded": RewardTermCfg(  # [v1] 한 번
            func=rewards_keeper.goal_conceded, weight=-10.0, params=dict(COMMAND)
        ),
        "ball_saved": RewardTermCfg(  # [v1] 한 번
            func=rewards_keeper.ball_saved, weight=2.0, params=dict(COMMAND)
        ),
        # [v1] 예측 통과점을 막아도 되는 부위로 가린 정도 exp(-(d / 0.2)^2). 중간 공의 팔은 절반
        "intercept_cover": RewardTermCfg(
            func=rewards_keeper.intercept_cover,
            weight=2.0,
            params={**COMMAND, "asset_cfg": SceneEntityCfg("robot"), "sigma": 0.2, "arm_share": 0.5},
        ),
        "ball_trap": RewardTermCfg(  # [제안] 한 번. 정면의 빠른 땅볼을 느리게 만든 정도(0~1)
            func=rewards_keeper.ball_trap, weight=5.0, params=dict(COMMAND)
        ),
        "ball_direction": RewardTermCfg(  # [B]
            func=rewards_keeper.ball_direction, weight=10.0, params=dict(COMMAND)
        ),
        "ball_speed": RewardTermCfg(  # [v1]
            func=rewards_keeper.ball_speed, weight=4.0, params=dict(COMMAND)
        ),
        "ball_strong": RewardTermCfg(  # [v1]
            func=rewards_keeper.ball_strong, weight=5.0, params=dict(COMMAND)
        ),
        "clear_time": RewardTermCfg(  # [v1], 거리 0.8 m는 [제안]
            func=rewards_keeper.clear_time, weight=-1.0, params=dict(COMMAND)
        ),
        "wrong_touch": RewardTermCfg(  # [v1] 한 번
            func=rewards_keeper.wrong_touch, weight=-1.0, params=dict(COMMAND)
        ),
        # [v1] 1 m 다가갈 때 -3점, 거리 0.8~1.0 m는 [제안]
        "far_ball_approach": RewardTermCfg(
            func=rewards_keeper.far_ball_approach, weight=-3.0, params=dict(COMMAND)
        ),
        # [v1] 착지한 발마다, 닿기 직전의 하강 속도가 2.0 m/s를 넘은 만큼 1 m/s에 -5점
        "jump_landing": RewardTermCfg(
            func=rewards_keeper.JumpLandingPenalty,
            weight=-5.0,
            params={
                "asset_cfg": _feet(),
                "sensor_name": "feet_ground",
                "threshold": 1.0,
                "limit": 2.0,
            },
        ),
    }


def _body_rewards() -> dict[str, RewardTermCfg]:
    """자세와 안정(7.2절). 넘어지지 않고 무리 없이 움직이고, 끝나면 안정되게 선다."""
    return {
        # [제안] 마무리 1초 동안만. 걷는 정책이 이어받을 수 있게 멈춰 선다.
        "settle": RewardTermCfg(
            func=rewards_body.settle, weight=2.0, params={**COMMAND, "speed_scale": 0.3}
        ),
        # [제안] 몸이 걷어낼 방향에서 60도 넘게 돌아간 만큼(rad)의 제곱
        "face_kick": RewardTermCfg(
            func=rewards_body.face_kick,
            weight=-2.0,
            params={**COMMAND, "max_angle": math.radians(60)},
        ),
        # [B] 한 번. -100을 0.12초 동안 주는 것과 합계가 같다.
        "fall": RewardTermCfg(func=rewards_body.fall, weight=-12.0),
        # -40 x 0.25 [v1]. 땅볼이 1초 안에 올 때와 높은 공이 올 때는 0 [제안]
        "base_height": RewardTermCfg(
            func=rewards_body.base_height_l2,
            weight=-10.0,
            params={**COMMAND, "target_height": 0.52},
        ),
        "orientation": RewardTermCfg(  # 걷어내려고 공에 닿은 뒤에는 두 배 [B]
            func=rewards_body.projected_gravity_l2, weight=-5.0, params=dict(COMMAND)
        ),
        # 정면의 빠른 땅볼과 높은 공이 1초 안에 올 때는 0 [제안]
        "lin_vel_z": RewardTermCfg(
            func=rewards_body.lin_vel_z_l2, weight=-2.0, params=dict(COMMAND)
        ),
        "ang_vel_xy": RewardTermCfg(func=rewards_body.ang_vel_xy_l2, weight=-0.2),
        "root_acc": RewardTermCfg(
            func=rewards_body.root_acc_l2,
            weight=-1e-4,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("Trunk",))},
        ),
        # [B] 공이 로봇에 닿은 step은 세지 않는다 [v1].
        "collision": RewardTermCfg(
            func=rewards_body.undesired_contacts,
            weight=-2.0,
            params={
                "sensor_name": "nonfoot_ground",
                "ball_sensor_name": "ball_robot",
                "threshold": 1.0,
            },
        ),
        "torques": RewardTermCfg(
            func=rewards_body.joint_torques_l2, weight=-2e-4, params={"asset_cfg": _joints()}
        ),
        "torque_tiredness": RewardTermCfg(
            func=rewards_body.torque_tiredness, weight=-0.01, params={"asset_cfg": _joints()}
        ),
        "power": RewardTermCfg(
            func=rewards_body.power_positive, weight=-2e-4, params={"asset_cfg": _joints()}
        ),
        "dof_vel": RewardTermCfg(
            func=rewards_body.joint_vel_l2, weight=-1e-4, params={"asset_cfg": _joints()}
        ),
        "dof_acc": RewardTermCfg(
            func=rewards_body.joint_acc_l2, weight=-1e-7, params={"asset_cfg": _joints()}
        ),
        "action_rate": RewardTermCfg(func=rewards_body.action_rate_l2, weight=-1.0),
        "dof_pos_limits": RewardTermCfg(
            func=rewards_body.joint_pos_limits_count, weight=-1.0, params={"asset_cfg": _joints()}
        ),
        "joint_target_limits": RewardTermCfg(  # [B]
            func=rewards_body.joint_target_limits_count,
            weight=-1.0,
            params={"action_name": "joint_pos", "asset_cfg": _joints()},
        ),
        "arm_posture": RewardTermCfg(  # 중간, 높은 공이 오는 동안은 0 [v1]
            func=rewards_body.ArmPosturePenalty,
            weight=-0.1,
            params={
                **COMMAND,
                "asset_cfg": _joints(WALK_ARM_JOINTS),
                "std_walking": {r".*": 0.15},
                "std_running": {
                    r".*_Shoulder_Pitch": 0.5,
                    r".*_Shoulder_Roll": 0.15,
                    r".*_Elbow_.*": 0.15,
                },
                "running_threshold": 1.0,
            },
        ),
    }


def _feet_rewards() -> dict[str, RewardTermCfg]:
    """발을 들고 딛는 방법(7.2절) [B]. ``feet_swing``과 ``feet_height``는 막는 순간에 0이다."""
    return {
        "feet_swing": RewardTermCfg(
            func=rewards_feet.feet_swing,
            weight=3.0,
            params={
                **COMMAND,
                "sensor_name": "feet_ground",
                "swing_period": 0.2,
                "threshold": 1.0,
                "slow_speed": 0.2,
                "fast_speed": 1.0,
                "fast_reduction": 0.75,
            },
        ),
        "feet_height": RewardTermCfg(  # [v1] 드는 발이 3 cm보다 낮으면 벌점
            func=rewards_feet.feet_height,
            weight=-2.0,
            params={**COMMAND, "asset_cfg": _feet(), "swing_period": 0.2, "min_height": 0.03},
        ),
        "feet_landing_speed": RewardTermCfg(
            func=rewards_feet.LandingSpeedPenalty,
            weight=-0.1,
            params={"asset_cfg": _feet(), "sensor_name": "feet_ground", "threshold": 1.0},
        ),
        "feet_slip": RewardTermCfg(
            func=rewards_feet.feet_slip,
            weight=-0.1,
            params={"asset_cfg": _feet(), "sensor_name": "feet_ground", "threshold": 1.0},
        ),
        # [v1]의 신호 1 값. 너무 좁을 때만 벌점이어서 발 뻗기를 막지 않는다.
        "feet_distance": RewardTermCfg(
            func=rewards_feet.feet_distance,
            weight=-0.25,
            params={"asset_cfg": _feet(), "min_distance": 0.192},
        ),
        "feet_yaw_diff": RewardTermCfg(
            func=rewards_feet.feet_yaw_diff, weight=-0.25, params={"asset_cfg": _feet()}
        ),
        "feet_yaw_mean": RewardTermCfg(
            func=rewards_feet.feet_yaw_mean, weight=-0.25, params={"asset_cfg": _feet()}
        ),
        "feet_roll": RewardTermCfg(
            func=rewards_feet.feet_roll_l2, weight=-0.1, params={"asset_cfg": _feet()}
        ),
        "gait_frequency_range": RewardTermCfg(
            func=rewards_feet.gait_frequency_excess,
            weight=-0.1,
            params={"action_name": "gait_frequency"},
        ),
    }
