"""보상의 종류와 가중치. 이 파일만 보면 무엇에 점수를 주는지 알 수 있다.

가중치는 초당 점수이다(환경이 step 시간 0.02초를 곱한다). "한 번"이라고 적은 것(``fall``,
``goal_conceded``, ``ball_saved``, ``ball_trap``, ``wrong_touch``, ``jump_landing``)은 일이 일어난
순간의 점수이다.
출처 표시: [v3] walk_kick_v3 그대로, [B] B-Human K1 걷기와 킥, [유지] position_walk, [사용자] 사용자가
정한 값, [제안] 새로 정한 값. 값과 이유는 DESIGN.md 8.2절(신호 1의 보상), 8.3절(늘 주는 보상)에 있다.

걷기 보상은 v3와 같고 8.3절의 항목만 다르다. 골키퍼 신호가 1일 때 바뀌는 것은 각 함수의 설명에 있다.
상태를 가진 보상(``standing_yaw_hold``, ``jump_landing``, ``feet_landing_speed``, ``trunk_twist``)은
가중치를 0으로 두지 않는다. 보상 manager는 가중치가 0인 항목을 부르지 않아서, 나중에 켜면 기억한 값이
어긋난다.
"""

from __future__ import annotations

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_ARM_JOINTS, WALK_JOINT_ORDER
from goalkeeper_mjlab.tasks.goalkeeper.mdp import (
    rewards_body,
    rewards_feet,
    rewards_goal,
    rewards_keeper,
)

COMMAND = "motion"


def _joints(names: tuple[str, ...] = WALK_JOINT_ORDER) -> SceneEntityCfg:
    """관절을 이름 순서 그대로 고른다."""
    return SceneEntityCfg("robot", joint_names=names, preserve_order=True)


def _feet() -> SceneEntityCfg:
    """``[왼발, 오른발]``을 고른다."""
    names = ("left_foot_link", "right_foot_link")
    return SceneEntityCfg("robot", body_names=names, preserve_order=True)


def walk_reward_cfgs() -> dict[str, RewardTermCfg]:
    """모든 보상 설정을 만든다."""
    return {**_goal_rewards(), **_keeper_rewards(), **_body_rewards(), **_feet_rewards()}


def _goal_rewards() -> dict[str, RewardTermCfg]:
    """목표로 가서 멈추게 하는 보상. 골키퍼 신호가 1이면 ``goal_progress``만 남는다."""
    return {
        # [사용자] 2.0 m/s까지 빠를수록 점수를 준다. 29999는 1.5 m/s에 2.0점으로 배웠다. 속도를
        # max_speed로 나누므로 가중치도 v3처럼 2.67로 올려야 1 m 다가갈 때의 점수가 그대로이다.
        # 신호 1에서는 공 뒤로 돌아가는 거리로 잰다.
        "goal_progress": RewardTermCfg(
            func=rewards_goal.goal_progress,
            weight=2.67,
            params={"command_name": COMMAND, "max_speed": 2.0},
        ),
        "goal_position_coarse": RewardTermCfg(
            func=rewards_goal.goal_position_coarse,
            weight=1.0,
            params={"command_name": COMMAND, "scale": 4.0},
        ),
        "goal_position_fine": RewardTermCfg(
            func=rewards_goal.goal_position_fine,
            weight=2.0,
            params={"command_name": COMMAND, "tolerance": 0.10, "scale": 0.15},
        ),
        "goal_heading": RewardTermCfg(
            func=rewards_goal.goal_heading,
            weight=1.0,
            params={
                "command_name": COMMAND,
                "tolerance": 0.12,
                "scale": 0.2,
                "distance_scale": 0.5,
            },
        ),
        "goal_hold": RewardTermCfg(
            func=rewards_goal.goal_hold,
            weight=3.0,
            params={
                "command_name": COMMAND,
                "max_distance": 0.25,
                "speed_scale": 0.1,
                "yaw_weight": 0.25,
            },
        ),
        # [제안] 0 0 0 뒤 1 m 밀리면 -1점
        "stop_slide": RewardTermCfg(
            func=rewards_goal.stop_slide, weight=-1.0, params={"command_name": COMMAND}
        ),
        # [v3] 곧게 걸을 때(목표 위치와 도착 후 각도가 모두 앞쪽 30도 안)와 서 있을 때, 몸통 회전
        # 속도가 기준(각도 오차 x 4)에서 벗어나면 벌점. sigma 1.0은 v3 학습에서 쓴 값이다(v3 저장소는
        # 0.25). 걸을 때 몸이 한쪽으로 돌아가거나 좌우로 비틀리는 것을 막는다.
        "goal_yaw_rate": RewardTermCfg(
            func=rewards_goal.goal_yaw_rate,
            weight=-0.5,
            params={"command_name": COMMAND, "max_angle": 0.5236, "tracking_sigma": 1.0},
        ),
        # [제안] 도착한 뒤 돌아간 각도(rad)의 제곱. 0.1 rad 돌면 초당 -0.5점(DESIGN.md 9.2절)
        "standing_yaw_hold": RewardTermCfg(
            func=rewards_goal.StandingYawHold, weight=-50.0, params={"command_name": COMMAND}
        ),
    }


def _keeper_rewards() -> dict[str, RewardTermCfg]:
    """골키퍼 신호 1에서 주는 보상: 막기, 발 앞에 멈추기, 걷어내기(DESIGN.md 8.2절).

    판정은 ``mdp/keeper_signal.py``가 하고 ``mdp/rewards_keeper.py``가 점수로 돌려준다.
    """
    params = {"command_name": COMMAND}
    return {
        "goal_conceded": RewardTermCfg(  # [제안] 실점 한 번에 -10점
            func=rewards_keeper.goal_conceded, weight=-10.0, params=dict(params)
        ),
        "ball_saved": RewardTermCfg(  # [제안] 막음 한 번에 +2점
            func=rewards_keeper.ball_saved, weight=2.0, params=dict(params)
        ),
        # [제안] 예측 통과점을 막아도 되는 부위로 가린 정도 exp(-(d / 0.2)^2). 중간 공의 팔은 절반
        "intercept_cover": RewardTermCfg(
            func=rewards_keeper.intercept_cover,
            weight=2.0,
            params={
                "command_name": COMMAND,
                "asset_cfg": SceneEntityCfg("robot"),
                "sigma": 0.2,
                "arm_share": 0.5,
            },
        ),
        "ball_trap": RewardTermCfg(  # [제안] 빠른 땅볼을 발 앞에 멈춘 한 번에 +1점
            func=rewards_keeper.ball_trap, weight=1.0, params=dict(params)
        ),
        "ball_direction": RewardTermCfg(  # [v3][B]
            func=rewards_keeper.ball_direction, weight=10.0, params=dict(params)
        ),
        "ball_speed": RewardTermCfg(  # [v3]
            func=rewards_keeper.ball_speed, weight=4.0, params=dict(params)
        ),
        "ball_strong": RewardTermCfg(  # [v3]
            func=rewards_keeper.ball_strong, weight=5.0, params=dict(params)
        ),
        "clear_time": RewardTermCfg(  # [v3의 kick_time] 1초 늦을 때마다 -1점
            func=rewards_keeper.clear_time, weight=-1.0, params=dict(params)
        ),
        # [사용자]의 생각: 먼 공으로 나가지 않는다. 크기는 [제안]: 공 쪽으로 1 m 다가갈 때 -3점
        "far_ball_approach": RewardTermCfg(
            func=rewards_keeper.far_ball_approach, weight=-3.0, params=dict(params)
        ),
        "wrong_touch": RewardTermCfg(  # 한 번에 -1점 [v3의 1~3단계 값]
            func=rewards_keeper.wrong_touch, weight=-1.0, params=dict(params)
        ),
        # [제안] 착지한 발마다, 닿기 직전의 하강 속도가 2.0 m/s를 넘은 만큼 1 m/s에 -5점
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
    """넘어지지 않고 무리 없이 움직이게 하는 보상."""
    height_sensor = SceneEntityCfg("height_scanner")
    return {
        # [B] -100을 0.12초 동안 주는 것과 합계가 같다.
        "fall": RewardTermCfg(func=rewards_body.fall, weight=-12.0),
        # [사용자] v3 그대로 -40, 목표 0.52 m. position_walk는 -20. 신호 1에서는 0.25배 [제안]
        "base_height": RewardTermCfg(
            func=rewards_body.base_height_l2,
            weight=-40.0,
            params={
                "command_name": COMMAND,
                "target_height": 0.52,
                "signal_share": 0.25,
                "sensor_cfg": height_sensor,
            },
        ),
        "orientation": RewardTermCfg(  # 걷어내려고 공에 닿은 뒤에는 두 배 [v3][B]
            func=rewards_body.projected_gravity_l2,
            weight=-5.0,
            params={"command_name": COMMAND},
        ),
        "lin_vel_z": RewardTermCfg(  # 신호 1에서 높은 공이 1초 안에 올 때는 0 [제안]
            func=rewards_body.lin_vel_z_l2, weight=-2.0, params={"command_name": COMMAND}
        ),
        "ang_vel_xy": RewardTermCfg(func=rewards_body.ang_vel_xy_l2, weight=-0.2),
        # [booster_mjlab] 몸 전체 각운동량 제곱. 팔을 다리와 반대로 흔들고 몸통 비틀림을 줄이게 한다.
        # 센서는 로봇 파일 k1.xml에 원래 있는 root_angmom(몸통 아래 몸 전체)이다.
        "angular_momentum": RewardTermCfg(
            func=rewards_body.angular_momentum,
            weight=-0.005,
            params={"sensor_name": "robot/root_angmom"},
        ),
        # [제안] 몸통이 걸음마다 좌우로 왔다 갔다 하는 비틀림. 몸통 회전 속도에서 최근 0.5초 평균을 빼서
        # 일부러 도는 회전은 빼고, 골키퍼 신호가 켜진 동안만 끈다. sigma 1.0은 goal_yaw_rate와 같다.
        "trunk_twist": RewardTermCfg(
            func=rewards_body.TrunkTwistPenalty,
            weight=-1.0,
            params={"command_name": COMMAND, "window_s": 0.5, "tracking_sigma": 1.0},
        ),
        "root_acc": RewardTermCfg(
            func=rewards_body.root_acc_l2,
            weight=-1e-4,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("Trunk",))},
        ),
        # [B] position_walk는 -1. 공이 로봇에 닿은 step은 세지 않는다(공과 닿는 것은 벌점 없음) [제안]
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
        "power": RewardTermCfg(  # [유지] B-Human은 -2e-3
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
        "standing_hip_roll": RewardTermCfg(  # [B]
            func=rewards_body.standing_hip_roll,
            weight=-1.0,
            params={
                "command_name": COMMAND,
                "asset_cfg": _joints(("Left_Hip_Roll", "Right_Hip_Roll")),
            },
        ),
        "arm_posture": RewardTermCfg(  # [유지] 신호 1에서 중간, 높은 공이 오는 동안은 0 [제안]
            func=rewards_body.ArmPosturePenalty,
            weight=-0.1,
            params={
                "asset_cfg": _joints(WALK_ARM_JOINTS),
                "command_name": COMMAND,
                "std_standing": {r".*": 0.05},
                "std_walking": {r".*": 0.15},
                "std_running": {
                    r".*_Shoulder_Pitch": 0.5,
                    r".*_Shoulder_Roll": 0.15,
                    r".*_Elbow_.*": 0.15,
                },
                "walking_threshold": 0.05,
                "running_threshold": 1.0,
            },
        ),
    }


def _feet_rewards() -> dict[str, RewardTermCfg]:
    """발을 들고 딛는 방법에 대한 보상. 따로 적지 않은 것은 [B], ``feet_slip``은 [유지].

    ``feet_distance``와 ``feet_yaw_*``는 골키퍼 신호가 1이면 -0.25로 줄어든다(``kick_share``, v3의 킥
    때 값). ``feet_swing``과 ``feet_height``는 신호 1에서 공을 막는 순간에 0이다.
    """
    return {
        "feet_swing": RewardTermCfg(
            func=rewards_feet.feet_swing,
            weight=3.0,
            params={
                "command_name": COMMAND,
                "sensor_name": "feet_ground",
                "swing_period": 0.2,
                "threshold": 1.0,
                "slow_speed": 0.2,
                "fast_speed": 1.0,
                "fast_reduction": 0.75,
            },
        ),
        # 드는 발이 3 cm보다 낮거나 7 cm보다 높으면 벌점. 신호 1에서는 3 cm 아래쪽만 본다.
        # v2에서 사용자가 승인한 규칙이다(DESIGN.md 8.3절). v3는 4 cm보다 낮은 것만 보았다.
        "feet_height": RewardTermCfg(
            func=rewards_feet.feet_height,
            weight=-2.0,
            params={
                "command_name": COMMAND,
                "asset_cfg": _feet(),
                "swing_period": 0.2,
                "min_height": 0.03,
                "max_height": 0.07,
            },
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
        "feet_distance": RewardTermCfg(
            func=rewards_feet.feet_distance,
            weight=-1.0,
            params={
                "command_name": COMMAND,
                "asset_cfg": _feet(),
                "min_distance": 0.192,
                "kick_share": 0.25,
            },
        ),
        # [유지] position_walk의 feet_offset_x, feet_offset_y(각 -5)를 서 있을 때만 쓴다.
        "feet_standing_x": RewardTermCfg(
            func=rewards_feet.feet_standing_x,
            weight=-5.0,
            params={"command_name": COMMAND, "asset_cfg": _feet()},
        ),
        "feet_standing_y": RewardTermCfg(
            func=rewards_feet.feet_standing_y,
            weight=-5.0,
            params={"command_name": COMMAND, "asset_cfg": _feet(), "target_distance": 0.192},
        ),
        "feet_yaw_diff": RewardTermCfg(
            func=rewards_feet.feet_yaw_diff,
            weight=-1.0,
            params={"command_name": COMMAND, "asset_cfg": _feet(), "kick_share": 0.25},
        ),
        "feet_yaw_mean": RewardTermCfg(
            func=rewards_feet.feet_yaw_mean,
            weight=-1.0,
            params={"command_name": COMMAND, "asset_cfg": _feet(), "kick_share": 0.25},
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
