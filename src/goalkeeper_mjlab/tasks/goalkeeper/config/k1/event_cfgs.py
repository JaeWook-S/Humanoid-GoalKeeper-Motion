"""랜덤화와 외란의 크기. 이 파일만 보면 학습이 얼마나 험한지 알 수 있다.

로봇과 외란은 v3와 같다(DESIGN.md 12.1절). 관절 오차 셋(토크 손실, 관절 영점 오차, 게인 폭)만 학습 처음
500번 동안 0에서 아래 값까지 서서히 올린다(11.1절, ``mdp/curriculum.py``의 ``joint_error_window``). 시작 정책
(29999)이 이 셋을 겪은 적이 없기 때문이다. 공 좌표의 잡음과 지연은 ``mdp/ball_sight.py``에 있다.

출처 표시: [B] B-Human K1 걷기와 킥(IsaacGymRL ``envs/K1.yaml``, ``envs/K1_Ball.yaml``), [유지] position_walk.
σ는 평균 0인 정규분포의 표준편차이다.
"""

from __future__ import annotations

from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import (
    WALK_JOINT_ORDER,
    randomize_walking_torque_loss,
    reset_walking_actuator_delays,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp import events_push, events_reset, events_robot

LEG_PITCH_JOINTS = tuple(
    f"{side}_{joint}_Pitch" for side in ("Left", "Right") for joint in ("Hip", "Knee", "Ankle")
)
OTHER_JOINTS = tuple(name for name in WALK_JOINT_ORDER if name not in LEG_PITCH_JOINTS)


def _joints(names: tuple[str, ...]) -> SceneEntityCfg:
    """관절을 이름 순서 그대로 고른다."""
    return SceneEntityCfg("robot", joint_names=names, preserve_order=True)


def walk_event_cfgs(*, play: bool) -> dict[str, EventTermCfg]:
    """모든 event 설정을 만든다. Play는 랜덤화 없이 기본 자세로만 시작한다."""
    if play:
        return {
            "reset_base": EventTermCfg(func=events_reset.reset_base, mode="reset"),
            "reset_joints": EventTermCfg(
                func=events_reset.reset_joints,
                mode="reset",
                params={"asset_cfg": _joints(WALK_JOINT_ORDER)},
            ),
            "park_ball": EventTermCfg(func=events_reset.park_ball, mode="reset"),
        }
    # reset에서는 적힌 순서대로 실행된다. 영점 오차를 정한 뒤에 그 자세로 시작해야 한다.
    return {**_startup_randomization(), **_reset_randomization(), **_start_state(), **_pushes()}


def _startup_randomization() -> dict[str, EventTermCfg]:
    """학습을 시작할 때 로봇마다 한 번 뽑는 값."""
    return {
        # [유지] 좌우 발이 다른 값을 받는다. 바닥 마찰은 0이라 로봇 쪽 값이 그대로 쓰인다.
        "robot_friction": EventTermCfg(
            func=events_robot.randomize_sliding_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=(r".*_collision",)),
                "dynamic_friction_range": (0.1, 2.0),
                "num_buckets": 64,
            },
        ),
        # [유지] 바닥 반발력은 넣지 않는다. 튀는 정도는 이 감쇠 범위로 조절한다.
        "terrain_contact": EventTermCfg(
            func=events_robot.randomize_terrain_contact,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("terrain"),
                "solref_ranges": {0: (0.006, 0.03), 1: (0.95, 1.05)},
                "solimp_ranges": {0: (0.88, 0.92), 1: (0.94, 0.99), 2: (0.003, 0.01)},
                "shared_random": True,
            },
        ),
        "body_mass_com": EventTermCfg(
            func=events_robot.randomize_body_mass_com,
            mode="startup",
            params={
                "trunk_mass_scale": (0.8, 1.2),  # [B] [유지]
                "trunk_com_x": (-0.15, 0.1),  # [B] 앞뒤(m)
                "trunk_com_yz": (-0.1, 0.1),  # [B] [유지]
                "link_mass_scale": (0.98, 1.02),  # [B]
                "link_com": (-0.005, 0.005),  # [B]
            },
        ),
        # [B] 다리 관절마다 0~2 Nm. 실제로 쓰는 값은 reset마다 여기에 지금 단계의 배율을 곱한 것이다.
        "joint_torque_loss": EventTermCfg(
            func=randomize_walking_torque_loss, mode="startup", params={"loss_range": (0.0, 2.0)}
        ),
        "ball": EventTermCfg(  # [B] 4호 공에서 반지름 ±1 cm, 질량 ±10 g
            func=events_robot.randomize_ball,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "ball", geom_names=("ball_collision",), body_names=("ball",)
                ),
                "radius_offset": (-0.01, 0.01),
                "mass_offset": (-0.01, 0.01),
            },
        ),
    }


def _reset_randomization() -> dict[str, EventTermCfg]:
    """Episode마다 다시 뽑는 값. 영점 오차, 게인, 토크 손실에는 지금 단계의 배율(0~1)이 곱해진다."""
    return {
        "leg_pitch_calibration": EventTermCfg(  # [B] σ 0.05 rad
            func=events_robot.randomize_joint_calibration,
            mode="reset",
            params={"asset_cfg": _joints(LEG_PITCH_JOINTS), "std": 0.05},
        ),
        "other_joint_calibration": EventTermCfg(  # [B] σ 0.025 rad. 팔은 B-Human에 없어 [제안]
            func=events_robot.randomize_joint_calibration,
            mode="reset",
            params={"asset_cfg": _joints(OTHER_JOINTS), "std": 0.025},
        ),
        "actuator_gains": EventTermCfg(  # [B] 팔은 B-Human에 없어 나머지 관절 값을 쓴다. [제안]
            func=events_robot.randomize_actuator_gains,
            mode="reset",
            params={
                "ranges": (
                    (r".*_Ankle_.*", (0.7, 1.3), (0.8, 1.2)),
                    (r".*_Hip_Roll", (0.8, 1.2), (0.8, 1.2)),
                    (r".*", (0.95, 1.05), (0.95, 1.05)),
                )
            },
        ),
        # 시작할 때 뽑은 토크 손실(joint_torque_loss)에 지금 단계의 배율을 곱해 넣는다.
        "scale_torque_loss": EventTermCfg(func=events_robot.scale_torque_loss, mode="reset"),
        # [사용자] 0~36 ms. 범위는 robots/k1/goalkeeper.py의 WALK_MIN_DELAY, WALK_MAX_DELAY
        "actuator_delays": EventTermCfg(func=reset_walking_actuator_delays, mode="reset"),
    }


def _start_state() -> dict[str, EventTermCfg]:
    """Episode 시작 자세와 속도."""
    return {
        "reset_base": EventTermCfg(
            func=events_reset.reset_base,
            mode="reset",
            params={
                "position_range": 0.2,  # [유지]
                "random_heading": True,  # [B] [유지]
                "horizontal_speed_std": 0.3,  # [B] m/s
                "vertical_speed_std": 0.1,  # [B] m/s
                "angular_speed_std": 1.0,  # [B] 세 축, rad/s
            },
        ),
        "reset_joints": EventTermCfg(
            func=events_reset.reset_joints,
            mode="reset",
            params={
                "asset_cfg": _joints(WALK_JOINT_ORDER),
                "position_std": 0.1,  # [B] rad
                "velocity_range": 0.1,  # [유지] rad/s
            },
        ),
        "park_ball": EventTermCfg(func=events_reset.park_ball, mode="reset"),
    }


def _pushes() -> dict[str, EventTermCfg]:
    """걷는 동안의 외란."""
    return {
        "velocity_shove": EventTermCfg(
            func=events_push.shove_by_velocity,
            mode="interval",
            interval_range_s=(4.0, 4.0),  # [유지]
            params={
                "horizontal_std": 0.5,  # [유지] m/s
                "vertical_std": 0.1,  # [B] m/s
                "angular_std": 0.1,  # [B] [유지] rad/s
            },
        ),
        "long_push": EventTermCfg(
            func=events_push.LongPush,
            mode="step",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("Trunk",)),
                "interval_s": 5.0,  # [B]
                "duration_s": 2.0,  # [B]
                "force_std": 10.0,  # [B] N
                "torque_std": 2.0,  # [B] Nm
            },
        ),
    }
