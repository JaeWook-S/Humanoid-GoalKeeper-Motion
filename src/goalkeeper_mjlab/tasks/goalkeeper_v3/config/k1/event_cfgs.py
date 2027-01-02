"""랜덤화와 외란의 크기. 이 파일만 보면 학습이 얼마나 험한지 알 수 있다.

시작할 때의 흔들림(``_start_state``)만 v1보다 작고 나머지 값은 v1과 같다. 관절 오차 셋(토크 손실,
관절 영점 오차, 게인 폭)은 시작 정책(25600)이 이미 배웠으므로 처음부터 최종 크기이다. 공 좌표의 잡음과
지연은 ``mdp/ball_sight.py``에 있다.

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

from ...mdp import events_push, events_reset, events_robot
from ...mdp.walk_start import WalkStart

LEG_PITCH_JOINTS = tuple(
    f"{side}_{joint}_Pitch" for side in ("Left", "Right") for joint in ("Hip", "Knee", "Ankle")
)
OTHER_JOINTS = tuple(name for name in WALK_JOINT_ORDER if name not in LEG_PITCH_JOINTS)
START_POSITION_RANGE = 0.2  # [유지] 시작 자리를 x, y로 흔드는 거리(m)


def _joints(names: tuple[str, ...]) -> SceneEntityCfg:
    """관절을 이름 순서 그대로 고른다."""
    return SceneEntityCfg("robot", joint_names=names, preserve_order=True)


def keeper_event_cfgs(*, play: bool) -> dict[str, EventTermCfg]:
    """모든 event 설정을 만든다. Play는 랜덤화 없이 기본 자세로만 시작한다."""
    if play:
        return {
            "reset_base": EventTermCfg(func=events_reset.reset_base, mode="reset"),
            "reset_joints": EventTermCfg(
                func=events_reset.reset_joints,
                mode="reset",
                params={"asset_cfg": _joints(WALK_JOINT_ORDER)},
            ),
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
        # [B] 다리 관절마다 0~2 Nm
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
                "command_name": "keeper",
            },
        ),
    }


def _reset_randomization() -> dict[str, EventTermCfg]:
    """Episode마다 다시 뽑는 값."""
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
        # [사용자] 0~36 ms. 범위는 robots/k1/goalkeeper.py의 WALK_MIN_DELAY, WALK_MAX_DELAY
        "actuator_delays": EventTermCfg(func=reset_walking_actuator_delays, mode="reset"),
    }


def _start_state() -> dict[str, EventTermCfg]:
    """Episode 시작 자세와 속도. 80%는 서 있는 자세, 20%는 35100이 걷던 자세이다 [사용자].

    서 있는 자세를 흔드는 크기는 v1(B-Human 값)의 1/3~1/2이다 [사용자]. 공의 절반 남짓이 시작 직후에 와서,
    v1 값 그대로면 몸을 바로잡느라 발 뻗기 공의 실점이 25%에서 35%로 는다 [실측].
    """
    return {
        "reset_base": EventTermCfg(
            func=events_reset.reset_base,
            mode="reset",
            params={
                "position_range": START_POSITION_RANGE,
                "random_heading": True,  # [B] [유지]
                "horizontal_speed_std": 0.1,  # [사용자] m/s. v1은 0.3
                "vertical_speed_std": 0.03,  # [사용자] m/s. v1은 0.1
                "angular_speed_std": 0.33,  # [사용자] 세 축, rad/s. v1은 1.0
            },
        ),
        "reset_joints": EventTermCfg(
            func=events_reset.reset_joints,
            mode="reset",
            params={
                "asset_cfg": _joints(WALK_JOINT_ORDER),
                "position_std": 0.05,  # [사용자] rad. v1은 0.1
                "velocity_range": 0.1,  # [유지] rad/s
            },
        ),
        # 뽑힌 로봇의 자세와 관절 영점을 걷던 순간의 것으로 바꾼다. 위의 둘보다 뒤에 있어야 한다.
        "walk_start": EventTermCfg(
            func=WalkStart,
            mode="reset",
            params={
                "share": 0.2,
                "position_range": START_POSITION_RANGE,
                "asset_cfg": _joints(WALK_JOINT_ORDER),
            },
        ),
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
