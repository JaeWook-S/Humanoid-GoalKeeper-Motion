"""goalkeeper 환경. 나눠 둔 설정을 하나로 묶고, 시뮬레이션과 센서를 정한다.

| 알고 싶은 것 | 파일 |
|---|---|
| 무엇에 점수를 주는가 | ``reward_cfgs.py`` |
| 로봇과 외란을 얼마나 흔드는가 | ``event_cfgs.py`` |
| 지형 | ``terrain_cfgs.py`` |
| 정책이 무엇을 보는가 | ``observation_cfgs.py``, ``policy_contract.py`` |
| 걷기 목표를 어떻게 주는가 | ``mdp/goal_sampling.py``, ``mdp/goal_command.py`` |
| 공과 슛을 어떻게 주는가 | ``mdp/keeper_sampling.py``, ``mdp/shots.py`` |
| 신호를 언제 켜고 끄며 어떻게 판정하는가 | ``mdp/keeper_signal.py``, ``mdp/keeper_tracking.py`` |
| 정책이 보는 공 좌표의 잡음, 지연, 놓침 | ``mdp/ball_sight.py`` |
| 공의 종류 여섯 단계와 속도 상한 | ``mdp/keeper_levels.py`` |
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sensor.builtin_sensor import ObjRef
from mjlab.sensor.raycast_sensor import RayCastSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.viewer import ViewerConfig

from goalkeeper_mjlab.robots.k1.goalkeeper import (
    WALK_JOINT_ORDER,
    get_goalkeeper_ball_cfg,
    get_goalkeeper_robot_cfg,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp import terminations
from goalkeeper_mjlab.tasks.goalkeeper.mdp.actions import (
    DefaultOffsetJointPositionActionCfg,
    GaitFrequencyActionCfg,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSightCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.curriculum import terrain_levels
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_command import WalkGoalCommandCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_tracking import GoalNoiseCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_sampling import KeeperSamplingCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_signal import KeeperCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.state import HeightScanPatternCfg

from .event_cfgs import walk_event_cfgs
from .observation_cfgs import walk_observation_cfgs
from .reward_cfgs import walk_reward_cfgs
from .terrain_cfgs import walk_terrain_cfg

WALK_NUM_ENVS = 4096
WALK_EPISODE_LENGTH_S = 30.0
PHYSICS_DT = 0.002  # 물리 500 Hz
DECIMATION = 10  # 정책 50 Hz
# Play는 입력한 목표를 유지하므로, 시간 초과로 로봇만 원점으로 돌아가지 않게 한다.
WALK_PLAY_EPISODE_LENGTH_S = 3600.0


def inha_k1_goalkeeper_env_cfg(
    play: bool = False,
    *,
    num_envs: int = WALK_NUM_ENVS,
    rough_terrain: bool = True,
) -> ManagerBasedRlEnvCfg:
    """학습 환경을 만든다.

    ``play``면 평지에서 랜덤화 없이 로봇 한 대가 목표 입력을 기다린다. ``rough_terrain=False``는
    랜덤화와 외란은 그대로 두고 바닥만 평평하게 한다(평가용). 키퍼 episode와 이벤트는 평지 칸의
    로봇에만 주므로(``mdp/goal_command.py``), 지형 칸이 없는 평지에서는 모든 로봇이 받을 수 있다.
    """
    rough = rough_terrain and not play
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=walk_terrain_cfg(play=play, rough=rough),
            num_envs=1 if play else num_envs,
            env_spacing=2.5,
            entities={
                "robot": get_goalkeeper_robot_cfg(play=play),
                "ball": get_goalkeeper_ball_cfg(),
            },
            sensors=_sensors(),
        ),
        observations=walk_observation_cfgs(play=play),
        actions={
            # 이 순서가 정책 출력의 순서이다: 관절 20개, 박자 1개.
            "joint_pos": DefaultOffsetJointPositionActionCfg(
                entity_name="robot",
                actuator_names=WALK_JOINT_ORDER,
                scale=1.0,
                preserve_order=True,
                use_default_offset=True,
                clip=None,
            ),
            "gait_frequency": GaitFrequencyActionCfg(entity_name="robot"),
        },
        commands={
            "motion": WalkGoalCommandCfg(
                play=play,
                play_terminal_input=play,
                # 입력한 목표(빨간 점과 화살표)와 골문(흰 선)을 Play 화면에만 표시한다.
                debug_vis=play,
                stay_on_terrain_patch=rough,
                noise=GoalNoiseCfg(scale_range=(0.0, 0.0) if play else (0.0, 2.0)),
                keeper=KeeperCfg(
                    sight=_ball_sight_cfg(play=play), sampling=_keeper_sampling_cfg(play=play)
                ),
            )
        },
        events=walk_event_cfgs(play=play),
        rewards=walk_reward_cfgs(),
        terminations=_terminations(),
        curriculum={"terrain_levels": CurriculumTermCfg(func=terrain_levels)} if rough else {},
        sim=SimulationCfg(
            nconmax=160,
            njmax=2000,
            mujoco=MujocoCfg(timestep=PHYSICS_DT, iterations=10, ls_iterations=20),
        ),
        decimation=DECIMATION,
        episode_length_s=WALK_PLAY_EPISODE_LENGTH_S if play else WALK_EPISODE_LENGTH_S,
        scale_rewards_by_dt=True,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_BODY,
            entity_name="robot",
            body_name="Trunk",
            distance=3.0,
            elevation=-15.0,
            azimuth=120.0,
        ),
    )


def _ball_sight_cfg(*, play: bool) -> BallSightCfg:
    """정책이 보는 공 좌표의 설정. Play에서는 공이 잡음, 지연, 놓침 없이 그대로 보인다.

    Play의 검출은 정책 step마다 하나씩 온다(카메라 주기 = step 시간, 어긋남 없음). 학습의 값은
    DESIGN.md 10.1절과 10.2절에 있다.
    """
    if not play:
        return BallSightCfg()
    step_s = PHYSICS_DT * DECIMATION
    return BallSightCfg(
        scale_range=(0.0, 0.0),
        period_s=(step_s, step_s),
        period_jitter_s=0.0,
        random_phase=False,
        delay_s=(0.0, 0.0),
        miss_share=0.0,
        gap_share=0.0,
        lost_share=0.0,
        freeze_share=0.0,
        outlier_share=0.0,
    )


def _keeper_sampling_cfg(*, play: bool) -> KeeperSamplingCfg:
    """공 상황을 뽑는 설정. Play에서는 골문을 로봇의 바로 뒤에 놓는다(DESIGN.md 15장 [제안]).

    Play에서 직접 준 공과 슛은 그때마다 로봇 뒤에 골문을 다시 놓는다. 골대 바깥 방향은 로봇이 보는
    방향 그대로이고(방향 차이 0), 골라인까지의 거리는 학습 범위 0.3~1.0 m의 가운데인 0.65 m이다.
    그래서 입력한 슛 ``s dy z v``는 로봇의 정면에서 오고, 좌우 ``dy``는 로봇이 볼 때의 왼쪽이다.
    학습과 평가의 학습 조건은 방향과 거리를 무작위로 뽑는다.
    """
    if not play:
        return KeeperSamplingCfg()
    return KeeperSamplingCfg(goal_yaw_spread=0.0, home_distance=(0.65, 0.65))


def _terminations() -> dict[str, TerminationTermCfg]:
    """Episode를 끝내는 조건(DESIGN.md 12.3절). 넘어짐은 낮은 몸통이나 큰 기울기로 판단한다."""
    height_scanner = SceneEntityCfg("height_scanner")
    return {
        "time_out": TerminationTermCfg(func=terminations.time_out, time_out=True),
        # [제안] v3는 0.35 m. 땅볼을 막는 깊은 자세(무릎 103도)의 몸통 높이가 0.39 m라서 낮췄다.
        # 아래쪽만 본다. 점프해서 높이 뜬 로봇은 끝내지 않는다.
        "base_height": TerminationTermCfg(
            func=terminations.root_height_below_minimum,
            params={"minimum_height": 0.30, "sensor_cfg": height_scanner},
        ),
        # [제안] 60도 넘게 기울면 넘어진 것으로 본다.
        "tilted": TerminationTermCfg(
            func=terminations.tilted, params={"max_tilt": math.radians(60)}
        ),
        "root_velocity": TerminationTermCfg(
            func=terminations.root_velocity_above_threshold,
            params={"max_velocity_square": 400.0},
        ),
        # 공을 쫓다가 지형 끝 밖으로 나간 로봇. 오류로 학습을 멈추지 않고 그 episode만 끝낸다.
        "left_terrain": TerminationTermCfg(
            func=terminations.robot_left_terrain, params={"sensor_cfg": height_scanner}
        ),
    }


def _sensors() -> tuple:
    """발 접촉, 발이 아닌 부위의 접촉, 공과 로봇의 접촉, 발밑 땅 높이를 재는 센서."""
    return (
        ContactSensorCfg(
            name="feet_ground",
            primary=ContactMatch(
                mode="body", pattern=("left_foot_link", "right_foot_link"), entity="robot"
            ),
            secondary=None,
            fields=("found", "force"),
            reduce="netforce",
            history_length=3,
            track_air_time=True,
        ),
        ContactSensorCfg(
            name="nonfoot_ground",
            primary=ContactMatch(
                mode="body",
                pattern=r"^(?!left_foot_link$)(?!right_foot_link$).+$",
                entity="robot",
            ),
            secondary=None,
            fields=("force",),
            reduce="netforce",
            history_length=3,
        ),
        # 공이 닿는 순간은 0.02초보다 짧을 수 있으므로 한 정책 step의 물리 step 10개를 모두 본다.
        ContactSensorCfg(
            name="ball_robot",
            primary=ContactMatch(mode="body", pattern="ball", entity="ball"),
            secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
            fields=("force",),
            reduce="netforce",
            history_length=10,
        ),
        # 로봇과 공은 group 2와 3이므로, 지형(group 0)만 재면 로봇과 공에 맞지 않는다.
        RayCastSensorCfg(
            name="height_scanner",
            frame=ObjRef(type="body", name="Trunk", entity="robot"),
            pattern=HeightScanPatternCfg(size=(0.3, 0.3), resolution=0.1),
            ray_alignment="yaw",
            max_distance=100.0,
            include_geom_groups=(0,),
        ),
    )
