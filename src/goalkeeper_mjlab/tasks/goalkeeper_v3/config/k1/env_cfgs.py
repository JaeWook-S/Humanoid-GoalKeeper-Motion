"""골키퍼 환경. 나눠 둔 설정을 하나로 묶고, 시뮬레이션과 센서를 정한다.

| 알고 싶은 것 | 파일 |
|---|---|
| 무엇에 점수를 주는가 | ``reward_cfgs.py`` |
| 로봇과 외란을 얼마나 흔드는가, 걷던 자세로 시작하는 비율 | ``event_cfgs.py`` |
| 정책이 무엇을 보는가 | ``observation_cfgs.py``, ``policy_contract.py`` |
| 공을 어떻게 뽑는가 | ``mdp/sampling.py`` |
| 이벤트가 언제 시작하고 끝나는가 | ``mdp/keeper.py`` |
| 걷어냄, 막음, 멈춤을 어떻게 판정하는가 | ``mdp/judges.py`` |
| 학습의 단계와 난이도 | ``mdp/stages.py`` |
| 정책이 보는 공 좌표의 잡음, 지연, 놓침 | ``mdp/ball_sight.py`` |
"""

from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.recorder_manager import RecorderTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.viewer import ViewerConfig

from goalkeeper_mjlab.robots.k1.goalkeeper import (
    WALK_JOINT_ORDER,
    get_goalkeeper_ball_cfg,
    get_goalkeeper_robot_cfg,
    get_goalkeeper_terrain_collisions,
)

from ...mdp import terminations
from ...mdp.actions import (
    DefaultOffsetJointPositionActionCfg,
    GaitFrequencyActionCfg,
)
from ...mdp.ball_sight import BallSightCfg
from ...mdp.command import KeeperCommandCfg
from ...mdp.keeper import KeeperCfg
from ...mdp.sampling import SamplingCfg
from ...mdp.walk_start import WalkHistory
from .event_cfgs import keeper_event_cfgs
from .observation_cfgs import keeper_observation_cfgs
from .reward_cfgs import keeper_reward_cfgs

NUM_ENVS = 4096
EPISODE_LENGTH_S = 20.0
PHYSICS_DT = 0.002  # 물리 500 Hz
DECIMATION = 10  # 정책 50 Hz
# Play는 공을 줄 때까지 기다리므로, 시간 초과로 로봇이 원점으로 돌아가지 않게 한다.
PLAY_EPISODE_LENGTH_S = 3600.0


def inha_k1_goalkeeper_env_cfg(
    play: bool = False, *, num_envs: int = NUM_ENVS
) -> ManagerBasedRlEnvCfg:
    """학습 환경을 만든다. 바닥은 늘 평지이다.

    ``play``면 랜덤화, 잡음, 외란 없이 로봇 한 대가 서서 공을 기다린다. 공은 터미널에 적거나
    (``mdp/typed_input.py``) 명령의 ``give_shot``과 ``give_ball``로 준다.
    """
    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            terrain=TerrainEntityCfg(
                terrain_type="plane",
                env_spacing=2.5,
                collisions=get_goalkeeper_terrain_collisions(play=play),
            ),
            num_envs=1 if play else num_envs,
            env_spacing=2.5,
            entities={
                "robot": get_goalkeeper_robot_cfg(play=play),
                "ball": get_goalkeeper_ball_cfg(),
            },
            sensors=_sensors(),
        ),
        observations=keeper_observation_cfgs(play=play),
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
            "keeper": KeeperCommandCfg(
                keeper=_play_keeper_cfg() if play else KeeperCfg(),
                typed_input=play,
                debug_vis=play,
            )
        },
        events=keeper_event_cfgs(play=play),
        # 걷던 자세로 시작한 로봇의 10프레임 기록을 첫 관측에 넣는다.
        recorders={} if play else {"walk_history": RecorderTermCfg(func=WalkHistory)},
        rewards=keeper_reward_cfgs(),
        terminations=_terminations(),
        sim=SimulationCfg(
            nconmax=160,
            njmax=2000,
            mujoco=MujocoCfg(timestep=PHYSICS_DT, iterations=10, ls_iterations=20),
        ),
        decimation=DECIMATION,
        episode_length_s=PLAY_EPISODE_LENGTH_S if play else EPISODE_LENGTH_S,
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


def _play_keeper_cfg() -> KeeperCfg:
    """공을 뽑지 않고, 공이 잡음, 지연, 놓침 없이 그대로 보이는 설정.

    검출은 정책 step마다 하나씩 온다. 골문은 로봇의 바로 뒤, 학습 범위의 가운데인 0.65 m에 놓는다.
    """
    step_s = PHYSICS_DT * DECIMATION
    return KeeperCfg(
        draws_balls=False,
        sampling=SamplingCfg(goal_yaw_spread=0.0, home_distance=(0.65, 0.65)),
        sight=BallSightCfg(
            scale_range=(0.0, 0.0),
            period_s=(step_s, step_s),
            period_jitter_s=0.0,
            random_phase=False,
            delay_s=(0.0, 0.0),
            miss_share=0.0,
            gap_share=0.0,
            freeze_share=0.0,
        ),
    )


def _terminations() -> dict[str, TerminationTermCfg]:
    """Episode를 끝내는 조건. 앞의 둘은 시간 초과이고, 나머지는 넘어진 것으로 다룬다."""
    return {
        "time_out": TerminationTermCfg(func=terminations.time_out, time_out=True),
        "episode_over": TerminationTermCfg(
            func=terminations.episode_over, params={"command_name": "keeper"}, time_out=True
        ),
        # [v1] 땅볼을 막는 깊은 자세(무릎 103도)의 몸통 높이가 0.39 m이다.
        "base_height": TerminationTermCfg(
            func=terminations.root_height_below_minimum, params={"minimum_height": 0.30}
        ),
        "tilted": TerminationTermCfg(  # [v1]
            func=terminations.tilted, params={"max_tilt": math.radians(60)}
        ),
        "root_velocity": TerminationTermCfg(  # [v1]
            func=terminations.root_velocity_above_threshold,
            params={"max_velocity_square": 400.0},
        ),
    }


def _sensors() -> tuple:
    """발 접촉, 발이 아닌 부위의 접촉, 공과 로봇의 접촉을 재는 센서."""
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
    )
