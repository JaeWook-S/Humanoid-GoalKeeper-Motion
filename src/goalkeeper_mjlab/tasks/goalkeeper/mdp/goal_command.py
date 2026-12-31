"""목표를 world에 고정하고, 매 step 정책이 볼 오차와 걸음 박자를 만드는 명령.

걷기는 v3와 같다. 골키퍼 신호 1은 목표의 한 종류(``GoalKind.KEEPER``)이고, 공과 신호와 판정은
``keeper_signal.py``가 맡는다(DESIGN.md 5장, 11.3절).

한 step의 순서는 다음과 같다.

1. 시간이 다 된 목표를 바꾼다. 걷는 중 정지 목표는 0 0 0으로, 나머지는 새 목표로.
2. 공과 신호를 한 step 진행하고(``keeper.update``), 이번에 끝난 이벤트에는 걷기 목표를 준비한다.
3. 키퍼 episode에서 이벤트를 시작할 때가 된 로봇에 공을 놓는다. 신호가 새로 켜진 로봇의 목표는 공
   근처로 잡는다.
4. 멈추는 중인 로봇은 목표를 로봇 위치로, 신호 1인 로봇은 목표를 공 근처로 옮긴다.
5. 목표 → 흔들림 → 필터 → 로봇 기준 오차 → 도착 판단.
6. 도착했으면 오차와 박자를 0으로, 아니면 정책이 고른 박자로 위상을 나아가게 한다.
7. 서 있는 자세와 착지를 걷기 지표(``metrics.py``)에 더한다. episode가 끝나면 ``reset``이 그 평균과
   단계, 속도 상한, 성공률을 로그로 돌려준다(DESIGN.md 9.3절).

이 파일은 목표를 world에 고정하고 정책 입력을 만드는 일을 한다. 나머지 두 역할은 파일을 나눴고,
``WalkGoalCommand``가 그 두 클래스를 이어받아 한 명령으로 묶는다.

| 파일 | 역할 |
|---|---|
| ``keeper_episode.py`` | 키퍼 episode의 차례: 골문, 이벤트 시작, 이벤트 사이의 걷기, 끝난 이벤트 |
| ``keeper_typed.py`` | 직접 주는 공과 슛(``set_ball``, ``set_shot``, ``set_pass``). Play 입력과 평가가 쓴다. |

**키퍼 episode**는 30초 동안 이벤트와 짧은 걷기를 번갈아 한다 [v3의 킥 episode 방식].

- 평지 칸의 로봇만 키퍼 episode가 된다. 시작할 때 로봇 뒤에 골문을 두고, 선 자리가 홈이 된다.
- 이벤트는 로봇이 홈 근처(``home_radius``)에 있을 때만 시작한다. 가까운 공과 먼 공은 신호가 바로
  켜지고, 슛은 신호가 켜질 때까지 로봇이 ``0 0 0``을 받은 채 서 있는다.
- 이벤트가 끝나면 절반은 ``0 0 0``, 절반은 홈 근처로 돌아가는 목표를 준다. 홈에서 멀면 항상 홈으로
  돌아가는 목표이다. 그 걷기가 끝나고 로봇이 홈 근처에 있으면 다음 이벤트를 시작한다.

**판정을 읽는 순서.** ``keeper.update``가 낸 한 step짜리 판정(실점, 막음, 발 앞에 멈춤, 잘못 건드림,
걷어낸 점수)은 다음 step의 보상이 읽는다. 이벤트가 끝나는 step에 나오는 판정도 있으므로, 이벤트가
끝난 갱신에서는 걷기 목표만 주고 그 로봇의 ``keeper.start``나 ``keeper.place_goal``은 부르지 않는다
(판정이 지워진다). 다음 이벤트는 그 뒤의 갱신에서 시작한다. 시간이 흐르지 않은 갱신(환경의
``reset(env_ids=...)``는 모든 로봇의 dt를 0으로 두고 갱신한다)에서는 ``keeper``가 dt 0인 로봇의 판정을
그대로 두고, 명령은 그 판정을 지표에 다시 세지 않는다.

보상들이 공통으로 읽도록 이름은 ``motion``이고, ``command``는
``[기준 vx, 기준 vy, 기준 yaw rate, 걸음 박자]``이다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from .curriculum import TrainingScheduleCfg, TrainingStage, training_stage
from .goal_input import TerminalGoalInput, TypedBall, TypedShot
from .goal_sampling import GoalKind, GoalSamplingCfg, sample_goals
from .goal_tracking import (
    ArrivalCfg,
    ArrivalSwitch,
    GoalFilter,
    GoalNoise,
    GoalNoiseCfg,
    body_error,
    desired_velocity,
    limit_distance,
    wrap_to_pi,
)
from .keeper_episode import KeeperEpisode
from .keeper_levels import BallKind
from .keeper_signal import KeeperCfg, KeeperSignal
from .keeper_typed import KeeperTyped
from .metrics import WalkMetrics
from .rewards_feet import _feet_raw_rel
from .state import FeetLanding, feet_contact_mask, terrain_height

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

# Play 화면의 목표 표시. 화면에만 그리므로 로봇과 부딪히지 않고 정책 입력에도 영향이 없다.
GOAL_MARKER_COLOR = (1.0, 0.0, 0.0, 1.0)
GOAL_MARKER_RADIUS = 0.05  # 도착 기준 5 cm와 같은 크기
GOAL_MARKER_ARROW_LENGTH = 0.5
# Play 화면의 골문 선(두 기둥과 가로대)의 색. 목표 표시와 구분되게 흰색으로 그린다.
GOAL_MOUTH_COLOR = (1.0, 1.0, 1.0, 1.0)


def _between_events() -> GoalSamplingCfg:
    """이벤트와 이벤트 사이에 주는 걷기 목표의 시간. 이벤트를 자주 연습하도록 짧게 준다 [v3].

    이 가운데 쓰는 값은 셋이다. ``0 0 0``은 ``hold_time_s`` 동안, 홈 근처로 돌아가는 목표는
    ``거리 / goal_speed + goal_margin_s`` 동안 준다(DESIGN.md 11.3절의 "짧은 걷기").
    """
    return GoalSamplingCfg(goal_margin_s=2.0, hold_time_s=(2.0, 2.0))


@dataclass(kw_only=True)
class WalkGoalCommandCfg(CommandTermCfg):
    """목표 명령 설정. 값의 출처는 DESIGN.md에 있다."""

    # 목표 유지 시간은 목표를 뽑을 때 정하므로 기본 resample 범위는 쓰지 않는다.
    resampling_time_range: tuple[float, float] = (1.0, 1.0)
    entity_name: str = "robot"
    gait_action_name: str = "gait_frequency"  # 정책이 고른 박자를 읽을 action 이름
    play: bool = False
    play_terminal_input: bool = False
    stay_on_terrain_patch: bool = False  # True면 목표를 로봇이 시작한 지형 칸 안에만 둔다.
    # 평지 칸의 이름(``terrain_cfgs.py``의 ``sub_terrains``). 키퍼 episode와 이벤트는 이 칸에서만 한다.
    flat_terrain: str = "flat"
    num_steps_per_iteration: int = 24
    sampling: GoalSamplingCfg = field(default_factory=GoalSamplingCfg)
    between_events: GoalSamplingCfg = field(default_factory=_between_events)
    keeper: KeeperCfg = field(default_factory=KeeperCfg)
    schedule: TrainingScheduleCfg = field(default_factory=TrainingScheduleCfg)
    noise: GoalNoiseCfg = field(default_factory=GoalNoiseCfg)
    arrival: ArrivalCfg = field(default_factory=ArrivalCfg)
    filter_time_constant: float = 0.2
    input_distance_limit: float = 3.0  # 정책 입력에서 이보다 먼 거리는 3 m로 자른다.
    # 0 0 0을 받은 뒤 목표가 로봇을 따라가는 시간. 1.6 m/s에서 1.0초에 멈추므로 2.0 m/s는 1.25초. [제안]
    stop_follow_s: float = 1.25
    walking_speed: float = 0.3  # 이보다 빠르면 "걷는 중"으로 보고 방향 전환을 제한한다. [제안]
    # 걷기 지표가 착지를 찾는 발 접촉 센서와, 닿았다고 보는 힘(N). 착지 벌점들(reward_cfgs.py)과 같다.
    feet_sensor: str = "feet_ground"
    feet_contact_threshold: float = 1.0

    def build(self, env: ManagerBasedRlEnv) -> WalkGoalCommand:
        """이 설정으로 명령을 만든다."""
        return WalkGoalCommand(self, env)


class WalkGoalCommand(KeeperTyped, KeeperEpisode, CommandTerm):
    """목표까지의 오차, 도착과 정지 상태, 걸음 위상, 골키퍼 이벤트의 차례를 로봇마다 관리한다.

    키퍼 episode의 차례(``KeeperEpisode``)와 직접 주는 공과 슛(``KeeperTyped``)은 다른 파일에 있고,
    이 클래스가 이어받는다. 그 함수들이 쓰는 로봇별 상태는 모두 여기 ``__init__``에서 만든다.
    """

    cfg: WalkGoalCommandCfg

    def __init__(self, cfg: WalkGoalCommandCfg, env: ManagerBasedRlEnv) -> None:
        """로봇별 상태를 모두 0으로 준비한다."""
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        n, device = self.num_envs, self.device
        self._command = torch.zeros((n, 4), device=device)
        self.gait_process = torch.zeros(n, device=device)
        self._step_dt: float | torch.Tensor = 0.0

        self.goal_w = torch.zeros((n, 3), device=device)
        self.policy_error = torch.zeros((n, 3), device=device)
        self.distance_at_command = torch.zeros(n, device=device)
        self.kind = torch.zeros(n, dtype=torch.long, device=device)
        self.stopping = torch.zeros(n, dtype=torch.bool, device=device)
        """0 0 0을 받은 뒤 다음 목표를 받기 전까지 True. 밀린 거리 벌점이 쓴다."""
        self._follow_left = torch.zeros(n, device=device)
        self._needs_goal = torch.zeros(n, dtype=torch.bool, device=device)  # 새 목표를 뽑아야 함
        self._fresh = torch.zeros(n, dtype=torch.bool, device=device)  # 이번 step에 목표가 바뀜
        self._reached = torch.zeros_like(self._fresh)
        self._goal_typed = torch.zeros_like(self._fresh)

        self._noise = GoalNoise(n, device, cfg.noise)
        self._filter = GoalFilter(n, device, cfg.filter_time_constant)
        self._arrival = ArrivalSwitch(n, device, cfg.arrival)
        self.keeper = KeeperSignal(env, self.robot, cfg.keeper, bumpy=cfg.stay_on_terrain_patch)
        """골키퍼 신호, 공, 골문, 판정. 보상과 관측이 읽는다."""
        self.guarding = torch.zeros_like(self._fresh)
        """이번 episode에 골문이 놓였는가. 키퍼 episode이거나 공이나 슛을 직접 받은 로봇이다."""
        self._keeper_episode = torch.zeros_like(self._fresh)  # 이번 episode가 키퍼 episode인가
        self._home_pending = torch.zeros_like(self._fresh)  # 다음 갱신에서 골문과 홈을 정할 로봇
        self._event_due = torch.zeros_like(self._fresh)  # 이벤트를 시작할 때가 된 로봇
        # 지난 갱신이 끝났을 때 이벤트가 진행 중이었는가와 그때의 신호
        self._event_before = torch.zeros_like(self._fresh)
        self._signal_before = torch.zeros_like(self._fresh)

        self.walk_metrics = WalkMetrics(n, device)
        """걷기 지표: 서 있는 높이와 회전, 착지 속도와 발 각도. ``reset``이 평균을 꺼내 로그로 돌려준다."""
        # 걷기 지표의 착지를 찾는 기억. 착지 벌점들의 것과 따로 가진다(``landed``는 step에 한 번만 부른다).
        self._landing = FeetLanding(env)
        # 이번 episode에 땅을 디딘 적이 있는 발 ``[왼발, 오른발]``. 놓인 뒤 처음 닿는 것은 착지로 세지 않는다.
        # 신호가 1인 step에 떠 있던 발은 이 표시를 잃고, 다시 닿으면 얻는다(``_measure_walk``).
        self._has_stepped = torch.zeros((n, 2), dtype=torch.bool, device=device)
        feet = ("left_foot_link", "right_foot_link")
        self._feet = self.robot.find_bodies(feet, preserve_order=True)[0]
        self._height_sensor = SceneEntityCfg(cfg.keeper.height_sensor)

        self._pinned_iteration: int | None = None  # ``pin_schedule``로 고정한 iteration
        for name in (
            "goals",
            "settle_goals",
            "settle_reached",
            "switched_while_walking",
            "restarts",
            "stop_slide_m",
            "events",
            "clears",
            "saves",
            "traps",
            "conceded",
            "events_cancelled",
            "events_ball_out",
            "wrong_touches",
            "keeper_level",
            "keeper_share",
        ):
            self.metrics[name] = torch.zeros(n, device=device)
        self._terminal_input = TerminalGoalInput() if cfg.play and cfg.play_terminal_input else None

    # --- 다른 곳에서 읽는 값 ----------------------------------------------------------------

    @property
    def command(self) -> torch.Tensor:
        """``[기준 vx, 기준 vy, 기준 yaw rate, 걸음 박자]``. 도착하면 모두 0이다."""
        return self._command

    @property
    def gait_frequency(self) -> torch.Tensor:
        """현재 걸음 박자(Hz). 도착한 로봇은 0이다."""
        return self._command[:, 3]

    @property
    def arrived(self) -> torch.Tensor:
        """서 있어야 하는 로봇. 도착했거나 0 0 0을 받은 경우이다."""
        return self._arrival.arrived

    @property
    def stage(self) -> TrainingStage:
        """읽는 순간의 iteration(``pin_schedule``로 고정했으면 고정한 iteration)의 단계별 값.

        저장해 두지 않고 읽을 때마다 환경의 step 수에서 계산한다. 그래서 ``pin_schedule`` 직후, runner가
        checkpoint의 step 수를 되살린 직후, reset event 안에서 읽어도 그 시점의 값이다.
        """
        iteration = self._pinned_iteration
        if iteration is None:
            steps_per_iteration = max(self.cfg.num_steps_per_iteration, 1)
            iteration = int(self._env.common_step_counter) // steps_per_iteration
        return training_stage(iteration, self.cfg.schedule)

    @property
    def on_flat_tile(self) -> torch.Tensor:
        """평지 칸에서 시작한 로봇 ``(N,)``. 지형 칸이 없으면(Play, 평지 평가) 모두 평지이다.

        키퍼 episode와 이벤트는 평지에서만 한다(DESIGN.md 12.2절). 공은 받은 높이에 그대로 놓이므로
        요철 위에서는 땅에 묻힐 수 있다.
        """
        if not self.cfg.stay_on_terrain_patch:
            return torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        terrain = self._env.scene.terrain
        names = list(terrain.cfg.terrain_generator.sub_terrains)
        return terrain.terrain_types == names.index(self.cfg.flat_terrain)

    def robot_pose(self) -> torch.Tensor:
        """World 기준 로봇 몸통의 ``[x, y, yaw]``를 읽는다."""
        data = self.robot.data
        yaw = euler_xyz_from_quat(data.root_link_quat_w)[2]
        return torch.cat((data.root_link_pos_w[:, :2], yaw.unsqueeze(-1)), dim=-1)

    def true_error(self) -> torch.Tensor:
        """흔들림이 없는 실제 목표까지의 로봇 기준 오차. 보상과 critic이 쓴다."""
        return body_error(self.goal_w, self.robot_pose())

    # --- 직접 주는 목표 ---------------------------------------------------------------------

    def set_goal_error(self, error: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """로봇 기준 오차로 목표를 정한다. Play 입력과 평가에서 쓴다.

        ``error``는 ``(고른 로봇 수, 3)``이고, ``env_ids``가 없으면 모든 로봇에 준다. 세 값이 모두
        0이면 정지 명령으로 처리한다. 이렇게 준 목표는 다음에 부를 때까지 바뀌지 않는다. 진행 중이던
        이벤트는 끝나고 신호가 0이 된다.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        pose = self.robot_pose()
        yaw = pose[env_ids, 2]
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        displacement = torch.stack(
            (
                cos * error[:, 0] - sin * error[:, 1],
                sin * error[:, 0] + cos * error[:, 1],
                error[:, 2],
            ),
            dim=-1,
        )
        stop = (error == 0.0).all(dim=-1)
        kind = torch.where(stop, int(GoalKind.HOLD), int(GoalKind.SETTLE))
        duration = torch.full((len(env_ids),), math.inf, device=self.device)
        self.keeper.stop(env_ids)
        self._signal_before[env_ids] = False
        self._event_before[env_ids] = False
        self._assign_goals(env_ids, pose, kind, displacement, duration)
        self._take_over(env_ids)
        self._refresh_inputs(pose, torch.zeros(self.num_envs, device=self.device))

    def pin_schedule(self, iteration: int) -> None:
        """단계별 값을 ``iteration`` 시점으로 고정한다. Play와 평가에서 쓴다.

        고정한 값은 곧바로 쓰인다(``stage``). 명령을 갱신하거나 reset할 때까지 기다리지 않는다.
        """
        self._pinned_iteration = iteration

    # --- 목표를 정하는 방법 -----------------------------------------------------------------

    def _assign_goals(
        self,
        env_ids: torch.Tensor,
        pose: torch.Tensor,
        kind: torch.Tensor,
        displacement: torch.Tensor,
        duration: torch.Tensor,
    ) -> None:
        """선택한 로봇의 목표를 ``현재 위치 + 이동량``으로 정한다.

        신호는 건드리지 않는다. 슛을 기다리는 동안에도 걷기 목표와 0 0 0을 주기 때문이다.
        """
        goal = pose[env_ids] + displacement
        goal[:, 2] = wrap_to_pi(goal[:, 2])
        self.goal_w[env_ids] = goal
        self.kind[env_ids] = kind
        self.time_left[env_ids] = math.inf if self.cfg.play else duration
        self._noise.resample(env_ids)
        self._fresh[env_ids] = True
        self._reached[env_ids] = False
        self.stopping[env_ids] = False
        self._follow_left[env_ids] = 0.0
        self.metrics["goals"][env_ids] += 1.0
        self.metrics["settle_goals"][env_ids] += (kind == GoalKind.SETTLE).float()
        self._command_stop(env_ids[kind == GoalKind.HOLD], duration[kind == GoalKind.HOLD])

    def _command_stop(self, env_ids: torch.Tensor, duration: torch.Tensor | float) -> None:
        """0 0 0을 내린다. ``stop_follow_s`` 동안 목표가 로봇을 따라가므로 되돌아가지 않는다."""
        self.stopping[env_ids] = True
        self._follow_left[env_ids] = self.cfg.stop_follow_s
        self.time_left[env_ids] = math.inf if self.cfg.play else duration
        self._noise.clear_bias(env_ids)
        self._fresh[env_ids] = True

    def _sample_new_goals(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """학습 중인 로봇에게 새 걷기 목표를 뽑아 준다.

        키퍼 episode의 로봇은 이벤트 사이의 걷기 목표를, 나머지는 걷기만 하는 episode의 목표를 받는다.
        이벤트는 여기서 시작하지 않는다(``_start_due_events``).
        """
        keeper = self._keeper_episode[env_ids]
        self._sample_gaps(env_ids[keeper], pose)
        self._sample_walks(env_ids[~keeper], pose, self.cfg.sampling)

    def _sample_walks(self, env_ids: torch.Tensor, pose: torch.Tensor, cfg: GoalSamplingCfg) -> None:
        """걷기 목표를 뽑는다. 걷는 중이면 방향 전환 각도를 제한한다."""
        if len(env_ids) == 0:
            return
        velocity = self.robot.data.root_com_lin_vel_w[env_ids, :2]
        center = self._env.scene.env_origins[env_ids, :2] if self.cfg.stay_on_terrain_patch else None
        goals = sample_goals(
            pose[env_ids],
            torch.atan2(velocity[:, 1], velocity[:, 0]),
            torch.linalg.vector_norm(velocity, dim=-1) > self.cfg.walking_speed,
            self.stage.max_turn,
            center,
            cfg,
        )
        self._assign_goals(env_ids, pose, goals.kind, goals.displacement, goals.duration)

    # --- MJLab이 매 step 부르는 함수 ---------------------------------------------------------

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        """목표 시간이 끝난 로봇을 처리한다.

        걷는 중 정지 목표는 0 0 0으로 바꾸고, 나머지는 새 목표가 필요하다고 표시한다. reset에서는
        로봇 위치가 아직 갱신되지 않았으므로 실제 목표는 ``_update_command``에서 뽑는다. 키퍼
        episode에서 이벤트 사이의 걷기가 끝난 로봇은 이벤트를 시작할 때가 된 것이다.
        """
        if self.cfg.play:
            self._fresh[env_ids] = True
            self.time_left[env_ids] = math.inf
            return
        stop = (self.kind[env_ids] == GoalKind.STOP) & ~self.stopping[env_ids]
        self._command_stop(env_ids[stop], self.cfg.sampling.stop_time_s)
        rest = env_ids[~stop]
        self._needs_goal[rest] = True
        in_event = (self.keeper.pending | self.keeper.active)[rest]
        self._event_due[rest] |= self._keeper_episode[rest] & ~in_event
        walking = ~self.arrived[rest]
        self.metrics["switched_while_walking"][rest] += walking.float()

    def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """경과 시간을 저장한 뒤 목표 시간과 명령을 갱신한다."""
        # 이번에 reset된 로봇에는 dt=0이 들어온다. 위상과 필터도 같은 dt를 써야 멈춰 있는다.
        self._step_dt = dt
        super().compute(dt, env_ids)

    def _elapsed(self, env_ids: torch.Tensor | None) -> torch.Tensor:
        """로봇별 경과 시간을 만든다. 이번 호출의 대상이 아닌 로봇은 0이다."""
        if isinstance(self._step_dt, torch.Tensor):
            return self._step_dt
        elapsed = torch.zeros(self.num_envs, device=self.device)
        elapsed[slice(None) if env_ids is None else env_ids] = self._step_dt
        return elapsed

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        """공과 신호, 새 목표, 정책 입력을 차례로 갱신한다."""
        pose, dt = self.robot_pose(), self._elapsed(env_ids)
        # 새 episode의 골문은 로봇이 놓인 자리가 읽히는 첫 갱신에서 정한다.
        self._place_goals(self._home_pending.nonzero(as_tuple=False).flatten(), pose)
        ended = self.keeper.update(pose, dt)
        # 밖에서 ``keeper.stop``으로 끝낸 이벤트도 끝난 이벤트로 다뤄 걷기 목표를 준다.
        in_event = self.keeper.pending | self.keeper.active
        self._end_events(ended | (self._event_before & ~in_event), dt)

        # 터미널 입력은 실제로 시간이 흐를 때만 읽는다. reset이 입력을 가져가면 안 된다.
        if self._terminal_input is not None and env_ids is None:
            self._apply_typed(self._terminal_input.poll())

        if self.cfg.play:
            # 입력이 없으면 제자리에 서서 기다리고, 입력한 목표는 reset 뒤에도 유지한다.
            waiting = (self._fresh & ~self._goal_typed).nonzero(as_tuple=False).flatten()
            if len(waiting) > 0:
                self.goal_w[waiting] = pose[waiting]
                self._command_stop(waiting, math.inf)
                self._goal_typed[waiting] = True
        else:
            self._start_due_events(pose, dt)
            new_ids = self._needs_goal.nonzero(as_tuple=False).flatten()
            if len(new_ids) > 0:
                self._sample_new_goals(new_ids, pose)
                self._needs_goal[new_ids] = False
        self._follow_signal(pose)
        self._refresh_inputs(pose, dt)
        self._measure_walk(dt)

    def _apply_typed(
        self, entered: tuple[float, float, float] | TypedBall | TypedShot | None
    ) -> None:
        """터미널에 입력한 목표, 공, 슛을 모든 로봇에 준다."""
        if entered is None:
            return

        def everyone(*values: float) -> torch.Tensor:
            """같은 값을 로봇 수만큼 늘어놓는다."""
            return torch.tensor([values], device=self.device).expand(self.num_envs, -1)

        if isinstance(entered, TypedBall):
            theta = everyone(entered.theta)[:, 0]
            self.set_ball(everyone(*entered.ball), theta, everyone(*entered.ball_velocity))
        elif isinstance(entered, TypedShot):
            # ``TypedShot``의 순서(좌우, 통과 높이, 도착 속도, 거리)가 ``set_shot``의 인자 순서이다.
            self.set_shot(*everyone(*entered).unbind(-1))
        else:
            self.set_goal_error(everyone(*entered))

    def _refresh_inputs(self, pose: torch.Tensor, dt: torch.Tensor) -> None:
        """목표 → 흔들림 → 필터 → 오차 → 도착 판단 → 걸음 박자 순으로 갱신한다.

        ``dt``가 0이고 새 목표도 없는 로봇의 값은 바꾸지 않는다.
        """
        keeper = self.keeper
        signal = keeper.active
        self.goal_w = torch.where(signal.unsqueeze(-1), keeper.true_goal(), self.goal_w)
        following = self._follow_left > 0.0
        moved = following & ((dt > 0) | self._fresh)
        self.goal_w = torch.where(moved.unsqueeze(-1), pose, self.goal_w)
        # 따라가는 동안은 매번 새 목표와 같다. 필터와 도착 상태가 옛 자리에 끌리지 않는다.
        fresh = self._fresh | moved
        active = (dt > 0) | fresh
        was_arrived = self.arrived & ~fresh
        distance = torch.linalg.vector_norm(self.goal_w[:, :2] - pose[:, :2], dim=-1)
        observed = self._noise.observe(
            self.goal_w, distance, self.gait_process, ~was_arrived, dt, fresh
        )
        # 신호 1에서는 BT가 보이는 공으로 목표를 계산하므로, 흔들림도 공에서 온다.
        observed = torch.where(
            signal.unsqueeze(-1), keeper.observed_goal(pose, observed), observed
        )
        error = body_error(self._filter.update(observed, dt, fresh), pose)
        error = torch.where(following.unsqueeze(-1), 0.0, error)
        self._arrival.update(error, dt, fresh)
        # 신호 1에서는 도착 처리를 하지 않는다. 걸음 위상은 계속 흐른다 [v3].
        arrived = self._arrival.keep_walking(signal)

        rows, standing = active.unsqueeze(-1), arrived.unsqueeze(-1)
        policy_error = torch.where(
            standing, 0.0, limit_distance(error, self.cfg.input_distance_limit)
        )
        self.policy_error = torch.where(rows, policy_error, self.policy_error)
        # 신호 1의 기준 속도는 목표가 아니라 공까지의 거리로 정한다. 목표 근처에서 느려지면 안 된다.
        to_ball = torch.cat((keeper.ball_b[:, :2], error[:, 2:]), dim=-1)
        velocity = desired_velocity(torch.where(signal.unsqueeze(-1), to_ball, error), arrived)
        self._command[:, :3] = torch.where(rows, velocity, self._command[:, :3])

        chosen = self._env.action_manager.get_term(self.cfg.gait_action_name).frequency
        frequency = torch.where(arrived, 0.0, chosen)
        self._command[:, 3] = torch.where(active, frequency, self._command[:, 3])
        phase = torch.remainder(self.gait_process + dt * self.gait_frequency, 1.0)
        self.gait_process = torch.where(active, torch.where(arrived, 0.0, phase), self.gait_process)
        self.distance_at_command = torch.where(active, distance, self.distance_at_command)

        self._follow_left = (self._follow_left - dt).clamp_min(0.0)
        self.metrics["restarts"] += was_arrived & ~arrived
        newly_reached = arrived & ~self._reached & (self.kind == GoalKind.SETTLE)
        self.metrics["settle_reached"] += newly_reached
        self._reached |= arrived
        speed = torch.linalg.vector_norm(self.robot.data.root_com_lin_vel_w[:, :2], dim=-1)
        self.metrics["stop_slide_m"] += speed * dt * self.stopping
        self._fresh = torch.zeros_like(self._fresh)

    def _measure_walk(self, dt: torch.Tensor) -> None:
        """이번 step의 서 있는 자세와 착지를 걷기 지표에 더한다(DESIGN.md 9.3절 [제안]).

        step마다 한 번, ``_update_command``만 부른다. 직접 준 목표나 공의 경로(``_refresh_inputs``를
        dt 0으로 부른다)에서는 재지 않는다.

        - **서 있음**은 ``arrived``이다(신호 1에서는 늘 False). 높이는 ``base_height`` 보상이 읽는
          것과 같이 발밑 땅에서 잰 몸통 높이이고, 회전은 몸통 yaw 각속도이다.
        - **착지**는 땅에서 떨어져 있던 발이 닿은 step이다. 속도는 닿기 직전 step의 하강 속도
          그대로이다(``JumpLandingPenalty``와 같은 순서로 읽는다). 걷기의 착지 벌점이 쓰는 부드럽게
          기억한 값이 아니다. 발 각도는 닿은 step에 발이 몸통에서 돌아가 있는 각도이다.
        - **이번 episode에 땅을 디딘 적이 있는 발의 착지만 센다**(발마다의 표시 ``_has_stepped``).
          환경은 로봇을 두 발이 땅에서 뜬 높이에 놓으므로, 놓인 뒤 처음 닿는 것은 걸음의 착지가
          아니다. 발마다 따로 본다. 이 규칙은 걷기 지표에만 있고, 착지 벌점들(``FeetLanding``)은
          그대로이다.
        - **신호가 1인 로봇의 착지는 세지 않는다.** 점프와 킥의 착지가 섞이면 걷기가 나빠지는 것을
          볼 수 없다. 닿은 step의 신호로 가린다.
        - **신호가 1인 동안 떠 있던 발의 첫 착지도 세지 않는다.** 신호가 1인 로봇의 발이 땅에서
          떨어져 있는 step에는 그 발의 표시를 지운다. 그러면 이벤트가 공중에서 끝난 점프나 킥의
          착지는 신호가 0이 된 뒤에 닿아도 걷기 지표에 들어가지 않고, 그 발이 한 번 닿은 뒤의
          착지부터 다시 센다. 신호가 1인 동안 땅에 있던 발은 표시가 남으므로, 신호가 0이 된 뒤의 첫
          착지부터 센다.
        - ``dt``가 0인 로봇(이번에 reset된 로봇, 다른 로봇만 reset하는 갱신의 나머지 로봇)은 재지
          않고, 착지를 찾는 기억과 발의 표시도 그대로 둔다(``rows=live``). ``dt``가 0인 로봇의
          상태는 바꾸지 않는다는 규칙이다. 착지를 찾는 기억을 바꾸면, reset되지 않았는데 ``dt``가
          0인 로봇의 발이 그 사이에 닿았을 때 그 착지가 세어지지 않은 채 사라진다(다음 갱신에서는
          이미 닿아 있던 발이 된다). reset한 로봇의 첫 접촉은 이것이 아니라 위의 표시가 가린다.
        """
        data, live = self.robot.data, dt > 0
        cfg = self.cfg
        landed = self._landing.landed(
            self._env, cfg.feet_sensor, cfg.feet_contact_threshold, rows=live
        )
        # 이번 step의 속도를 적기 전에 읽는다. 그래서 닿기 직전 step의 속도이다.
        landing_speed = self._landing.last_falling_speed
        self._landing.remember(data.body_link_lin_vel_w[:, self._feet, 2], rows=live)
        # 이번 step 전에 이미 땅을 디딘 적이 있는 발만 센다. 표시는 센 다음에 고친다.
        landed = landed & self._has_stepped
        touching = feet_contact_mask(self._env, cfg.feet_sensor, cfg.feet_contact_threshold)
        # 로봇마다의 신호와 "시간이 흘렀다"를 발마다 견줄 수 있게 ``(N, 1)``로 늘린다.
        signal, passed = self.keeper.active.unsqueeze(-1), live.unsqueeze(-1)
        # 신호가 1인 step에 떠 있는 발은 표시를 잃고, 땅에 닿아 있는 발은 표시를 얻는다.
        self._has_stepped &= ~(signal & ~touching & passed)
        self._has_stepped |= touching & passed
        ground = terrain_height(self._env, self._height_sensor).squeeze(-1)
        self.walk_metrics.update(
            standing=self.arrived,
            base_height=data.root_link_pos_w[:, 2] - ground,
            yaw_rate=data.root_com_ang_vel_b[:, 2],
            landed=landed & ~signal,
            landing_speed=landing_speed,
            foot_yaw=_feet_raw_rel(self.robot, self._feet),
            dt=dt,
        )

    def _update_metrics(self) -> None:
        """Episode가 끝날 때 기록할 현재 단계 값을 저장한다."""
        self.metrics["keeper_share"][:] = self.stage.keeper_share
        self.metrics["keeper_level"][:] = self.keeper.progress.level_index + 1

    def _progress_log(self) -> dict[str, float]:
        """로그에 남길 슛의 속도 상한 세 개(m/s)와 종류별, 좌우별 성공률(DESIGN.md 9.3절).

        성공률의 이름은 ``success/<종류>_<left|right>``이고 ``KeeperProgress.success_rates()``의 키
        그대로이다. 아직 계산한 적이 없는 성공률은 0이다.
        """
        progress = self.keeper.progress
        log = {
            "cap_ground": progress.caps[BallKind.GROUND],
            "cap_mid": progress.caps[BallKind.MID],
            "cap_high": progress.caps[BallKind.HIGH],
        }
        for name, rate in progress.success_rates().items():
            log[f"success/{name}"] = rate
        return log

    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        """선택한 로봇의 기록을 정리하고 새 목표가 필요하다고 표시한다. 기록은 로그로 돌려준다.

        진행 중이던 이벤트를 끝내고 공을 치운 뒤, 이번 episode가 키퍼 episode인지 뽑는다. 평지 칸의
        로봇만 뽑히고, 확률은 ``stage.keeper_share / 평지 로봇의 비율``이어서 전체로 보면
        ``keeper_share``이다. 키퍼 episode는 이벤트로 시작한다.

        로그에는 ``self.metrics``의 값(그 로봇들의 평균)에 더해 걷기 지표 다섯(``metrics.py``. 그
        로봇들이 잰 것만), 지금의 단계(``keeper_level``, 1부터), 속도 상한 세 개, 성공률이 들어간다
        (DESIGN.md 9.3절). 그 로봇들의 착지를 찾는 기억은 지운다(``FeetLanding.reset``). 지난
        episode에 떠 있던 발이 새 episode의 첫 step에 닿아 있어도 착지가 아니다. 땅을 디딘 적이 있는
        발의 표시도 지운다. 발이 뜬 채로 놓인 로봇이 새 episode에서 처음 땅에 닿는 것도 착지가 아니다.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        elif isinstance(env_ids, slice):
            env_ids = torch.arange(self.num_envs, device=self.device)[env_ids]
        self._count_falls(env_ids)
        self.keeper.reset(env_ids)
        flat = self.on_flat_tile
        share = self.stage.keeper_share / flat.float().mean().clamp_min(1.0 / self.num_envs)
        chosen = self._chance(len(env_ids), share) & flat[env_ids] & (not self.cfg.play)
        self._keeper_episode[env_ids] = chosen
        self._home_pending[env_ids] = chosen
        self._event_due[env_ids] = chosen
        self.guarding[env_ids] = False
        self.keeper.sight.reset(env_ids[chosen])
        self._event_before[env_ids] = False
        self._signal_before[env_ids] = False
        # 넘어지기 전의 정지 목표가 새 episode로 이어지지 않게 한다.
        self.kind[env_ids] = int(GoalKind.SETTLE)
        self.stopping[env_ids] = False
        self._follow_left[env_ids] = 0.0
        # 단계 값은 갱신할 때 적는다. 갱신 없이 이어진 reset에서도 지금 값이 나가게 여기서도 적는다.
        self._update_metrics()
        log = super().reset(env_ids)
        self.metrics["switched_while_walking"][env_ids] = 0.0  # reset은 걷는 중 교체가 아니다.
        log.update(self.walk_metrics.pop(env_ids))
        self._landing.reset(env_ids)
        self._has_stepped[env_ids] = False
        log.update(self._progress_log())
        return log

    def _count_falls(self, env_ids: torch.Tensor) -> None:
        """신호가 켜진 채 넘어진 이벤트를 실패로 센다. 30초가 다 되어 끝난 것은 세지 않는다."""
        terminations = getattr(self._env, "termination_manager", None)
        if terminations is not None:
            self.keeper.give_up(env_ids[terminations.terminated[env_ids]])

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        """목표 위치를 바닥의 빨간 점으로, 목표 방향을 화살표로 그린다. Play에서만 불린다.

        골문이 놓인 로봇(``guarding``)에는 그 골문도 선으로 그린다.
        """
        for index in visualizer.get_env_indices(self.num_envs):
            if self.guarding[index]:
                self._draw_goal_mouth(visualizer, index)
            x, y, theta = self.goal_w[index].tolist()
            center = np.array([x, y, GOAL_MARKER_RADIUS])
            heading = np.array([math.cos(theta), math.sin(theta), 0.0])
            visualizer.add_sphere(
                center=center,
                radius=GOAL_MARKER_RADIUS,
                color=GOAL_MARKER_COLOR,
                label=f"goal_position_{index}",
            )
            visualizer.add_arrow(
                start=center,
                end=center + GOAL_MARKER_ARROW_LENGTH * heading,
                color=GOAL_MARKER_COLOR,
                label=f"goal_heading_{index}",
            )

    def _draw_goal_mouth(self, visualizer: DebugVisualizer, index: int) -> None:
        """로봇 ``index``의 골문을 선 세 개로 그린다: 두 기둥과 가로대(DESIGN.md 7.2절).

        기둥은 골라인 중앙에서 좌우로 골문 폭의 절반만큼 떨어진 바닥에서 골문 높이까지이고, 가로대는
        두 기둥의 꼭대기를 잇는다. 왼쪽은 골대에서 경기장 쪽을 볼 때의 왼쪽이다. 목표 표시처럼
        화면에만 그리므로 로봇이나 공과 부딪히지 않는다. Play는 평지여서 바닥의 높이는 0이다.
        """
        goal = self.keeper.goal
        x, y = goal.center[index].tolist()
        yaw, height = goal.outward_yaw[index].item(), goal.height[index].item()
        half_width = goal.width[index].item() / 2.0
        center = np.array([x, y, 0.0])
        left = np.array([-math.sin(yaw), math.cos(yaw), 0.0])
        top = np.array([0.0, 0.0, height])
        feet = {"left": center + half_width * left, "right": center - half_width * left}
        for side, foot in feet.items():
            visualizer.add_arrow(
                start=foot,
                end=foot + top,
                color=GOAL_MOUTH_COLOR,
                label=f"goal_post_{side}_{index}",
            )
        visualizer.add_arrow(
            start=feet["left"] + top,
            end=feet["right"] + top,
            color=GOAL_MOUTH_COLOR,
            label=f"goal_crossbar_{index}",
        )
