"""이벤트(공 하나)의 시작, 끝, 마무리와 그동안의 판정(docs/PLAN_V3.md 5장).

실제로는 BT가 공이 골대로 온다고 판단할 때 이 정책으로 바꾸고, 공이 걷어내졌거나 위협이 아니면 걷는
정책으로 돌아간다. ``Keeper``는 학습에서 그 사이에 일어나는 일을 로봇마다 차례대로 만든다.

| 차례(``Phase``) | 하는 일 | 다음으로 |
|---|---|---|
| ``WAITING`` | 공이 출발할 자리에 멈춰 있다 | 기다리는 시간이 지나거나 로봇이 공에 닿음 |
| ``FLYING`` | 공이 떠났다. 막고, 멈추고, 걷어낸다 | 아래의 끝 가운데 하나 |
| ``SETTLING`` | 이벤트가 끝났고 1.0초 동안 자세를 가다듬는다 | 다음 공이나 episode의 끝 |
| ``IDLE`` | 공이 없다. 주는 공을 기다리거나(Play) episode가 막 끝났다 | 공을 주거나 reset |

``WAITING``과 ``FLYING``이 "이벤트가 진행 중"이다(``event_running``). 이벤트는 실점, 걷어냄, 안전,
8초 초과로 끝난다(``_end_events``). 넘어짐은 종료 조건이 episode를 끝내고, 명령이 ``count_falls``로
알려 준다.

**성공은 이벤트마다 한 번만 센다.** 마무리까지 넘어지지 않아야 성공이므로 마무리가 끝날 때, 또는 그
전에 넘어졌을 때 센다(``_count``). Episode의 시간이 다 되어 끊긴 이벤트는 세지 않는다.

한 step(``update``)의 순서는 다음과 같다.

1. 공을 읽고 굴린다. 기다리는 시간이 지난 공을 보낸다.
2. 로봇 기준 공, 킥 방향, 예측 통과점, 골문으로 가는 공인지를 계산한다(``_look``).
3. 실점, 막음, 멈춤, 걷어냄을 차례로 판정한다.
4. 정책이 볼 공 좌표를 만든다. 공은 이벤트가 끝난 뒤에도 계속 보인다.
5. 끝난 이벤트를 마무리로 보내고, 마무리가 끝난 로봇에 다음 공을 주거나 episode를 끝낸다.
6. 새 episode의 로봇에 골문과 첫 공을 놓는다.

**판정을 읽는 순서.** 한 step짜리 판정(``conceded``, ``save.saved``, ``stop.score``, ``clear``의 판정과
점수)은 다음 step의 보상이 읽는다. 환경의 ``reset(env_ids=...)``는 그 사이에 나머지 로봇의 ``dt``를 0으로
두고 한 번 더 갱신하므로, ``dt``가 0인 로봇의 판정은 지난 갱신의 값 그대로 둔다. 다른 상태도 ``dt``가
0인 로봇의 것은 바꾸지 않는다. Reset한 로봇의 판정은 ``reset``이 지운다.

위치와 높이는 world 기준이고 바닥은 높이 0의 평지이다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import wrap_to_pi

from .ball import Ball, BallMotionCfg
from .ball_sight import BallSight, BallSightCfg
from .judges import (
    ClearJudgeCfg,
    ClearState,
    ClearTracker,
    SaveJudgeCfg,
    SaveState,
    SaveTracker,
    StopJudgeCfg,
    StopState,
    StopTracker,
    judge_success,
)
from .sampling import BallPlan, SamplingCfg, place_goal, sample_balls
from .shots import (
    Crossing,
    GoalMouth,
    crossed_goal,
    on_target,
    predict_crossing,
    time_to_goal_line,
)
from .stages import Aim, BallKind, StageProgress, StageProgressCfg

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

# 더해 온 시간이 기준 시간에 닿았는지 볼 때의 여유(초). float32로 0.02초씩 더한 오차를 넘긴다.
_TIME_SLACK = 1e-4


class Phase(IntEnum):
    """로봇마다의 차례. 뜻은 파일 위의 표에 있다."""

    IDLE = 0
    WAITING = 1
    FLYING = 2
    SETTLING = 3


@dataclass
class KeeperCfg:
    """이벤트의 설정 묶음. 거리는 m, 시간은 초이다."""

    ball: BallMotionCfg = field(default_factory=BallMotionCfg)
    sight: BallSightCfg = field(default_factory=BallSightCfg)
    sampling: SamplingCfg = field(default_factory=SamplingCfg)
    clear: ClearJudgeCfg = field(default_factory=ClearJudgeCfg)
    save: SaveJudgeCfg = field(default_factory=SaveJudgeCfg)
    stop: StopJudgeCfg = field(default_factory=StopJudgeCfg)
    progress: StageProgressCfg = field(default_factory=StageProgressCfg)
    draws_balls: bool = True  # False면 공을 뽑지 않고 ``give``로 준 공만 쓴다(Play, 평가).

    near_distance: float = 0.8  # [제안] 공이 로봇에서 이 안에 있으면 걷어내야 하는 공이다.
    far_distance: float = 1.0  # [제안] 이보다 먼 공으로 다가가는 것은 전부 벌점이다.
    safe_s: float = 0.3  # 위협이 아닌 채로 이만큼 지나면 안전으로 끝난다.
    time_limit_s: float = 8.0  # 공이 떠난 뒤 이만큼 지나면 끝난다.
    settle_s: float = 1.0  # 이벤트가 끝난 뒤 더 움직이는 시간
    stay_share: float = 0.5  # 마무리가 끝난 뒤 그 자리에서 다음 공을 받는 비율
    stay_distance: float = 0.6  # 처음 자리에서 이보다 멀면 늘 새 episode이다.
    excuse_steps: int = 15  # [v1] 막은 뒤 0.3초 안에 시작된 접촉은 잘못 건드린 것이 아니다.
    contact_sensor: str = "ball_robot"


class Keeper:
    """로봇마다 공, 골문, 이벤트의 차례, 판정 결과를 관리한다."""

    def __init__(self, env: ManagerBasedRlEnv, robot: Entity, cfg: KeeperCfg) -> None:
        """공이 없는 상태로 준비한다. 골문과 첫 공은 ``reset`` 뒤 첫 갱신에서 놓는다."""
        self._env, self._robot, self.cfg = env, robot, cfg
        n, device = env.num_envs, env.device
        self.ball = Ball(env, cfg.ball)
        self.sight = BallSight(n, device, cfg.sight, env.step_dt)
        self.save = SaveTracker(n, device, cfg.save)
        self.stop = StopTracker(n, device, cfg.stop)
        self.clear = ClearTracker(n, device, cfg.clear)
        self.progress = StageProgress(cfg.progress)
        feet = ("left_foot_link", "right_foot_link")
        self._feet = robot.find_bodies(feet, preserve_order=True)[0]
        self._everyone = torch.arange(n, device=device)

        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            """0(False)으로 채운 로봇별 상태 ``(n, *shape)``."""
            return torch.zeros((n, *shape), dtype=dtype, device=device)

        def flags() -> torch.Tensor:
            """False로 채운 로봇별 표시 ``(n,)``."""
            return zeros(dtype=torch.bool)

        width, height = cfg.sampling.goal_sizes[0]
        self.goal = GoalMouth(zeros(2), zeros(), zeros() + width, zeros() + height)
        """로봇마다의 골문."""
        self.home = zeros(2)
        """골문을 놓을 때 로봇이 서 있던 자리 ``[x, y]``(world)."""
        self.phase = zeros(dtype=torch.long)
        """지금 차례(``Phase``)."""

        # 이벤트마다 정하는 값
        self.kind = torch.full((n,), int(BallKind.NONE), device=device)
        """공의 종류(``BallKind``). 마무리 동안에도 남아 있고, 공이 없으면 ``NONE``이다."""
        self.aim = torch.full((n,), int(Aim.NONE), device=device)
        """땅볼 슛의 목적(``Aim``). 땅볼이 아니면 ``NONE``이다."""
        self.direction = zeros()
        """걷어낼 방향 θ(world, rad)."""
        self.front_fast = flags()
        """정면의 빠른 땅볼인가(7.1절)."""
        self._launch_velocity = zeros(3)
        self._wait_s = zeros()  # 떠날 때까지 남은 시간
        self._left, self._outer, self._near_cap = flags(), flags(), flags()  # progress에 넘긴다.
        self._version = zeros(dtype=torch.long)  # 공을 뽑을 때의 ``progress.version``

        # 이번 step의 공. 모두 진짜 공으로 계산한다.
        self.ball_b = zeros(3)
        """로봇 기준 공 ``[x, y, z]``. z는 바닥에서 공 중심까지의 높이이다."""
        self.theta = zeros()
        """몸에서 본 걷어낼 방향(rad, -pi~pi)."""
        self.crossing = Crossing(flags(), zeros(), zeros(), zeros(), zeros(3))
        """예측 통과점."""
        self.time_to_plane = zeros() + math.inf
        """공이 로봇 면에 올 때까지 남은 시간(초). 오지 않으면 inf이다."""
        self.incoming = flags()
        """공이 골문으로 가고 있는가: 가는 길이 골문 안이고, 골라인까지 닿으며, 아직 넘지 않았다."""

        # 한 step짜리 결과
        self.conceded = flags()
        """이번 step에 실점했는가. 이벤트마다 한 번이다."""
        self.first_touch = flags()
        """이번 step에 로봇이 이 공에 처음 닿았는가. 기록에 쓴다."""
        self.ended = flags()
        """이번 step에 이벤트가 끝나 마무리를 시작했는가. 기록에 쓴다."""
        self.settled = flags()
        """이번 step에 넘어지지 않고 마무리를 마쳤는가. 기록에 쓴다."""

        # 이벤트 동안 쌓는 값
        self.event_s = zeros()
        """공을 놓은 뒤 지난 시간(초). 마무리 동안에도 흐른다."""
        self.cleared, self.safe, self.timed_out = flags(), flags(), flags()
        """이벤트가 걷어냄, 안전, 8초 초과로 끝났는가. 다음 공까지 남는다."""
        self.blocked, self.stopped = flags(), flags()
        """이 이벤트에서 막음 판정이 났는가, 정면의 빠른 땅볼을 멈췄는가. 다음 공까지 남는다."""
        self.kicking_foot = zeros(dtype=torch.long)
        """공에 닿기 직전에 공과 가까웠던 발. 왼발 0, 오른발 1이다."""
        self._conceded = flags()
        self._cleared_well = flags()  # 2 m/s, 60도 기준까지 통과했는가
        self._reached = flags()  # 공이 로봇에서 near_distance 안에 있던 적이 있는가
        self._flying_s, self._safe_s, self._settle_s = zeros(), zeros(), zeros()
        self._since_block = zeros(dtype=torch.long)  # 오던 공에 처음 닿은 step이 1. 그 전에는 0
        self._excused = flags()  # 가장 최근의 걷어냄 지켜보기가 막은 직후에 시작됐는가

        # 직전 step의 값
        self._robot_xy = zeros(2)
        self._ball_before = zeros(3)
        self._last_speed = zeros()  # 공의 수평 속도(m/s)

        # Episode
        self.episode_over = flags()
        """마무리가 끝났고 다음 공이 없다. 종료 조건이 시간 초과로 끝낸다."""
        self.started_walking = flags()
        """걷던 자세로 시작했고 첫 공을 아직 뽑지 않았는가. ``walk_start.py``가 적는다."""
        self._goal_due = flags()  # 다음 갱신에서 골문과 첫 공을 놓을 로봇

    # --- 다른 곳에서 읽는 값 ----------------------------------------------------------------

    @property
    def event_running(self) -> torch.Tensor:
        """이벤트가 진행 중인가 ``(N,)``. 마무리는 들어가지 않는다."""
        return (self.phase == Phase.WAITING) | (self.phase == Phase.FLYING)

    @property
    def launched(self) -> torch.Tensor:
        """공이 떠났는가 ``(N,)``. 마무리 동안에도 True이다."""
        return (self.phase == Phase.FLYING) | (self.phase == Phase.SETTLING)

    @property
    def settling(self) -> torch.Tensor:
        """이벤트가 끝나 마무리 중인가 ``(N,)``."""
        return self.phase == Phase.SETTLING

    @property
    def ball_near(self) -> torch.Tensor:
        """공이 로봇에서 수평으로 ``near_distance``(0.8 m) 안에 있는가 ``(N,)``."""
        return torch.linalg.vector_norm(self.ball_b[:, :2], dim=-1) < self.cfg.near_distance

    @property
    def following_through(self) -> torch.Tensor:
        """걷어내는 중이거나 걷어낸 로봇 ``(N,)``. 몸 기울기 벌점이 두 배가 된다 [B].

        걷어내려고 공에 닿은 뒤 지켜보는 0.2초 동안과, 걷어낸 뒤 마무리가 끝날 때까지이다. 오는 공을
        막기만 한 접촉으로는 걷어냄 지켜보기가 시작되지 않으므로 켜지지 않는다.
        """
        return (self.event_running & (self.clear.steps > 0)) | self.clear.kicked

    @property
    def wrong_touch(self) -> torch.Tensor:
        """이번 step에 벌점을 줄 잘못 건드림 ``(N,)``.

        ``clear.wrong``에서, 오던 공에 처음 닿은 뒤 0.3초 안에 시작된 지켜보기에서 나온 것을 뺀다
        [v1]. 막은 공이 발에 닿아 멈춰 있는 것은 잘못 건드린 것이 아니다.
        """
        return self.clear.wrong & ~self._excused

    def far_ball_approach(self, robot_velocity_xy: torch.Tensor) -> torch.Tensor:
        """골문으로 오지 않는 먼 공 쪽으로 다가가는 속도(m/s, 0 이상) ``(N,)``.

        ``robot_velocity_xy``는 로봇의 수평 속도 ``(N, 2)``(world)이다. 공 쪽 성분만 센다. 공이
        로봇에서 0.8 m보다 멀 때부터 서서히 커지고 1.0 m부터 전부이다.
        """
        cfg = self.cfg
        to_ball = self.ball.position[:, :2] - self._robot_xy
        distance = torch.linalg.vector_norm(to_ball, dim=-1)
        toward = to_ball / distance.clamp_min(1e-6).unsqueeze(-1)
        speed = (robot_velocity_xy * toward).sum(dim=-1).clamp_min(0.0)
        far = (distance - cfg.near_distance) / (cfg.far_distance - cfg.near_distance)
        return torch.where(self.incoming, 0.0, speed * far.clamp(0.0, 1.0))

    # --- episode ----------------------------------------------------------------------------

    def reset(self, env_ids: torch.Tensor) -> None:
        """``env_ids``의 episode를 새로 시작한다. 진행 중이던 이벤트는 세지 않고 버린다.

        로봇이 놓인 자리는 다음 갱신(``dt`` 0)에서야 읽을 수 있으므로 골문과 첫 공은 그때 놓는다.
        아직 읽지 않은 판정도 지운다. 지난 episode의 판정이 새 episode의 첫 보상에 들어가면 안 된다.
        """
        self.phase[env_ids] = int(Phase.IDLE)
        self.kind[env_ids] = int(BallKind.NONE)
        self._goal_due[env_ids] = True
        for value in (self.conceded, self.episode_over, self.started_walking):
            value[env_ids] = False
        for judge in (self.save, self.stop, self.clear):
            judge.forget_verdicts(env_ids)
        self.sight.reset(env_ids)
        if not self.cfg.draws_balls:
            self.ball.park(env_ids)

    def count_falls(self, env_ids: torch.Tensor) -> None:
        """이벤트나 마무리 도중에 넘어진 로봇의 이벤트를 실패로 센다. ``reset``보다 먼저 부른다."""
        self._count(env_ids[self.phase[env_ids] != Phase.IDLE], fell=True)

    def give(self, pose: torch.Tensor, plan: BallPlan) -> None:
        """모든 로봇에 정해 둔 공을 준다. 골문은 지금 선 자리의 뒤에 새로 놓는다(Play, 평가)."""
        self._place_goal(self._everyone, pose)
        self._begin(self._everyone, plan, pose)

    # --- 매 step ----------------------------------------------------------------------------

    def update(self, pose: torch.Tensor, dt: torch.Tensor) -> None:
        """한 step 진행한다. ``pose``는 모든 로봇의 ``[x, y, yaw]``, ``dt``는 로봇별 경과 시간(초)이다."""
        live = dt > 0
        self.ball.refresh()
        self.ball.roll(dt)
        touched = self._touching() & live
        self._launch(touched, dt)
        self._look(pose)

        running = live & self.event_running
        self._judge(touched & running, running, dt)
        # 걷어내려고 닿은 뒤에는 공이 발밑에 가려질 수 있다. 막기만 한 공은 가려지지 않는다 [v1].
        hidden = running & ((self.clear.steps > 0) | self.clear.kicked)
        self.sight.update(self.ball_b, hidden, live)

        self.event_s += torch.where(self.phase != Phase.IDLE, dt, 0.0)
        settling = live & self.settling
        self._end_events(running, dt)
        self._ball_before = self.ball.position.clone()
        speed = torch.linalg.vector_norm(self.ball.velocity[:, :2], dim=-1)
        self._last_speed = torch.where(live, speed, self._last_speed)
        self._finish_settling(settling, pose, dt)
        self._start_episodes(pose)

    def _launch(self, touched: torch.Tensor, dt: torch.Tensor) -> None:
        """기다리는 시간이 지난 공을 보낸다. 공은 멈춰 있던 자리에서 떠난다.

        로봇이 먼저 건드린 공은 보내지 않고 그때부터 떠난 공으로 본다. 보내면 로봇이 찬 것이 지워진다.
        """
        waiting = self.phase == Phase.WAITING
        self._flying_s += torch.where(self.phase == Phase.FLYING, dt, 0.0)
        self._wait_s -= torch.where(waiting, dt, 0.0)
        due = waiting & (dt > 0) & (self._wait_s <= _TIME_SLACK)
        env_ids = (due & ~touched).nonzero(as_tuple=False).flatten()
        self.ball.place(env_ids, self.ball.position[env_ids], self._launch_velocity[env_ids])
        self.phase = torch.where(due | (waiting & touched), int(Phase.FLYING), self.phase)

    def _look(self, pose: torch.Tensor) -> None:
        """지금의 공과 로봇으로 로봇 기준 공, 킥 방향, 예측 통과점, 골문으로 가는 공인지를 계산한다."""
        position, velocity = self.ball.position, self.ball.velocity
        self._robot_xy = pose[:, :2].clone()
        dx, dy = (position[:, :2] - self._robot_xy).unbind(-1)
        cos, sin = pose[:, 2].cos(), pose[:, 2].sin()
        self.ball_b = torch.stack((cos * dx + sin * dy, cos * dy - sin * dx, position[:, 2]), -1)
        self.theta = wrap_to_pi(self.direction - pose[:, 2])
        self.crossing = predict_crossing(position, velocity, self._robot_xy, self.ball.radius)
        self.time_to_plane = torch.where(self.crossing.valid, self.crossing.time, math.inf)
        arrives = time_to_goal_line(position, velocity, self.goal).isfinite()
        self.incoming = on_target(position, velocity, self.goal) & arrives

    def _judge(self, touched: torch.Tensor, running: torch.Tensor, dt: torch.Tensor) -> None:
        """실점, 막음, 멈춤, 걷어냄을 차례로 판정한다.

        ``running``은 이벤트가 진행 중인 로봇, ``touched``는 그 가운데 이번 step에 공에 닿은 로봇이다.
        이벤트가 진행 중인 로봇에서만 판정기의 시간이 흐른다. 시간이 흐르지 않은 로봇(``frozen``)의
        한 step짜리 판정은 지난 값 그대로 둔다.
        """
        ball, live = self.ball, dt > 0
        event_dt, frozen = torch.where(running, dt, 0.0), ~live
        speed = torch.linalg.vector_norm(ball.velocity[:, :2], dim=-1)
        conceded = running & crossed_goal(self._ball_before, ball.position, self.goal)
        self._conceded |= conceded
        self.conceded = torch.where(live, conceded, self.conceded)
        self._reached |= running & self.ball_near

        # 막음 → 멈춤 → 걷어냄의 순서이다. 걷어냄이 이번 step의 ``stop.slowed``를 쓴다.
        self.first_touch = touched & ~self.save.touched_ever
        self._note_block(running)
        # 들어간 공은 더는 골문으로 가는 공이 아니므로, 맞고 들어간 공이 막음이 되지 않게 True로 넘긴다.
        self.save.update(SaveState(touched, self.incoming | self._conceded), event_dt, frozen)
        self.stop.update(
            StopState(touched, speed, self.ball_b[:, :2], self.front_fast, self._last_speed),
            event_dt,
            frozen,
        )
        self.clear.update(self._clear_state(touched), event_dt, frozen)
        began = running & (self.clear.steps == 1)
        just_blocked = (self._since_block > 0) & (self._since_block <= self.cfg.excuse_steps)
        self._excused = torch.where(began, just_blocked, self._excused)
        self.blocked |= running & self.save.saved
        self.stopped |= running & self.stop.stopped
        self._cleared_well |= running & self.clear.succeeded

    def _note_block(self, running: torch.Tensor) -> None:
        """오던 공에 처음 닿은 뒤 지난 step 수를 센다. 닿은 step이 1이다. ``wrong_touch``가 쓴다 [v1].

        "오던 공"은 닿기 직전에 0.5 m/s(``slow_ball_speed``) 이상으로 움직이던 공이다. 그보다 느린
        공은 건드리고 못 걷어내면 잘못 건드린 것이다.
        """
        blocked = self.first_touch & (self._last_speed >= self.cfg.clear.slow_ball_speed)
        counting = running & (self._since_block > 0)
        self._since_block = torch.where(blocked, 1, self._since_block + counting)

    def _clear_state(self, touched: torch.Tensor) -> ClearState:
        """걷어냄 판정에 필요한 값을 모은다. 차는 발은 닿기 직전에 공과 가까운 발이다."""
        data, rows = self._robot.data, self._everyone
        to_ball = self.ball.position[:, None, :2] - data.body_link_pos_w[:, self._feet, :2]
        distance = torch.linalg.vector_norm(to_ball, dim=-1)
        nearest = distance.argmin(dim=-1)
        self.kicking_foot = torch.where(self.clear.steps == 0, nearest, self.kicking_foot)
        foot = self.kicking_foot
        velocity = data.body_link_lin_vel_w[:, self._feet, :2][rows, foot]
        toward = to_ball[rows, foot] / distance[rows, foot].clamp_min(1e-6).unsqueeze(-1)
        return ClearState(
            signal=torch.ones_like(touched),
            allowed=~self.front_fast | self.stop.slowed,
            touched=touched,
            closing_speed=(velocity * toward).sum(dim=-1),
            ball_velocity=self.ball.velocity[:, :2],
            direction=self.direction,
            base_height=data.root_link_pos_w[:, 2],
        )

    def _end_events(self, running: torch.Tensor, dt: torch.Tensor) -> None:
        """끝난 이벤트를 마무리로 보낸다(5장 4번). 차례로 실점, 걷어냄, 안전, 8초 초과이다.

        - **걷어냄**은 판정이 난 step에 바로 끝난다.
        - **안전**은 공이 골문으로도 로봇 쪽(0.5 m 안)으로도 가지 않고 로봇에서 0.8 m 밖인 채로 0.3초가
          지났거나, 골문을 벗어나 골라인을 넘은 것이다. 떠난 공만 본다. 기다리는 슛은 늘 이 조건에 맞기 때문이다.
        - 막음이나 멈춤을 지켜보는 동안에는 걷어냄과 안전으로 끝내지 않는다. 먼저 끝내면 판정기가
          멈춰서 점수가 나오지 않는다. 걷어냄을 지켜보는 동안에는 안전으로 끝내지 않는다.
        """
        cfg, clear = self.cfg, self.clear
        flying = running & (self.phase == Phase.FLYING)
        judging = self.save.watching | self.stop.watching
        conceded = running & self.conceded
        cleared = flying & clear.kicked & ~judging

        # 로봇 가까이를 지나갈 공은 아직 멀어도 떠난 공이 아니다. 지나간 뒤부터 센다.
        passing = self.crossing.valid & (self.crossing.lateral.abs() < cfg.sampling.rolling_miss)
        quiet = flying & ~self.incoming & ~self.ball_near & ~passing
        self._safe_s = torch.where(
            quiet, self._safe_s + dt, torch.where(dt > 0, 0.0, self._safe_s)
        )
        yaw = self.goal.outward_yaw
        outward = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        front = ((self.ball.position[:, :2] - self.goal.center) * outward).sum(dim=-1)
        safe = (self._safe_s >= cfg.safe_s - _TIME_SLACK) | (front <= 0.0)
        safe &= flying & ~judging & (clear.steps == 0) & ~clear.kicked
        timed_out = flying & (self._flying_s >= cfg.time_limit_s - _TIME_SLACK)

        self.cleared |= cleared & ~conceded
        self.safe |= safe & ~conceded
        self.timed_out |= timed_out & ~(conceded | cleared | safe)
        self.ended = conceded | cleared | safe | timed_out
        self.phase = torch.where(self.ended, int(Phase.SETTLING), self.phase)

    # --- 마무리와 다음 공 -------------------------------------------------------------------

    def _finish_settling(
        self, settling: torch.Tensor, pose: torch.Tensor, dt: torch.Tensor
    ) -> None:
        """마무리 1.0초를 마친 이벤트를 세고, 다음 공을 주거나 episode를 끝낸다.

        ``settling``은 이번 step 전부터 마무리 중이던 로봇이다. 로봇이 처음 자리에서 0.6 m 안이면
        절반은 그 자리에서 다음 공을 받는다. 골문은 그대로이다.
        """
        cfg = self.cfg
        self._settle_s += torch.where(settling, dt, 0.0)
        self.settled = settling & (self._settle_s >= cfg.settle_s - _TIME_SLACK)
        env_ids = self.settled.nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        self._count(env_ids, fell=False)
        self.phase[env_ids] = int(Phase.IDLE)
        if not cfg.draws_balls:
            return
        away = torch.linalg.vector_norm(pose[env_ids, :2] - self.home[env_ids], dim=-1)
        stays = torch.rand_like(away) < cfg.stay_share
        stays &= away <= cfg.stay_distance
        self.episode_over[env_ids] = ~stays
        self._draw_balls(env_ids[stays], pose)

    def _start_episodes(self, pose: torch.Tensor) -> None:
        """새 episode의 로봇에 골문과 첫 공을 놓는다. 공을 뽑지 않으면(Play) 치워 둔 공을 보고 기다린다."""
        env_ids = self._goal_due.nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        self._place_goal(env_ids, pose)
        if self.cfg.draws_balls:
            self._draw_balls(env_ids, pose)
            return
        self._look(pose)
        self.sight.start(env_ids, self.ball_b[env_ids])

    def _place_goal(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """``env_ids``의 로봇 뒤에 골문을 놓는다. 걷어낼 방향은 공을 줄 때까지 골대 바깥 정면이다."""
        goal, home = place_goal(pose[env_ids], self.cfg.sampling)
        for kept, new in zip(self.goal, goal, strict=True):
            kept[env_ids] = new
        self.home[env_ids] = home
        self.direction[env_ids] = goal.outward_yaw
        self._goal_due[env_ids] = False

    def _draw_balls(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """지금 단계와 난이도로 공을 뽑아 새 이벤트를 시작한다."""
        if len(env_ids) == 0:
            return
        goal = GoalMouth(*(value[env_ids] for value in self.goal))
        plan = sample_balls(
            pose[env_ids],
            goal,
            self.progress,
            self.ball.radius[env_ids],
            self.started_walking[env_ids],
            self.cfg.sampling,
        )
        self.started_walking[env_ids] = False
        self._begin(env_ids, plan, pose)

    def _begin(self, env_ids: torch.Tensor, plan: BallPlan, pose: torch.Tensor) -> None:
        """``env_ids``의 지난 기록을 지우고, 공을 출발할 자리에 멈춰 놓아 이벤트를 시작한다."""
        still = torch.zeros_like(plan.velocity)
        self.ball.place(env_ids, plan.position, still)
        self.phase[env_ids] = int(Phase.WAITING)
        for kept, new in (
            (self.kind, plan.kind),
            (self.aim, plan.aim),
            (self.direction, plan.direction),
            (self.front_fast, plan.front_fast),
            (self._launch_velocity, plan.velocity),
            (self._wait_s, plan.wait_s),
            (self._left, plan.side > 0.0),
            (self._outer, plan.outer),
            (self._near_cap, plan.near_cap),
            (self._ball_before, plan.position),
        ):
            kept[env_ids] = new
        self._version[env_ids] = self.progress.version
        for value in (
            self.event_s, self.cleared, self.safe, self.timed_out, self.blocked, self.stopped,
            self._conceded, self._cleared_well, self._reached, self._flying_s, self._safe_s,
            self._settle_s, self._since_block, self._excused, self._last_speed,
        ):  # fmt: skip
            value[env_ids] = 0
        self.save.start(env_ids)
        self.stop.start(env_ids)
        self.clear.start(env_ids, still[:, 0])
        # 새로 놓은 공과 방향으로 다시 계산한다. 바로 뒤에 관측이 읽는다.
        self._look(pose)
        self.sight.start(env_ids, self.ball_b[env_ids])

    def _count(self, env_ids: torch.Tensor, *, fell: bool) -> None:
        """끝난 이벤트의 성공을 ``progress``에 넣는다. 무엇이 성공인지는 ``judge_success``의 표에 있다.

        공을 뽑은 뒤 난이도가 바뀌었으면, 그 공은 새 난이도의 끝에 있는 공이 아니다. 성공률에는
        넣되 난이도를 올리는 데는 세지 않는다.
        """
        counted, success = judge_success(
            self.kind[env_ids],
            cleared=self.cleared[env_ids],
            cleared_well=self._cleared_well[env_ids],
            safe=self.safe[env_ids],
            timed_out=self.timed_out[env_ids],
            conceded=self._conceded[env_ids],
            fell=torch.full_like(env_ids, fell, dtype=torch.bool),
            reached=self._reached[env_ids],
        )
        env_ids, success = env_ids[counted], success[counted]
        current = self._version[env_ids] == self.progress.version
        self.progress.record(
            self.kind[env_ids],
            self.aim[env_ids],
            self._left[env_ids],
            success,
            self._outer[env_ids] & current,
            self._near_cap[env_ids] & current,
        )

    def _touching(self) -> torch.Tensor:
        """지난 step 동안 로봇의 어느 부위라도 공에 닿았는가 ``(N,)``."""
        history = self._env.scene.sensors[self.cfg.contact_sensor].data.force_history
        return torch.linalg.vector_norm(history, dim=-1).flatten(1).amax(dim=-1) > 0.0
