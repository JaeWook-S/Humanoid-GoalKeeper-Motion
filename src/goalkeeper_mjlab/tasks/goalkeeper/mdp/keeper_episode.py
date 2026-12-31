"""키퍼 episode의 차례: 골문 놓기, 이벤트 시작, 이벤트 사이의 걷기, 끝난 이벤트의 처리.

``goal_command.py``의 ``WalkGoalCommand``가 이어받는 ``KeeperEpisode``가 여기에 있다. 목표를 world에
고정하고 정책 입력을 만드는 일은 ``goal_command.py``에, Play와 평가에서 직접 주는 공과 슛은
``keeper_typed.py``에 있다. 이 파일은 그 둘 사이에서 "언제 무엇을 줄지"만 정한다(DESIGN.md 5.3절,
11.3절).

키퍼 episode는 30초 동안 이벤트와 짧은 걷기를 번갈아 한다 [v3의 킥 episode 방식].

- 평지 칸의 로봇만 키퍼 episode가 된다. 시작할 때 로봇 뒤에 골문을 두고, 선 자리가 홈이 된다
  (``_place_goals``).
- 이벤트는 로봇이 홈 근처(``home_radius``)에 있을 때만 시작한다(``_start_due_events``). 가까운 공과
  먼 공은 신호가 바로 켜지고, 슛은 신호가 켜질 때까지 로봇이 ``0 0 0``을 받은 채 서 있는다.
- 신호가 켜진 로봇의 목표는 공 근처로 잡는다(``_follow_signal``).
- 이벤트가 끝나면(``_end_events``) 절반은 ``0 0 0``, 절반은 홈 근처로 돌아가는 목표를 준다
  (``_sample_gaps``). 홈에서 멀면 항상 홈으로 돌아가는 목표이다. 그 걷기가 끝나고 로봇이 홈 근처에
  있으면 다음 이벤트를 시작한다.

``KeeperEpisode``는 혼자 쓰는 클래스가 아니다. 로봇별 상태(``_keeper_episode``, ``_event_due``,
``_needs_goal`` 등)와 목표를 주는 함수(``_assign_goals``, ``set_goal_error``)는 ``WalkGoalCommand``가
가지고 있고, 여기의 함수는 ``self``로 그것을 쓴다. ``goal_command.py``를 import하지 않으므로 import가
돌지 않는다.
"""

from __future__ import annotations

import math

import torch

from .goal_sampling import GoalKind
from .keeper_levels import BallKind
from .keeper_sampling import (
    SampledEvents,
    sample_events,
    sample_home_goals,
    sample_passing_balls,
)
from .shots import GoalMouth


class KeeperEpisode:
    """키퍼 episode에서 골문, 이벤트, 이벤트 사이의 걷기를 차례대로 주는 부분. ``WalkGoalCommand``가 이어받는다."""

    def _place_goals(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """``env_ids``의 로봇 뒤에 골문을 두고, 지금 선 자리를 홈으로 정한다."""
        if len(env_ids) == 0:
            return
        self.keeper.place_goal(env_ids, pose)
        self.guarding[env_ids] = True
        self._home_pending[env_ids] = False

    def _uniform(self, count: int, low: float, high: float) -> torch.Tensor:
        """``[low, high)``에서 ``count``개를 뽑는다."""
        return torch.empty(count, device=self.device).uniform_(low, high)

    def _chance(self, count: int, share: float) -> torch.Tensor:
        """``share``의 확률로 True인 값 ``count``개."""
        return torch.rand(count, device=self.device) < share

    def _from_home(self, pose: torch.Tensor) -> torch.Tensor:
        """홈에서 로봇까지의 거리(m) ``(N,)``."""
        return torch.linalg.vector_norm(pose[:, :2] - self.keeper.home, dim=-1)

    def _start_due_events(self, pose: torch.Tensor, dt: torch.Tensor) -> None:
        """키퍼 episode에서 이벤트를 시작할 때가 되었고 홈 근처에 있는 로봇에 공을 놓는다.

        홈에서 ``home_radius``보다 먼 로봇은 홈 근처에 올 때까지 기다린다(DESIGN.md 5.3절). 5단계부터
        (``level.real_match``) ``passing_share``만큼은 이벤트 대신 신호 0인 채로 지나가는 공을 놓고,
        이벤트 사이의 걷기를 한 번 더 한다. 시간이 흐르지 않았고(``dt`` 0) 새 목표를 받을 차례도
        아닌 로봇은 건드리지 않는다. 다른 로봇만 reset하는 갱신에서 이벤트가 시작되면 안 된다.
        """
        keeper, sampling = self.keeper, self.cfg.keeper.sampling
        in_event = keeper.pending | keeper.active
        near_home = self._from_home(pose) <= sampling.home_radius
        ready = self._keeper_episode & self._event_due & ~in_event & near_home
        ready &= (dt > 0) | self._needs_goal
        env_ids = ready.nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return
        self._event_due[env_ids] = False
        passing = self._chance(len(env_ids), sampling.passing_share)
        passing &= keeper.progress.level.real_match
        self._pass_balls(env_ids[passing], pose)

        env_ids = env_ids[~passing]
        if len(env_ids) == 0:
            return
        events = sample_events(
            pose[env_ids],
            keeper.home[env_ids],
            GoalMouth(*(value[env_ids] for value in keeper.goal)),
            keeper.progress,
            keeper.ball.radius[env_ids],
            sampling,
        )
        walking_share = sampling.walking_share if keeper.progress.level.real_match else 0.0
        self._start_events(env_ids, events, pose, walking_share)

    def _start_events(
        self,
        env_ids: torch.Tensor,
        events: SampledEvents,
        pose: torch.Tensor,
        walking_share: float,
    ) -> None:
        """공을 놓아 이벤트를 시작한다. 슛이면 신호가 켜질 때까지 로봇에 0 0 0을 준다.

        ``walking_share``의 슛은 0 0 0을 주지 않고 걷는 목표를 그대로 둔다(걷는 중에 오는 슛,
        DESIGN.md 7.4절). 그 가운데 목표 시간이 끝난 로봇은 홈 근처의 새 목표를 받아 걷는다. 가까운
        공과 먼 공은 신호가 바로 켜지므로 목표는 ``_follow_signal``이 공 근처로 잡는다.
        """
        self.keeper.start(env_ids, events, pose)
        self.metrics["events"][env_ids] += 1.0
        shot = (events.kind >= BallKind.GROUND) & (events.kind <= BallKind.HIGH)
        walking = shot & self._chance(len(env_ids), walking_share)

        hold = env_ids[shot & ~walking]
        still = torch.zeros((len(hold), 3), device=self.device)
        forever = torch.full((len(hold),), math.inf, device=self.device)
        self._assign_goals(hold, pose, torch.full_like(hold, int(GoalKind.HOLD)), still, forever)
        self._go_home(env_ids[walking & self._needs_goal[env_ids]], pose)
        self._needs_goal[env_ids] = False

    def _pass_balls(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """신호 0인 채로 로봇 옆을 지나가는 공을 놓는다. 로봇은 이벤트 사이의 걷기를 한 번 더 한다."""
        if len(env_ids) == 0:
            return
        keeper = self.keeper
        position, velocity = sample_passing_balls(
            pose[env_ids],
            GoalMouth(*(value[env_ids] for value in keeper.goal)),
            keeper.progress,
            keeper.ball.radius[env_ids],
            self.cfg.keeper.sampling,
        )
        keeper.pass_by(env_ids, position, velocity)
        self._needs_goal[env_ids] = True

    def _go_home(
        self, env_ids: torch.Tensor, pose: torch.Tensor, duration: torch.Tensor | None = None
    ) -> None:
        """홈 근처(``home_radius`` 안)의 한 점으로 가는 목표를 준다. 방향은 골대 바깥을 본다.

        ``duration``을 주지 않으면 ``거리 / goal_speed + goal_margin_s``초이다(``between_events``).
        """
        if len(env_ids) == 0:
            return
        keeper = self.keeper
        goal = sample_home_goals(
            pose[env_ids],
            keeper.home[env_ids],
            GoalMouth(*(value[env_ids] for value in keeper.goal)),
            self.cfg.keeper.sampling,
        )
        displacement = goal - pose[env_ids]
        if duration is None:
            between = self.cfg.between_events
            travel = torch.linalg.vector_norm(displacement[:, :2], dim=-1) / between.goal_speed
            duration = travel + between.goal_margin_s
        kind = torch.full_like(env_ids, int(GoalKind.SETTLE))
        self._assign_goals(env_ids, pose, kind, displacement, duration)

    def _sample_gaps(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """이벤트 사이의 걷기 목표를 준다: 절반은 0 0 0, 절반은 홈 근처로 돌아가는 목표 [v3].

        홈에서 ``home_radius``보다 멀면 항상 홈으로 돌아가는 목표이다. 0 0 0은 ``hold_time_s`` 동안,
        홈 목표는 걸어갈 시간만큼 준다(``between_events``). 5단계부터(``level.real_match``) 이벤트가
        끝난 뒤의 걷기는 ``second_shot_s``(1~3초)이다(연속 슛). 이벤트를 시작할 때가 되었는데 홈에서
        멀어 기다리는 로봇에는 그 시간을 쓰지 않고 걸어갈 시간을 준다.
        """
        if len(env_ids) == 0:
            return
        sampling, between = self.cfg.keeper.sampling, self.cfg.between_events
        count = len(env_ids)
        far = self._from_home(pose)[env_ids] > sampling.home_radius
        stop = self._chance(count, sampling.cancel_stop_share) & ~far
        waiting = self._event_due[env_ids]
        consecutive = self.keeper.progress.level.real_match & ~waiting
        second = self._uniform(count, *sampling.second_shot_s)

        hold = env_ids[stop]
        still = torch.zeros((len(hold), 3), device=self.device)
        hold_s = self._uniform(count, *between.hold_time_s)
        hold_s = torch.where(consecutive, second, hold_s)[stop]
        self._assign_goals(hold, pose, torch.full_like(hold, int(GoalKind.HOLD)), still, hold_s)
        self._go_home(env_ids[~stop & ~consecutive], pose)
        walk = ~stop & consecutive
        self._go_home(env_ids[walk], pose, second[walk])

    def _end_events(self, ended: torch.Tensor, dt: torch.Tensor) -> None:
        """방금 나온 판정을 세고, 이벤트가 끝난 로봇에 걷기 목표를 준비한다.

        직접 준 공이나 슛이었다면 그 자리에 멈춘다. 뽑아 준 이벤트였다면 이벤트 사이의 걷기 목표를
        받는다(``_sample_gaps``). 판정은 이벤트가 끝나는 step에도 나오므로 신호로 가리지 않고 센다.

        판정은 시간이 흐른 로봇(``dt`` > 0)의 것만 센다. ``dt``가 0인 로봇의 판정은 지난 갱신에서
        나온 것이 보상이 읽을 때까지 남아 있는 것이어서(``keeper_signal.py``), 그때 이미 셌다.
        """
        keeper, live = self.keeper, dt > 0
        self.metrics["events"] += keeper.rearmed & live
        self.metrics["clears"] += keeper.clear.good & live
        self.metrics["saves"] += keeper.save.saved & live
        self.metrics["traps"] += keeper.save.trapped & live
        self.metrics["conceded"] += keeper.conceded & live
        self.metrics["wrong_touches"] += keeper.wrong_touch & live
        self.metrics["events_cancelled"] += keeper.cancelled & live
        self.metrics["events_ball_out"] += keeper.ball_left & live
        typed = (ended & self._goal_typed).nonzero(as_tuple=False).flatten()
        if len(typed) > 0:
            self.set_goal_error(torch.zeros((len(typed), 3), device=self.device), typed)
        sampled = ended & ~self._goal_typed
        self._needs_goal |= sampled
        self._event_due &= ~sampled

    def _follow_signal(self, pose: torch.Tensor) -> None:
        """신호가 새로 켜진 로봇의 목표를 공 근처로 잡는다.

        놓자마자 켜진 가까운 공과 먼 공, 기다리다가 켜진 슛, 약하게 걷어낸 공이 홈 근처에 멈춰 다시
        켜진 것(``keeper.rearmed``)이 모두 여기로 온다. 0 0 0으로 서 있던 로봇도 다시 걷게 된다.
        신호가 켜져 있는 동안 목표는 공을 따라가고, 이벤트는 ``keeper``가 끝낸다.
        """
        turned_on = self.keeper.active & ~self._signal_before
        self._aim_at_ball(turned_on.nonzero(as_tuple=False).flatten(), pose)
        self._remember_events()

    def _aim_at_ball(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """``env_ids``의 로봇에 신호 1의 목표(``GoalKind.KEEPER``)를 새 목표로 준다.

        목표는 공 뒤의 자리이고, 시간 제한이 없다(이벤트는 ``keeper``가 끝낸다). 새 목표이므로 목표
        필터와 도착 상태가 옛 목표에서 이어지지 않는다.
        """
        if len(env_ids) == 0:
            return
        displacement = self.keeper.true_goal()[env_ids] - pose[env_ids]
        kind = torch.full_like(env_ids, int(GoalKind.KEEPER))
        forever = torch.full((len(env_ids),), math.inf, device=self.device)
        self._assign_goals(env_ids, pose, kind, displacement, forever)
        self._needs_goal[env_ids] = False

    def _remember_events(self, env_ids: torch.Tensor | None = None) -> None:
        """다음 갱신에서 새로 켜진 신호와 밖에서 끝낸 이벤트를 알아보도록 지금 상태를 적어 둔다.

        ``env_ids``를 주면 그 로봇의 것만 적는다. 갱신과 갱신 사이에 한 로봇에만 공을 줄 때,
        그동안 밖에서 끝낸 다른 로봇의 이벤트를 다음 갱신이 알아볼 수 있어야 한다.
        """
        rows = slice(None) if env_ids is None else env_ids
        self._signal_before[rows] = self.keeper.active[rows]
        self._event_before[rows] = (self.keeper.pending | self.keeper.active)[rows]
