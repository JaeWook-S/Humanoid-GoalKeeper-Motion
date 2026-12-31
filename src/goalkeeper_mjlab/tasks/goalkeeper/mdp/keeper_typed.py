"""직접 주는 공과 슛: Play의 터미널 입력과 평가가 로봇에 공 하나나 슛 하나를 준다.

``goal_command.py``의 ``WalkGoalCommand``가 이어받는 ``KeeperTyped``가 여기에 있다. 학습에서 이벤트를
뽑아 주는 차례는 ``keeper_episode.py``에 있고, 이 파일은 사람이 정한 값으로 이벤트 하나를 시작하는
일만 한다.

- ``set_ball``: 로봇 기준으로 바닥에 공을 놓는다. 가까운 공이나 먼 공이어서 신호가 바로 켜진다.
- ``set_sampled_ball``: 학습과 같은 함수로 뽑은 가까운 공을 놓는다(평가의 ``clear``, ``cancel``).
- ``set_shot``: 골대 정면에서 오는 슛 하나를 쏜다. 신호는 켜는 규칙이 맞을 때 켜진다.
- ``set_sampled_shot``: 종류와 도착 속도만 받아, 나머지는 학습과 같은 함수로 뽑은 슛 하나를 쏜다
  (평가의 ``shots``, ``cancel``).
- ``set_pass``: 슛의 땅볼과 같은 공을 신호 0인 채로 지나가게 한다. 이벤트가 아니다(평가의 ``pass``).

다섯 다 부를 때마다 로봇 뒤에 골문을 새로 두고 지금 선 자리를 홈으로 한다. 공과 슛의 이벤트에는
무작위 취소가 없고, 이벤트가 끝나면 0 0 0을 준 것처럼 그 자리에 멈춘다(``keeper_episode.py``의
``_end_events``). 이렇게 공이나 슛을 받은 로봇에는 뽑아 주는 이벤트가 더 오지 않는다(``_take_over``).

``KeeperTyped``는 혼자 쓰는 클래스가 아니다. 로봇별 상태와 ``robot_pose``, ``_refresh_inputs``,
``set_goal_error``는 ``WalkGoalCommand``가, 이벤트를 시작하는 함수(``_start_events``)는
``KeeperEpisode``가 가지고 있고, 여기의 함수는 ``self``로 그것을 쓴다. ``goal_command.py``를 import하지
않으므로 import가 돌지 않는다.
"""

from __future__ import annotations

import math

import torch

from .goal_tracking import wrap_to_pi
from .keeper_levels import BallKind
from .keeper_sampling import SampledEvents, sample_near_spots
from .shots import GoalMouth, flight_velocity, ground_launch_speed, sample_shots


class KeeperTyped:
    """공 하나나 슛 하나를 직접 받아 이벤트를 시작하는 부분. ``WalkGoalCommand``가 이어받는다."""

    def set_ball(
        self,
        ball_b: torch.Tensor,
        theta: torch.Tensor,
        ball_velocity_b: torch.Tensor | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """로봇 기준으로 바닥에 공을 놓고 신호를 1로 켠다. Play 입력과 평가에서 쓴다.

        ``ball_b``는 공 위치 ``(고른 로봇 수, 2)``, ``theta``는 몸에서 본 걷어낼 방향(rad),
        ``ball_velocity_b``는 공을 굴리는 속도(m/s)이다. 골문은 로봇 뒤에 새로 두고, 지금 선 자리가
        홈이 된다. 홈에서 ``near_radius`` 안이면 가까운 공, 밖이면 먼 공이다. 무작위 취소는 없고,
        이벤트가 끝나면 0 0 0을 준 것처럼 멈춘다.
        """
        env_ids, pose = self._begin_typed_event(env_ids)
        sampling = self.cfg.keeper.sampling
        yaw = pose[env_ids, 2]
        cos, sin = torch.cos(yaw), torch.sin(yaw)

        def to_world(vector: torch.Tensor) -> torch.Tensor:
            """로봇 기준 벡터를 world 방향으로 돌린다."""
            x, y = vector.unbind(-1)
            return torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1)

        if ball_velocity_b is None:
            ball_velocity_b = torch.zeros_like(ball_b)
        radius = self.keeper.ball.radius[env_ids].unsqueeze(-1)
        near = torch.linalg.vector_norm(ball_b, dim=-1) <= sampling.near_radius
        events = SampledEvents(
            kind=torch.where(near, int(BallKind.NEAR), int(BallKind.FAR)),
            ball_position=torch.cat((pose[env_ids, :2] + to_world(ball_b), radius), dim=-1),
            ball_velocity=torch.cat((to_world(ball_velocity_b), torch.zeros_like(radius)), dim=-1),
            direction=yaw + theta,
            goal_offset=self._typed_goal_offset(len(env_ids)),
            t_on=self._typed_t_on(len(env_ids)),
            cancel_after_s=torch.full_like(theta, math.inf),
            side=torch.where(ball_b[:, 1] >= 0.0, 1.0, -1.0),
            speed=torch.linalg.vector_norm(ball_velocity_b, dim=-1),
        )
        self._start_typed_event(env_ids, events, pose)

    def set_sampled_ball(self, ball_speed: float, env_ids: torch.Tensor | None = None) -> None:
        """학습과 같은 함수(sample_near_spots)로 뽑은 가까운 공을 놓고 신호를 1로 켠다. 평가에서 쓴다.

        골문은 ``set_ball``처럼 로봇 뒤에 새로 두고, 지금 선 자리가 홈이 된다. 공은 학습의 가까운 공
        (``keeper_sampling.py``의 ``sample_events``)과 같은 곳에 놓는다: 로봇에서 지금 단계
        (``progress.level``)의 ``near_distance``, 정면에서 ``±near_bearing``이고, 홈 ``near_radius`` 안,
        골라인 앞이다. 걷어낼 방향도 학습처럼 골대 바깥 방향에서 ``±clear_spread`` 안이다. 그래서
        정책이 기다리도록 배우는 먼 공과, 골대 쪽으로 걷어내라는 지시는 나오지 않는다.

        공은 ``ball_speed``(m/s)로 아무 방향으로나 구른다. 목표가 공 뒤로 떨어진 거리와 취소가 없는
        것은 ``set_ball``과 같다. 로봇이 홈에 서 있어서 공이 ``near_distance``보다 가까워지지 않으므로
        학습의 밀어내기(``min_ball_gap``)는 필요 없다.
        """
        env_ids, pose = self._begin_typed_event(env_ids)
        keeper, sampling, count = self.keeper, self.cfg.keeper.sampling, len(env_ids)
        goal = GoalMouth(*(value[env_ids] for value in keeper.goal))
        radius, level = keeper.ball.radius[env_ids], keeper.progress.level

        def angle(limit: float) -> torch.Tensor:
            """``±limit``(rad) 안에서 로봇마다 하나씩 뽑는다."""
            return torch.empty(count, device=self.device).uniform_(-limit, limit)

        spots = sample_near_spots(
            pose[env_ids], keeper.home[env_ids], goal, radius,
            level.near_distance, level.near_bearing, sampling,
        )  # fmt: skip
        heading, yaw = angle(math.pi), pose[env_ids, 2]
        speed = torch.full_like(yaw, ball_speed)
        velocity = torch.stack(
            (speed * heading.cos(), speed * heading.sin(), torch.zeros_like(speed)), dim=-1
        )
        offset = spots - pose[env_ids, :2]
        left = -yaw.sin() * offset[:, 0] + yaw.cos() * offset[:, 1]  # 로봇이 볼 때 왼쪽이 +
        events = SampledEvents(
            kind=torch.full_like(env_ids, int(BallKind.NEAR)),
            ball_position=torch.cat((spots, radius.unsqueeze(-1)), dim=-1),
            ball_velocity=velocity,
            direction=wrap_to_pi(goal.outward_yaw + angle(sampling.clear_spread)),
            goal_offset=self._typed_goal_offset(count),
            t_on=self._typed_t_on(count),
            cancel_after_s=torch.full_like(speed, math.inf),
            side=torch.where(left >= 0.0, 1.0, -1.0),
            speed=speed,
        )
        self._start_typed_event(env_ids, events, pose)

    def set_shot(
        self,
        lateral: torch.Tensor,
        height: torch.Tensor,
        speed: torch.Tensor,
        distance: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """슛 하나를 쏜다. 신호는 켜는 규칙(DESIGN.md 5.3절)이 맞을 때 켜진다. Play 입력과 평가에서 쓴다.

        네 값 모두 ``(고른 로봇 수,)``이다. 공은 골대 정면에서 와서 로봇 면(7.4절)을 로봇 중심의
        왼쪽 ``lateral``(m), 높이 ``height``(m)에서 수평 속도 ``speed``(m/s)로 지난다. 출발하는 곳은
        로봇 면에서 ``distance``(m) 앞이다. ``height``가 중간 슛이 시작하는 높이(0.3 m)보다 낮으면
        땅볼, 높은 슛이 시작하는 높이(0.9 m) 이상이면 높은 슛, 그 사이면 중간 슛이다. 땅볼은 바닥을
        구르므로 ``height``를 쓰지 않는다.

        골문은 로봇 뒤에 새로 두고, 지금 선 자리가 홈이 된다. 뽑지 않고 정하는 값은 v3의 직접 준
        킥처럼 범위의 가운데를 쓴다: 신호가 켜지는 기준 ``t_on_s``, 뜬 공의 출발 높이
        ``launch_height``(공 반지름보다 낮지 않게), 목표가 공 뒤로 떨어진 거리 ``goal_behind``.
        걷어낼 방향은 골대 바깥 방향이다. 신호가 켜질 때까지 로봇은 0 0 0을 받은 채 서 있고,
        이벤트가 끝나면 그 자리에 멈춘다.
        """
        env_ids, pose = self._begin_typed_event(env_ids)
        shot = self.cfg.keeper.sampling.shot
        radius = self.keeper.ball.radius[env_ids]
        ground, high = height < shot.mid_height[0], height >= shot.high_height[0]
        kind = torch.where(
            ground, int(BallKind.GROUND), torch.where(high, int(BallKind.HIGH), int(BallKind.MID))
        )

        start, outward = self._launch_spot(env_ids, pose, lateral, distance)
        launch_height = torch.full_like(radius, sum(shot.launch_height) / 2.0).maximum(radius)
        z_start = torch.where(ground, radius, launch_height)
        flight_time = distance / speed.clamp_min(1e-6)
        _, climb = flight_velocity(speed, flight_time, z_start, height)
        launch_speed = torch.where(ground, ground_launch_speed(speed, distance), speed)
        climb = torch.where(ground, 0.0, climb).unsqueeze(-1)
        events = SampledEvents(
            kind=kind,
            ball_position=torch.cat((start, z_start.unsqueeze(-1)), dim=-1),
            ball_velocity=torch.cat((-launch_speed.unsqueeze(-1) * outward, climb), dim=-1),
            direction=self.keeper.goal.outward_yaw[env_ids],
            goal_offset=self._typed_goal_offset(len(env_ids)),
            t_on=self._typed_t_on(len(env_ids)),
            cancel_after_s=torch.full_like(speed, math.inf),
            side=torch.where(lateral >= 0.0, 1.0, -1.0),
            speed=speed,
        )
        self._start_typed_event(env_ids, events, pose)

    def set_sampled_shot(
        self, kind: torch.Tensor, speed: torch.Tensor, env_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """학습과 같은 함수(shots.sample_shots)로 슛 하나를 뽑아 쏜다. 평가에서 쓴다. 뽑힌 좌우(m) (n,)를 돌려준다.

        ``kind``는 슛의 종류(``BallKind``의 ``GROUND``, ``MID``, ``HIGH``), ``speed``는 로봇 면
        (DESIGN.md 7.4절)에서의 수평 속도(m/s)이고 둘 다 ``(고른 로봇 수,)``이다. 돌려주는 좌우는 공이
        로봇 면을 지나는 곳이 로봇 중심에서 왼쪽으로 벗어난 거리이다(왼쪽이 +).

        골문은 ``set_shot``처럼 로봇 뒤에 새로 두고, 지금 선 자리가 홈이 된다. 슛은 학습이 이벤트를
        뽑을 때(``keeper_sampling.py``의 ``sample_events``)와 같은 인자로 ``sample_shots``를 불러
        뽑는다: 로봇이 선 자리, 방금 놓은 골문, ``kind``, 도착 속도 ``speed``, 신호가 켜지는 기준
        ``t_on``(직접 준 슛의 값인 ``t_on_s``의 가운데), 지금 단계(``progress.level``)의 좌우 범위
        배율 ``reach_scale``, 공의 반지름, ``sampling.shot``. 그래서 공이 오는 방향(골대 정면에서
        35도 안), 출발하는 거리와 높이, 통과 높이는 학습과 같고, 좌우는 신호가 켜진 뒤 남는 시간으로
        계산한 막을 수 있는 범위에 그 배율을 곱한 것 안에서 왼쪽과 오른쪽이 반반이다. 골문 안으로
        향하지 않는 길은 학습처럼 다시 뽑는다.

        학습의 5단계부터 섞이는 것은 넣지 않는다: 골문 안 아무 곳으로 오는 슛은 없고(``anywhere``가
        False), 한 번 튀는 슛으로 바꾸지 않는다. 걷어낼 방향(골대 바깥 방향), 목표가 공 뒤로 떨어진
        거리, 취소가 없는 것은 ``set_shot``과 같다. 신호가 켜질 때까지 로봇은 0 0 0을 받은 채 서 있고,
        이벤트가 끝나면 그 자리에 멈춘다.

        학습은 뽑은 공이 로봇에서 ``min_ball_gap``(0.3 m)보다 가까우면 밀어내는데 여기서는 하지 않는다.
        학습이 만드는 속도의 슛(땅볼 0.5, 뜬 공 3 m/s 이상)은 로봇 면에서 1.2 m 이상 떨어져 출발해서
        밀려나는 공이 없다. 평가는 그보다 느린 슛을 받지 않는다(``evaluate.py``).
        """
        env_ids, pose = self._begin_typed_event(env_ids)
        keeper, sampling = self.keeper, self.cfg.keeper.sampling
        count = len(env_ids)
        t_on = self._typed_t_on(count)
        shots = sample_shots(
            pose[env_ids, :2],
            GoalMouth(*(value[env_ids] for value in keeper.goal)),
            kind,
            speed,
            t_on,
            keeper.progress.level.reach_scale,
            torch.zeros(count, dtype=torch.bool, device=self.device),
            keeper.ball.radius[env_ids],
            sampling.shot,
        )
        events = SampledEvents(
            kind=kind,
            ball_position=shots.position,
            ball_velocity=shots.velocity,
            direction=keeper.goal.outward_yaw[env_ids],
            goal_offset=self._typed_goal_offset(count),
            t_on=t_on,
            cancel_after_s=torch.full_like(speed, math.inf),
            side=torch.where(shots.lateral >= 0.0, 1.0, -1.0),
            speed=speed,
        )
        self._start_typed_event(env_ids, events, pose)
        return shots.lateral

    def set_pass(
        self,
        lateral: torch.Tensor,
        speed: torch.Tensor,
        distance: torch.Tensor,
        env_ids: torch.Tensor | None = None,
    ) -> None:
        """신호 0인 채로 지나가는 땅볼 하나를 놓는다. 골문과 홈은 set_shot처럼 로봇 뒤에 새로 둔다.

        세 값 모두 ``(고른 로봇 수,)``이다. 공의 자리와 속도는 ``set_shot``의 땅볼과 같다: 골대
        정면에서 와서 로봇 면(DESIGN.md 7.4절)을 로봇 중심의 왼쪽 ``lateral``(m)에서 ``speed``(m/s)로
        지나고, 로봇 면에서 ``distance``(m) 앞에서 출발한다.

        이벤트가 아니다(7.3절의 지나가는 공). 공은 ``keeper.pass_by``로 놓으므로 신호가 켜지지 않고
        성공률에도 들어가지 않으며, 진행 중이던 이벤트는 끝난다. 로봇은 0 0 0을 받은 채 서 있고,
        뽑아 주는 이벤트는 더 오지 않는다. 평가의 ``pass`` 시험이 쓴다.
        """
        env_ids, pose = self._begin_typed_event(env_ids)
        radius = self.keeper.ball.radius[env_ids].unsqueeze(-1)
        start, outward = self._launch_spot(env_ids, pose, lateral, distance)
        launch_speed = ground_launch_speed(speed, distance).unsqueeze(-1)
        position = torch.cat((start, radius), dim=-1)
        velocity = torch.cat((-launch_speed * outward, torch.zeros_like(radius)), dim=-1)
        self.keeper.pass_by(env_ids, position, velocity)
        # 0 0 0을 준다. 끝난 이벤트의 뒤처리(이벤트 사이의 걷기 목표)가 따라오지 않게 하는 일도 여기서 한다.
        self.set_goal_error(torch.zeros((len(env_ids), 3), device=self.device), env_ids)

    def _launch_spot(
        self,
        env_ids: torch.Tensor,
        pose: torch.Tensor,
        lateral: torch.Tensor,
        distance: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """슛이 출발하는 자리 ``(n, 2)``(world)와 골대 바깥 방향의 단위 벡터 ``(n, 2)``를 돌려준다.

        공은 골대 정면에서 온다. 출발하는 자리는 로봇에서 골대 바깥 방향으로 ``distance``(m),
        공을 마주 본 로봇의 왼쪽으로 ``lateral``(m)인 곳이다. 공이 가는 방향은 바깥 방향의 반대이다.
        ``_begin_typed_event``가 골문을 놓은 뒤에 부른다.
        """
        yaw = self.keeper.goal.outward_yaw[env_ids]
        outward = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        left = torch.stack((-outward[:, 1], outward[:, 0]), dim=-1)  # 공을 마주 본 로봇의 왼쪽
        start = pose[env_ids, :2] + lateral.unsqueeze(-1) * left + distance.unsqueeze(-1) * outward
        return start, outward

    def _begin_typed_event(self, env_ids: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        """직접 주는 공이나 슛을 받을 로봇과 모든 로봇의 위치를 돌려주고, 그 로봇 뒤에 골문을 둔다.

        평지 칸의 로봇이 아니면 오류를 낸다. 공은 받은 높이에 그대로 놓이므로 요철 위에서는 쓸 수 없다.
        골문의 방향, 홈까지의 거리, 크기는 ``keeper.place_goal``이 설정(``KeeperSamplingCfg``)대로
        뽑는다. Play 설정은 바로 뒤에 놓고, 평가의 학습 조건은 학습과 같이 무작위이다.
        """
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        if not self.on_flat_tile[env_ids].all():
            raise ValueError("공과 슛은 평지 칸의 로봇에만 줄 수 있습니다(DESIGN.md 12.2절).")
        pose = self.robot_pose()
        self._place_goals(env_ids, pose)
        return env_ids, pose

    def _typed_goal_offset(self, count: int) -> torch.Tensor:
        """직접 준 공과 슛의 목표: 공 뒤로 ``goal_behind``의 가운데 거리 [v3]. ``(count, 2)``이다."""
        behind = sum(self.cfg.keeper.sampling.goal_behind) / 2.0
        return torch.tensor((behind, 0.0), device=self.device).repeat(count, 1)

    def _typed_t_on(self, count: int) -> torch.Tensor:
        """직접 준 슛의 신호가 켜지는 기준: ``t_on_s``의 가운데 값(초). ``(count,)``이다."""
        return torch.full((count,), sum(self.cfg.keeper.sampling.t_on_s) / 2.0, device=self.device)

    def _start_typed_event(
        self, env_ids: torch.Tensor, events: SampledEvents, pose: torch.Tensor
    ) -> None:
        """직접 준 공이나 슛으로 이벤트를 시작하고 정책 입력을 바로 고친다.

        공이나 슛을 받은 로봇은 언제나 새 목표를 받는다 [v3의 ``set_kick``]. 슛은 ``_start_events``가
        0 0 0을 주고, 신호가 바로 켜지는 공은 여기서 공 뒤의 목표를 준다. 신호가 이미 1이던 로봇도
        같다. 새 목표로 다루지 않으면 목표 필터가 옛 공의 목표에서 새 공의 목표로 미끄러진다.

        "지난 갱신의 상태"는 이 로봇들의 것만 고쳐 적는다. 다른 로봇의 것까지 적으면, 그 사이에
        밖에서 끝낸 다른 로봇의 이벤트(``keeper.stop``)를 다음 갱신이 끝난 이벤트로 알아보지 못한다.
        """
        self._start_events(env_ids, events, pose, walking_share=0.0)
        self._take_over(env_ids)
        self._aim_at_ball(env_ids[self.keeper.active[env_ids]], pose)
        self._remember_events(env_ids)
        self._refresh_inputs(pose, torch.zeros(self.num_envs, device=self.device))

    def _take_over(self, env_ids: torch.Tensor) -> None:
        """직접 준 목표나 이벤트를 받은 로봇을 표시한다. 뽑아 주던 이벤트의 차례는 멈춘다."""
        self._goal_typed[env_ids] = True
        self._needs_goal[env_ids] = False
        self._event_due[env_ids] = False
