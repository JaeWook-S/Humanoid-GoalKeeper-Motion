"""골키퍼의 판정: 공을 돌아가는 거리, 걷어냄, 잘못 건드림, 막음, 발 앞에 멈춤.

시뮬레이터가 필요 없는 계산만 모았다. 닿기 전에는 걷어낸 것과 잘못 건드린 것을 나눌 수 없으므로,
로봇이 공에 닿은 뒤 공이 움직인 결과로 나눈다. 값과 이유는 DESIGN.md 5.3절(걷어냄)과 8.2절에 있다.

| 이름 | 역할 |
|---|---|
| ``path_to_ball`` | 공을 건드리지 않고 걷어낼 방향의 뒤쪽으로 돌아가는 거리. ``goal_progress``가 쓴다. |
| ``ClearTracker`` | 닿은 뒤 0.2초 동안 공이 나간 결과로 걷어냄과 잘못 건드림을 나누고 점수를 매긴다. |
| ``SaveTracker`` | 오던 공에 닿은 뒤의 결과로 막음과 발 앞에 멈춤을 판정한다. |

두 판정기의 판정과 점수는 한 step짜리이다. 판정이 난 갱신에만 값이 있고, 다음 step의 보상이 읽은 뒤
그다음 갱신에서 없어진다. 시간이 흐르지 않은 갱신(다른 로봇만 reset하는 갱신)은 그 사이에 끼어드는
것이어서, ``update``에 ``frozen``으로 알려 주면 그 로봇의 판정과 점수를 지우지 않고 그대로 둔다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .goal_tracking import wrap_to_pi


@dataclass
class ApproachCfg:
    """공을 돌아가는 길의 모양. [v3]. 반지름은 B-Human이 공 뒤에 서는 거리와 같다."""

    radius: float = 0.35  # 공 둘레의 이 원 안으로는 지나가지 않는다(m).
    open_angle: float = math.radians(30)  # 걷어낼 방향의 바로 뒤에서 이 각도 안이면 곧장 간다.


def path_to_ball(
    robot: torch.Tensor, ball: torch.Tensor, direction: torch.Tensor, cfg: ApproachCfg
) -> torch.Tensor:
    """공을 건드리지 않고 걷어낼 방향의 뒤쪽으로 돌아가서 공까지 가는 가장 짧은 거리(m).

    ``robot``과 ``ball``은 world ``[x, y]``이다. 이미 뒤쪽에 있으면 공까지의 직선거리이고, 앞이나 옆에
    있으면 공 둘레의 원을 따라 돌아가는 거리가 더해진다.
    """
    offset = robot - ball
    distance = torch.linalg.vector_norm(offset, dim=-1)
    behind = wrap_to_pi(torch.atan2(offset[:, 1], offset[:, 0]) - direction - math.pi).abs()
    around = (behind - cfg.open_angle).clamp_min(0.0)  # 더 돌아가야 하는 각도
    radius = cfg.radius

    # 원 밖: 뒤쪽 입구까지 곧장 보이면 직선, 공에 가리면 원에 닿는 선과 원둘레를 따라간다.
    visible = torch.acos((radius / distance.clamp_min(radius)).clamp(max=1.0))
    straight = torch.sqrt(
        (distance.square() + radius**2 - 2.0 * distance * radius * torch.cos(around)).clamp_min(0.0)
    )
    tangent = torch.sqrt((distance.square() - radius**2).clamp_min(0.0))
    outside = radius + torch.where(
        around <= visible, straight, tangent + radius * (around - visible)
    )
    # 원 안: 뒤쪽이면 공에 가까울수록 짧다. 옆이나 앞이면 공에 다가가도 짧아지지 않는다.
    toward = (1.0 - around / cfg.open_angle).clamp_min(0.0)
    inside = radius * (1.0 + around) - (radius - distance) * toward
    return torch.where(distance >= radius, outside, inside)


def _kept(frozen: torch.Tensor | None, old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """이번 갱신의 판정이나 점수 ``new``를 돌려준다. ``frozen``인 로봇의 것은 지난 값 ``old`` 그대로이다.

    ``frozen``은 이번 갱신에서 시간이 흐르지 않은 로봇 ``(N,)``이다. 없으면 모두 ``new``이다.
    """
    return new if frozen is None else torch.where(frozen, old, new)


# --- 걷어냄과 잘못 건드림 --------------------------------------------------------------------


@dataclass
class ClearJudgeCfg:
    """걷어내기를 판정하는 기준. 각도는 rad, 속도는 m/s이다."""

    window_steps: int = 10  # [B] 닿은 뒤 0.2초 동안 공이 나가는 것을 본다.
    target_speed: float = 5.0  # [사용자] 걷어낸 직후의 공 속도
    # [v3] 이보다 느리면 멈춘 공이다. 멈춘 공에 닿으면 항상 로봇이 한 일이다.
    still_speed: float = 0.1
    # [B] 구르는 공은 발이 공 쪽으로 이만큼 움직였을 때만 로봇이 한 일이다.
    closing_speed: float = 0.1
    # [v3] 걷어낸 것이 아님: 방향이 크게 틀리거나 거의 나가지 않음
    wrong_angle: float = math.radians(45)
    wrong_speed: float = 1.0
    # 성공: 걷어냈고 이 기준까지 통과함
    success_angle: float = math.radians(45)  # [제안] v3는 15도
    success_speed: float = 2.0  # [v3]
    release_steps: int = 5  # [v3] 잘못 건드린 뒤 이만큼 떨어져 있어야 다음 접촉을 새로 센다.
    base_height: tuple[float, float] = (0.45, 0.49)  # [B] 주저앉으며 차면 점수를 줄인다(m).
    # [v3][B] 점수의 기준은 v3의 1단계 값이다. v3는 단계가 오르면 조였지만 여기서는 바뀌지 않는다.
    direction_sigma: float = 1.0  # 방향 오차(rad)의 제곱을 나누는 값
    wrong_way_share: float = 0.1  # 방향이 틀렸을 때 음수 점수에 곱하는 값
    speed_sigma: float = 1.0  # 공 속도 오차(m/s)의 제곱을 나누는 값
    slow_ball_speed: float = 0.5  # [제안] 이보다 느린 공을 건드리고 못 걷어냈을 때만 wrong이다.


@dataclass
class ClearState:
    """한 step의 상태. 모두 로봇마다 값 하나이고, ``ball_velocity``만 world ``[vx, vy]``이다."""

    signal: torch.Tensor  # 신호
    touched: torch.Tensor  # 로봇이 공에 닿았는가
    closing_speed: torch.Tensor  # 공에 가까운 발이 공 쪽으로 움직이는 속도
    ball_velocity: torch.Tensor
    direction: torch.Tensor  # 걷어낼 방향(world)
    base_height: torch.Tensor


class ClearTracker:
    """로봇이 공에 닿은 순간부터 0.2초 동안 공을 지켜보고, 걷어냈는지 판정해 점수를 매긴다.

    v3의 ``KickTracker``에서 준비 자세와 발 각도를 뺀 것이다(DESIGN.md 8.2절). 오는 공을 막은 것은
    걷어내지 못해도 잘못 건드린 것으로 세지 않는다.
    """

    def __init__(self, num_envs: int, device: str, cfg: ClearJudgeCfg) -> None:
        """로봇별 상태를 모두 0으로 준비한다."""
        self.cfg = cfg

        def zeros(dtype: torch.dtype = torch.float32) -> torch.Tensor:
            """로봇마다 0 하나를 만든다."""
            return torch.zeros(num_envs, dtype=dtype, device=device)

        self.steps = zeros(torch.long)
        """공에 닿은 뒤 지난 step 수. 지켜보는 중이 아니면 0이다."""
        self.kicked = zeros(torch.bool)
        """이번 공을 걷어냈는가. 새 공을 받으면 False로 돌아간다."""
        self.good, self.wrong, self.succeeded = (zeros(torch.bool) for _ in range(3))
        """이번 step에 내린 판정: 걷어냄, 잘못 건드림, 걷어냈고 기준까지 통과함."""
        self.direction_score, self.speed_score, self.strong_score = (zeros() for _ in range(3))
        """이번 step의 점수. 지켜보는 동안이 아니면 0이다."""
        self.peak_speed, self.angle_error = zeros(), zeros()
        """지켜보는 동안 공의 가장 빠른 속도(m/s)와, 공이 나간 방향과 걷어낼 방향의 차이(rad)."""
        self._speed_before, self._last_speed = zeros(), zeros()
        self._waiting_release = zeros(torch.bool)
        self._apart_steps = zeros(torch.long)

    def start(self, env_ids: torch.Tensor, ball_speed: torch.Tensor) -> None:
        """새 공을 받은 로봇의 기록을 지운다. ``ball_speed``는 그 공의 지금 속도(m/s)이다."""
        for value in (
            self.steps, self.kicked, self.good, self.wrong, self.succeeded,
            self.direction_score, self.speed_score, self.strong_score,
            self.peak_speed, self.angle_error, self._waiting_release, self._apart_steps,
        ):  # fmt: skip
            value[env_ids] = 0
        self._last_speed[env_ids] = ball_speed

    def forget_verdicts(self, env_ids: torch.Tensor) -> None:
        """``env_ids``의 한 step짜리 판정과 점수를 지운다. Episode를 reset한 로봇에 부른다.

        걷어낸 공이라는 표시(``kicked``), 지켜보던 접촉, 공이 나간 속도와 방향은 그대로 둔다.
        """
        for value in (
            self.good, self.wrong, self.succeeded,
            self.direction_score, self.speed_score, self.strong_score,
        ):  # fmt: skip
            value[env_ids] = 0

    def update(
        self, state: ClearState, dt: torch.Tensor, frozen: torch.Tensor | None = None
    ) -> None:
        """한 step 진행한다. ``dt``가 0인 로봇의 지켜보기는 멈춰 있고, 그 갱신의 판정과 점수는 없다.

        ``frozen``은 이번 갱신에서 시간이 흐르지 않은 로봇 ``(N,)``이다(``dt``도 0이어야 한다). 그
        로봇의 한 step짜리 판정(``good``, ``wrong``, ``succeeded``)과 점수는 지난 갱신의 값 그대로
        둔다. 다음 step의 보상이 아직 읽지 않았을 수 있다. ``dt``만으로는 알 수 없어서 따로 받는다:
        ``KeeperSignal``은 이벤트가 진행 중이 아닌 로봇에도 ``dt`` 0을 넘기고, 그 로봇의 판정은
        시간이 흐르면 없어져야 한다.
        """
        cfg, live = self.cfg, dt > 0
        speed = torch.linalg.vector_norm(state.ball_velocity, dim=-1)

        # 1. 잘못 건드린 뒤에는 공에서 떨어져야 다음 접촉을 센다.
        self._apart_steps = torch.where(
            live, torch.where(state.touched, 0, self._apart_steps + 1), self._apart_steps
        )
        self._waiting_release &= self._apart_steps < cfg.release_steps

        # 2. 로봇이 한 일인 접촉이면 지켜보기 시작한다.
        waiting = live & state.signal & (self.steps == 0) & ~self.kicked
        own_touch = (self._last_speed < cfg.still_speed) | (state.closing_speed > cfg.closing_speed)
        begins = waiting & state.touched & own_touch & ~self._waiting_release
        self._speed_before = torch.where(begins, self._last_speed, self._speed_before)
        watching = live & (self.steps > 0)
        self.steps = torch.where(watching, self.steps + 1, torch.where(begins, 1, self.steps))
        watching = watching | begins

        # 3. 공이 나간 속도와 방향을 기록한다. 오는 공은 걷어낼 방향(wrong_angle 안)으로 가는 동안의
        #    속도만 나간 속도이다. 닿은 step에는 아직 골대 쪽으로 오던 속도여서, 그대로 적으면 빠른
        #    공을 멈추기만 해도 세게 걷어낸 것이 된다.
        angle = torch.atan2(state.ball_velocity[:, 1], state.ball_velocity[:, 0])
        error = wrap_to_pi(angle - state.direction)
        incoming = self._speed_before >= cfg.slow_ball_speed
        sent = torch.where(incoming & (error.abs() > cfg.wrong_angle), 0.0, speed)
        self.peak_speed = torch.where(
            begins, sent, torch.where(watching, sent.maximum(self.peak_speed), self.peak_speed)
        )
        self.angle_error = torch.where(watching, error, self.angle_error)
        self._score(state, watching & (speed > 0.05), frozen)

        # 4. 0.2초가 지나면 결과로 판정한다.
        judged = watching & (self.steps >= cfg.window_steps)
        good = (
            judged
            & (self.angle_error.abs() <= cfg.wrong_angle)
            & (self.peak_speed >= cfg.wrong_speed)
        )
        # 오는 공에 닿은 것은 걷어내지 못해도 막은 것이다. 느린 공일 때만 잘못 건드린 것이다.
        wrong = judged & ~good & (self._speed_before < cfg.slow_ball_speed)
        succeeded = (
            good
            & (self.angle_error.abs() <= cfg.success_angle)
            & (self.peak_speed >= cfg.success_speed)
        )
        self.kicked |= good
        self._waiting_release |= wrong
        self._apart_steps = torch.where(wrong, 0, self._apart_steps)
        self.steps = torch.where(judged, 0, self.steps)
        self._last_speed = torch.where(live, speed, self._last_speed)
        # 한 step짜리 판정을 적는다. 시간이 흐르지 않은 로봇의 것은 지난 갱신의 값 그대로 둔다.
        self.good = _kept(frozen, self.good, good)
        self.wrong = _kept(frozen, self.wrong, wrong)
        self.succeeded = _kept(frozen, self.succeeded, succeeded)

    def _score(
        self, state: ClearState, scoring: torch.Tensor, frozen: torch.Tensor | None
    ) -> None:
        """B-Human의 킥 점수를 계산한다. 지켜보는 동안이 아니면 0이다.

        방향 점수는 정확하면 1, 크게 틀리면 ``-wrong_way_share``이다. 몸통 높이가 낮으면 1보다
        작아진다. 속도 점수들은 방향 점수에 곱하므로 엉뚱한 쪽으로 세게 차도 이득이 없다.
        시간이 흐르지 않은 로봇(``frozen``)의 점수는 지난 갱신의 값 그대로 둔다.
        """
        cfg = self.cfg
        fade = 1.0 - (self.steps - 1) / 50.0
        direction = 2.0 * (torch.exp(-self.angle_error.square() / cfg.direction_sigma) - 0.5) * fade
        low, high = cfg.base_height
        upright = ((state.base_height - low) / (high - low)).clamp(0.0, 1.0)
        # 이미 빠르게 구르던 공은 방향이 틀려도 로봇 탓이 작다.
        blame = cfg.wrong_way_share * (1.0 - 0.45 * self._speed_before.clamp_max(2.0))
        direction = torch.where(direction < 0.0, direction * blame, direction * upright)
        direction_score = torch.where(scoring, direction, 0.0)

        good_way = direction_score.clamp_min(0.0)
        bad_way = 0.1 * direction_score.clamp_max(0.0) * self.peak_speed
        miss = (cfg.target_speed - self.peak_speed).square() / cfg.speed_sigma
        speed_score = torch.exp(-miss) * good_way + bad_way
        strong_score = self.peak_speed * good_way + bad_way
        self.direction_score = _kept(frozen, self.direction_score, direction_score)
        self.speed_score = _kept(frozen, self.speed_score, speed_score)
        self.strong_score = _kept(frozen, self.strong_score, strong_score)


# --- 막음과 발 앞에 멈춤 ---------------------------------------------------------------------


@dataclass
class SaveJudgeCfg:
    """막음과 발 앞에 멈춤을 판정하는 기준 [제안]. 속도는 m/s, 거리는 m이다."""

    watch_steps: int = 10  # 닿은 뒤 0.2초 동안 골대로 가지 않으면 막은 것이다.
    trap_speed_in: float = 4.0  # [제안] 이보다 빨리 오던 땅볼만 멈춘 것으로 센다.
    trap_speed_out: float = 1.0  # 닿은 뒤 공이 이보다 느려져야 한다.
    trap_steps: int = 15  # 닿은 뒤 0.3초 안에 느려져야 한다.
    trap_distance: float = 0.6  # 느려진 공이 로봇 앞 이 거리 안에 있어야 한다.


@dataclass
class SaveState:
    """한 step의 상태. 모두 로봇마다 값 하나이고, ``ball_b``만 ``(N, 2)``이다.

    부르는 쪽이 지켜야 하는 것은 ``SaveTracker``의 설명에 모아 두었다.
    """

    touched: torch.Tensor  # 로봇이 공에 닿았는가
    # 공이 골문으로 가고 있는가: 공이 가는 길이 골문 안이고, 공이 골라인까지 닿는다.
    # 이 이벤트에서 공이 골문에 들어간 뒤에는 계속 True로 넘겨야 한다. 그러지 않으면 로봇에 맞고
    # 들어간 공이 0.2초 뒤에 "막음"이 된다.
    on_target: torch.Tensor
    ball_speed: torch.Tensor  # 수평 속도(m/s)
    ball_b: torch.Tensor  # (N, 2). 로봇 기준 공의 수평 위치(x 앞, y 왼쪽). 높이는 넣지 않는다.
    ground: torch.Tensor  # 땅볼 슛인가. 이벤트 동안 바뀌지 않는다.


class SaveTracker:
    """오던 공에 닿은 순간부터 지켜보고 "막음"과 "발 앞에 멈춤"을 판정한다.

    이벤트는 ``start``부터 다음 ``start``까지이다. 두 판정 모두 이벤트마다 한 번만, 판정한 step에만
    True가 된다. 시간이 흐르지 않은 갱신(``update``의 ``frozen``)은 step으로 세지 않아서, 그 로봇의
    판정은 그대로 남는다.

    - **막음**(DESIGN.md 8.2절 ``ball_saved``): 골문으로 가던 공이 로봇에 닿고 ``watch_steps``가
      지났을 때 골문으로 가고 있지 않다. "골문으로 가던 공"은 닿은 step이나 그 직전 step에
      ``on_target``이었던 공이다. 지켜보는 동안 또 닿은 것은 새로 세지 않는다.
      ``watch_steps``가 지났을 때도 공이 골문으로 가고 있으면 막지 못한 것이고, 그다음 접촉부터 같은
      방법으로 다시 지켜본다(정강이에 맞고도 골문으로 가던 공을 발로 막은 것도 막음이다). 판정하는
      step에 닿아 있으면 그 step이 다음 지켜보기의 시작이다. 골문으로 가지 않던 공에 닿아 시작한
      지켜보기는 막음 없이 끝나고, 그 이벤트에서는 더 지켜보지 않는다(로봇이 골문 쪽으로 보낸 공을
      다시 막은 것은 막음이 아니다).
    - **발 앞에 멈춤**(``ball_trap``): ``trap_speed_in``보다 빨리 오던 땅볼이 이벤트에서 처음 닿은 뒤
      ``trap_steps`` 안에 ``trap_speed_out``보다 느려져서 로봇 앞 ``trap_distance`` 안에 있다.
      다시 지켜보기 시작해도 이 시간은 처음 닿은 때부터 잰다.

    부르는 쪽이 지켜야 하는 것:

    - ``SaveState.on_target``은 "공이 골문으로 가고 있다"이다. 공이 가는 길이 골문 안이고, 공이
      골라인까지 닿는다는 뜻이다.
    - 이 이벤트에서 공이 골문에 들어간 뒤에는 ``on_target``을 계속 True로 넘긴다. 골라인을 넘은 공은
      더는 "골문으로 가는 공"이 아니므로, 그러지 않으면 로봇에 맞고 들어간 공이 0.2초 뒤에 막음이 된다.
    - ``start``의 ``incoming_speed``는 공을 쏜 속도가 아니라 공이 로봇에 도착할 때의 속도이다.
    - ``SaveState.ball_b``는 ``(N, 2)``이다(로봇 기준 수평 위치).
    - ``SaveState.ground``는 이벤트 동안 바뀌지 않는다.
    """

    def __init__(self, num_envs: int, device: str, cfg: SaveJudgeCfg) -> None:
        """로봇별 상태를 모두 0으로 준비한다."""
        self.cfg = cfg

        def zeros(dtype: torch.dtype = torch.bool) -> torch.Tensor:
            """로봇마다 0(False) 하나를 만든다."""
            return torch.zeros(num_envs, dtype=dtype, device=device)

        self.saved = zeros()
        """이번 step에 "막음"으로 판정했는가."""
        self.trapped = zeros()
        """이번 step에 "발 앞에 멈춤"으로 판정했는가."""
        self.touched_ever = zeros()
        """이번 이벤트에서 로봇이 공에 닿은 적이 있는가."""
        self._steps = zeros(torch.long)  # 이벤트에서 처음 닿은 step이 1이다. 닿기 전에는 0이다.
        self._incoming_speed = zeros(torch.float32)
        self._was_on_target = zeros()  # 지난 step에 공이 골문으로 가고 있었는가
        self._watch = zeros(torch.long)  # 지금 지켜보는 접촉의 step이 1이다. 지켜보지 않으면 0이다.
        self._goal_bound = zeros()  # 지금 지켜보는 접촉이 골문으로 가던 공에 닿은 것인가
        # 이번 이벤트의 막음 판정이 끝났는가(막음을 냈거나, 골문으로 가지 않던 공에 닿았다)
        self._save_done = zeros()
        self._trap_done = zeros()  # 이번 이벤트에서 "발 앞에 멈춤"을 이미 냈는가

    @property
    def watching(self) -> torch.Tensor:
        """막음을 지켜보는 중인가 ``(N,)``. 닿은 step부터 판정하기 직전 step까지 True이다.

        판정한 step에는 False로 돌아간다(그 step에 닿아 있어서 다시 지켜보기 시작한 로봇만 True로
        남는다). ``dt``가 0이어서 멈춰 있는 지켜보기는 True 그대로이고, ``start``가 지운다.
        ``KeeperSignal``은 이 동안 걷어냄, 위협 없음, 빗나감으로 이벤트를 끝내지 않고 막음 판정이 나는
        step까지 기다린다. 먼저 끝내면 판정기가 멈춰서 막음이 나오지 않는다.
        """
        return self._watch > 0

    def start(self, env_ids: torch.Tensor, incoming_speed: torch.Tensor) -> None:
        """새 공을 받은 로봇의 기록을 지운다.

        ``incoming_speed``는 공이 로봇에 도착할 때의 속도(m/s)이다. 공을 쏜 속도가 아니다.
        """
        for value in (
            self.saved, self.trapped, self.touched_ever, self._steps, self._was_on_target,
            self._watch, self._goal_bound, self._save_done, self._trap_done,
        ):  # fmt: skip
            value[env_ids] = 0
        self._incoming_speed[env_ids] = incoming_speed

    def forget_verdicts(self, env_ids: torch.Tensor) -> None:
        """``env_ids``의 한 step짜리 판정(``saved``, ``trapped``)을 지운다. Episode를 reset한 로봇에 부른다.

        닿은 적이 있다는 것과 지켜보던 접촉은 그대로 둔다.
        """
        self.saved[env_ids] = False
        self.trapped[env_ids] = False

    def update(
        self, state: SaveState, dt: torch.Tensor, frozen: torch.Tensor | None = None
    ) -> None:
        """한 step 진행한다. ``dt``가 0인 로봇의 지켜보기는 멈춰 있고, 그 갱신의 판정은 없다.

        ``frozen``은 이번 갱신에서 시간이 흐르지 않은 로봇 ``(N,)``이다(``dt``도 0이어야 한다). 그
        로봇의 ``saved``와 ``trapped``는 지난 갱신의 값 그대로 둔다. 다음 step의 보상이 아직 읽지
        않았을 수 있다. 따로 받는 까닭은 ``ClearTracker.update``에 적었다.
        """
        cfg, live = self.cfg, dt > 0

        # 1. 이벤트에서 처음 닿은 step부터 센다. 발 앞에 멈춤은 이 수로 잰다.
        first = live & state.touched & ~self.touched_ever
        counting = live & (self._steps > 0)
        self._steps = torch.where(counting, self._steps + 1, torch.where(first, 1, self._steps))
        counting = counting | first
        self.touched_ever |= first

        # 2. 막음: 골문으로 가던 공이 닿고 0.2초가 지났을 때 골문으로 가고 있지 않다.
        #    지켜보지 않는 중에 닿으면 그 step부터 지켜본다.
        running = live & (self._watch > 0)
        begins = live & state.touched & (self._watch == 0) & ~self._save_done
        self._watch = torch.where(running, self._watch + 1, torch.where(begins, 1, self._watch))
        # 닿은 것을 아는 step에는 공이 이미 튕겨 나갔을 수 있어, 그 직전 step의 방향도 본다.
        self._goal_bound = torch.where(
            begins, self._was_on_target | state.on_target, self._goal_bound
        )
        judged = (running | begins) & (self._watch == cfg.watch_steps)
        saved = judged & self._goal_bound & ~state.on_target
        # 아직 골문으로 가고 있으면 막지 못한 것이다. 그다음 접촉부터 다시 지켜본다.
        again = judged & self._goal_bound & state.on_target
        self._save_done |= judged & ~again
        # 판정하는 step에 닿아 있으면 그 step이 다음 지켜보기의 첫 step이다. 공이 골문으로 가고
        # 있으므로 ``_goal_bound``는 True 그대로이다. 이 step에 시작한 지켜보기는 잇지 않는다.
        restart = again & running & state.touched
        self._watch = torch.where(judged, restart.long(), self._watch)

        # 3. 발 앞에 멈춤: 빠르게 오던 땅볼이 닿고 0.3초 안에 느려져서 로봇 앞 가까이에 있다.
        fast_ground = (self._incoming_speed > cfg.trap_speed_in) & state.ground
        distance = torch.linalg.vector_norm(state.ball_b, dim=-1)
        in_front = (state.ball_b[:, 0] > 0.0) & (distance < cfg.trap_distance)
        stopped = state.ball_speed < cfg.trap_speed_out
        in_time = counting & (self._steps <= cfg.trap_steps)
        trapped = in_time & fast_ground & stopped & in_front & ~self._trap_done
        self._trap_done |= trapped

        self._was_on_target = torch.where(live, state.on_target, self._was_on_target)
        # 한 step짜리 판정을 적는다. 시간이 흐르지 않은 로봇의 것은 지난 갱신의 값 그대로 둔다.
        self.saved = _kept(frozen, self.saved, saved)
        self.trapped = _kept(frozen, self.trapped, trapped)
