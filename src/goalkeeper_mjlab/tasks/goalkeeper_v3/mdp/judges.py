"""골키퍼의 판정: 걷어냄, 막음, 빠른 땅볼을 멈춤, 끝난 이벤트의 성공.

시뮬레이터가 필요 없는 계산만 모았다. 닿기 전에는 걷어낸 것과 잘못 건드린 것을 나눌 수 없으므로,
로봇이 공에 닿은 뒤 공이 움직인 결과로 나눈다. 값과 이유는 docs/PLAN_V3.md 7.1절과 8장에 있다.

| 이름 | 역할 |
|---|---|
| ``ClearTracker`` | 닿은 뒤 0.2초 동안 공이 나간 결과로 걷어냄과 잘못 건드림을 나누고 점수를 매긴다. |
| ``SaveTracker`` | 골문으로 가던 공에 닿은 뒤 0.2초의 결과로 막음을 판정한다. |
| ``StopTracker`` | 정면의 빠른 땅볼을 닿고 0.3초 뒤에 얼마나 느리게 만들었는지 점수를 매긴다. |
| ``judge_success`` | 끝난 이벤트를 성공률에 넣을지와 성공인지를 정한다. |

한 step에 부르는 순서는 ``StopTracker`` → ``ClearTracker``이다. ``ClearState.allowed``가 이번 step의
``StopTracker.slowed``를 쓰기 때문이다(``allowed = ~front_fast | slowed``). ``SaveTracker``는 언제
불러도 된다.

세 판정기의 판정과 점수는 한 step짜리이다. 판정이 난 갱신에만 값이 있고, 다음 step의 보상이 읽은 뒤
그다음 갱신에서 없어진다. 시간이 흐르지 않은 갱신(다른 로봇만 reset하는 갱신)은 그 사이에 끼어드는
것이어서, ``update``에 ``frozen``으로 알려 주면 그 로봇의 판정과 점수를 지우지 않고 그대로 둔다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .stages import BallKind


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """각도를 ``[-pi, pi)`` 범위로 바꾼다."""
    return (angle + torch.pi) % (2.0 * torch.pi) - torch.pi


def _kept(frozen: torch.Tensor | None, old: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """이번 갱신의 판정이나 점수 ``new``를 돌려준다. ``frozen``인 로봇의 것은 지난 값 ``old`` 그대로이다.

    ``frozen``은 이번 갱신에서 시간이 흐르지 않은 로봇 ``(N,)``이다. 없으면 모두 ``new``이다.
    """
    return new if frozen is None else torch.where(frozen, old, new)


def _struck(
    touched: torch.Tensor, speed: torch.Tensor, before: torch.Tensor, kick_speed: float
) -> torch.Tensor:
    """발 앞에 멈춰 있던 공을 로봇이 찬 step인가: 닿은 step에 공이 빨라져서 ``kick_speed`` 이상이 됐다.

    멈춘 공이 발에 닿은 채로 있거나 살짝 밀리는 것은 찬 것이 아니다. ``before``는 직전 step의 속도이다.
    """
    return touched & (speed >= kick_speed) & (speed > before)


# --- 걷어냄과 잘못 건드림 --------------------------------------------------------------------


@dataclass
class ClearJudgeCfg:
    """걷어내기를 판정하는 기준. 각도는 rad, 속도는 m/s이다."""

    window_steps: int = 10  # [v1] 닿은 뒤 0.2초 동안 공이 나가는 것을 본다.
    target_speed: float = 5.0  # [v1] 걷어낸 직후의 공 속도
    # [v1] 이보다 느리면 멈춘 공이다. 멈춘 공에 닿으면 항상 로봇이 한 일이다.
    still_speed: float = 0.1
    # [v1] 구르는 공은 발이 공 쪽으로 이만큼 움직였을 때만 로봇이 한 일이다.
    closing_speed: float = 0.1
    # 이 각도 안으로 이 속도 이상이면 걷어낸 것이다. 각도는 [제안], 속도는 [v1]
    wrong_angle: float = math.radians(60)
    wrong_speed: float = 1.0
    # 성공: 걷어냈고 이 기준까지 통과함. 각도는 [제안], 속도는 [v1]
    success_angle: float = math.radians(60)
    success_speed: float = 2.0
    release_steps: int = 5  # [v1] 이만큼 떨어져 있어야 다음 접촉을 새로 센다.
    # [제안] 몸통 높이(m). 앞의 값에서 0점, 뒤의 값부터 전부이다. 발을 뻗으면 몸통이 약 0.4 m까지 내려간다.
    base_height: tuple[float, float] = (0.33, 0.38)
    # [제안] 방향 점수는 (zero_angle - |오차|) / angle_range를 -1~1로 자른 값이다.
    zero_angle: float = math.radians(75)
    angle_range: float = math.radians(45)
    wrong_way_share: float = 0.1  # [v1] 방향이 틀렸을 때 음수 점수에 곱하는 값
    speed_sigma: float = 1.0  # [v1] 공 속도 오차(m/s)의 제곱을 나누는 값
    slow_ball_speed: float = 0.5  # [v1] 이보다 느린 공을 건드리고 못 걷어냈을 때만 wrong이다.


@dataclass
class ClearState:
    """한 step의 상태. 모두 로봇마다 값 하나이고, ``ball_velocity``만 world ``[vx, vy]``이다."""

    signal: torch.Tensor  # 새 접촉을 셀 것인가. 이벤트가 진행 중이면 True이다.
    # 걷어낸 것으로 셀 수 있는 공인가. 정면의 빠른 땅볼은 닿은 뒤 느려진 적이 있어야 True이다
    # (``~front_fast | StopTracker.slowed``). 나머지 공은 늘 True이다.
    allowed: torch.Tensor
    touched: torch.Tensor  # 로봇이 공에 닿았는가
    closing_speed: torch.Tensor  # 공에 가까운 발이 공 쪽으로 움직이는 속도
    ball_velocity: torch.Tensor
    direction: torch.Tensor  # 걷어낼 방향 θ(world)
    base_height: torch.Tensor  # 발밑 땅에서 잰 몸통 높이


class ClearTracker:
    """로봇이 공에 닿은 순간부터 0.2초 동안 공을 지켜보고, 걷어냈는지 판정해 점수를 매긴다.

    오는 공을 막은 것은 걷어내지 못해도 잘못 건드린 것으로 세지 않는다.

    **정면의 빠른 땅볼**(``ClearState.allowed``가 False로 시작하는 공)은 느려진 적이 있어야 그 뒤의
    걷어내기를 센다(7.1절). 그래서 그 공을 막은 접촉과 그 뒤의 킥을 나눈다.

    1. ``allowed``가 False인 동안에도 지켜보기는 똑같이 하지만, 점수는 0이고 걷어냄 판정이 없다.
    2. ``allowed``가 True가 되면 막은 접촉의 지켜보기를 판정 없이 끝낸다. 막으면서 튕겨 나간 속도는
       걷어낸 것이 아니고, 곧이어 찬 킥은 처음부터 0.2초를 다 지켜봐야 점수를 다 받는다.
    3. 멈춘 공은 발에 닿은 채로 있기 쉽다. 그런 접촉으로 지켜보기 시작하면 킥이 그 중간에 들어가
       점수가 깎이고, 늦게 차면 잘못 건드린 것이 된다. 그래서 공이 발에서 ``release_steps`` 동안
       떨어지기 전까지는, 공이 빨라져 ``wrong_speed`` 이상이 된 접촉(찬 것)부터 지켜본다.
    4. 한 번 떨어졌거나 찬 뒤에는 다른 느린 공과 똑같이 센다.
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
        # 아직 셀 수 없는 공(정면의 빠른 땅볼)을 막았고, 그 접촉이 끝나지 않았는가
        self._blocked = zeros(torch.bool)

    def start(self, env_ids: torch.Tensor, ball_speed: torch.Tensor) -> None:
        """새 공을 받은 로봇의 기록을 지운다. ``ball_speed``는 그 공의 지금 속도(m/s)이다."""
        for value in (
            self.steps, self.kicked, self.good, self.wrong, self.succeeded,
            self.direction_score, self.speed_score, self.strong_score, self.peak_speed,
            self.angle_error, self._waiting_release, self._apart_steps, self._blocked,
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
        이벤트가 진행 중이 아닌 로봇에도 ``dt`` 0을 넘기고, 그 로봇의 판정은 시간이 흐르면 없어져야
        한다.
        """
        cfg, live = self.cfg, dt > 0
        speed = torch.linalg.vector_norm(state.ball_velocity, dim=-1)

        # 1. 잘못 건드린 뒤에는 공에서 떨어져야 다음 접촉을 센다.
        self._apart_steps = torch.where(
            live, torch.where(state.touched, 0, self._apart_steps + 1), self._apart_steps
        )
        apart = self._apart_steps >= cfg.release_steps
        self._waiting_release &= ~apart

        # 2. 빠르게 온 정면의 땅볼을 막은 접촉. 공이 느려지면 그 지켜보기를 판정 없이 끝내고, 공이 발에서
        #    떨어지거나 로봇이 찰 때까지의 접촉은 세지 않는다.
        self._blocked |= live & state.touched & ~state.allowed
        settling = live & self._blocked & state.allowed
        self.steps = torch.where(settling, 0, self.steps)
        self._blocked &= ~(settling & apart)
        struck = _struck(state.touched, speed, self._last_speed, cfg.wrong_speed)
        resting = self._blocked & state.allowed & ~struck

        # 3. 로봇이 한 일인 접촉이면 지켜보기 시작한다.
        waiting = live & state.signal & (self.steps == 0) & ~self.kicked
        own_touch = (self._last_speed < cfg.still_speed) | (state.closing_speed > cfg.closing_speed)
        begins = waiting & state.touched & own_touch & ~self._waiting_release & ~resting
        self._blocked &= ~(begins & state.allowed)
        self._speed_before = torch.where(begins, self._last_speed, self._speed_before)
        watching = live & (self.steps > 0)
        self.steps = torch.where(watching, self.steps + 1, torch.where(begins, 1, self.steps))
        watching = watching | begins

        # 4. 공이 나간 속도와 방향을 기록한다. 오는 공은 걷어낼 방향(wrong_angle 안)으로 가는 동안의
        #    속도만 나간 속도이다. 닿은 step에는 아직 골대 쪽으로 오던 속도여서, 그대로 적으면 빠른
        #    공을 멈추기만 해도 세게 걷어낸 것이 된다.
        angle = torch.atan2(state.ball_velocity[:, 1], state.ball_velocity[:, 0])
        error = _wrap_to_pi(angle - state.direction)
        incoming = self._speed_before >= cfg.slow_ball_speed
        sent = torch.where(incoming & (error.abs() > cfg.wrong_angle), 0.0, speed)
        self.peak_speed = torch.where(
            begins, sent, torch.where(watching, sent.maximum(self.peak_speed), self.peak_speed)
        )
        self.angle_error = torch.where(watching, error, self.angle_error)
        self._score(state, watching & state.allowed & (speed > 0.05), frozen)

        # 5. 0.2초가 지나면 결과로 판정한다.
        judged = watching & (self.steps >= cfg.window_steps)
        good = (
            judged
            & state.allowed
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

    def _score(self, state: ClearState, scoring: torch.Tensor, frozen: torch.Tensor | None) -> None:
        """걷어낸 공의 점수를 계산한다. ``scoring``이 아니면 0이다.

        방향 점수는 30도 안이면 1, 75도에서 0이고 그보다 틀리면 음수이다(7.1절의 표). 음수에는
        ``wrong_way_share``를 곱한다. 닿은 뒤 시간이 지날수록 조금씩 작아지고(``fade``), 몸통 높이가
        낮으면 작아진다. 속도 점수들은 방향 점수에 곱하므로 엉뚱한 쪽으로 세게 차도 이득이 없다.
        시간이 흐르지 않은 로봇(``frozen``)의 점수는 지난 갱신의 값 그대로 둔다.
        """
        cfg = self.cfg
        fade = 1.0 - (self.steps - 1) / 50.0
        direction = (cfg.zero_angle - self.angle_error.abs()) / cfg.angle_range
        direction = direction.clamp(-1.0, 1.0) * fade
        low, high = cfg.base_height
        upright = ((state.base_height - low) / (high - low)).clamp(0.0, 1.0)
        # 이미 빠르게 구르던 공은 방향이 틀려도 로봇 탓이 작다.
        blame = cfg.wrong_way_share * (1.0 - 0.45 * self._speed_before.clamp_max(2.0))
        direction = torch.where(direction < 0.0, direction * blame, direction * upright)
        # 걷어낸 것이 될 만큼(1 m/s) 나가야 좋은 점수를 준다. 그러지 않으면 살살 여러 번 건드리는 것이
        # 세게 한 번 차는 것보다 점수가 높다(8초 동안 58점 대 7점). 나쁜 점수는 그대로 준다.
        direction = torch.where(self.peak_speed < cfg.wrong_speed, direction.clamp_max(0.0), direction)
        direction_score = torch.where(scoring, direction, 0.0)

        good_way = direction_score.clamp_min(0.0)
        bad_way = 0.1 * direction_score.clamp_max(0.0) * self.peak_speed
        miss = (cfg.target_speed - self.peak_speed).square() / cfg.speed_sigma
        speed_score = torch.exp(-miss) * good_way + bad_way
        strong_score = self.peak_speed * good_way + bad_way
        self.direction_score = _kept(frozen, self.direction_score, direction_score)
        self.speed_score = _kept(frozen, self.speed_score, speed_score)
        self.strong_score = _kept(frozen, self.strong_score, strong_score)


# --- 막음 -----------------------------------------------------------------------------------


@dataclass
class SaveJudgeCfg:
    """막음을 판정하는 기준."""

    watch_steps: int = 10  # [v1] 닿은 뒤 0.2초가 지났을 때 골대로 가지 않으면 막은 것이다.


@dataclass
class SaveState:
    """한 step의 상태. 모두 로봇마다 값 하나이다."""

    touched: torch.Tensor  # 로봇이 공에 닿았는가
    # 공이 골문으로 가고 있는가: 공이 가는 길이 골문 안이고, 공이 골라인까지 닿는다.
    # 이 이벤트에서 공이 골문에 들어간 뒤에는 계속 True로 넘겨야 한다. 골라인을 넘은 공은 더는
    # "골문으로 가는 공"이 아니어서, 그러지 않으면 로봇에 맞고 들어간 공이 0.2초 뒤에 막음이 된다.
    on_target: torch.Tensor


class SaveTracker:
    """골문으로 가던 공에 닿은 순간부터 지켜보고 막음을 판정한다. 규칙은 v1과 같다.

    이벤트는 ``start``부터 다음 ``start``까지이다. 막음은 이벤트마다 한 번만, 판정한 step에만 True가
    된다.

    - 막음은 골문으로 가던 공이 로봇에 닿고 ``watch_steps``가 지났을 때 골문으로 가고 있지 않은
      것이다. "골문으로 가던 공"은 닿은 step이나 그 직전 step에 ``on_target``이었던 공이다. 지켜보는
      동안 또 닿은 것은 새로 세지 않는다.
    - ``watch_steps``가 지났을 때도 공이 골문으로 가고 있으면 막지 못한 것이고, 그다음 접촉부터 같은
      방법으로 다시 지켜본다(정강이에 맞고도 골문으로 가던 공을 발로 막은 것도 막음이다). 판정하는
      step에 닿아 있으면 그 step이 다음 지켜보기의 시작이다.
    - 골문으로 가지 않던 공에 닿아 시작한 지켜보기는 막음 없이 끝나고, 그 이벤트에서는 더 지켜보지
      않는다. 로봇이 골문 쪽으로 보낸 공을 다시 막은 것은 막음이 아니다.
    """

    def __init__(self, num_envs: int, device: str, cfg: SaveJudgeCfg) -> None:
        """로봇별 상태를 모두 0으로 준비한다."""
        self.cfg = cfg

        def zeros(dtype: torch.dtype = torch.bool) -> torch.Tensor:
            """로봇마다 0(False) 하나를 만든다."""
            return torch.zeros(num_envs, dtype=dtype, device=device)

        self.saved = zeros()
        """이번 step에 막음으로 판정했는가."""
        self.touched_ever = zeros()
        """이번 이벤트에서 로봇이 공에 닿은 적이 있는가."""
        self._was_on_target = zeros()  # 지난 step에 공이 골문으로 가고 있었는가
        self._watch = zeros(torch.long)  # 지금 지켜보는 접촉의 step이 1이다. 지켜보지 않으면 0이다.
        self._goal_bound = zeros()  # 지금 지켜보는 접촉이 골문으로 가던 공에 닿은 것인가
        # 이번 이벤트의 판정이 끝났는가(막음을 냈거나, 골문으로 가지 않던 공에 닿았다)
        self._done = zeros()

    @property
    def watching(self) -> torch.Tensor:
        """막음을 지켜보는 중인가 ``(N,)``. 닿은 step부터 판정하기 직전 step까지 True이다.

        판정한 step에는 False로 돌아간다(그 step에 닿아 있어서 다시 지켜보기 시작한 로봇만 True로
        남는다). 이 동안 걷어냄이나 안전으로 이벤트를 끝내면 판정기가 멈춰서 막음이 나오지 않으므로,
        부르는 쪽은 판정이 나는 step까지 기다려야 한다.
        """
        return self._watch > 0

    def start(self, env_ids: torch.Tensor) -> None:
        """새 공을 받은 로봇의 기록을 지운다."""
        for value in (
            self.saved, self.touched_ever, self._was_on_target,
            self._watch, self._goal_bound, self._done,
        ):  # fmt: skip
            value[env_ids] = 0

    def forget_verdicts(self, env_ids: torch.Tensor) -> None:
        """``env_ids``의 한 step짜리 판정(``saved``)을 지운다. Episode를 reset한 로봇에 부른다.

        닿은 적이 있다는 것과 지켜보던 접촉은 그대로 둔다.
        """
        self.saved[env_ids] = False

    def update(
        self, state: SaveState, dt: torch.Tensor, frozen: torch.Tensor | None = None
    ) -> None:
        """한 step 진행한다. ``dt``가 0인 로봇의 지켜보기는 멈춰 있고, 그 갱신의 판정은 없다.

        ``frozen``은 이번 갱신에서 시간이 흐르지 않은 로봇 ``(N,)``이다(``dt``도 0이어야 한다). 그
        로봇의 ``saved``는 지난 갱신의 값 그대로 둔다. 까닭은 ``ClearTracker.update``에 적었다.
        """
        live = dt > 0
        self.touched_ever |= live & state.touched

        # 1. 지켜보지 않는 중에 닿으면 그 step부터 지켜본다. 닿은 것을 아는 step에는 공이 이미 튕겨
        #    나갔을 수 있어, 그 직전 step의 방향도 본다.
        running = live & (self._watch > 0)
        begins = live & state.touched & (self._watch == 0) & ~self._done
        self._watch = torch.where(running, self._watch + 1, torch.where(begins, 1, self._watch))
        self._goal_bound = torch.where(
            begins, self._was_on_target | state.on_target, self._goal_bound
        )

        # 2. 0.2초가 지났을 때 골문으로 가고 있지 않으면 막은 것이다. 아직 가고 있으면 막지 못한
        #    것이고, 그다음 접촉부터 다시 지켜본다.
        judged = (running | begins) & (self._watch == self.cfg.watch_steps)
        saved = judged & self._goal_bound & ~state.on_target
        again = judged & self._goal_bound & state.on_target
        self._done |= judged & ~again
        # 판정하는 step에 닿아 있으면 그 step이 다음 지켜보기의 첫 step이다. 공이 골문으로 가고
        # 있으므로 ``_goal_bound``는 True 그대로이다. 이 step에 시작한 지켜보기는 잇지 않는다.
        restart = again & running & state.touched
        self._watch = torch.where(judged, restart.long(), self._watch)

        self._was_on_target = torch.where(live, state.on_target, self._was_on_target)
        self.saved = _kept(frozen, self.saved, saved)


# --- 정면의 빠른 땅볼을 멈춤 ----------------------------------------------------------------


@dataclass
class StopJudgeCfg:
    """정면의 빠른 땅볼을 느리게 만든 것을 재는 기준(7.1절). 속도는 m/s, 거리는 m이다."""

    judge_steps: int = 15  # [제안] 닿고 0.3초 뒤에 잰다. 닿은 step이 1이다.
    distance: float = 0.6  # [제안] 그때 공이 로봇 앞 이 거리 안에 있어야 한다.
    rebound_share: float = 0.48  # [실측] 가만히 선 다리에 맞고 튕긴 속도의 비율. 여기서 0점이다.
    slow_speed: float = 1.5  # [제안] 이보다 느려진 적이 있어야 그 뒤의 걷어내기를 센다.
    stopped_speed: float = 1.0  # [v1] 기록에서 이보다 느려진 공을 멈춘 것으로 센다.
    kick_speed: float = 1.0  # [v1] 멈춘 공이 닿아서 이 속도 이상으로 빨라지면 다시 찬 것이다.


@dataclass
class StopState:
    """한 step의 상태. 모두 로봇마다 값 하나이고, ``ball_b``만 ``(N, 2)``이다."""

    touched: torch.Tensor  # 로봇이 공에 닿았는가
    ball_speed: torch.Tensor  # 수평 속도(m/s)
    ball_b: torch.Tensor  # (N, 2). 로봇 기준 공의 수평 위치(x 앞, y 왼쪽). 높이는 넣지 않는다.
    front_fast: torch.Tensor  # 정면의 빠른 땅볼인가. 이벤트 동안 바뀌지 않는다.
    speed_in: torch.Tensor  # 직전 step의 공 속도(m/s). 처음 닿은 step의 값만 쓴다.


class StopTracker:
    """정면의 빠른 땅볼을 처음 닿고 0.3초 뒤에 얼마나 느리게 만들었는지 점수를 매긴다(7.1절).

    점수는 ``clip(1 - v_out / (rebound_share x v_in), 0, 1)``이고 이벤트마다 한 번이다. ``v_in``은 처음
    닿기 직전 step의 공 속도이다. ``v_out``과 공의 자리(로봇 앞 ``distance`` 안)는 다음과 같이 잰다.

    - 보통은 처음 닿고 0.3초가 된 step의 값이다.
    - **멈춘 공을 로봇이 0.3초가 되기 전에 다시 찼으면**, 닿은 뒤 가장 느렸던 step의 값이다. 그러지
      않으면 멈추자마자 걷어낸 공은 이미 빠르고 멀리 있어서, 가장 잘한 동작이 멈춤 점수를 잃는다.
      다시 찬 것은 공이 ``slow_speed``보다 느려진 적이 있고, 그 뒤 로봇이 닿은 step에 공이 빨라져서
      ``kick_speed`` 이상이 된 것이다. 저절로 흘러 나간 공은 다시 찬 것이 아니어서 0.3초 뒤에 잰다.

    처음 닿은 step의 속도는 느려진 것으로도, 가장 느린 값으로도 세지 않는다. 튕겨 나가는 공은 방향이
    바뀌는 순간 속도가 0을 지난다. 접촉은 약 24 ms이고 공은 닿은 뒤 4~20 ms에 1.5 m/s보다 느려서
    [실측: 공과 막대만 둔 계산], 한 번에 튕겨 낸 공의 10~50%는 닿은 step(20 ms 간격)에 그 순간이 찍힌다.
    정말로 멈춘 공은 다음 step에도 느리다.
    """

    def __init__(self, num_envs: int, device: str, cfg: StopJudgeCfg) -> None:
        """로봇별 상태를 모두 0으로 준비한다."""
        self.cfg = cfg

        def zeros(dtype: torch.dtype = torch.float32) -> torch.Tensor:
            """로봇마다 0(False) 하나를 만든다."""
            return torch.zeros(num_envs, dtype=dtype, device=device)

        self.score = zeros()
        """이번 step의 멈춤 점수(0~1). 판정한 step이 아니면 0이다. 보상에서 가중치 5를 곱한다."""
        self.stopped = zeros(torch.bool)
        """이번 step에 점수를 줬고 ``v_out``이 ``stopped_speed``보다 느린가. 기록에 쓴다."""
        self.slowed = zeros(torch.bool)
        """처음 닿은 뒤 공이 ``slow_speed``보다 느려진 적이 있는가. 다음 공까지 남는다."""
        self.speed_out = zeros()
        """판정한 ``v_out``(m/s). 판정하기 전에는 0이고, 다음 공까지 남는다."""
        self._steps = zeros(torch.long)  # 처음 닿은 step이 1이다. 닿기 전에는 0이다.
        self._front_fast = zeros(torch.bool)
        self._speed_in, self._last_speed = zeros(), zeros()
        self._lowest = zeros()  # 처음 닿은 다음 step부터 가장 느렸던 속도
        self._lowest_near = zeros(torch.bool)  # 그때 공이 로봇 앞 가까이에 있었는가
        self._kicked_again = zeros(torch.bool)  # 멈춘 공을 다시 찼는가

    @property
    def watching(self) -> torch.Tensor:
        """정면의 빠른 땅볼에 닿아서 멈춤 점수를 기다리는 중인가 ``(N,)``. 판정한 step에는 False이다.

        이 동안 걷어냄으로 이벤트를 끝내면 점수가 나오지 않으므로, 부르는 쪽은 판정이 나는 step까지
        기다려야 한다(``SaveTracker.watching``과 같다).
        """
        return self._front_fast & (self._steps > 0) & (self._steps < self.cfg.judge_steps)

    def start(self, env_ids: torch.Tensor) -> None:
        """새 공을 받은 로봇의 기록을 지운다."""
        for value in (
            self.score, self.stopped, self.slowed, self.speed_out, self._steps, self._front_fast,
            self._speed_in, self._last_speed, self._lowest_near, self._kicked_again,
        ):  # fmt: skip
            value[env_ids] = 0
        self._lowest[env_ids] = math.inf

    def forget_verdicts(self, env_ids: torch.Tensor) -> None:
        """``env_ids``의 한 step짜리 값(``score``, ``stopped``)을 지운다. Episode를 reset한 로봇에 부른다."""
        self.score[env_ids] = 0.0
        self.stopped[env_ids] = False

    def update(
        self, state: StopState, dt: torch.Tensor, frozen: torch.Tensor | None = None
    ) -> None:
        """한 step 진행한다. ``dt``가 0인 로봇의 상태는 멈춰 있고, 그 갱신의 점수는 없다.

        ``frozen``은 이번 갱신에서 시간이 흐르지 않은 로봇 ``(N,)``이다(``dt``도 0이어야 한다). 그
        로봇의 ``score``와 ``stopped``는 지난 갱신의 값 그대로 둔다. 까닭은 ``ClearTracker.update``에
        적었다. ``ClearTracker.update``보다 먼저 불러야 한다.
        """
        cfg, live, speed = self.cfg, dt > 0, state.ball_speed
        in_front = (state.ball_b[:, 0] > 0.0) & (
            torch.linalg.vector_norm(state.ball_b, dim=-1) < cfg.distance
        )

        # 1. 처음 닿은 step부터 센다. after는 그 step을 뺀 나머지이다.
        after = live & (self._steps > 0)
        first = live & state.touched & (self._steps == 0)
        self._steps = torch.where(first, 1, self._steps + after)
        self._speed_in = torch.where(first, state.speed_in, self._speed_in)
        self._front_fast = torch.where(first, state.front_fast, self._front_fast)

        # 2. 가장 느렸던 순간, 다시 찼는가, 느려진 적이 있는가. 다시 찬 것은 앞 step까지 느려진 적이
        #    있는 공만 본다.
        lower = after & (speed < self._lowest)
        self._lowest = torch.where(lower, speed, self._lowest)
        self._lowest_near = torch.where(lower, in_front, self._lowest_near)
        struck = _struck(state.touched, speed, self._last_speed, cfg.kick_speed)
        self._kicked_again |= after & self.slowed & struck
        self.slowed |= after & (speed < cfg.slow_speed)

        # 3. 0.3초가 된 step에 한 번 판정한다.
        judged = after & (self._steps == cfg.judge_steps)
        speed_out = torch.where(self._kicked_again, self._lowest, speed)
        near = torch.where(self._kicked_again, self._lowest_near, in_front)
        rebound = (cfg.rebound_share * self._speed_in).clamp_min(1e-6)
        score = (1.0 - speed_out / rebound).clamp(0.0, 1.0)
        score = torch.where(judged & self._front_fast & near, score, 0.0)
        self.speed_out = torch.where(judged, speed_out, self.speed_out)
        self._last_speed = torch.where(live, speed, self._last_speed)
        self.score = _kept(frozen, self.score, score)
        stopped = (score > 0.0) & (speed_out < cfg.stopped_speed)
        self.stopped = _kept(frozen, self.stopped, stopped)


# --- 끝난 이벤트의 성공 ---------------------------------------------------------------------


def judge_success(
    kind: torch.Tensor,
    *,
    cleared: torch.Tensor,
    cleared_well: torch.Tensor,
    safe: torch.Tensor,
    timed_out: torch.Tensor,
    conceded: torch.Tensor,
    fell: torch.Tensor,
    reached: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """끝난 이벤트마다 (성공률에 넣는가, 성공인가)를 돌려준다(8장의 "성공"). 모두 ``(N,)``이다.

    ``kind``는 ``BallKind`` 정수이고 나머지는 bool이다. 마무리까지 넘어지지 않아야 성공이므로,
    마무리 1초가 끝났거나 로봇이 넘어졌을 때 부른다.

    - ``cleared``: 걷어냄으로 끝났다(1 m/s, 60도). ``cleared_well``: 그 걷어냄이 2 m/s, 60도 기준까지
      통과했다(``ClearTracker.succeeded``가 난 적이 있다).
    - ``safe``: 안전으로 끝났다. ``timed_out``: 8초가 지나서 끝났다.
    - ``conceded``: 이 이벤트에서 실점했다. ``fell``: 이벤트나 마무리에서 넘어졌다.
    - ``reached``: 이 이벤트에서 공이 로봇에서 0.8 m 안에 있던 적이 있다. 가까운 공에만 쓴다.

    실점했거나 넘어졌으면 실패이고, 그 밖에는 끝난 방법과 종류로 정한다.

    | 끝난 방법 | 땅볼, 중간 공 | 높은 공 | 가까운 공 |
    |---|---|---|---|
    | 걷어냄 | 성공 | 성공 | 2 m/s 기준을 통과하면 성공 |
    | 안전 | 성공 | 성공 | 실패. 0.8 m 안에 온 적이 없으면 세지 않음 |
    | 8초 초과 | 실패 | 성공 | 실패 |

    가까운 공 가운데 0.8 m 안에 들어오지 않는 공은 따라가지 않는 것이 맞으므로(6.3절) 걷어내지 않은 것을
    실패로 세지 않는다. 위의 어느 것도 아닌 끝(episode의 시간이 다 됨, 공이 치워짐)과 공이 없는 로봇도
    세지 않는다.
    """
    near, high = kind == BallKind.NEAR, kind == BallKind.HIGH
    left_alone = near & safe & ~cleared & ~reached
    counted = conceded | fell | cleared | timed_out | (safe & ~left_alone)
    counted = counted & (kind != BallKind.NONE)
    held = torch.where(near, cleared & cleared_well, high | cleared | safe)
    return counted, counted & held & ~conceded & ~fell
