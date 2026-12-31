"""정책이 보는 공 좌표: 카메라와 BT를 거쳐 늦고, 흔들리고, 가끔 빠지는 검출값.

진짜 공은 보상과 critic이 쓰고, 정책은 ``BallSight``가 만든 값만 본다. 시뮬레이터가 필요 없는
계산이다. 값과 이유는 DESIGN.md 4.1절(입력), 10.1절(잡음), 10.2절(공을 못 보는 경우)에 있다.

한 step의 순서는 다음과 같다.

1. 진짜 위치를 보관하고, 이번 step에 새 검출이 도착했는지 본다.
2. 도착했으면 카메라가 찍은 시각의 진짜 위치에 잡음을 한 번 더해 검출값을 만든다.
3. 놓친 검출은 버린다. 버리면 직전 값을 그대로 들고, 마지막으로 본 뒤 지난 시간만 늘어난다.
4. 들고 있는 값을 기록에 넣는다. 정책 입력(최근 10 step, 옛 시점 5개)은 이 기록에서 뽑는다.

``reset``/``start``에 들어 있지 않은 환경과 ``update``에서 ``live``가 아닌 환경의 상태는 바뀌지
않으므로, 일부 환경만 reset해도 나머지 환경에 영향이 없다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .goal_tracking import limit_distance

# 진짜 위치를 보관하는 step 수. 가장 늦은 검출(지연 100 ms + 주기 67 ms + 흔들림 5 ms = 8.6 step
# 전에 찍은 것)까지 담는다.
TRUE_STEPS = 12


@dataclass
class BallSightCfg:
    """정책이 보는 공 좌표의 주기, 지연, 잡음, 놓침. DESIGN.md 10.1절과 10.2절의 값이다.

    두 절의 값은 [B]라고 적은 것만 빼고 모두 [제안]이고, 10.1절의 값은 실제 값을 재서 바꾼다.
    """

    scale_range: tuple[float, float] = (0.0, 1.5)  # [제안] 이벤트마다 뽑는 잡음 배율. Play는 (0, 0)
    period_s: tuple[float, float] = (0.033, 0.067)  # [제안] episode마다 카메라 주기
    period_jitter_s: float = 0.005  # 검출마다 찍는 시각이 ±5 ms 흔들린다
    # 카메라와 정책 step이 어긋난 정도를 episode마다 뽑는다. False면 step 시각에 맞춘다
    random_phase: bool = True
    delay_s: tuple[float, float] = (0.040, 0.100)  # [제안] episode마다 좌표 지연
    range_std: tuple[float, float] = (0.02, 0.005)  # 거리 방향 σ = a + b * d^2
    cross_std: tuple[float, float] = (0.01, 0.01)  # 좌우, 높이 σ = a + b * d
    range_bias: float = 0.03  # 이벤트 동안 고정, ±3%
    angle_bias: float = math.radians(1.0)  # 좌우와 높이 각각 ±1도
    miss_share: float = 0.05  # 검출 하나를 놓칠 확률
    gap_share: float = 0.15  # 잠깐 놓침이 있는 이벤트의 비율
    gap_s: tuple[float, float] = (0.1, 0.4)  # 잠깐 놓침의 길이(초)
    gap_start_s: tuple[float, float] = (0.0, 2.0)  # [제안] 공을 놓은 뒤 놓침이 시작되는 때
    lost_start_s: tuple[float, float] = (0.0, 2.0)  # [제안] 공을 놓은 뒤 잃기 시작하는 때
    lost_share: float = 0.03  # 완전히 잃는 이벤트의 비율. 5단계부터
    lost_after_s: float = 0.5  # 이만큼 안 보이면 잃은 것이다
    freeze_share: float = 0.2  # [B] 발이 닿는 순간부터 좌표가 멈추는 비율
    outlier_share: float = 0.005  # 튀는 값. 5단계부터
    outlier_size: float = 0.5  # 튀는 값이 수평으로 벗어나는 최대 거리(m)
    distance_limit: float = 6.0  # [제안] 정책 입력의 수평 거리를 자르는 값(m). v3는 3 m였다
    max_age_s: float = 1.0  # [제안] 지난 시간 입력을 자르는 값(초)
    frames: int = 10  # [v3] 최근 값의 개수
    old_steps: tuple[int, ...] = (50, 40, 30, 22, 15)  # [제안] 오래된 것이 앞


class BallSight:
    """배포 코드가 매 step 들고 있는 가장 최근 공 검출값과 그 기록을 흉내 낸다.

    좌표는 모두 로봇 기준 ``[x, y, z]``이다(x 앞, y 왼쪽, z는 바닥에서 공 중심까지). 카메라는
    ``위상 + 번호 x 주기``에 찍고, 찍은 좌표는 지연만큼 뒤에 도착한다. 도착한 검출값은 다음 검출이
    올 때까지 바뀌지 않는다. 놓침과 잃음의 시각은 공을 놓은 뒤 검출이 도착할 때를 기준으로 잰다.
    """

    def __init__(
        self, num_envs: int, device: str, cfg: BallSightCfg, step_dt: float = 0.02
    ) -> None:
        """환경별 상태를 0으로 만들고 카메라 주기와 지연을 한 번 뽑아 둔다."""
        if cfg.delay_s[1] + cfg.period_s[1] + cfg.period_jitter_s > (TRUE_STEPS - 1) * step_dt:
            raise ValueError("지연과 카메라 주기의 합이 보관하는 진짜 위치(TRUE_STEPS)보다 길다.")
        self.cfg, self._step_dt = cfg, step_dt
        length = max(max(cfg.old_steps) + 1, cfg.frames)
        self._old_index = [length - 1 - steps for steps in cfg.old_steps]
        self._everyone = torch.arange(num_envs, device=device)

        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            """0으로 채운 환경별 상태 ``(num_envs, *shape)``."""
            return torch.zeros((num_envs, *shape), dtype=dtype, device=device)

        self.seen = zeros(3)
        """지금 들고 있는 가장 최근 검출값 ``[x, y, z]``(m). 6 m로 자르기 전의 값이다."""
        self._record = zeros(length, 3)  # 매 step의 seen. 맨 뒤가 지금
        self._true = zeros(TRUE_STEPS, 3)  # 매 step의 진짜 위치. 맨 뒤가 지금
        self._unseen = zeros(dtype=torch.long)  # 마지막 검출이 도착한 뒤 지난 step 수

        # 시각 계산은 float64로 한다. float32로는 0.02초 주기에서 검출 번호가 한 칸 밀릴 수 있다.
        self._step = zeros(dtype=torch.long)  # reset 뒤 지난 step 수
        self._period = zeros(dtype=torch.float64)
        self._delay = zeros(dtype=torch.float64)
        self._phase = zeros(dtype=torch.float64)
        self._last = zeros(dtype=torch.long)  # 이미 받은 가장 최근 검출의 번호

        # 이벤트(공 하나)마다 뽑는 값
        self._event_step = zeros(dtype=torch.long)  # start 뒤 지난 step 수
        self._scale = zeros(1)
        self._bias = zeros(3)  # 거리, 좌우, 높이 치우침. 각각 -1~1
        self._gap_from = zeros(dtype=torch.float64)  # 잠깐 놓침 구간(초). 없으면 inf
        self._gap_to = zeros(dtype=torch.float64)
        self._lost_from = zeros(dtype=torch.float64)  # 잃기 시작하는 때(초). 없으면 inf
        self._freezes = zeros(dtype=torch.bool)  # 발이 닿으면 좌표가 멈추는 이벤트인가
        self._frozen = zeros(dtype=torch.bool)  # 발이 닿아서 좌표가 멈췄는가
        self._outliers = zeros(dtype=torch.bool)  # 튀는 값이 나오는 이벤트인가
        self.reset(self._everyone)

    # --- 다른 곳에서 읽는 값 ----------------------------------------------------------------

    @property
    def age(self) -> torch.Tensor:
        """마지막 검출이 도착한 뒤 지난 시간(초) ``(N,)``. ``max_age_s``에서 자른다."""
        return (self._unseen * self._step_dt).clamp_max(self.cfg.max_age_s)

    @property
    def lost(self) -> torch.Tensor:
        """공을 잃었는가 ``(N,)``. 검출 없이 ``lost_after_s``를 넘기면 True이다."""
        return self._unseen * self._step_dt > self.cfg.lost_after_s + 1e-6

    def frames(self) -> torch.Tensor:
        """최근 10 step에 들고 있던 값 ``(N, 30)``. 오래된 것이 앞이고 수평 거리 6 m로 자른다."""
        return self._limited(self._record[:, -self.cfg.frames :])

    def old(self) -> torch.Tensor:
        """``old_steps`` 전에 들고 있던 값 ``(N, 15)``. 오래된 것이 앞이고 같은 방식으로 자른다."""
        return self._limited(self._record[:, self._old_index])

    # --- episode와 이벤트의 시작 ------------------------------------------------------------

    def reset(self, env_ids: torch.Tensor) -> None:
        """새 episode: 카메라 주기, 좌표 지연, 카메라와 정책 step이 어긋난 정도를 다시 뽑는다.

        카메라가 찍는 시각을 재는 시계도 0으로 되돌린다. 공의 기록은 ``start``가 채운다.
        """
        cfg, count = self.cfg, len(env_ids)
        period = self._seconds(count, *cfg.period_s)
        self._period[env_ids] = period
        self._delay[env_ids] = self._seconds(count, *cfg.delay_s)
        self._phase[env_ids] = torch.rand_like(period) * period if cfg.random_phase else 0.0
        self._step[env_ids] = 0
        self._last[env_ids] = self._newest()[env_ids]

    def start(
        self, env_ids: torch.Tensor, position_b: torch.Tensor, *, real_match: bool = False
    ) -> None:
        """새 공을 보기 시작한다. 배율, 치우침, 놓침 계획을 뽑고 기록을 첫 검출값으로 채운다.

        ``position_b``는 ``env_ids``의 진짜 공 위치 ``(len(env_ids), 3)``이다. 완전히 잃음과 튀는
        값은 ``real_match``(5단계부터)일 때만 뽑는다.
        """
        cfg, count = self.cfg, len(env_ids)
        self._scale[env_ids] = self.seen.new_empty(count, 1).uniform_(*cfg.scale_range)
        self._bias[env_ids] = self.seen.new_empty(count, 3).uniform_(-1.0, 1.0)
        self._freezes[env_ids] = self._chance(count, cfg.freeze_share)
        self._frozen[env_ids] = False
        self._outliers[env_ids] = real_match

        has_gap = self._chance(count, cfg.gap_share)
        gap_from = torch.where(has_gap, self._seconds(count, *cfg.gap_start_s), math.inf)
        self._gap_from[env_ids] = gap_from
        self._gap_to[env_ids] = gap_from + self._seconds(count, *cfg.gap_s)
        loses = self._chance(count, cfg.lost_share) & real_match
        self._lost_from[env_ids] = torch.where(
            loses, self._seconds(count, *cfg.lost_start_s), math.inf
        )

        # 이미 도착해 있던 검출 대신 첫 값을 준다. 새 검출은 다음 번호부터 만든다.
        self._event_step[env_ids] = 0
        self._last[env_ids] = self._newest()[env_ids]
        self._true[env_ids] = position_b.unsqueeze(1)
        first = self._with_noise(position_b, self._scale[env_ids], self._bias[env_ids])
        self.seen[env_ids] = first
        self._record[env_ids] = first.unsqueeze(1)
        self._unseen[env_ids] = 0

    # --- 매 step ----------------------------------------------------------------------------

    def update(self, position_b: torch.Tensor, touched: torch.Tensor, live: torch.Tensor) -> None:
        """한 step 지난 공을 본다. ``live``가 아닌 환경은 아무것도 바꾸지 않는다.

        ``position_b``는 진짜 공 위치 ``(N, 3)``, ``touched``는 이번 step에 발이 공에 닿았는가이다.
        """
        self._step += live
        self._event_step += live
        moved = torch.cat((self._true[:, 1:], position_b.unsqueeze(1)), dim=1)
        self._true = torch.where(live[:, None, None], moved, self._true)

        # 검출 번호가 커진 step에만 새 검출이 도착한다.
        newest = self._newest()
        arrived = live & (newest > self._last)
        self._last = torch.where(live, newest, self._last)
        detection = self._detection(newest)

        # 놓친 검출은 버린다. 그러면 seen은 그대로이고 지난 시간만 늘어난다.
        self._frozen |= live & touched & self._freezes
        event_s = self._clock(self._event_step)
        in_gap = (event_s >= self._gap_from) & (event_s < self._gap_to)
        gone = event_s >= self._lost_from
        missed = self._chance(len(live), self.cfg.miss_share)
        taken = arrived & ~(missed | in_gap | gone | self._frozen)

        self.seen = torch.where(taken.unsqueeze(-1), detection, self.seen)
        self._unseen = torch.where(taken, 0, self._unseen + live)
        pushed = torch.cat((self._record[:, 1:], self.seen.unsqueeze(1)), dim=1)
        self._record = torch.where(live[:, None, None], pushed, self._record)

    # --- 내부 계산 --------------------------------------------------------------------------

    def _clock(self, steps: torch.Tensor) -> torch.Tensor:
        """step 수를 시각(초)으로 바꾼다. 시각 계산에 쓰므로 float64이다."""
        return steps.double() * self._step_dt

    def _seconds(self, count: int, low: float, high: float) -> torch.Tensor:
        """``low``~``high``에서 고르게 뽑은 시간(초) ``count``개. 시각 계산에 쓰므로 float64이다."""
        values = torch.empty(count, dtype=torch.float64, device=self.seen.device)
        return values.uniform_(low, high)

    def _chance(self, count: int, share: float) -> torch.Tensor:
        """``share``의 확률로 True인 값 ``count``개."""
        return torch.rand(count, device=self.seen.device) < share

    def _newest(self) -> torch.Tensor:
        """지금 도착해 있는 가장 최근 검출의 번호 ``k = floor((지금 - 지연 - 위상) / 주기)``."""
        waited_s = self._clock(self._step) - self._delay - self._phase
        # 내림할 때 부동소수 오차로 한 칸 밀리지 않게 1e-6을 더한다.
        return torch.floor(waited_s / self._period + 1e-6).long()

    def _detection(self, number: torch.Tensor) -> torch.Tensor:
        """``number``번째 검출값 ``(N, 3)``: 찍은 시각의 진짜 위치에 잡음을 한 번 더한 것이다."""
        cfg = self.cfg
        jitter = self._seconds(len(number), -cfg.period_jitter_s, cfg.period_jitter_s)
        shot_s = self._phase + number * self._period + jitter
        # 찍은 시각이 지금보다 몇 step 전인지 구해, 두 step 사이의 진짜 위치를 선형으로 구한다.
        back = ((self._clock(self._step) - shot_s) / self._step_dt).clamp(0.0, TRUE_STEPS - 1)
        whole = back.floor().long()
        newer = self._true[self._everyone, TRUE_STEPS - 1 - whole]
        older = self._true[self._everyone, (TRUE_STEPS - 2 - whole).clamp_min(0)]
        true_b = torch.lerp(newer, older, (back - whole).float().unsqueeze(-1))
        detection = self._with_noise(true_b, self._scale, self._bias)

        # 튀는 값: 이 검출 하나만 수평으로 최대 outlier_size만큼 엉뚱한 곳에 둔다.
        wild = self._outliers & self._chance(len(number), cfg.outlier_share)
        angle = torch.empty_like(detection[:, 0]).uniform_(-math.pi, math.pi)
        reach = cfg.outlier_size * torch.rand_like(angle) * wild
        jump = reach.unsqueeze(-1) * torch.stack((torch.cos(angle), torch.sin(angle)), dim=-1)
        return detection + torch.cat((jump, torch.zeros_like(jump[:, :1])), dim=-1)

    def _with_noise(
        self, position_b: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor
    ) -> torch.Tensor:
        """진짜 위치에 로봇에서 공을 보는 방향 기준의 잡음과 치우침을 더한다.

        수평 거리 ``d``의 방향(거리 방향), 그에 수직인 좌우 방향, 높이 방향으로 나눈다. 치우침은
        거리에 ``1 + range_bias * u``를 곱하고 좌우와 높이에 ``d * angle_bias * u``를 더한다.
        ``scale``은 이벤트의 잡음 배율 ``(M, 1)``, ``bias``는 이벤트 동안 고정된 ``u``(-1~1)
        ``(M, 3)``이다.
        """
        cfg = self.cfg
        flat = position_b[:, :2]
        distance = torch.linalg.vector_norm(flat, dim=-1, keepdim=True)
        # 공이 로봇과 같은 자리이면 방향이 없으므로 로봇의 앞을 쓴다(NaN을 막는다).
        front = flat.new_tensor((1.0, 0.0)).expand_as(flat)
        toward = torch.where(distance > 1e-6, flat / distance.clamp_min(1e-6), front)
        side = torch.stack((-toward[:, 1], toward[:, 0]), dim=-1)
        range_std = cfg.range_std[0] + cfg.range_std[1] * distance.square()
        cross_std = cfg.cross_std[0] + cfg.cross_std[1] * distance
        random = torch.randn_like(position_b)
        along = distance * cfg.range_bias * bias[:, 0:1] + range_std * random[:, 0:1]
        across = distance * cfg.angle_bias * bias[:, 1:2] + cross_std * random[:, 1:2]
        up = distance * cfg.angle_bias * bias[:, 2:3] + cross_std * random[:, 2:3]
        return position_b + scale * torch.cat((toward * along + side * across, up), dim=-1)

    def _limited(self, values: torch.Tensor) -> torch.Tensor:
        """``(N, 시점, 3)``의 수평 거리를 ``distance_limit`` 이하로 줄여 ``(N, 시점 x 3)``으로 편다.

        방향과 높이는 그대로 둔다.
        """
        limited = limit_distance(values.reshape(-1, 3), self.cfg.distance_limit)
        return limited.reshape(len(values), -1)
