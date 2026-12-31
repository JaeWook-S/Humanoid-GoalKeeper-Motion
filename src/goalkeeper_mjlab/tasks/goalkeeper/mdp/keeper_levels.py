"""골키퍼 난이도 여섯 단계와 슛의 속도 상한. 성공률이 오르면 모든 로봇이 함께 다음으로 간다.

시뮬레이터가 필요 없는 계산이다. 값과 이유는 DESIGN.md 11.4절(공의 종류), 11.5절(공의 속도),
11.6절(다음으로 넘어가는 기준)에 있다.

| 이름 | 역할 |
|---|---|
| ``BallKind`` | 공 상황(이벤트)의 종류 |
| ``KEEPER_LEVELS`` | 단계마다 달라지는 값: 종류의 비율, 가까운 공을 놓는 곳, 슛의 좌우 범위 배율 |
| ``KeeperProgress`` | 끝난 이벤트의 성공률로 단계와 속도 상한을 올리고, 종류와 슛 속도를 뽑는다. |
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import torch


class BallKind(IntEnum):
    """공 상황(이벤트)의 종류(DESIGN.md 7.3절). ``shots.py``가 정수로 다루는 값과 같다."""

    NEAR = 0  # 가까운 공. 걸어가서 걷어낸다.
    FAR = 1  # 먼 공. 나가지 않고 기다린다.
    GROUND = 2  # 땅볼 슛
    MID = 3  # 중간 슛
    HIGH = 4  # 높은 슛
    NONE = 5  # 이벤트가 없다.


# ``KeeperLevel.mix``의 순서. ``BallKind``의 값 0~4와 같다.
_EVENT_KINDS = (BallKind.NEAR, BallKind.FAR, BallKind.GROUND, BallKind.MID, BallKind.HIGH)
# 속도 상한이 있는 종류. ``KeeperProgressCfg``의 ``cap_start``, ``cap_slowest``의 순서이다.
_SHOT_KINDS = (BallKind.GROUND, BallKind.MID, BallKind.HIGH)
_SIDES = ("left", "right")  # 좌우를 세는 순서


@dataclass(frozen=True)
class KeeperLevel:
    """난이도 한 단계에서 쓰는 값."""

    mix: tuple[float, float, float, float, float]  # NEAR, FAR, GROUND, MID, HIGH의 비율
    near_distance: tuple[float, float]  # 가까운 공까지의 거리(m)
    near_bearing: float  # 로봇 정면에서 벗어나는 최대 각도(rad)
    reach_scale: float  # 좌우 범위 배율
    real_match: bool  # 5단계의 실전 상황을 켠다


_AROUND = math.pi
_FRONT = math.radians(30)

# [제안] DESIGN.md 11.4절의 표이다.
# - 3, 4단계의 "1~2단계의 공" 30%와 20%는 2단계의 비율(가까운 공 8 : 먼 공 2)로 나눈 것이다.
# - 5단계의 비율은 DESIGN.md가 "위 전부"라고만 적어, 4단계의 가까운 공과 먼 공의 비율을 유지하고
#   슛을 반반으로 둔 것이다 [제안].
# - 6단계는 높은 슛 60%에 5단계 비율의 40%이다.
# - 좌우 범위 배율은 슛에만 쓴다. 슛이 없는 1, 2단계에서는 쓰이지 않아 3단계의 값을 적어 두었다.
KEEPER_LEVELS: tuple[KeeperLevel, ...] = (
    # 1: 바로 앞에 있는 공을 걷어낸다.
    KeeperLevel(
        mix=(1.0, 0.0, 0.0, 0.0, 0.0), near_distance=(0.4, 0.8), near_bearing=_FRONT,
        reach_scale=0.75, real_match=False,
    ),
    # 2: 1.5 m 안 아무 곳에 있는 공으로 돌아가서 걷어낸다. 먼 공(20%)은 기다린다.
    KeeperLevel(
        mix=(0.8, 0.2, 0.0, 0.0, 0.0), near_distance=(0.4, 1.5), near_bearing=_AROUND,
        reach_scale=0.75, real_match=False,
    ),
    # 3: 땅볼 슛 70%, 1~2단계의 공 30%
    KeeperLevel(
        mix=(0.24, 0.06, 0.7, 0.0, 0.0), near_distance=(0.4, 1.5), near_bearing=_AROUND,
        reach_scale=0.75, real_match=False,
    ),
    # 4: 중간 슛 50%, 땅볼 슛 30%, 1~2단계의 공 20%. 몸통으로 막고 못 닿으면 팔을 쓴다.
    KeeperLevel(
        mix=(0.16, 0.04, 0.3, 0.5, 0.0), near_distance=(0.4, 1.5), near_bearing=_AROUND,
        reach_scale=0.75, real_match=False,
    ),
    # 5: 실전 혼합. 위의 공 전부에 실전 상황(연속 슛, 늦게 켜지는 신호, 공을 잃음 등)을 더한다.
    KeeperLevel(
        mix=(0.16, 0.04, 0.4, 0.4, 0.0), near_distance=(0.4, 1.5), near_bearing=_AROUND,
        reach_scale=1.0, real_match=True,
    ),
    # 6: 점프. 높은 슛 60%, 5단계 혼합 40%
    KeeperLevel(
        mix=(0.064, 0.016, 0.16, 0.16, 0.6), near_distance=(0.4, 1.5), near_bearing=_AROUND,
        reach_scale=1.0, real_match=True,
    ),
)  # fmt: skip

# 단계의 index. 1, 2단계와 5단계는 성공률로, 3, 4단계는 속도 상한으로 다음 단계에 간다(11.6절).
_GROUND_LEVEL = 2  # 3단계: 땅볼 슛이 처음 나온다. 그 앞의 두 단계에는 슛이 없다.
_MID_LEVEL = 3  # 4단계: 중간 슛이 처음 나온다.
_MIX_LEVEL = 4  # 5단계: 실전 혼합


@dataclass
class KeeperProgressCfg:
    """단계와 속도 상한을 올리는 기준.

    출처를 따로 적지 않은 값은 DESIGN.md 11.5, 11.6절의 [제안]이다.
    """

    success_rate: float = 0.7  # [v3 문서 값] 전체 성공률. 서버에서는 0.6으로 낮춰 썼다.
    side_rate: float = 0.6  # [제안] 왼쪽과 오른쪽 각각의 성공률
    window: int = 5000  # [v3] 이만큼 이벤트가 끝날 때마다 단계를 판단한다.
    cap_window: int = 2000  # 상한 근처의 슛이 이만큼 끝날 때마다 그 종류의 상한을 판단한다.
    cap_start: tuple[float, float, float] = (1.5, 3.5, 3.5)  # 처음 상한(m/s). GROUND, MID, HIGH
    cap_slowest: tuple[float, float, float] = (0.5, 3.0, 3.0)  # 가장 느린 슛(m/s). 같은 순서
    cap_step: float = 0.5  # 한 번에 올리는 폭(m/s)
    cap_max: float = 8.0  # [사용자] 상한의 최대(m/s)
    cap_band: float = 1.5  # 상한 근처는 상한보다 이만큼 아래부터 상한까지이다(m/s).
    cap_band_share: float = 0.6  # 상한 근처에서 뽑는 슛의 비율
    to_mid_speed: float = 4.5  # 3 → 4단계: 땅볼 상한이 이 값이 되면 넘어간다(m/s).
    to_mix_speed: float = 6.0  # 4 → 5단계: 땅볼과 중간 슛의 상한이 모두 이 값이 되면 넘어간다.


def _shot_values(values: Sequence[float], kind: torch.Tensor) -> torch.Tensor:
    """슛의 종류별 값 (GROUND, MID, HIGH)을 이벤트마다의 값 ``(K,)``로 편다. 슛이 아니면 0이다."""
    table = torch.zeros(len(BallKind), device=kind.device)
    for shot, value in zip(_SHOT_KINDS, values, strict=True):
        table[shot] = value
    return table[kind]


def _count(
    kind: torch.Tensor, left: torch.Tensor, success: torch.Tensor, use: torch.Tensor
) -> torch.Tensor:
    """``use``인 이벤트를 종류와 좌우로 나눠 센 수와 그 가운데 성공한 수.

    모양은 ``(2, 5, 2)``이고 차례로 [전체 / 성공, 종류, 왼쪽 / 오른쪽]이다. ``success``는 bool이고,
    ``use``에는 종류가 ``NONE``인 이벤트가 없어야 한다.
    """
    cell = (2 * kind + (~left).long())[use]
    cells = 2 * len(_EVENT_KINDS)
    total = torch.bincount(cell, minlength=cells)
    won = torch.bincount(cell[success[use]], minlength=cells)
    return torch.stack((total, won)).view(2, len(_EVENT_KINDS), 2).cpu()


class KeeperProgress:
    """끝난 이벤트의 성공률을 세어 단계와 슛의 속도 상한을 올린다. 둘 다 내려가지 않는다.

    - **단계**(DESIGN.md 11.6절): 1 → 2, 2 → 3단계는 가까운 공과 먼 공 ``window``개, 5 → 6단계는
      종류와 상관없이 ``window``개의 성공률로 넘어간다. 3 → 4단계는 땅볼 상한이 ``to_mid_speed``가
      될 때, 4 → 5단계는 땅볼과 중간 슛의 상한이 모두 ``to_mix_speed``가 될 때 넘어간다.
    - **속도 상한**(11.5절): 슛의 종류마다 하나이다. 상한 근처(상한보다 ``cap_band`` 아래부터
      상한까지)의 슛만 세고, ``cap_window``개가 모일 때마다 판단해 ``cap_step``씩 올린다.
    - **기준**은 둘이 같다: 전체 성공률이 ``success_rate`` 이상이고 왼쪽과 오른쪽이 각각
      ``side_rate`` 이상이다.

    ``level_index``와 ``caps``는 밖에서 직접 바꿔도 된다(테스트). 다만 3, 4단계에서 상한이 이미
    다음 단계의 조건에 맞으면, 다음 ``record``에서 단계가 넘어간다. 평가와 Play처럼 단계와 상한을
    붙잡아 두어야 할 때는 ``pin``을 쓴다.
    """

    def __init__(self, cfg: KeeperProgressCfg) -> None:
        """1단계와 처음 속도 상한에서 시작한다."""
        self.cfg = cfg
        self.level_index = 0
        self.caps: dict[BallKind, float] = dict(zip(_SHOT_KINDS, cfg.cap_start, strict=True))
        """슛의 종류별 속도 상한(m/s)."""
        # 세고 있는 이벤트. 모양은 ``_count``와 같다. 앞은 단계를, 뒤는 속도 상한을 판단할 때 쓴다.
        self._events = torch.zeros(2, len(_EVENT_KINDS), 2, dtype=torch.long)
        self._near_cap = torch.zeros_like(self._events)  # 상한 근처의 슛
        names = [kind.name.lower() for kind in _EVENT_KINDS]
        self._rates = {f"{name}_{side}": 0.0 for name in names for side in _SIDES}
        self._pinned = False  # ``pin``으로 단계와 속도 상한을 붙잡아 두었는가

    @property
    def level(self) -> KeeperLevel:
        """지금 단계의 값."""
        return KEEPER_LEVELS[self.level_index]

    def record(
        self, kind: torch.Tensor, side: torch.Tensor, speed: torch.Tensor, success: torch.Tensor
    ) -> None:
        """끝난 이벤트들을 세고, 충분히 모이면 단계와 속도 상한을 판단한다.

        네 값 모두 이벤트마다 하나씩인 ``(K,)``이다. ``kind``는 ``BallKind`` 정수, ``side``는 왼쪽이
        +1이고 오른쪽이 -1, ``speed``는 슛을 뽑은 속도(m/s. 슛이 아니면 보지 않는다), ``success``는
        성공했는가(bool)이다. 이벤트가 없으면 세는 값과 속도 상한은 바뀌지 않는다.

        성공률로 넘어가는 단계를 먼저 판단하고 속도 상한을 판단한다. 상한으로 넘어가는 단계(3 → 4,
        4 → 5단계)의 조건은 마지막에, 호출할 때마다 본다. 상한이 오른 호출에서만 보면
        ``level_index``와 ``caps``를 직접 넣었거나 되살렸을 때, 조건이 이미 맞는데도 상한이 더
        오르지 않아(예: 이미 ``cap_max``) 단계가 멈춘다.

        ``pin``으로 고정한 동안에는 이벤트를 세어 ``success_rates``의 값만 새로 적는다. 단계와 속도
        상한은 바뀌지 않는다.
        """
        if kind.numel() > 0:
            left = side > 0
            self._record_level(kind, left, success)
            self._record_caps(kind, left, speed, success)
        if not self._pinned:
            self._follow_caps()

    def pin(self, level_index: int, caps: dict[BallKind, float] | None = None) -> None:
        """단계와 속도 상한을 정해 넣고, ``unpin``을 부를 때까지 붙잡아 둔다(평가, Play).

        ``level_index``는 0부터 마지막 단계의 index까지로 자른다. ``caps``를 주면 그 속도
        상한(m/s)도 넣는다. 키는 ``BallKind.GROUND``, ``MID``, ``HIGH``이고, 없는 키의 상한은 지금
        값 그대로이다. 세고 있던 이벤트는 버린다.

        고정한 동안에도 ``record``는 이벤트를 세어 ``success_rates``의 값을 새로 적는다. 단계와 속도
        상한만 바꾸지 않는다.
        """
        self._set_level(level_index)
        for kind in _SHOT_KINDS:
            if caps is not None and kind in caps:
                self.caps[kind] = float(caps[kind])
        self._pinned = True

    def unpin(self) -> None:
        """``pin``의 고정을 푼다. 다음 ``record``부터 단계와 속도 상한이 다시 오른다."""
        self._pinned = False

    def sample_kind(self, count: int, device: str) -> torch.Tensor:
        """지금 단계의 비율(``mix``)로 공의 종류를 뽑는다. ``BallKind`` 정수 ``(count,)``이다."""
        if count == 0:
            return torch.empty(0, dtype=torch.long, device=device)
        # mix의 순서가 BallKind의 값과 같아서, 뽑힌 자리가 곧 종류이다.
        mix = torch.tensor(self.level.mix, device=device)
        return torch.multinomial(mix, count, replacement=True)

    def sample_speed(self, kind: torch.Tensor) -> torch.Tensor:
        """슛마다 도착 속도(m/s)를 뽑는다 ``(K,)``. 슛이 아닌 종류의 값은 0이고 뜻이 없다.

        ``cap_band_share``의 확률로 상한 근처 ``[max(가장 느린 슛, 상한 - cap_band), 상한]``에서,
        나머지는 그보다 느린 ``[가장 느린 슛, max(가장 느린 슛, 상한 - cap_band)]``에서 고르게
        뽑는다. ``상한 - cap_band``가 가장 느린 슛보다 작거나 같으면 느린 구간이 없으므로, 전부
        ``[가장 느린 슛, 상한]``에서 고르게 뽑는다(DESIGN.md 11.5절).
        """
        cfg = self.cfg
        cap = _shot_values(self._cap_values(), kind)
        slowest = _shot_values(cfg.cap_slowest, kind)
        edge = torch.maximum(slowest, cap - cfg.cap_band)  # 두 구간이 만나는 속도
        no_slower = edge <= slowest  # 느린 구간이 없다. 이때 상한 근처는 [가장 느린 슛, 상한]이다.
        near_cap = (torch.rand_like(cap) < cfg.cap_band_share) | no_slower
        low = torch.where(near_cap, edge, slowest)
        high = torch.where(near_cap, cap, edge)
        return low + (high - low) * torch.rand_like(cap)

    def success_rates(self) -> dict[str, float]:
        """로그에 남길, 가장 최근에 계산한 종류별, 좌우별 성공률.

        키는 ``near_left``, ``ground_right`` 같은 ``<종류>_<left|right>``이다. 가까운 공과 먼 공은
        이벤트 ``window``개마다, 슛은 상한 근처의 슛 ``cap_window``개마다 계산한다. 슛의 값은 그
        종류의 상한을 판단한 바로 그 비율이다. 아직 계산한 적이 없는 값은 0이다.
        """
        return dict(self._rates)

    def state_dict(self) -> dict:
        """checkpoint에 넣을 단계와 속도 상한 세 개. 세고 있던 이벤트와 고정 여부는 넣지 않는다."""
        caps = {kind.name.lower(): self.caps[kind] for kind in _SHOT_KINDS}
        return {"level_index": self.level_index, "caps": caps}

    def load_state_dict(self, state: dict) -> None:
        """``state_dict``가 만든 값에서 단계와 속도 상한을 되살린다. 이벤트는 처음부터 다시 센다.

        ``pin``으로 고정해 두었더라도 고정은 풀린다.
        """
        self._set_level(state["level_index"])
        for kind in _SHOT_KINDS:
            self.caps[kind] = float(state["caps"][kind.name.lower()])
        self._pinned = False

    def _set_level(self, level_index: int) -> None:
        """단계를 0부터 마지막 단계의 index까지로 잘라 넣고, 세고 있던 이벤트를 버린다."""
        self.level_index = min(max(int(level_index), 0), len(KEEPER_LEVELS) - 1)
        self._events.zero_()
        self._near_cap.zero_()

    def _cap_values(self) -> tuple[float, ...]:
        """속도 상한을 GROUND, MID, HIGH의 순서로 돌려준다."""
        return tuple(self.caps[kind] for kind in _SHOT_KINDS)

    def _record_level(self, kind: torch.Tensor, left: torch.Tensor, success: torch.Tensor) -> None:
        """이벤트를 세고, ``window``개가 모이면 가까운 공과 먼 공의 성공률을 적고 단계를 판단한다.

        1, 2단계에서는 가까운 공과 먼 공만, 그 뒤에는 모든 종류를 센다. 성공률로 넘어가는
        단계(1, 2, 5단계)가 아니거나 ``pin``으로 고정한 동안에는 성공률만 적는다.
        """
        before_shots = self.level_index < _GROUND_LEVEL
        counted = kind <= BallKind.FAR if before_shots else kind < BallKind.NONE
        self._events += _count(kind, left, success, counted)
        if int(self._events[0].sum()) < self.cfg.window:
            return
        self._note_rates(self._events, (BallKind.NEAR, BallKind.FAR))
        by_rate = before_shots or self.level_index == _MIX_LEVEL
        passed = by_rate and self._passes(*self._events.sum(dim=1).tolist())
        self._events.zero_()
        if passed and not self._pinned:
            self._level_up()

    def _record_caps(
        self, kind: torch.Tensor, left: torch.Tensor, speed: torch.Tensor, success: torch.Tensor
    ) -> None:
        """상한 근처의 슛을 종류마다 세고, ``cap_window``개가 모인 종류의 상한을 판단한다.

        기준을 넘으면 ``cap_step``만큼 올린다. 최대(``cap_max``)에 닿은 상한은 성공률만 적는다.
        ``pin``으로 고정한 동안에도 성공률만 적는다.
        """
        cfg = self.cfg
        cap = _shot_values(self._cap_values(), kind)
        is_shot = (kind >= BallKind.GROUND) & (kind <= BallKind.HIGH)
        near_cap = is_shot & (speed >= cap - cfg.cap_band) & (speed <= cap)
        self._near_cap += _count(kind, left, success, near_cap)
        for shot in _SHOT_KINDS:
            total, won = self._near_cap[:, shot].tolist()
            if sum(total) < cfg.cap_window:
                continue
            self._note_rates(self._near_cap, (shot,))
            self._near_cap[:, shot] = 0
            if self._passes(total, won) and not self._pinned:
                self.caps[shot] = min(self.caps[shot] + cfg.cap_step, cfg.cap_max)

    def _follow_caps(self) -> None:
        """속도 상한으로 넘어가는 단계(3 → 4, 4 → 5단계)의 조건을 보고 단계를 올린다.

        조건이 둘 다 맞으면 3단계에서 5단계까지 한 번에 간다.
        """
        cfg = self.cfg
        ground, mid = self.caps[BallKind.GROUND], self.caps[BallKind.MID]
        if self.level_index == _GROUND_LEVEL and ground >= cfg.to_mid_speed:
            self._level_up()
        if self.level_index == _MID_LEVEL and min(ground, mid) >= cfg.to_mix_speed:
            self._level_up()

    def _level_up(self) -> None:
        """다음 단계로 간다. 단계를 판단하려고 세던 이벤트는 버려, 새 단계의 이벤트만 세게 한다."""
        self.level_index += 1
        self._events.zero_()

    def _passes(self, total: list[int], won: list[int]) -> bool:
        """전체 성공률이 ``success_rate`` 이상이고 왼쪽과 오른쪽이 각각 ``side_rate`` 이상인가.

        ``total``과 ``won``은 [왼쪽, 오른쪽]의 이벤트 수와 그 가운데 성공한 수이다. 이벤트가 없는
        쪽이 있으면 False이다.
        """
        if min(total) == 0:
            return False
        sides = all(w / t >= self.cfg.side_rate for w, t in zip(won, total, strict=True))
        return sides and sum(won) / sum(total) >= self.cfg.success_rate

    def _note_rates(self, counts: torch.Tensor, kinds: tuple[BallKind, ...]) -> None:
        """``counts``에서 ``kinds``의 좌우별 성공률을 계산해 로그 값으로 적는다.

        이벤트가 없는 칸은 지난 값을 그대로 둔다.
        """
        for kind in kinds:
            totals, wins = counts[:, kind].tolist()
            for side, total, won in zip(_SIDES, totals, wins, strict=True):
                if total > 0:
                    self._rates[f"{kind.name.lower()}_{side}"] = won / total
