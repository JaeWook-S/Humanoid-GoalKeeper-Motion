"""학습의 네 단계와, 성공률이 오르면 넓히는 난이도(docs/PLAN_V3.md 8장).

시뮬레이터가 필요 없는 계산이다. 모든 로봇이 같은 단계와 난이도를 쓴다.

| 이름 | 역할 |
|---|---|
| ``BallKind``, ``Aim`` | 공의 종류와 땅볼 슛의 목적 |
| ``STAGES`` | 단계마다 달라지는 값: 공의 비율, 높은 공이 지나는 높이와 좌우 |
| ``StageProgress`` | 끝난 공의 성공률로 난이도를 올리고, 조건이 차면 다음 단계로 간다 |

난이도는 다섯 개이다.

| 난이도 | 뜻 | 세는 공 |
|---|---|---|
| ``lunge`` (G) | 발 뻗기 공이 ``b(T)``를 넘어가는 거리(m) | 바깥쪽 0.10 m 안의 발 뻗기 공 |
| ``arm`` (A) | 중간 공이 ``b(T)``를 넘어가는 거리(m) | 바깥쪽 0.10 m 안의 중간 공 |
| ``caps`` 세 개 | 땅볼, 중간, 높은 공의 속도 상한(m/s) | 상한 근처의 그 종류의 공 |
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import torch


class BallKind(IntEnum):
    """공의 종류."""

    NONE = -1  # 공이 없다.
    GROUND = 0  # 땅볼 슛
    MID = 1  # 중간 공
    HIGH = 2  # 높은 공
    NEAR = 3  # 가까운 공(멈춘 공과 구르는 공)


class Aim(IntEnum):
    """땅볼 슛의 목적(6.2절). 다른 종류의 공은 ``NONE``이다."""

    NONE = -1
    LUNGE = 0  # 발 뻗기
    WALK = 1  # 걸어서 가기
    FRONT = 2  # 정면


@dataclass(frozen=True)
class Stage:
    """한 단계에서 쓰는 값."""

    mix: tuple[float, float, float, float, float]  # 땅볼, 중간, 높은, 멈춘 가까운, 구르는 가까운
    high_height: tuple[float, float]  # 높은 공이 로봇 면을 지나는 높이(m)
    high_lateral: float  # 높은 공이 로봇 중심에서 좌우로 벗어나는 최대 거리(m)


# 8장의 표와 6.4절. 1, 2단계에는 높은 공이 없어서 3단계의 높이와 좌우를 적어 두었다(쓰이지 않는다).
STAGES: tuple[Stage, ...] = (
    Stage(mix=(0.60, 0.15, 0.00, 0.10, 0.15), high_height=(0.90, 1.05), high_lateral=0.15),
    Stage(mix=(0.35, 0.45, 0.00, 0.10, 0.10), high_height=(0.90, 1.05), high_lateral=0.15),
    Stage(mix=(0.25, 0.25, 0.35, 0.05, 0.10), high_height=(0.90, 1.05), high_lateral=0.15),
    Stage(mix=(0.25, 0.20, 0.40, 0.05, 0.10), high_height=(1.05, 1.20), high_lateral=0.25),
)
_ARM_STAGE = 1  # A를 올리기 시작하는 단계의 index(2단계). 1단계의 중간 공으로는 올리지 않는다.
_LAST_STAGE = len(STAGES) - 1

_SHOTS = (BallKind.GROUND, BallKind.MID, BallKind.HIGH)  # 속도 상한이 있는 종류
# 성공률을 적는 묶음과 난이도의 이름. 세는 표의 줄 순서이다.
_RATED = ("ground", "mid", "high", "near", "lunge")
_RAISED = ("lunge", "arm", *_SHOTS)
_SIDES = ("left", "right")


@dataclass
class StageProgressCfg:
    """난이도의 시작, 한 칸, 끝과 올리는 기준(8장)."""

    pass_rate: float = 0.7  # [v1] 전체 성공률
    side_rate: float = 0.6  # [v1] 왼쪽과 오른쪽 각각의 성공률
    batch: int = 2000  # 이만큼 모일 때마다 판단한다.
    lunge: tuple[float, float, float] = (0.05, 0.05, 0.35)  # G의 시작, 한 칸, 끝(m)
    arm: tuple[float, float, float] = (0.0, 0.05, 0.25)  # A의 시작, 한 칸, 끝(m)
    ground_cap: tuple[float, float, float] = (4.5, 0.5, 8.0)  # 땅볼 상한의 시작, 한 칸, 끝(m/s)
    mid_cap: tuple[float, float, float] = (8.0, 0.5, 8.0)  # 중간 공 상한. 처음부터 끝 값이다.
    high_cap: tuple[float, float, float] = (3.5, 0.5, 8.0)  # 높은 공 상한
    next_ground_cap: float = 6.0  # 1 → 2단계: G가 끝이고 땅볼 상한이 이 값 이상(m/s)
    next_high_cap: float = 6.0  # 3 → 4단계: 높은 공의 상한이 이 값 이상(m/s)
    cap_band: float = 1.5  # 상한 근처는 상한보다 이만큼 아래부터이다(m/s).
    outer_band: float = 0.10  # G와 A를 올릴 때 세는, 바깥쪽 끝에서부터의 폭(m)


def _count(groups: torch.Tensor, left: torch.Tensor, success: torch.Tensor) -> torch.Tensor:
    """묶음마다 왼쪽과 오른쪽의 공의 수와 그 가운데 성공한 수를 센다.

    ``groups``는 공이 그 묶음에 드는가 ``(묶음 수, K)``, ``left``와 ``success``는 ``(K,)``이고 모두
    bool이다. CPU의 ``(묶음 수, 2, 2)``를 돌려주며 차례로 [묶음, 전체 / 성공, 왼쪽 / 오른쪽]이다.
    """
    ended = groups.unsqueeze(1) & torch.stack((left, ~left))  # (묶음 수, 2, K)
    return torch.stack((ended.sum(dim=-1), (ended & success).sum(dim=-1)), dim=1).cpu()


class StageProgress:
    """단계, ``lunge``(G, m), ``arm``(A, m), 종류별 속도 상한 ``caps``(m/s)를 들고 있다.

    - **난이도**마다 세는 공(파일 위의 표)이 ``batch``개 모이면 판단한다. 전체 성공률이
      ``pass_rate`` 이상이고 왼쪽과 오른쪽이 각각 ``side_rate`` 이상이면 한 칸 올린다. 통과하든 못
      하든 다시 0개부터 센다. 값은 끝에서 멈추고 내려가지 않는다.
    - **언제 올리는가:** ``A``는 2단계부터 올린다. 땅볼 상한은 1단계를 끝내는 6 m/s를 지나 8 m/s까지
      가야 하므로 2단계 뒤에도 계속 올린다.
    - **다음 단계:** 1단계는 ``G``가 끝이고 땅볼 상한이 6 m/s, 2단계는 ``A``가 끝, 3단계는 높은 공의
      상한이 6 m/s일 때 끝난다. 4단계는 공이 더 높으므로 높은 공의 상한을 처음 값으로 되돌린다.

    값을 밖에서 정할 때는 ``pin``을 쓴다. ``pin``은 ``unpin``할 때까지 값을 붙잡아 둔다.
    """

    def __init__(self, cfg: StageProgressCfg) -> None:
        """1단계와 처음 난이도에서 시작한다."""
        self.cfg = cfg
        self.index = 0
        """지금 단계. 0부터 센다."""
        self.lunge = cfg.lunge[0]
        self.arm = cfg.arm[0]
        self.caps: dict[BallKind, float] = {kind: self._cap_cfg(kind)[0] for kind in _SHOTS}
        self.version = 0
        """단계나 난이도가 바뀔 때마다 1씩 커지는 번호. 공을 뽑을 때 적어 두면, 그 공의 ``outer``와
        ``near_cap``이 지금 난이도로 정한 것인지 끝날 때 알 수 있다."""
        # 세고 있는 공. 모양은 ``_count``와 같다. 앞은 성공률을 적을 때, 뒤는 난이도를 올릴 때 쓴다.
        self._rated = torch.zeros((len(_RATED), 2, 2), dtype=torch.long)
        self._raised = torch.zeros((len(_RAISED), 2, 2), dtype=torch.long)
        self._rates: dict[str, float] = {}
        self._pinned = False

    @property
    def stage(self) -> Stage:
        """지금 단계의 값."""
        return STAGES[self.index]

    def record(
        self,
        kind: torch.Tensor,
        aim: torch.Tensor,
        left: torch.Tensor,
        success: torch.Tensor,
        outer: torch.Tensor,
        near_cap: torch.Tensor,
    ) -> None:
        """끝난 공들을 세고, 충분히 모이면 난이도와 단계를 올린다.

        모두 공마다 하나씩인 ``(K,)``이다. ``kind``와 ``aim``은 ``BallKind``와 ``Aim``의 정수,
        ``left``는 왼쪽으로 온 공인가, ``success``는 성공했는가, ``outer``와 ``near_cap``은 공을
        뽑을 때 정해진 표시(``BallPlan``)이다. 종류가 ``NONE``인 것은 세지 않는다. ``K``가 0이어도
        된다.

        고정한 동안에는 성공률만 새로 적는다.
        """
        lunge = (kind == BallKind.GROUND) & (aim == Aim.LUNGE)
        kinds = [kind == shot for shot in _SHOTS]
        if kind.numel() > 0:
            rated = torch.stack((*kinds, kind == BallKind.NEAR, lunge))
            self._rated += _count(rated, left, success)
            self._note_rates()
        if self._pinned:
            return
        if kind.numel() > 0:
            arm = (kind == BallKind.MID) & (self.index >= _ARM_STAGE)
            raised = torch.stack((lunge & outer, arm & outer, *(one & near_cap for one in kinds)))
            self._raised += _count(raised, left, success)
            self._raise_difficulties()
        # 저장한 값이나 pin으로 넣은 값이 이미 조건에 맞을 수 있어서 공이 없어도 본다.
        while self._stage_done():
            self._enter_next_stage()

    def rates(self) -> dict[str, float]:
        """로그에 남길, 가장 최근 묶음의 성공률. 키는 ``<종류>_<left|right>``이고 잰 것만 있다.

        종류는 ``ground``, ``mid``, ``high``, ``near``와 발 뻗기 공인 ``lunge``이다. 난이도의 끝에
        있는 공만이 아니라 그 종류의 공 전부를 세고, ``batch``개마다 새로 적는다. 아직 모이지
        않은 것은 키가 없다. 0을 넣으면 정말로 0%인 것과 구별되지 않는다.
        """
        return dict(self._rates)

    def state_dict(self) -> dict:
        """checkpoint에 넣을 단계, G, A, 속도 상한. 세고 있던 공과 고정 여부는 넣지 않는다."""
        caps = {kind.name.lower(): cap for kind, cap in self.caps.items()}
        return {"index": self.index, "lunge": self.lunge, "arm": self.arm, "caps": caps}

    def load_state_dict(self, state: dict) -> None:
        """``state_dict``의 값을 되살린다. 공은 처음부터 다시 세고, 고정은 풀린다."""
        caps = {kind: state["caps"][kind.name.lower()] for kind in _SHOTS}
        self.pin(state["index"], lunge=state["lunge"], arm=state["arm"], caps=caps)
        self.unpin()

    def pin(
        self,
        index: int,
        *,
        lunge: float | None = None,
        arm: float | None = None,
        caps: dict[BallKind, float] | None = None,
    ) -> None:
        """단계와 난이도를 정해 넣고 ``unpin``할 때까지 붙잡아 둔다(평가, Play).

        ``index``는 0부터 마지막 단계까지로 자른다. 주지 않은 값과 ``caps``에 없는 종류의 상한은
        지금 값 그대로이다. 세고 있던 공은 버린다.
        """
        self.index = min(max(int(index), 0), _LAST_STAGE)
        self.lunge = self.lunge if lunge is None else float(lunge)
        self.arm = self.arm if arm is None else float(arm)
        self.caps.update({kind: float(cap) for kind, cap in (caps or {}).items()})
        self._rated.zero_()
        self._raised.zero_()
        self._pinned = True
        self.version += 1

    def unpin(self) -> None:
        """고정을 푼다. 다음 ``record``부터 다시 오른다."""
        self._pinned = False

    def _cap_cfg(self, kind: BallKind) -> tuple[float, float, float]:
        """그 종류의 속도 상한의 시작, 한 칸, 끝(m/s)."""
        cfg = self.cfg
        return {
            BallKind.GROUND: cfg.ground_cap, BallKind.MID: cfg.mid_cap, BallKind.HIGH: cfg.high_cap
        }[kind]  # fmt: skip

    def _note_rates(self) -> None:
        """``batch``개가 모인 묶음의 좌우별 성공률을 적고 그 묶음을 비운다.

        한쪽에 온 공이 없으면 그쪽은 지난 값을 그대로 둔다.
        """
        for name, counts in zip(_RATED, self._rated, strict=True):
            totals, wins = counts.tolist()
            if sum(totals) < self.cfg.batch:
                continue
            for side, total, won in zip(_SIDES, totals, wins, strict=True):
                if total > 0:
                    self._rates[f"{name}_{side}"] = won / total
            counts.zero_()

    def _raise_difficulties(self) -> None:
        """``batch``개가 모인 난이도를 판단해 통과하면 한 칸 올리고, 그 난이도의 수를 비운다.

        ``version``은 값이 정말로 바뀌었을 때만 올린다. 이미 끝 값인 난이도(중간 공의 상한)가 통과할
        때마다 올리면, 그때 날아가던 공의 표시가 모두 버려진다.
        """
        before = (self.lunge, self.arm, *self.caps.values())
        for name, counts in zip(_RAISED, self._raised, strict=True):
            totals, wins = counts.tolist()
            if sum(totals) < self.cfg.batch:
                continue
            counts.zero_()
            if not self._passes(totals, wins):
                continue
            if name == "lunge":
                self.lunge = self._one_step(self.lunge, self.cfg.lunge)
            elif name == "arm":
                self.arm = self._one_step(self.arm, self.cfg.arm)
            else:
                self.caps[name] = self._one_step(self.caps[name], self._cap_cfg(name))
        self.version += before != (self.lunge, self.arm, *self.caps.values())

    @staticmethod
    def _one_step(value: float, scale: tuple[float, float, float]) -> float:
        """``value``를 한 칸 올린다. ``scale``은 (시작, 한 칸, 끝)이고 끝을 넘지 않는다.

        0.05를 여러 번 더해도 끝 값과 정확히 같아지도록 소수점 여섯째 자리에서 반올림한다.
        """
        _, step, end = scale
        return max(value, min(round(value + step, 6), end))

    def _passes(self, totals: list[int], wins: list[int]) -> bool:
        """[왼쪽, 오른쪽]의 수와 성공한 수가 기준을 넘는가. 공이 없는 쪽이 있으면 False이다."""
        if min(totals) == 0:
            return False
        sides = all(w / n >= self.cfg.side_rate for w, n in zip(wins, totals, strict=True))
        return sides and sum(wins) / sum(totals) >= self.cfg.pass_rate

    def _stage_done(self) -> bool:
        """지금 단계를 끝내는 조건이 찼는가. 마지막 단계는 끝나지 않는다."""
        cfg = self.cfg
        if self.index == 0:
            return self.lunge >= cfg.lunge[2] and self.caps[BallKind.GROUND] >= cfg.next_ground_cap
        if self.index == 1:
            return self.arm >= cfg.arm[2]
        return self.index < _LAST_STAGE and self.caps[BallKind.HIGH] >= cfg.next_high_cap

    def _enter_next_stage(self) -> None:
        """다음 단계로 간다. 마지막 단계에 들어갈 때 높은 공의 상한을 처음 값으로 되돌린다."""
        self.index += 1
        self.version += 1
        if self.index == _LAST_STAGE:
            self.caps[BallKind.HIGH] = self.cfg.high_cap[0]
