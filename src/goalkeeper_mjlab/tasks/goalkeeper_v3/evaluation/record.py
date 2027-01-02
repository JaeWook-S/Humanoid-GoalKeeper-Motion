"""로봇마다 공 하나의 결과를 잰다.

판정(실점, 걷어냄, 멈춤)은 학습과 같은 ``Keeper``와 ``judges.py``의 것을 읽고 따로 만들지 않는다. 여기서
더 재는 것은 몸의 자세, 공에 닿은 부위, 공의 속도이다. 재는 구간은 다음과 같다.

| 구간 | 재는 것 |
|---|---|
| 처음 닿은 step | 닿은 부위, 두 발 간격, 무릎, 닿기 전 공 속도 |
| 닿고 0.3초 뒤 | 닿은 뒤 공 속도, 멈춤. 그 전에 멈췄다가 찬 공은 가장 느렸을 때(``StopTracker``) |
| 공이 떠난 때부터 이벤트가 끝난 step까지 | 무릎과 발의 최댓값, 몸통 높이의 최솟값 |
| 마무리 1초가 끝날 때까지 | 넘어짐 |

넘어진 로봇의 공은 그때까지의 결과만 남는다. 넘어진 뒤에 들어간 공은 실점으로 세지 않는다.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from ..mdp.judges import StopState, StopTracker

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

    from ..mdp.keeper import Keeper
    from ..mdp.metrics import KeeperMetrics

BODY_SENSOR = "ball_bodies"  # 몸의 부위마다 공과의 접촉을 재는 센서(``trial.py``)
PARTS = ("발", "다리", "몸통", "팔", "머리")
_PART_WORDS = (("foot",), ("Hip", "Shank", "Ankle"), ("Trunk",), ("Arm", "hand"), ("Head",))


class BallRecord:
    """공 하나가 끝날 때까지 step마다 ``update``를 부르고, 끝난 뒤 로봇별 값을 읽는다.

    bool은 일어났는가이고, 수는 재지 못했으면 nan이다(닿지 않은 공의 무릎 각도 등).
    """

    def __init__(
        self, env: ManagerBasedRlEnv, robot: Entity, keeper: Keeper, measured: KeeperMetrics
    ) -> None:
        """방금 준 공을 잴 준비를 한다."""
        self._env, self._robot, self._keeper, self._measured = env, robot, keeper, measured
        n, device = env.num_envs, env.device
        feet = ("left_foot_link", "right_foot_link")
        self._feet = robot.find_bodies(feet, preserve_order=True)[0]
        knees = ("Left_Knee_Pitch", "Right_Knee_Pitch")
        self._knees = robot.find_joints(knees, preserve_order=True)[0]
        names = [name.rsplit("/", 1)[-1] for name in env.scene.sensors[BODY_SENSOR].primary_names]
        self._parts = torch.tensor([_part_of(name) for name in names], device=device)

        def flags() -> torch.Tensor:
            """False로 채운 로봇별 표시."""
            return torch.zeros(n, dtype=torch.bool, device=device)

        def blank() -> torch.Tensor:
            """아직 재지 못한(nan) 로봇별 값."""
            return torch.full((n,), math.nan, device=device)

        self.conceded, self.cleared, self.stopped, self.fell = (flags() for _ in range(4))
        """실점, 걷어냄으로 끝남(학습과 같은 기준), 닿은 공을 1 m/s 아래로 멈춤, 넘어짐."""
        self.over, self.done = flags(), flags()
        """이벤트가 끝났는가, 마무리까지 마쳤거나 넘어져서 더 잴 것이 없는가."""
        self.first_part = torch.full((n,), -1, device=device)
        """공에 처음 닿은 부위(``PARTS``의 번호). 닿지 않았으면 -1이다."""
        self.foot_gap, self.knee_at_touch = blank(), blank()
        """처음 닿은 순간 두 발의 좌우 간격(m)과 두 무릎 각도의 평균(도, 다 편 것이 0)."""
        self.foot_reach, self.knee_max, self.trunk_min = blank(), blank(), blank()
        """몸통에서 좌우로 가장 멀리 간 발까지의 거리(m), 두 무릎의 평균이 가장 클 때(도),
        가장 낮은 몸통 높이(m)."""
        self.speed_before, self.speed_after = blank(), blank()
        """처음 닿기 직전과, 닿고 0.3초 뒤 공의 수평 속도(m/s)."""
        self.kicked = flags()
        """로봇이 건드린 공이 0.2초 뒤 1 m/s 이상으로 나갔는가. 방향은 보지 않는다. 처음 한 번만 센다."""
        self.kick_foot = torch.full((n,), -1, device=device)
        self.kick_part = torch.full((n,), -1, device=device)
        """그때 찬 발(왼발 0, 오른발 1)과 발의 부위(``KeeperMetrics.kick_part``의 번호)."""
        self.kick_error = blank()
        """그때 공이 나간 방향과 킥 방향의 차이(도, 0~180)."""

        self._speed = torch.zeros(n, device=device)  # 직전 step의 공 속도
        self._clear_steps = torch.zeros(n, dtype=torch.long, device=device)
        self._touch_steps = torch.zeros(n, dtype=torch.long, device=device)
        self._foot_low, self._foot_high = blank(), blank()  # 두 발 가운데 낮은 발의 높이
        # 느린 공과 옆 공에도 같은 기준으로 멈춤을 재려고, 모든 공을 정면의 빠른 공으로 넘기는 판정기
        self._stop = StopTracker(n, device, keeper.cfg.stop)
        self._stop.start(torch.arange(n, device=device))

    @property
    def foot_lift(self) -> torch.Tensor:
        """두 발 가운데 낮은 발이 가장 낮을 때보다 떠오른 높이(m) ``(N,)``. 점프한 높이이다."""
        return self._foot_high - self._foot_low

    def update(self, fell: torch.Tensor) -> None:
        """한 step을 잰다. ``fell``은 이번 step에 넘어진 로봇이다. 환경이 이미 다시 세웠으므로 재지 않는다."""
        keeper = self._keeper
        self.fell |= fell & ~self.done
        self.done |= fell
        live = ~self.done
        speed = torch.linalg.vector_norm(keeper.ball.velocity[:, :2], dim=-1)

        during = live & keeper.launched & ~self.over
        knee = torch.rad2deg(self._robot.data.joint_pos[:, self._knees]).mean(dim=-1)
        self._note_posture(during, knee)
        self._note_touch(live, knee, speed)
        self._note_kick(live, speed)

        self.conceded |= live & keeper.conceded
        self.cleared |= live & keeper.ended & keeper.cleared
        self.over |= live & keeper.ended
        self.done |= live & keeper.settled
        self._speed = speed

    def _note_posture(self, during: torch.Tensor, knee: torch.Tensor) -> None:
        """이벤트 동안 무릎, 몸통, 발의 가장 큰(작은) 값을 적는다."""
        data, yaw = self._robot.data, self._keeper.goal.outward_yaw
        feet = data.body_link_pos_w[:, self._feet]
        away = feet[..., :2] - data.root_link_pos_w[:, None, :2]
        sideways = yaw.cos().unsqueeze(-1) * away[..., 1] - yaw.sin().unsqueeze(-1) * away[..., 0]
        lower = feet[..., 2].amin(dim=-1)
        self.knee_max = _largest(self.knee_max, knee, during)
        self.foot_reach = _largest(self.foot_reach, sideways.abs().amax(dim=-1), during)
        self.trunk_min = _smallest(self.trunk_min, data.root_link_pos_w[:, 2], during)
        self._foot_high = _largest(self._foot_high, lower, during)
        self._foot_low = _smallest(self._foot_low, lower, during)

    def _note_touch(self, live: torch.Tensor, knee: torch.Tensor, speed: torch.Tensor) -> None:
        """처음 닿은 순간의 값과, 0.3초 뒤의 공 속도와 멈춤을 적는다."""
        keeper = self._keeper
        history = self._env.scene.sensors[BODY_SENSOR].data.force_history
        force = torch.linalg.vector_norm(
            history, dim=-1
        )
        first = live & keeper.first_touch
        self.first_part = torch.where(first, self._parts[_first_body(force)], self.first_part)
        self.foot_gap = torch.where(first, self._measured.foot_gap, self.foot_gap)
        self.knee_at_touch = torch.where(first, knee, self.knee_at_touch)
        self.speed_before = torch.where(first, self._speed, self.speed_before)

        state = StopState(
            touched=live & (force > 0.0).flatten(1).any(dim=-1),
            ball_speed=speed,
            ball_b=keeper.ball_b[:, :2],
            front_fast=torch.ones_like(live),
            speed_in=self._speed,
        )
        self._stop.update(state, live * self._env.step_dt)
        self._touch_steps += live & (first | (self._touch_steps > 0))
        judged = live & (self._touch_steps == self._stop.cfg.judge_steps)
        self.speed_after = torch.where(judged, self._stop.speed_out, self.speed_after)
        self.stopped |= judged & self._stop.stopped

    def _note_kick(self, live: torch.Tensor, speed: torch.Tensor) -> None:
        """걷어냄 판정기가 지켜보기를 마친 step에, 공이 1 m/s 이상으로 나가고 있으면 찬 것으로 적는다."""
        clear = self._keeper.clear
        judged = live & (self._clear_steps > 0) & (clear.steps == 0)
        kick = judged & (speed >= clear.cfg.wrong_speed) & ~self.kicked
        self.kicked |= kick
        self.kick_foot = torch.where(kick, self._keeper.kicking_foot, self.kick_foot)
        self.kick_part = torch.where(kick, self._measured.kick_part, self.kick_part)
        error = torch.rad2deg(clear.angle_error.abs())
        self.kick_error = torch.where(kick, error, self.kick_error)
        self._clear_steps = clear.steps.clone()


def _part_of(body: str) -> int:
    """몸의 부위 이름을 ``PARTS``의 번호로 바꾼다."""
    for number, words in enumerate(_PART_WORDS):
        if any(word in body for word in words):
            return number
    raise ValueError(f"어느 부위인지 모르는 이름입니다: {body}")


def _first_body(force: torch.Tensor) -> torch.Tensor:
    """한 step 안에서 공에 가장 먼저 닿은 부위의 번호 ``(N,)``. 함께 닿았으면 더 세게 닿은 쪽이다."""
    age = torch.arange(1, force.shape[-1] + 1, device=force.device)  # 오래된 물리 step일수록 크다.
    oldest = ((force > 0.0) * age).amax(dim=-1)
    strongest = force.amax(dim=-1)
    return (oldest + strongest / (1.0 + strongest)).argmax(dim=-1)


def _largest(kept: torch.Tensor, value: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``rows``인 로봇만 지금까지의 값과 ``value`` 가운데 큰 것으로 바꾼다. nan은 아직 없는 값이다."""
    return torch.where(rows, torch.fmax(kept, value), kept)


def _smallest(kept: torch.Tensor, value: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """``rows``인 로봇만 지금까지의 값과 ``value`` 가운데 작은 것으로 바꾼다."""
    return torch.where(rows, torch.fmin(kept, value), kept)
