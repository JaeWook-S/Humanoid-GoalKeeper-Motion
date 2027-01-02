"""학습 중에 tensorboard에 남기는 값(docs/PLAN_V3.md 9장).

``KeeperMetrics``가 로봇마다 더해 두었다가, episode가 끝날 때 명령(``command.py``의 ``reset``)이 평균을
꺼내 로그로 돌려준다. MJLab이 ``Metrics/keeper/<이름>``으로 남긴다. 단계, G, A, 속도 상한, 성공률은
명령이 함께 남긴다.

| 이름 | 뜻 | 평균하는 기준 |
|---|---|---|
| ``lunge_foot_gap_m`` | 발 뻗기 공에 처음 닿은 순간 두 발의 좌우 간격(m) | 처음 닿은 발 뻗기 공 |
| ``front_fast_stopped`` | 정면의 빠른 땅볼을 1 m/s 아래로 멈춘 비율 | 끝난 정면의 빠른 땅볼 |
| ``front_fast_speed_out`` | 정면의 빠른 땅볼의 닿은 뒤 속도(m/s) | 그 속도를 잰 공 |
| ``blocked_then_cleared`` | 막은 공을 걷어낸 비율 | 막음 판정이 난 공 |
| ``kick_toe``, ``kick_inside``, ``kick_outside`` | 걷어낸 부위가 발끝, 안쪽, 바깥쪽인 비율 | 걷어냄 |
| ``settle_fall`` | 마무리에서 넘어진 비율 | 마무리를 마치거나 넘어진 이벤트 |
| ``landing_speed`` | 발이 닿기 직전 step의 하강 속도(m/s) | 착지한 발 |
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import wrap_to_pi

from .stages import Aim
from .state import FeetLanding, feet_contact_mask, yaw_from_quat

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

    from .keeper import Keeper

_NAMES = (
    "lunge_foot_gap_m", "front_fast_stopped", "front_fast_speed_out", "blocked_then_cleared",
    "kick_toe", "kick_inside", "kick_outside", "settle_fall", "landing_speed",
)  # fmt: skip
# 공이 발의 앞에서 몸 안쪽으로 돌아간 각도(rad). 발끝은 ±30도, 안쪽은 30~120도, 바깥쪽은 -30~-120도
_TOE, _SIDE = math.radians(30), math.radians(120)
_FEET_SENSOR, _FEET_FORCE = "feet_ground", 1.0  # 착지 벌점(reward_cfgs.py)과 같은 접촉 기준(N)


class KeeperMetrics:
    """이름마다 로봇별 합과 횟수를 쌓고, episode가 끝난 로봇들의 평균을 낸다."""

    def __init__(self, env: ManagerBasedRlEnv, robot: Entity, keeper: Keeper) -> None:
        """쌓을 칸을 0으로 준비한다."""
        self._env, self._robot, self._keeper = env, robot, keeper
        n, device = env.num_envs, env.device
        self._sums = torch.zeros((n, len(_NAMES)), device=device)
        self._counts = torch.zeros((n, len(_NAMES)), device=device)
        feet = ("left_foot_link", "right_foot_link")
        self._feet = robot.find_bodies(feet, preserve_order=True)[0]
        self._rows = torch.arange(n, device=device)
        self._kick_angle = torch.zeros(n, device=device)  # 지금 지켜보는 접촉에서 공이 닿은 각도
        self._landing = FeetLanding(env)
        # 이번 episode에 땅을 디딘 적이 있는 발. 놓인 뒤 처음 닿는 것은 착지로 세지 않는다 [v1].
        self._has_stepped = torch.zeros((n, 2), dtype=torch.bool, device=device)

    @property
    def foot_gap(self) -> torch.Tensor:
        """지금 두 발의 좌우 간격(m) ``(N,)``. 평가가 읽는다."""
        return self._foot_gap()

    @property
    def kick_part(self) -> torch.Tensor:
        """가장 최근에 지켜본 접촉에서 공이 닿은 부위 ``(N,)``. 평가가 읽는다.

        0은 발끝, 1은 안쪽, 2는 바깥쪽, 3은 그 밖(뒤꿈치)이다. 경계는 학습 기록과 같다.
        """
        angle, size = self._kick_angle, self._kick_angle.abs()
        side = torch.where(angle > 0.0, 1, 2)
        return torch.where(size <= _TOE, 0, torch.where(size <= _SIDE, side, 3))

    def update(self, dt: torch.Tensor) -> None:
        """한 step의 값을 더한다. ``Keeper.update`` 다음에 부른다. ``dt``가 0인 로봇은 재지 않는다."""
        keeper, live = self._keeper, dt > 0
        lunge_touch = keeper.first_touch & (keeper.aim == Aim.LUNGE)
        self._add("lunge_foot_gap_m", self._foot_gap(), lunge_touch)

        ended, fast = keeper.ended, keeper.front_fast
        self._add("front_fast_stopped", keeper.stopped, ended & fast)
        measured = ended & fast & keeper.save.touched_ever & ~keeper.stop.watching
        self._add("front_fast_speed_out", keeper.stop.speed_out, measured)
        self._add("blocked_then_cleared", keeper.cleared, ended & keeper.blocked)
        self._add("settle_fall", torch.zeros_like(dt), keeper.settled)

        angle = self._ball_angle()
        self._kick_angle[:] = torch.where(keeper.clear.steps == 1, angle, self._kick_angle)
        kicked, angle = live & keeper.clear.good, self._kick_angle
        self._add("kick_toe", angle.abs() <= _TOE, kicked)
        self._add("kick_inside", (angle > _TOE) & (angle <= _SIDE), kicked)
        self._add("kick_outside", (angle < -_TOE) & (angle >= -_SIDE), kicked)
        self._add_landings(live)

    def note_falls(self, env_ids: torch.Tensor) -> None:
        """방금 넘어진 로봇 가운데 마무리 중이던 것을 적는다. ``Keeper.reset``보다 먼저 부른다."""
        fell = env_ids[self._keeper.settling[env_ids]]
        column = _NAMES.index("settle_fall")
        self._sums[fell, column] += 1.0
        self._counts[fell, column] += 1.0

    def pop(self, env_ids: torch.Tensor) -> dict[str, float]:
        """``env_ids`` 로봇들의 값을 모두 합쳐 평균을 내고 그 로봇들의 기록을 지운다.

        잰 것이 없는 값은 키를 넣지 않는다. 0을 넣으면 RSL-RL의 logger가 그 0까지 평균한다.
        """
        totals = torch.stack((self._sums[env_ids].sum(0), self._counts[env_ids].sum(0))).tolist()
        self._sums[env_ids] = 0.0
        self._counts[env_ids] = 0.0
        self._landing.reset(env_ids)
        self._has_stepped[env_ids] = False
        rows = zip(_NAMES, *totals, strict=True)
        return {name: total / count for name, total, count in rows if count > 0}

    def _add(self, name: str, value: torch.Tensor, mask: torch.Tensor) -> None:
        """``mask``인 로봇의 ``value``(참/거짓이나 수) ``(N,)``를 더한다."""
        column = _NAMES.index(name)
        self._sums[:, column] += torch.where(mask, value.float(), 0.0)
        self._counts[:, column] += mask

    def _foot_gap(self) -> torch.Tensor:
        """골대 바깥을 보고 잰 두 발의 좌우 간격(m) ``(N,)``. 옆으로 뻗은 정도를 본다."""
        feet = self._robot.data.body_link_pos_w[:, self._feet, :2]
        yaw = self._keeper.goal.outward_yaw
        apart = feet[:, 0] - feet[:, 1]
        return (yaw.cos() * apart[:, 1] - yaw.sin() * apart[:, 0]).abs()

    def _ball_angle(self) -> torch.Tensor:
        """차는 발의 앞쪽에서 잰 공의 방향(rad) ``(N,)``. 몸 안쪽이 +이다."""
        data, foot = self._robot.data, self._keeper.kicking_foot
        body = torch.tensor(self._feet, device=foot.device)[foot]
        to_ball = self._keeper.ball.position - data.body_link_pos_w[self._rows, body]
        yaw = yaw_from_quat(data.body_link_quat_w[self._rows, body])
        angle = wrap_to_pi(torch.atan2(to_ball[:, 1], to_ball[:, 0]) - yaw)
        return torch.where(foot == 0, -angle, angle)  # 왼발의 안쪽은 오른쪽이다.

    def _add_landings(self, live: torch.Tensor) -> None:
        """이번 step에 땅을 디딘 발마다 닿기 직전 step의 하강 속도를 더한다 [v1의 방법]."""
        landed = self._landing.landed(self._env, _FEET_SENSOR, _FEET_FORCE, rows=live)
        landed = landed & self._has_stepped
        speed = self._landing.last_falling_speed  # 이번 step의 속도를 적기 전에 읽는다.
        column = _NAMES.index("landing_speed")
        self._sums[:, column] += torch.where(landed, speed, 0.0).sum(dim=-1)
        self._counts[:, column] += landed.sum(dim=-1)
        velocity = self._robot.data.body_link_lin_vel_w[:, self._feet, 2]
        self._landing.remember(velocity, rows=live)
        touching = feet_contact_mask(self._env, _FEET_SENSOR, _FEET_FORCE)
        self._has_stepped |= touching & live.unsqueeze(-1)
