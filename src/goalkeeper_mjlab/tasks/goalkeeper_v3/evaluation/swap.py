"""시험 ``swap``: 걷는 정책(35100) → 키퍼 → 걷는 정책(docs/PLAN_V3.md 9장, 10장).

| 구간 | 움직이는 정책 | 하는 일 |
|---|---|---|
| 전 2초 | 걷는 정책 | 짝수 번째 로봇은 서 있고, 홀수 번째는 3 m 밖의 목표로 걷는다 |
| 키퍼 중 | 키퍼 | 공이 놓이는 순간 이어받는다. 이벤트가 끝난 step까지 움직인다 |
| 뒤 3초 | 걷는 정책 | 서 있던 로봇은 그 자리에 서고, 걷던 로봇은 새 목표로 걷는다 |

- 섞지 않고 바로 바꾼다. 몸 상태의 10프레임 기록은 끊기지 않는다(10장).
- 키퍼의 마무리 1초(5장 5번)는 기다리지 않는다. 끝나자마자 돌려받는 쪽이 더 어렵다.
- 걷는 로봇이 출발하는 때를 0~0.7초로 흩어서, 걸음의 아무 순간에나 바뀌게 한다.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from .tables import mean, percent
from .trial import WATCH_S, Trial
from .walk_policy import WalkPolicy

BEFORE_S, AFTER_S = 2.0, 3.0  # [제안]
START_SPREAD_S = 0.7  # [제안] 걸음 한 번(1.0~2.0 Hz)과 비슷한 길이
WALK_GOAL_M = 3.0  # [제안] 바꾸는 순간까지 도착하지 않는 거리
# 2장에서 25600을 잰 공: 좌우 0.35 m 안, 2.5~4.5 m/s. 시간은 [제안]이고 1.5 m 밖에서 온다.
SHOT_LATERAL, SHOT_SPEED, SHOT_TIME = 0.35, (2.5, 4.5), (0.6, 1.2)


def swap(trial: Trial, walk_checkpoint: Path) -> dict:
    """세 구간을 차례로 돌리고, 서 있던 로봇과 걷던 로봇으로 나눠 실점과 넘어짐을 센다."""
    walker = WalkPolicy(trial.env, trial.command, walk_checkpoint)
    everyone = torch.ones_like(trial.fallen)
    walks = torch.arange(trial.num_envs, device=trial.device) % 2 == 1

    # 1. 걷는 정책
    start = (trial.uniform(0.0, START_SPREAD_S) / trial.env.step_dt).long()
    first_goal, next_goal = _goal(trial), _goal(trial)
    for step in range(trial.steps(BEFORE_S)):
        walker.set_goal(walks & (start == step), first_goal)
        trial.step(walker.act())
        walker.after_step(everyone)
    before = trial.fallen.clone()
    speed = torch.linalg.vector_norm(trial.command.robot.data.root_link_lin_vel_w[:, :2], dim=-1)

    # 2. 공이 놓이는 순간 키퍼가 이어받고, 로봇마다 이벤트가 끝나면 걷는 정책이 돌려받는다.
    lateral = trial.uniform(-SHOT_LATERAL, SHOT_LATERAL)
    trial.give_shot(lateral, 0.0, trial.uniform(*SHOT_SPEED), trial.uniform(*SHOT_TIME))
    record = trial.new_record()
    record.done |= before
    keeps = ~before
    during, after = torch.zeros_like(before), torch.zeros_like(before)
    after_s = torch.zeros(trial.num_envs, device=trial.device)
    limit, rest = trial.steps(WATCH_S), trial.steps(AFTER_S)
    for step in range(limit + rest):
        trial.step(torch.where(keeps.unsqueeze(-1), trial.act(), walker.act()))
        walker.after_step(~keeps)
        record.update(trial.fell)
        during |= trial.fell & keeps
        after |= trial.fell & ~keeps
        after_s += trial.env.step_dt * ~keeps
        handed = keeps & (record.over | trial.fell | (step + 1 >= limit))
        keeps &= ~handed
        walker.set_goal(handed, next_goal * walks.unsqueeze(-1))
        if (trial.fallen | (after_s >= AFTER_S - 1e-6)).all():
            break

    rows = []
    for name, group in (("서 있음", ~walks), ("걷는 중", walks)):
        played = group & ~before
        rows.append(
            {
                "state": name,
                "balls": int(played.sum()),
                "walk_speed_mps": mean(speed, played),
                "conceded_percent": percent(record.conceded, played),
                "cleared_percent": percent(record.cleared, played),
                "fell_before_percent": percent(before, group),
                "fell_during_percent": percent(during, played),
                "fell_after_percent": percent(after, played & ~during),
            }
        )
    return {"rows": rows}


def _goal(trial: Trial) -> torch.Tensor:
    """아무 방향으로 ``WALK_GOAL_M`` 떨어진 로봇 기준 목표 ``(N, 3)``. 몸의 방향은 그대로이다."""
    bearing = trial.uniform(-math.pi, math.pi)
    x, y = WALK_GOAL_M * bearing.cos(), WALK_GOAL_M * bearing.sin()
    return torch.stack((x, y, torch.zeros_like(x)), dim=-1)
