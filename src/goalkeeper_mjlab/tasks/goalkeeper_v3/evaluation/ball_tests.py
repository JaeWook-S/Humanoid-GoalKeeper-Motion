"""키퍼만 움직이는 다섯 시험(docs/PLAN_V3.md 9장). 로봇마다 공을 하나씩 받는다.

| 시험 | 공 |
|---|---|
| ``ground`` | 땅볼. 좌우 0, 0.2, 0.4, 0.6 m x 시간 0.4, 0.6, 0.8, 1.2초 |
| ``front`` | 정면의 땅볼. 2, 3.5, 5, 7 m/s |
| ``mid`` | 중간 공. 높이 0.35, 0.55, 0.75 m x 좌우 0, 0.2, 0.4 m |
| ``high`` | 높은 공. 높이 0.95, 1.05, 1.15 m x 좌우 0, 0.15, 0.25 m |
| ``near`` | 가까운 공. 학습과 같은 분포로 멈춘 공과 구르는 공을 반씩 |

로봇은 번호 순서로 표의 칸에 고르게 나뉘고, 한 칸 안에서는 왼쪽과 오른쪽을 번갈아 받는다. 앞의 넷은
로봇의 정면에서 오고 걷어낼 방향도 로봇의 정면이다.
"""

from __future__ import annotations

import itertools
from dataclasses import replace
from types import SimpleNamespace

import torch

from ..mdp.sampling import place_goal, sample_balls
from ..mdp.stages import StageProgress
from .record import PARTS, BallRecord
from .tables import Row, mean, percent, shares
from .trial import Trial

GROUND_TIMES = (0.4, 0.6, 0.8, 1.2)  # 초. 9장
GROUND_LATERALS = (0.0, 0.2, 0.4, 0.6)  # m. 9장
# [제안] 6.1절의 표를 잰 속도이다. 학습은 1.5 m 밖에서만 쏘므로 0.4초에 오는 공은 더 빠르다(3.7 m/s).
GROUND_SPEED = 3.5
FRONT_SPEEDS = (2.0, 3.5, 5.0, 7.0)  # m/s. 9장
FRONT_TIME = 0.8  # [제안] 초. 네 속도의 거리가 모두 학습 범위(1.5~6 m) 안이다.
MID_HEIGHTS = (0.35, 0.55, 0.75)  # [제안] m. 학습은 0.3~0.9 m
MID_LATERALS = (0.0, 0.2, 0.4)  # [제안] m. 학습의 끝은 0.6초에 0.49 m
HIGH_HEIGHTS = (0.95, 1.05, 1.15)  # [제안] m. 학습은 3단계 0.9~1.05 m, 4단계 1.05~1.2 m
HIGH_LATERALS = (0.0, 0.15, 0.25)  # m. 학습의 끝은 3단계 0.15 m, 4단계 0.25 m(6.4절)
FLYING_SPEED, FLYING_TIME = 5.0, 0.6  # [제안] m/s, 초. 3 m 앞에서 온다.


def ground(trial: Trial) -> dict:
    """땅볼을 시간과 좌우의 칸마다 준다. 발을 얼마나 뻗는지를 함께 본다."""
    (time, lateral), side, cells = _spread(trial, GROUND_TIMES, GROUND_LATERALS)
    nearest = trial.keeper.cfg.sampling.distance[0]
    # ``ground_distance``(v T + 0.15 T^2)가 학습의 가장 가까운 거리 이상이 되는 속도
    speed = ((nearest - 0.15 * time.square()) / time).clamp_min(GROUND_SPEED)
    trial.give_shot(lateral * side, 0.0, speed, time)
    record = trial.watch()
    rows = [
        {
            "time_s": at,
            "lateral_m": off,
            **_outcome(record, cell),
            "foot_gap_m": mean(record.foot_gap, cell),
            "foot_reach_m": mean(record.foot_reach, cell),
        }
        for (at, off), cell in cells
    ]
    return {"rows": rows, **_sides(record, lateral * side)}


def front(trial: Trial) -> dict:
    """정면의 땅볼을 네 속도로 준다. 무릎을 굽혀 멈추는지, 그냥 튕기는지를 본다."""
    (speed,), _, cells = _spread(trial, FRONT_SPEEDS)
    trial.give_shot(0.0, 0.0, speed, FRONT_TIME)
    record = trial.watch()
    rows = [
        {
            "speed_mps": v,
            **_outcome(record, cell),
            "stopped_percent": percent(record.stopped, cell),
            "knee_touch_deg": mean(record.knee_at_touch, cell),
            "knee_max_deg": mean(record.knee_max, cell),
            "trunk_min_m": mean(record.trunk_min, cell),
            "speed_before_mps": mean(record.speed_before, cell),
            "speed_after_mps": mean(record.speed_after, cell),
        }
        for (v,), cell in cells
    ]
    return {"rows": rows}


def mid(trial: Trial) -> dict:
    """중간 공을 높이와 좌우의 칸마다 준다. 몸통과 팔 가운데 무엇으로 막는지를 본다."""
    return _flying(trial, MID_HEIGHTS, MID_LATERALS)


def high(trial: Trial) -> dict:
    """높은 공을 높이와 좌우의 칸마다 준다. 점프한 높이를 함께 본다."""
    return _flying(trial, HIGH_HEIGHTS, HIGH_LATERALS, lift=True)


def near(trial: Trial) -> dict:
    """가까운 공을 학습과 같은 함수로 뽑아 준다. 걷어낼 방향은 골대 바깥 정면에서 ±45도 안이다.

    걷어냄은 1 m/s, 60도 기준이다. 발과 부위, 방향 오차는 걷어냄과 상관없이 처음으로 1 m/s 이상으로
    찬 공에서 잰다. 그래서 엉뚱한 쪽으로 찬 것도 오차에 들어간다.
    """
    keeper, pose = trial.keeper, trial.command.robot_pose()
    first = StageProgress(keeper.cfg.progress)
    # ``sample_balls``가 읽는 단계의 값. 비율만 멈춘 공과 구르는 공이 반씩이 되게 바꾼다.
    only_near = SimpleNamespace(
        stage=replace(first.stage, mix=(0.0, 0.0, 0.0, 0.5, 0.5)),
        cfg=first.cfg, caps=first.caps, lunge=first.lunge, arm=first.arm,
    )  # fmt: skip
    # ``give``가 골문을 다시 놓으므로, 같은 난수로 먼저 놓아 본 골문에 맞춰 공을 뽑는다.
    trial.seed_ball()
    goal, _ = place_goal(pose, keeper.cfg.sampling)
    standing = torch.zeros_like(trial.fallen)
    plan = sample_balls(pose, goal, only_near, keeper.ball.radius, standing, keeper.cfg.sampling)
    trial.seed_ball()
    keeper.give(pose, plan)
    trial.look_again()
    record = trial.watch()

    rolling, left = plan.speed > 0.0, plan.side > 0.0
    rows = []
    for name, cell in (
        ("멈춤, 왼쪽", ~rolling & left),
        ("멈춤, 오른쪽", ~rolling & ~left),
        ("구름, 왼쪽", rolling & left),
        ("구름, 오른쪽", rolling & ~left),
    ):
        kicked = cell & record.kicked
        rows.append(
            {
                "ball": name,
                **_outcome(record, cell),
                "left_foot_percent": percent(record.kick_foot == 0, kicked),
                "right_foot_percent": percent(record.kick_foot == 1, kicked),
                **{
                    f"{key}_percent": percent(record.kick_part == number, kicked)
                    for number, key in enumerate(("toe", "inside", "outside"))
                },
                "kick_error_deg": mean(record.kick_error, kicked),
            }
        )
    return {"rows": rows}


# --- 함께 쓰는 것 ---------------------------------------------------------------------------


def _flying(
    trial: Trial, heights: tuple[float, ...], laterals: tuple[float, ...], *, lift: bool = False
) -> dict:
    """뜬 공을 높이와 좌우의 칸마다 준다."""
    (height, lateral), side, cells = _spread(trial, heights, laterals)
    trial.give_shot(lateral * side, height, FLYING_SPEED, FLYING_TIME)
    record = trial.watch()
    rows = []
    for (up, off), cell in cells:
        row: Row = {
            "height_m": up,
            "lateral_m": off,
            **_outcome(record, cell),
            "first_part": shares(record.first_part, PARTS, cell),
        }
        if lift:
            row["foot_lift_cm"] = 100.0 * mean(record.foot_lift, cell)
        rows.append(row)
    return {"rows": rows, **_sides(record, lateral * side)}


def _spread(
    trial: Trial, *axes: tuple[float, ...]
) -> tuple[list[torch.Tensor], torch.Tensor, list[tuple[tuple[float, ...], torch.Tensor]]]:
    """로봇을 ``axes``의 모든 조합(칸)에 번호 순서로 나눈다.

    로봇마다의 축별 값 ``(N,)``들, 공이 오는 쪽(왼쪽 +1, 오른쪽 -1) ``(N,)``, 칸마다의 (값들, 그
    칸의 로봇)을 돌려준다.
    """
    combinations = list(itertools.product(*axes))
    robot = torch.arange(trial.num_envs, device=trial.device)
    number = robot % len(combinations)
    values = torch.tensor(combinations, device=trial.device)[number].unbind(-1)
    side = 1.0 - 2.0 * ((robot // len(combinations)) % 2)
    return list(values), side, [(c, number == i) for i, c in enumerate(combinations)]


def _outcome(record: BallRecord, cell: torch.Tensor) -> Row:
    """모든 시험의 표에 들어가는 공의 수와 결과."""
    return {
        "balls": int(cell.sum()),
        "conceded_percent": percent(record.conceded, cell),
        "cleared_percent": percent(record.cleared, cell),
        "fell_percent": percent(record.fell, cell),
    }


def _sides(record: BallRecord, lateral: torch.Tensor) -> Row:
    """왼쪽으로 온 공과 오른쪽으로 온 공의 실점 비율. 정면의 공은 빼고 센다."""
    return {
        "left_conceded_percent": percent(record.conceded, lateral > 0.0),
        "right_conceded_percent": percent(record.conceded, lateral < 0.0),
    }
