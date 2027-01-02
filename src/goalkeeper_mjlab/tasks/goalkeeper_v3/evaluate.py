"""정책 하나를 정해진 공으로 시험하고 표로 출력한다(docs/PLAN_V3.md 9장).

| ``--test`` | 시험 |
|---|---|
| ``ground`` | 좌우와 시간을 바꾼 땅볼. 두 발 간격, 몸통에서 가장 멀리 간 발도 잰다 |
| ``front`` | 정면 2~7 m/s의 땅볼. 무릎, 몸통 높이, 닿기 전과 뒤의 공 속도, 멈춤, 걷어냄 |
| ``mid``, ``high`` | 높이와 좌우를 바꾼 뜬 공. 처음 닿은 부위, 높은 공은 발이 뜬 높이 |
| ``near`` | 멈춘 공과 구르는 공. 걷어냄, 차는 발, 발의 부위, 방향 오차 |
| ``swap`` | 걷는 정책 → 키퍼 → 걷는 정책. ``--walk-checkpoint``가 있어야 한다 |

``python -m <이 폴더의 패키지>.evaluate --test front``처럼 부른다. 전체 명령은 ``README.md``에 있다.
같은 seed, 로봇 수, 조건이면 정책이 달라도 같은 로봇이 같은 공을 받으므로 표를 바로 견줄 수 있다.

비율은 그 칸의 공 가운데의 비율이다. 공 하나는 길어도 6초 동안 본다. 공의 값은
``evaluation/ball_tests.py``와 ``evaluation/swap.py``의 맨 위에, 무엇을 언제 재는지는
``evaluation/record.py``의 맨 위에 있다.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
import tyro

from .config.k1.start_policy import START_POLICY
from .evaluation import ball_tests
from .evaluation.swap import swap
from .evaluation.tables import table
from .evaluation.trial import Trial


@dataclass
class EvaluateConfig:
    """평가 조건."""

    test: Literal["ground", "front", "mid", "high", "near", "swap"] = "ground"
    checkpoint: Path | None = None
    """시험할 model_*.pt. 주지 않으면 이 폴더의 시작 정책(25600)이다."""
    walk_checkpoint: Path | None = None
    """``swap``에서 앞뒤로 움직일 걷는 정책(입력 516개, model_35100.pt)."""
    condition: Literal["train", "play"] = "train"
    """train은 학습과 같은 랜덤화, 외란, 잡음, 시작 자세이다. play는 아무것도 흔들지 않는다."""
    num_envs: int = 256
    """로봇 수. 로봇마다 공 하나를 받고, 표의 칸에 고르게 나뉜다."""
    seed: int = 1
    device: str = "cpu"


def evaluate(cfg: EvaluateConfig) -> dict:
    """시험 하나를 돌려 조건과 표의 줄들(``rows``)을 돌려준다."""
    if cfg.test == "swap" and cfg.walk_checkpoint is None:
        raise ValueError("swap은 걷는 정책이 있어야 합니다: --walk-checkpoint model_35100.pt")
    trial = Trial(cfg.checkpoint, cfg.condition, cfg.num_envs, cfg.seed, cfg.device)
    try:
        with torch.inference_mode():
            if cfg.test == "swap":
                measured = swap(trial, cfg.walk_checkpoint)
            else:
                measured = getattr(ball_tests, cfg.test)(trial)
    finally:
        trial.close()
    return {
        "test": cfg.test,
        "policy": (cfg.checkpoint or START_POLICY).name,
        "condition": cfg.condition,
        "robots": cfg.num_envs,
        "seed": cfg.seed,
        **measured,
    }


def main() -> None:
    """명령줄에서 시험 하나를 돌리고 표를 출력한다."""
    result = evaluate(tyro.cli(EvaluateConfig, description=__doc__))
    print(
        f"\n{result['test']} | 정책 {result['policy']} | 조건 {result['condition']}"
        f" | 로봇 {result['robots']}대 | seed {result['seed']}\n"
    )
    print(table(result["rows"]))
    if "left_conceded_percent" in result:
        left, right = result["left_conceded_percent"], result["right_conceded_percent"]
        print(f"\n옆으로 온 공의 실점: 왼쪽 {left:.0f}%, 오른쪽 {right:.0f}%")


if __name__ == "__main__":
    main()
