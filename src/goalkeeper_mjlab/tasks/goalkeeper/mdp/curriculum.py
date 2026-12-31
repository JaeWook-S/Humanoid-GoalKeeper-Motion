"""학습이 진행되면서 바뀌는 값: 관절 오차의 크기, 키퍼 episode의 비율, 지형 단계(DESIGN.md 11.1절).

공의 종류(단계)와 속도 상한은 횟수가 아니라 성공률로 올라가므로 ``keeper_levels.py``에 따로 있다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass
class TrainingScheduleCfg:
    """PPO iteration에 따라 바꿀 값의 구간. 출처를 따로 적지 않은 값은 [제안]이다.

    시작 정책(29999)이 걷기를 이미 배웠으므로 방향 전환과 feet_swing 감소는 처음부터 최종값이다.
    처음 500번 동안 관절 오차(토크 손실, 영점 오차, 게인 폭)를 0에서 v3 값까지 올린다. 29999는 이 셋을
    겪은 적이 없다. 처음 1500번은 걷기만 하고(신호는 늘 0), 그 뒤 3000번까지 키퍼 episode를 늘린다.
    구간은 실행할 때 바꿀 수 있다.
    """

    max_turn: float = math.pi  # 걷는 중 목표가 바뀔 때 허용하는 방향 전환
    swing_reduction: float = 1.0
    # 키퍼 episode의 비율을 0에서 최종값까지 올리는 구간(iteration)
    keeper_window: tuple[int, int] = (1500, 3000)
    keeper_share: float = 0.5  # [v3] 키퍼 episode의 최종 비율. 나머지는 끝까지 걷기만 한다.
    # 관절 오차의 배율을 0에서 1까지 올리는 구간(iteration)
    joint_error_window: tuple[int, int] = (0, 500)


class TrainingStage(NamedTuple):
    """현재 iteration에서 쓰는 값."""

    max_turn: float  # 걷는 중 새 목표의 최대 방향 전환(rad)
    swing_reduction: float  # 0이면 feet_swing을 그대로, 1이면 B-Human 식으로 모두 줄인다.
    keeper_share: float  # 새 episode가 키퍼 episode일 확률(전체 로봇 기준)
    # 토크 손실, 관절 영점 오차, 게인 폭에 곱하는 배율. 0이면 오차가 없고 1이면 v3 값이다.
    joint_error_scale: float


def _ramp(iteration: int, window: tuple[int, int]) -> float:
    """``window``의 시작에서 0, 끝에서 1이 되도록 선형으로 오르는 값. 구간 밖에서는 0이나 1에 머문다."""
    start, end = window
    if iteration >= end:  # 시작과 끝이 같은 구간은 그 iteration부터 1이다.
        return 1.0
    return max((iteration - start) / (end - start), 0.0) if iteration > start else 0.0


def training_stage(iteration: int, cfg: TrainingScheduleCfg) -> TrainingStage:
    """PPO iteration에 맞는 값을 계산한다."""
    return TrainingStage(
        max_turn=cfg.max_turn,
        swing_reduction=cfg.swing_reduction,
        keeper_share=_ramp(iteration, cfg.keeper_window) * cfg.keeper_share,
        joint_error_scale=_ramp(iteration, cfg.joint_error_window),
    )


def terrain_levels(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
    """끝까지 안 넘어진 로봇은 더 거친 지형으로, 넘어진 로봇은 덜 거친 지형으로 옮긴다.

    가장 거친 단계를 통과한 로봇은 무작위 단계로 간다(MJLab 방식). 그래야 낮은 단계를 잊지 않는다.
    로그에는 지형 종류별 평균 단계를 남긴다.
    """
    terrain = env.scene.terrain
    survived = env.termination_manager.time_outs[env_ids]
    fell = env.termination_manager.terminated[env_ids]
    if env.common_step_counter == 0:  # 첫 reset은 아직 걸은 결과가 없다.
        survived, fell = torch.zeros_like(survived), torch.zeros_like(fell)
    terrain.update_env_origins(env_ids, survived & ~fell, fell)
    levels = terrain.terrain_levels.float()
    names = terrain.cfg.terrain_generator.sub_terrains
    return {
        name: levels[terrain.terrain_types == index].mean()
        for index, name in enumerate(names)
        if torch.any(terrain.terrain_types == index)
    }
