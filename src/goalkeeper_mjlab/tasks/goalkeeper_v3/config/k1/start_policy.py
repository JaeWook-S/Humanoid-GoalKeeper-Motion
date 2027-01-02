"""시작 정책의 actor를 읽는다. 입력이 542개인 25600은 530개로 옮긴다(docs/PLAN_V3.md 4장).

25600의 입력에는 이 정책에 없는 두 가지가 있다. 그냥 버리면 출력이 달라지므로(관절 출력 차이 RMS
0.099 rad) 그 몫을 남는 입력으로 옮긴다(0.026 rad) [실측].

- **신호 10프레임**은 공을 막는 동안 늘 1이었다. 가중치의 합을 bias에 더한다.
- **목표 x, y**는 "공 뒤 0.35 m"였다. 가중치를 지금 프레임의 공 x, y로 옮기고, 0.35 m와 정규화의
  평균은 bias에 더한다.
"""

from __future__ import annotations

from pathlib import Path

import torch

from . import policy_contract as io

# 시작 정책을 따로 주지 않을 때 쓰는, 이 task 폴더에 들어 있는 25600
START_POLICY = Path(__file__).resolve().parents[2] / "checkpoints" / "model_25600.pt"

# 25600의 입력 542개의 자리
_OLD_DIM = 542
_GOAL_X, _GOAL_Y, _THETA = 483, 484, 485
_SIGNAL = slice(486, 496)
_KEPT = [*range(_GOAL_X), _THETA, *range(_SIGNAL.stop, _OLD_DIM)]
_GOAL_BEHIND = 0.35  # 목표가 공 뒤로 떨어진 거리(m)
_NORMALIZER_EPS = 1e-2  # RSL-RL의 정규화가 폭에 더하는 값


def load_start_actor(
    path: str | Path, new_state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """checkpoint의 actor를 이 정책의 모양으로 돌려준다. action std도 checkpoint의 값이다.

    입력이 542개면 옮기고, 530개(이 task에서 학습한 정책)면 그대로 쓴다. ``new_state``는 새로 만든
    actor의 ``state_dict``이고 모양을 확인하는 데만 쓴다.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    actor = checkpoint["actor_state_dict"]
    if actor["mlp.0.weight"].shape[1] == _OLD_DIM:
        actor = convert_actor(actor)
    for name, value in new_state.items():
        if actor[name].shape != value.shape:
            raise ValueError(f"{path}: {name}의 크기가 {tuple(actor[name].shape)}입니다.")
    return {name: actor[name] for name in new_state}


def convert_actor(old: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """입력 542개인 actor를 530개로 옮긴다. 첫 층과 정규화만 바뀐다."""
    new = dict(old)
    for name in ("_mean", "_var", "_std"):
        new[f"obs_normalizer.{name}"] = old[f"obs_normalizer.{name}"][:, _KEPT].clone()
    mean, std = old["obs_normalizer._mean"][0], old["obs_normalizer._std"][0] + _NORMALIZER_EPS
    old_weight = old["mlp.0.weight"]
    weight = old_weight[:, _KEPT].clone()
    bias = old["mlp.0.bias"] + old_weight[:, _SIGNAL].sum(dim=1)
    ball_x = io.newest_frame(io.BALL_FRAMES).start
    for axis, (goal, behind) in enumerate(((_GOAL_X, _GOAL_BEHIND), (_GOAL_Y, 0.0))):
        # 목표 = 공 - behind이므로 (목표 - 평균) / 폭 = 공 / 폭 - (평균 + behind) / 폭
        per_metre = old_weight[:, goal] / std[goal]
        weight[:, ball_x + axis] += per_metre
        bias = bias - per_metre * (mean[goal] + behind)
    new["mlp.0.weight"], new["mlp.0.bias"] = weight, bias
    return new
