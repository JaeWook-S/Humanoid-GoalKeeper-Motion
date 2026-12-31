"""position_walk의 29999 정책을 goalkeeper의 actor로 바꾼다(DESIGN.md 14.1절).

입력과 출력의 개수가 달라서 가중치를 그대로 넣을 수 없다. 바꾼 직후에는 29999와 똑같이 움직이도록
아래처럼 옮긴다.

| 29999 (입력 75개, 출력 20개) | goalkeeper (입력 542개, 출력 21개) |
|---|---|
| 길잡이 속도 3개(항상 0) | 없앤다. 가중치가 만들던 일정한 값은 첫 층의 bias에 더한다. |
| 현재 값 72개 | 같은 값의 새 자리로 옮긴다. history가 있는 항목은 지금 프레임 자리이다. |
| 없음 | 지난 9프레임, 신호 10개, 공 46개의 가중치는 0으로 시작한다. |
| 관절 출력 20개 | 그대로 |
| 없음 | 박자 출력은 0(= 1.5 Hz)으로 시작한다. |
"""

from __future__ import annotations

from pathlib import Path

import torch

from goalkeeper_mjlab import GOALKEEPER_MJLAB_SRC_PATH

from . import policy_contract as io

# 시작 정책을 따로 주지 않을 때 쓰는, 패키지에 들어 있는 29999
START_POLICY = GOALKEEPER_MJLAB_SRC_PATH / "tasks" / "goalkeeper" / "checkpoints" / "model_29999.pt"
POSITION_WALK_OBS_DIM = 75
_GUIDE = slice(0, 3)  # 29999에서 항상 0인 길잡이 속도
_NORMALIZER_EPS = 1e-2  # RSL-RL EmpiricalNormalization의 (x - 평균) / (폭 + eps)


def _old_to_new_channels() -> torch.Tensor:
    """29999의 입력 3~74번이 새 입력에서 몇 번인지 순서대로 돌려준다."""
    blocks = (
        io.GAIT_FREQUENCY,
        io.GAIT_PHASE,
        io.newest_frame(io.PROJECTED_GRAVITY),
        io.newest_frame(io.BASE_ANG_VEL),
        io.newest_frame(io.JOINT_POS),
        io.JOINT_VEL,
        io.newest_frame(io.LAST_ACTION),
        io.GOAL_ERROR,
    )
    return torch.cat([torch.arange(block.start, block.stop) for block in blocks])


def _read_actor_state(path: Path) -> dict[str, torch.Tensor]:
    """RSL-RL 학습 checkpoint(model_*.pt)에서 actor 가중치와 normalizer를 읽는다."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if "actor_state_dict" not in checkpoint:
        raise ValueError(f"{path}에 actor_state_dict가 없습니다. 지원하지 않는 checkpoint입니다.")
    return dict(checkpoint["actor_state_dict"])


def _copy_to_past_frames(values: torch.Tensor) -> None:
    """지금 프레임의 정규화 값을 지난 9프레임에도 복사한다. 같은 센서이므로 분포도 같다.

    신호 블록은 지금 프레임이 평균 0, 폭 1이어서 복사해도 그대로이다.
    """
    for block in io.HISTORY_BLOCKS:
        values[:, block] = values[:, io.newest_frame(block)].repeat(1, io.HISTORY_LENGTH)


def load_start_actor(path: str | Path, current: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """``path``의 position_walk 정책을 새 actor의 ``state_dict``로 바꾼다.

    ``current``는 새로 만든 actor의 ``state_dict``이며 크기 확인과, 파일에 없는 탐색 크기(std)의
    초기값으로 쓴다. 쓸 수 없는 파일이면 이유를 담은 오류를 낸다.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"시작 정책을 찾을 수 없습니다: {path}")
    old = _read_actor_state(path)
    inputs = old["obs_normalizer._mean"].shape[1]
    if inputs != POSITION_WALK_OBS_DIM:
        raise ValueError(
            f"{path}: 입력이 {inputs}차원입니다. position_walk 정책({POSITION_WALK_OBS_DIM}차원)만 "
            "시작 정책으로 쓸 수 있습니다. goalkeeper checkpoint는 --agent.resume으로 이어갑니다."
        )
    channels = _old_to_new_channels()
    new = {key: value.clone() for key, value in old.items()}

    # 정규화: 새로 생긴 입력은 평균 0, 폭 1로 시작한다(신호와 공은 끝까지 그대로 쓴다).
    for name, initial in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
        key = f"obs_normalizer.{name}"
        values = old[key].new_full((1, io.POLICY_OBS_DIM), initial)
        values[:, channels] = old[key][:, _GUIDE.stop :]
        _copy_to_past_frames(values)
        new[key] = values

    # 첫 층: 길잡이 입력이 0일 때 만들던 값을 bias에 더하고, 나머지 열을 새 자리로 옮긴다.
    weight = old["mlp.0.weight"]
    mean, std = old["obs_normalizer._mean"][0, _GUIDE], old["obs_normalizer._std"][0, _GUIDE]
    new["mlp.0.bias"] = old["mlp.0.bias"] + weight[:, _GUIDE] @ (-mean / (std + _NORMALIZER_EPS))
    new["mlp.0.weight"] = weight.new_zeros((len(weight), io.POLICY_OBS_DIM))
    new["mlp.0.weight"][:, channels] = weight[:, _GUIDE.stop :]

    # 마지막 층: 박자 출력 한 줄을 0으로 더한다.
    last = max(int(key.split(".")[1]) for key in old if key.startswith("mlp."))
    for part in ("weight", "bias"):
        key = f"mlp.{last}.{part}"
        new[key] = torch.cat((old[key], old[key].new_zeros((1, *old[key].shape[1:]))))

    # 탐색 크기: 관절 20개는 29999의 값을 이어받고 박자는 새 actor의 초기값으로 시작한다.
    std_key = "distribution.std_param"
    fresh_std = current[std_key].cpu().clone()
    if std_key in old:
        fresh_std[: io.JOINT_ACTION_DIM] = old[std_key]
    new[std_key] = fresh_std

    for key, value in current.items():
        if key not in new or new[key].shape != value.shape:
            found = tuple(new[key].shape) if key in new else "없음"
            raise ValueError(
                f"{path}: {key}의 크기가 {found}입니다. {tuple(value.shape)}여야 합니다."
            )
    return {key: new[key] for key in current}
