"""골키퍼 checkpoint를 혼자 쓸 수 있는 TorchScript 정책으로 내보낸다.

``inha_mjlab``의 ``export_torchscript.py``를 복사한 것이다. 코드는 같고 설명만 이 저장소에 맞췄다.

goalkeeper_mjlab 학습 환경에서 실행한다(시뮬레이터와 GPU는 켜지 않는다):
    python export_torchscript.py /path/to/model_27000.pt
    python export_torchscript.py /path/to/model_27000.pt --output /path/to/goalkeeper_policy.pt

``--output``을 주지 않으면 <checkpoint 폴더>/exported/<checkpoint 이름>_policy.pt에 쓴다.
checkpoint는 그대로 둔다. 입력과 출력의 순서는 학습과 같다(``policy_contract.py``: 입력 542개,
출력 21개). 이 파일은 출력 자르기, 기본 자세 더하기, PD 제어를 넣지 않는다. 배포 코드가 한다.
"""

from __future__ import annotations

import argparse
import re
import tempfile
from pathlib import Path

import torch
import yaml
from rsl_rl.models import MLPModel
from tensordict import TensorDict


class _AgentConfigLoader(yaml.SafeLoader):
    """MJLab이 설정을 저장할 때 쓰는 tuple 태그를 읽을 수 있는 YAML loader."""


_AgentConfigLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    lambda loader, node: tuple(loader.construct_sequence(node)),
)


def _actor_state(checkpoint: dict) -> dict[str, torch.Tensor]:
    """checkpoint에서 Actor의 가중치만 꺼내 지금의 RSL-RL ``MLPModel``이 읽는 이름으로 돌려준다."""
    if "actor_state_dict" in checkpoint:
        state = dict(checkpoint["actor_state_dict"])
    elif "model_state_dict" in checkpoint:
        # 옛 형식의 Actor 이름을 MJLab의 checkpoint loader와 같은 방법으로 바꾼다.
        state = {}
        for key, value in checkpoint["model_state_dict"].items():
            if key.startswith("actor."):
                state[key.replace("actor.", "mlp.", 1)] = value
            elif key.startswith("actor_obs_normalizer."):
                state[key.replace("actor_obs_normalizer.", "obs_normalizer.", 1)] = value
            elif key in ("std", "log_std"):
                state[key] = value
        if not any(key.startswith("obs_normalizer.") for key in state):
            for key, value in checkpoint.get("obs_norm_state_dict", {}).items():
                state[f"obs_normalizer.{key}"] = value
    else:
        raise ValueError("Expected an INHA/RSL-RL training checkpoint with Actor weights.")

    # RSL-RL 4.x는 이 값들을 distribution 모듈 밖에 저장했다.
    for old, new in (("std", "std_param"), ("log_std", "log_std_param")):
        if old in state:
            state[f"distribution.{new}"] = state.pop(old)
    return state


def _actor_config(checkpoint_file: Path, state: dict) -> dict:
    """checkpoint 옆의 ``params/agent.yaml``에서 Actor 설정을 읽는다. 없으면 ELU로 본다."""
    config_file = checkpoint_file.parent / "params" / "agent.yaml"
    if config_file.is_file():
        with config_file.open(encoding="utf-8") as stream:
            config = yaml.load(stream, Loader=_AgentConfigLoader)
        actor = config["actor"]
        if (
            actor.get("class_name", "MLPModel") != "MLPModel"
            or actor.get("rnn_type") is not None
            or actor.get("cnn_cfg") is not None
        ):
            raise ValueError("This walking exporter supports MLP Actor checkpoints only.")
        return actor

    # 학습의 Actor는 ELU를 쓴다. activation은 state_dict에 저장되지 않으므로, 원래의
    # params/agent.yaml이 있으면 늘 그 값을 쓴다.
    print("[INFO] No params/agent.yaml found; using the INHA walking ELU activation.")
    return {"activation": "elu"}


def export_checkpoint(checkpoint_file: Path, output_file: Path | None = None) -> Path:
    """checkpoint의 Actor를 TorchScript로 저장하고 그 경로를 돌려준다.

    저장한 파일을 다시 불러, 같은 입력(0 한 줄과 무작위 32줄)에 원래 Actor와 같은 출력을 내는지
    확인한 뒤에만 ``output_file``에 둔다. 가장 큰 차이를 출력한다.
    """
    checkpoint_file = checkpoint_file.expanduser().resolve(strict=True)
    output_file = (
        output_file.expanduser().resolve()
        if output_file is not None
        else checkpoint_file.parent / "exported" / f"{checkpoint_file.stem}_policy.pt"
    )
    if output_file == checkpoint_file:
        raise ValueError("The output must differ from the training checkpoint.")

    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    state = _actor_state(checkpoint)
    config = _actor_config(checkpoint_file, state)
    layers = sorted(
        (int(match[1]), value)
        for key, value in state.items()
        if (match := re.fullmatch(r"mlp\.(\d+)\.weight", key)) and value.ndim == 2
    )
    if not layers:
        raise ValueError("No supported MLP Actor layers found in the checkpoint.")
    # 입력과 출력의 개수는 정해 두지 않고 저장된 Actor에서 읽는다.
    observation_dim = layers[0][1].shape[1]
    action_dim = layers[-1][1].shape[0]
    distribution = config.get(
        "distribution_cfg",
        {
            "class_name": "GaussianDistribution",
            "init_std": 0.15,
            "std_type": "log" if "distribution.log_std_param" in state else "scalar",
        }
        if any(key.startswith("distribution.") for key in state)
        else None,
    )
    if distribution is not None and distribution["class_name"] != "GaussianDistribution":
        raise ValueError("This exporter supports Gaussian or deterministic MLP Actors only.")
    actor = MLPModel(
        obs=TensorDict({"actor": torch.zeros(1, observation_dim)}, batch_size=[1]),
        obs_groups={"actor": ["actor"]},
        obs_set="actor",
        output_dim=action_dim,
        hidden_dims=tuple(weight.shape[0] for _, weight in layers[:-1]),
        activation=config.get("activation", "elu"),
        obs_normalization=config.get(
            "obs_normalization", any(key.startswith("obs_normalizer.") for key in state)
        ),
        distribution_cfg=distribution,
    )
    actor.load_state_dict(state, strict=True)
    actor.eval()
    # RSL-RL의 내보내기 wrapper는 입력 정규화와 잡음 없는 Actor 출력을 담는다. critic, optimizer,
    # 탐색 잡음은 넣지 않는다.
    scripted = torch.jit.script(actor.as_jit().cpu().eval())
    observations = torch.cat(
        (
            torch.zeros(1, observation_dim),
            torch.randn(32, observation_dim, generator=torch.Generator().manual_seed(42)),
        )
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_file.parent, suffix=".pt", delete=False) as tmp:
        temporary_file = Path(tmp.name)
    try:
        scripted.save(str(temporary_file))
        # booster_deploy가 쓰는 것과 같은 loader로 다시 불러온다. 저장한 파일이 Actor와 같은 출력을
        # 내는 것을 확인한 뒤에만 그 파일을 내놓는다.
        reloaded = torch.jit.load(str(temporary_file), map_location="cpu").eval()
        with torch.inference_mode():
            expected = actor(TensorDict({"actor": observations}, batch_size=[len(observations)]))
            actual = reloaded(observations)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        max_error = (actual - expected).abs().max().item()
        temporary_file.replace(output_file)
    finally:
        temporary_file.unlink(missing_ok=True)
    print(f"[OK] TorchScript: {output_file}")
    print(f"[OK] Input: (batch, {observation_dim}); output: (batch, {action_dim})")
    print(f"[OK] Reloaded Actor output matches; max absolute error: {max_error:.3e}")
    return output_file


def main() -> None:
    """명령줄에서 checkpoint 경로와 ``--output``을 받아 내보낸다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Training model_*.pt checkpoint")
    parser.add_argument("--output", type=Path, help="Optional output TorchScript .pt path")
    args = parser.parse_args()
    export_checkpoint(args.checkpoint, args.output)


if __name__ == "__main__":
    main()
