"""학습을 시작하고 이어가는 방법.

MJLab 기본 runner에 네 가지를 더한다.

1. 25600의 actor에서 시작하기(``start_policy.py``). 다른 정책은 ``--agent.init-policy``로 준다.
2. 학습의 단계, G, A, 속도 상한을 checkpoint에 저장하고 이어하기에서 되살리기
3. 다음 단계에 처음 들어갈 때의 checkpoint를 ``model_before_stage_<번호>.pt``로 따로 남기기
4. 학습을 시작할 때 모든 로봇을 한 번 reset해, 첫 공도 되살린 단계와 난이도로 뽑기
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner

from ...mdp.stages import StageProgress
from .start_policy import START_POLICY, load_start_actor


class GoalkeeperRunner(MjlabOnPolicyRunner):
    """새 학습은 시작 정책에서, 이어하기는 checkpoint에서 시작하는 runner."""

    _has_policy = False
    # 지금까지 들어간 가장 높은 단계의 index. 이보다 높은 단계에 들어가면 checkpoint를 따로 남긴다.
    _entered_stage = 0

    @property
    def _progress(self) -> StageProgress:
        """환경이 쓰는 단계와 난이도."""
        return self.env.unwrapped.command_manager.get_term("keeper").keeper.progress

    def load_start_policy(self, path: str | Path) -> None:
        """시작 정책의 actor를 넣는다. critic은 새로 만든 상태로 두고, 단계는 1단계부터이다."""
        actor = self.alg.get_policy()
        actor.load_state_dict(load_start_actor(path, actor.state_dict()), strict=True)
        self._has_policy = True
        print(f"[INFO]: Started the actor from: {path}")

    def save(self, path: str, infos: dict | None = None) -> None:
        """checkpoint에 지금의 단계와 난이도(``stage_progress``)를 함께 저장한다.

        새 단계에 들어간 것을 처음 본 저장에서는 같은 내용을 로그 폴더에
        ``model_before_stage_<번호>.pt``(번호는 들어간 단계, 1부터)로 한 번 더 남긴다. ``learn``이
        ``save_interval``번마다 저장하므로, 단계가 바뀐 뒤 그 횟수 안에서 남는다.
        """
        progress = self._progress
        infos = {**(infos or {}), "stage_progress": progress.state_dict()}
        super().save(path, infos)
        for index in range(self._entered_stage + 1, progress.index + 1):
            kept = os.path.join(os.path.dirname(path), f"model_before_stage_{index + 1}.pt")
            super().save(kept, infos)
            print(f"[INFO]: Kept the checkpoint before stage {index + 1}: {kept}")
        self._entered_stage = max(self._entered_stage, progress.index)

    def load(self, path: str, *args, **kwargs) -> dict:
        """checkpoint를 불러오고 단계와 난이도를 되살린다. 세고 있던 공은 처음부터 다시 센다."""
        infos = super().load(path, *args, **kwargs)
        self._has_policy = True
        self._progress.load_state_dict(infos["stage_progress"])
        self._entered_stage = self._progress.index
        return infos

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """학습한다. 불러온 정책이 없으면 먼저 시작 정책을 적용하고, 모든 로봇을 한 번 reset한 뒤 시작한다.

        이어하기에서는 wrapper의 첫 reset이 ``load``보다 먼저라, 그 첫 공이 1단계의 값으로 뽑혀 있다.
        그래서 여기서 다시 reset한다. rollout의 ``torch.inference_mode()`` 안에서 새로 만들어진 tensor는
        그 밖에서 제자리 쓰기를 하면 오류가 나므로, 이 reset도 inference mode 안에서 한다.
        """
        if not self._has_policy:
            self.load_start_policy(self.cfg.get("init_policy") or START_POLICY)
        with torch.inference_mode():
            self.env.reset()
        super().learn(num_learning_iterations, init_at_random_ep_len)
