"""학습을 시작하고 이어가는 방법.

MJLab 기본 runner에 여섯 가지를 더한다.

1. position_walk의 29999 정책에서 시작하기(``start_policy.py``)
2. 처음 100번은 critic만 학습하기
3. 신호와 공 입력은 정규화하지 않고 그대로 쓰기(이유는 ``policy_contract.py``)
4. 골키퍼 단계와 슛의 속도 상한 세 개를 checkpoint에 저장하고, 이어하기와 Play에서 되살리기
5. 6단계(점프)에 들어갈 때의 checkpoint를 ``model_before_jump.pt``로 따로 남기기(DESIGN.md 11.4절)
6. 학습을 시작할 때 모든 로봇을 한 번 reset해, 이어하기의 첫 episode도 되살린 iteration의 값으로 뽑기
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from mjlab.rl import MjlabOnPolicyRunner
from rsl_rl.algorithms import PPO

from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import KeeperProgress

from . import policy_contract as io
from .start_policy import START_POLICY, load_start_actor

JUMP_LEVEL_INDEX = 5  # 6단계(점프)의 index. 여섯 단계의 마지막이다(DESIGN.md 11.4절).
# 6단계에 들어갈 때 로그 폴더에 따로 남기는 checkpoint. 6단계 정책이 착지 기준을 넘으면 이 정책을 쓴다.
BEFORE_JUMP_CHECKPOINT = "model_before_jump.pt"


class WarmupPPO(PPO):
    """처음 몇 번의 update 동안 critic만 학습하고, 신호와 공 입력은 정규화하지 않는 PPO."""

    def __init__(
        self,
        *args,
        critic_warmup_updates: int = 0,
        critic_warmup_learning_rate: float = 1e-3,
        **kwargs,
    ) -> None:
        """warm-up 횟수와 그동안 쓸 learning rate를 저장한다."""
        super().__init__(*args, **kwargs)
        self.critic_warmup_updates = critic_warmup_updates
        self.critic_warmup_learning_rate = critic_warmup_learning_rate
        self.completed_updates = 0

    def _set_learning_rate(self, learning_rate: float) -> None:
        """PPO가 기억하는 값과 optimizer가 실제로 쓰는 learning rate를 함께 바꾼다."""
        self.learning_rate = learning_rate
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def _keep_keeper_inputs_unscaled(self) -> None:
        """방금 갱신된 정규화 값 가운데 골키퍼 입력(신호, 공, critic의 골키퍼 값)만 평균 0, 폭 1로 되돌린다."""
        for model, unscaled in (
            (self.actor, io.ACTOR_UNSCALED), (self.critic, io.CRITIC_UNSCALED)
        ):  # fmt: skip
            normalizer = model.obs_normalizer
            normalizer._mean[:, unscaled] = 0.0
            normalizer._var[:, unscaled] = 1.0
            normalizer._std[:, unscaled] = 1.0

    def update(self) -> dict[str, float]:
        """PPO update를 한 번 한다. warm-up 중에는 actor를 고정하고 critic만 바꾼다.

        actor가 고정돼도 KL은 부동소수 오차만큼 0보다 크게 계산될 수 있다. adaptive
        schedule이 그 값을 보고 learning rate를 계속 올리지 않도록 warm-up 동안에는 끈다.
        """
        warming_up = self.completed_updates < self.critic_warmup_updates
        schedule, learning_rate = self.schedule, self.learning_rate
        self.actor.requires_grad_(not warming_up)
        if warming_up:
            self.schedule = "fixed"
            self._set_learning_rate(self.critic_warmup_learning_rate)
        losses = super().update()
        self._keep_keeper_inputs_unscaled()
        if warming_up:
            self.schedule = schedule
            self._set_learning_rate(learning_rate)
        self.completed_updates += 1
        return losses

    def save(self) -> dict:
        """checkpoint에 완료한 update 횟수를 함께 저장한다."""
        return {**super().save(), "completed_updates": self.completed_updates}

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        """checkpoint를 불러온다. 학습을 이어갈 때는 warm-up을 반복하지 않게 횟수도 복원한다."""
        resumes_training = super().load(loaded_dict, load_cfg, strict)
        if resumes_training:
            self.completed_updates = loaded_dict.get("completed_updates", 0)
        return resumes_training


class GoalkeeperRunner(MjlabOnPolicyRunner):
    """새 학습은 시작 정책에서, 이어하기는 checkpoint에서 시작하는 runner."""

    alg: WarmupPPO
    _has_policy = False
    # 6단계 전 checkpoint를 이미 남겼는가. 이 run에서 남겼거나, 불러온 checkpoint가 이미 6단계이다.
    _kept_before_jump = False

    def load_start_policy(self, path: str | Path) -> None:
        """position_walk의 29999 정책을 변환해 actor에 넣는다. critic은 새로 만든 상태로 둔다."""
        actor = self.alg.get_policy()
        actor.load_state_dict(load_start_actor(path, actor.state_dict()), strict=True)
        self._has_policy = True
        print(f"[INFO]: Started the actor from position_walk policy: {path}")

    def save(self, path: str, infos: dict | None = None) -> None:
        """checkpoint에 지금의 골키퍼 단계와 슛의 속도 상한 세 개(``keeper_progress``)를 함께 저장한다.

        6단계(점프)에 들어간 것을 처음 본 저장에서는 같은 내용을 로그 폴더에 ``model_before_jump.pt``로
        한 번 더 남긴다(DESIGN.md 11.4절). 한 run에 한 번만 남기고, 이미 6단계인 checkpoint에서 이어
        하는 run은 남기지 않는다(그 run의 정책은 6단계 전의 정책이 아니다). ``learn``이 ``save_interval``
        번마다 저장하므로, 6단계에 들어간 뒤 그 횟수 안에서 남는다. 로그 폴더가 없으면 남기지 않는다.
        """
        progress = self.env.unwrapped.command_manager.get_term("motion").keeper.progress
        infos = {**(infos or {}), "keeper_progress": progress.state_dict()}
        super().save(path, infos)
        log_dir = self.logger.log_dir
        in_jump_level = progress.level_index >= JUMP_LEVEL_INDEX
        if in_jump_level and not self._kept_before_jump and log_dir is not None:
            kept = os.path.join(log_dir, BEFORE_JUMP_CHECKPOINT)
            super().save(kept, infos)
            self._kept_before_jump = True
            print(f"[INFO]: Kept the checkpoint before the jump level: {kept}")

    def load(self, path: str, *args, **kwargs) -> dict:
        """checkpoint를 불러오고 골키퍼 단계와 속도 상한 세 개를 되살린다. Play에서는 학습 단계도 고정한다.

        checkpoint에 ``keeper_progress``가 없으면 처음 상태(1단계, 처음 상한)로 둔다. 세고 있던 이벤트는
        처음부터 다시 센다. 환경의 step 수는 MJLab runner가 되살리므로, ``command.stage``는 곧바로 그
        iteration의 값이다.
        """
        infos = super().load(path, *args, **kwargs)
        self._has_policy = True
        env = self.env.unwrapped
        command = env.command_manager.get_term("motion")
        progress = command.keeper.progress
        fresh = KeeperProgress(progress.cfg).state_dict()
        progress.load_state_dict((infos or {}).get("keeper_progress", fresh))
        self._kept_before_jump = progress.level_index >= JUMP_LEVEL_INDEX
        if command.cfg.play:
            command.pin_schedule(env.common_step_counter // command.cfg.num_steps_per_iteration)
        return infos

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """학습한다. 불러온 정책이 없으면 먼저 시작 정책을 적용하고, 모든 로봇을 한 번 reset한 뒤 시작한다.

        ``--agent.init-walk-policy``를 주지 않으면 패키지에 들어 있는 ``model_29999.pt``에서 시작한다.

        이어하기에서는 wrapper의 첫 reset이 ``load``보다 먼저라, 그 첫 episode가 iteration 0의 값(관절
        오차 0, 키퍼 episode 없음)으로 뽑혀 있다. 그래서 여기서 다시 reset해 되살린 iteration의 값으로
        뽑는다. rollout의 ``torch.inference_mode()`` 안에서 새로 만들어진 tensor는 그 밖에서 제자리
        쓰기를 하면 오류가 나므로, 이 reset도 inference mode 안에서 해서 한 환경에서 ``learn``을 다시
        불러도 되게 한다.
        """
        if not self._has_policy:
            self.load_start_policy(self.cfg.get("init_walk_policy") or START_POLICY)
        with torch.inference_mode():
            self.env.reset()
        super().learn(num_learning_iterations, init_at_random_ep_len)
