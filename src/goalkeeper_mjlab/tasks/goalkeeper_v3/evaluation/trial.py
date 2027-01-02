"""평가 환경 하나와 키퍼 정책. 모든 로봇에 공을 하나씩 주고 결과가 날 때까지 돌린다.

**같은 공.** 공의 값은 로봇 번호와 ``rng``(seed로 정한 난수)로만 정하고, 골문의 자리를 뽑기 직전에
torch의 전역 난수를 seed로 다시 맞춘다. 그래서 정책이 달라도 같은 seed면 같은 로봇(랜덤화)이 같은 공을
받는다.

**언제 주는가.** 학습의 episode처럼 reset 직후에 준다. 공은 0.3초(학습 범위의 가운데) 멈춰 있다가
떠난다. 학습한 적이 없는 "공 없이 서 있는 시간"을 두지 않는다.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.sensor import ContactMatch, ContactSensorCfg

from ..config.k1 import policy_contract as io
from ..config.k1.env_cfgs import DECIMATION, inha_k1_goalkeeper_env_cfg
from ..config.k1.rl_cfg import inha_k1_goalkeeper_ppo_runner_cfg
from ..config.k1.runner import GoalkeeperRunner
from ..config.k1.start_policy import START_POLICY
from ..mdp import observations as obs
from .record import BODY_SENSOR, BallRecord

# 공을 준 뒤 지켜보는 가장 긴 시간(초). 그때까지 끝나지 않은 공은 걷어내지 못한 것이다.
WATCH_S = 6.0


class Trial:
    """평가할 환경과 정책. 시험 하나에 하나씩 새로 만든다."""

    def __init__(
        self, checkpoint: Path | None, condition: str, num_envs: int, seed: int, device: str
    ) -> None:
        """환경을 만들어 reset하고 정책을 읽는다. ``checkpoint``가 없으면 이 폴더의 시작 정책이다."""
        self.num_envs, self.seed, self.device = num_envs, seed, device
        self.env = ManagerBasedRlEnv(_env_cfg(condition, num_envs, seed), device=device)
        agent = inha_k1_goalkeeper_ppo_runner_cfg()
        self._wrapped = RslRlVecEnvWrapper(self.env, clip_actions=agent.clip_actions)
        runner = GoalkeeperRunner(self._wrapped, asdict(agent), device=device)
        runner.load_start_policy(checkpoint or START_POLICY)
        self._policy = runner.get_inference_policy(device=device)

        # 정책을 만들 때 쓴 난수가 시험에 영향을 주지 않게 여기서 다시 시작한다.
        self.rng = torch.Generator(device=device).manual_seed(seed)
        self.env.reset(seed=seed)
        self.command = self.env.command_manager.get_term("keeper")
        self.keeper = self.command.keeper
        self.observations = self._wrapped.get_observations()
        self.fell = torch.zeros(num_envs, dtype=torch.bool, device=device)
        """이번 step에 처음 넘어진 로봇."""
        self.fallen = self.fell.clone()
        """지금까지 한 번이라도 넘어진 로봇. 환경이 일으켜 세우지만 더는 재지 않는다."""

    def close(self) -> None:
        """환경을 닫는다."""
        self.env.close()

    def uniform(self, low: float, high: float) -> torch.Tensor:
        """로봇마다 ``low``~``high``에서 고르게 뽑은 값 ``(N,)``. 정책과 상관없이 seed로만 정해진다."""
        return low + (high - low) * torch.rand(
            self.num_envs, generator=self.rng, device=self.device
        )

    def steps(self, seconds: float) -> int:
        """초를 step 수로 바꾼다."""
        return round(seconds / self.env.step_dt)

    # --- 공 ---------------------------------------------------------------------------------

    def seed_ball(self) -> None:
        """골문과 공의 기록을 뽑을 전역 난수를 seed로 정한다. 환경이 reset에 쓴 수열과는 다르다."""
        torch.manual_seed(self.seed + 1)

    def give_shot(
        self,
        lateral: float | torch.Tensor,
        height: float | torch.Tensor,
        speed: float | torch.Tensor,
        time: float | torch.Tensor,
    ) -> None:
        """모든 로봇의 정면에서 슛을 하나씩 쏜다. 값은 명령의 ``give_shot``과 같다."""
        self.seed_ball()
        self.command.give_shot(lateral, height, speed, time)
        self.look_again()

    def look_again(self) -> None:
        """방금 준 공과 고친 걸음 위상을 정책의 지금 입력에 다시 적는다.

        입력은 step 안에서 만들어지므로, 그대로 두면 정책이 한 step 동안 지난 공을 본다.
        """
        actor = self.observations["actor"]
        for block, read in (
            (io.GAIT_PHASE, obs.gait_phase),
            (io.KICK_DIRECTION, obs.kick_direction),
            (io.BALL_FRAMES, obs.ball_frames),
            (io.BALL_OLD, obs.ball_old),
            (io.BALL_AGE, obs.ball_age),
        ):
            actor[:, block] = read(self.env, "keeper")

    # --- 움직이기 ---------------------------------------------------------------------------

    def act(self) -> torch.Tensor:
        """키퍼 정책의 잡음 없는 출력 ``(N, 21)``."""
        return self._policy(self.observations)

    def step(self, actions: torch.Tensor | None = None) -> None:
        """한 step 움직이고 넘어진 로봇을 적는다. ``actions``를 주지 않으면 키퍼가 움직인다."""
        self.observations = self._wrapped.step(self.act() if actions is None else actions)[0]
        self.fell = self.env.reset_terminated & ~self.fallen
        self.fallen = self.fallen | self.fell

    def watch(self) -> BallRecord:
        """방금 준 공이 모두 끝날 때까지(길어도 ``WATCH_S``) 키퍼로 움직이고 결과를 돌려준다."""
        record = self.new_record()
        for _ in range(self.steps(WATCH_S)):
            self.step()
            record.update(self.fell)
            if record.done.all():
                break
        return record

    def new_record(self) -> BallRecord:
        """방금 준 공의 결과를 잴 기록."""
        return BallRecord(self.env, self.command.robot, self.keeper, self.command.measured)


def _env_cfg(condition: str, num_envs: int, seed: int):
    """``train``은 학습과 같은 랜덤화, 외란, 잡음, 시작 자세이고 ``play``는 아무것도 없는 로봇이다.

    어느 쪽이든 공은 시험이 직접 주고, 시간 초과로 reset되지 않는다. 공에 닿은 부위를 알려고 몸의
    부위마다 공과의 접촉을 재는 센서를 더한다. 센서는 재기만 하므로 움직임은 학습과 같다.
    """
    cfg = inha_k1_goalkeeper_env_cfg(play=condition == "play", num_envs=num_envs)
    cfg.scene.num_envs, cfg.seed, cfg.episode_length_s = num_envs, seed, 3600.0
    command = cfg.commands["keeper"]
    command.keeper.draws_balls = command.typed_input = command.debug_vis = False
    cfg.scene.sensors += (
        ContactSensorCfg(
            name=BODY_SENSOR,
            primary=ContactMatch(mode="body", pattern=".*", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="ball", entity="ball"),
            fields=("force",),
            reduce="netforce",
            history_length=DECIMATION,
        ),
    )
    return cfg
