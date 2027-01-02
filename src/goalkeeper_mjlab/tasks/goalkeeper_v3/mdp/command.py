"""골키퍼(``keeper.py``)와 걸음 위상을 MJLab의 명령 하나로 묶는다. 명령의 이름은 ``keeper``이다.

한 step의 순서는 다음과 같다.

1. ``Keeper.update``: 공, 판정, 이벤트의 차례.
2. 기준 속도와 걸음 박자(``command``), 걸음 위상(``gait_process``). 위상은 늘 흐른다.
3. 기록(``metrics.py``)을 더한다. Episode가 끝나면 ``reset``이 평균을 꺼내 로그로 돌려준다.

``compute``와 ``reset``은 언제나 ``torch.inference_mode()`` 안에서 돈다. 학습의 rollout이 inference mode
안에서 상태를 새 tensor로 바꿔 두므로, 그 밖에서 그 tensor에 제자리 쓰기를 하면 오류가 난다. 안에서는
어느 쪽 tensor에도 쓸 수 있다. MJLab의 센서도 같은 까닭으로 rollout 뒤에는 밖에서 reset할 수 없으므로,
학습한 환경을 통째로 reset할 때는 ``env.reset()``도 inference mode 안에서 부른다(``runner.py``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from .drawing import draw_keeper
from .given_balls import given_ball, given_shot
from .keeper import Keeper, KeeperCfg
from .metrics import KeeperMetrics
from .stages import BallKind
from .typed_input import TerminalBallInput, TypedShot

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

# [v1] 보상이 "지금 얼마나 빨리 움직여야 하는가"를 볼 때 쓰는 값. 공까지의 거리와 킥 방향으로 정한다.
# 정책 입력에는 넣지 않는다.
_REFERENCE_GAIN = 4.0
_REFERENCE_LOWER = (-1.0, -1.0, -1.5)  # vx, vy (m/s), yaw rate (rad/s)
_REFERENCE_UPPER = (1.5, 1.0, 1.5)


@dataclass(kw_only=True)
class KeeperCommandCfg(CommandTermCfg):
    """골키퍼 명령의 설정."""

    # 공을 주는 때는 Keeper가 정하므로 MJLab의 resample은 오지 않게 한다.
    resampling_time_range: tuple[float, float] = (1e9, 1e9)
    entity_name: str = "robot"
    gait_action_name: str = "gait_frequency"  # 정책이 고른 박자를 읽을 action 이름
    keeper: KeeperCfg = field(default_factory=KeeperCfg)
    typed_input: bool = False  # Play에서 터미널에 적은 슛과 공을 받는다(``typed_input.py``).

    def build(self, env: ManagerBasedRlEnv) -> KeeperCommand:
        """이 설정으로 명령을 만든다."""
        return KeeperCommand(self, env)


class KeeperCommand(CommandTerm):
    """골키퍼, 걸음 위상, 기록을 로봇마다 관리한다."""

    cfg: KeeperCommandCfg

    def __init__(self, cfg: KeeperCommandCfg, env: ManagerBasedRlEnv) -> None:
        """로봇별 상태를 모두 0으로 준비한다."""
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self.keeper = Keeper(env, self.robot, cfg.keeper)
        """공, 이벤트, 판정. 보상과 관측이 읽는다."""
        self.gait_process = torch.zeros(self.num_envs, device=self.device)
        """걸음 위상(0~1). 왼발은 0.25, 오른발은 0.75를 중심으로 든다."""
        self._command = torch.zeros((self.num_envs, 4), device=self.device)
        self._elapsed = torch.zeros(self.num_envs, device=self.device)
        self._measured = KeeperMetrics(env, self.robot, self.keeper)
        self._typed = TerminalBallInput() if cfg.typed_input else None

    @property
    def command(self) -> torch.Tensor:
        """``[기준 vx, 기준 vy, 기준 yaw rate, 걸음 박자(Hz)]``."""
        return self._command

    @property
    def gait_frequency(self) -> torch.Tensor:
        """현재 걸음 박자(Hz)."""
        return self._command[:, 3]

    @property
    def measured(self) -> KeeperMetrics:
        """학습 기록을 쌓는 객체. 평가가 발 간격과 차는 부위를 같은 방법으로 읽는다."""
        return self._measured

    def robot_pose(self) -> torch.Tensor:
        """World 기준 로봇 몸통의 ``[x, y, yaw]``."""
        data = self.robot.data
        yaw = euler_xyz_from_quat(data.root_link_quat_w)[2]
        return torch.cat((data.root_link_pos_w[:, :2], yaw.unsqueeze(-1)), dim=-1)

    # --- 직접 주는 공(Play, 평가) -----------------------------------------------------------

    @torch.inference_mode()
    def give_shot(
        self,
        lateral: float | torch.Tensor,
        height: float | torch.Tensor,
        speed: float | torch.Tensor,
        time: float | torch.Tensor,
    ) -> None:
        """모든 로봇의 정면에서 슛 하나를 쏜다. 값은 숫자 하나나 로봇마다 하나인 ``(N,)``이다.

        왼쪽 ``lateral``(m), 높이 ``height``(m)를 수평 속도 ``speed``(m/s)로 지나고, 떠나서 거기까지
        ``time``초가 걸린다. 높이 0은 땅볼이다. 골문은 지금 선 자리의 뒤에 새로 놓는다.
        """
        pose, radius = self.robot_pose(), self.keeper.ball.radius
        given = (self._per_robot(value) for value in (lateral, height, speed, time))
        self.keeper.give(pose, given_shot(pose, radius, *given, self.cfg.keeper.sampling))

    @torch.inference_mode()
    def give_ball(
        self,
        x: float | torch.Tensor,
        y: float | torch.Tensor,
        vx: float | torch.Tensor = 0.0,
        vy: float | torch.Tensor = 0.0,
    ) -> None:
        """모든 로봇의 앞 ``x``, 왼쪽 ``y``(m)에 ``(vx, vy)``(m/s)로 구르는 공을 놓는다.

        값은 숫자 하나나 로봇마다 하나인 ``(N,)``이다. 골문은 지금 선 자리의 뒤에 새로 놓는다.
        """
        pose, radius = self.robot_pose(), self.keeper.ball.radius
        ball = torch.stack([self._per_robot(value) for value in (x, y, vx, vy)], dim=-1)
        self.keeper.give(pose, given_ball(pose, radius, ball))

    def _give_typed(self) -> None:
        """터미널에 새로 적은 슛이나 공이 있으면 준다."""
        typed = self._typed.poll()
        if typed is not None:
            (self.give_shot if isinstance(typed, TypedShot) else self.give_ball)(*typed)

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        """골문, 킥 방향, 예측 통과점을 그린다. Play에서만 불린다."""
        for index in visualizer.get_env_indices(self.num_envs):
            draw_keeper(visualizer, self.keeper, index)

    def _per_robot(self, value: float | torch.Tensor) -> torch.Tensor:
        """숫자 하나나 ``(N,)``을 로봇마다 하나인 ``(N,)``으로 만든다."""
        values = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        return values.expand(self.num_envs).clone()

    # --- MJLab이 부르는 함수 ----------------------------------------------------------------

    @torch.inference_mode()
    def compute(self, dt: float | torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """로봇별 경과 시간을 적은 뒤 갱신한다. 이번에 reset된 로봇과 ``env_ids``가 아닌 로봇은 0이다."""
        if isinstance(dt, torch.Tensor):
            self._elapsed[:] = dt
        else:
            self._elapsed[:] = 0.0
            self._elapsed[slice(None) if env_ids is None else env_ids] = dt
        super().compute(dt, env_ids)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        """공과 이벤트, 기준 속도, 걸음 위상, 기록을 차례로 갱신한다.

        ``env_ids``는 reset에서만 온다. 로봇별 경과 시간(``_elapsed``)에 이미 들어 있으므로, 터미널
        입력을 reset이 가져가지 않게 하는 데만 쓴다.
        """
        dt, keeper = self._elapsed, self.keeper
        keeper.update(self.robot_pose(), dt)
        gap = torch.cat((keeper.ball_b[:, :2], keeper.theta.unsqueeze(-1)), dim=-1)
        lower, upper = gap.new_tensor(_REFERENCE_LOWER), gap.new_tensor(_REFERENCE_UPPER)
        self._command[:, :3] = (_REFERENCE_GAIN * gap).clamp(lower, upper)
        action = self._env.action_manager.get_term(self.cfg.gait_action_name)
        self._command[:, 3] = action.frequency
        self.gait_process[:] = torch.remainder(self.gait_process + dt * self.gait_frequency, 1.0)
        self._measured.update(dt)
        # 새 공은 갱신이 끝난 뒤에 준다. 먼저 주면 이번 갱신이 옮기기 전의 공 자리를 읽는다.
        if self._typed is not None and env_ids is None:
            self._give_typed()

    @torch.inference_mode()
    def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
        """``env_ids``의 episode를 새로 시작하고, 지난 episode의 기록을 로그로 돌려준다.

        이벤트나 마무리 도중에 넘어진 로봇은 먼저 실패로 센다. 한 step도 지나지 않은 로봇은 보지
        않는다: 밖에서 ``env.reset()``을 부르면 종료 표시에 이미 센 지난 step의 값이 남아 있다.
        걸음 위상은 0에서 시작한다. 걷던 자세로 시작하는 로봇의 위상은 ``walk_start.py``가 이 뒤에 쓴다.
        """
        everyone = torch.arange(self.num_envs, device=self.device)
        env_ids = everyone[slice(None) if env_ids is None else env_ids]
        fell = self._env.termination_manager.terminated & (self._env.episode_length_buf > 0)
        fallen = env_ids[fell[env_ids]]
        self._measured.note_falls(fallen)
        self.keeper.count_falls(fallen)
        log = {
            **super().reset(env_ids),
            **self._measured.pop(env_ids),
            **self._progress_log(),
        }
        self.keeper.reset(env_ids)
        self.gait_process[env_ids] = 0.0
        return log

    def _progress_log(self) -> dict[str, float]:
        """로그에 남길 단계(1부터), G와 A(m), 속도 상한(m/s), 좌우별 성공률(잰 것만)."""
        progress = self.keeper.progress
        log = {
            "stage": float(progress.index + 1),
            "lunge_G_m": progress.lunge,
            "arm_A_m": progress.arm,
        }
        for kind in (BallKind.GROUND, BallKind.MID, BallKind.HIGH):
            log[f"cap_{kind.name.lower()}"] = progress.caps[kind]
        return {**log, **{f"success/{name}": rate for name, rate in progress.rates().items()}}

    def _update_metrics(self) -> None:
        """MJLab이 요구하는 함수. 기록은 ``KeeperMetrics``가 갱신 뒤에 한다."""

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        """MJLab이 요구하는 함수. 공을 주는 때는 ``Keeper``가 정한다."""
