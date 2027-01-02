"""정책 출력 21개를 로봇에 적용한다: 관절 목표 20개와 걸음 박자 1개."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


@dataclass(kw_only=True)
class DefaultOffsetJointPositionActionCfg(JointPositionActionCfg):
    """로봇별 기본 자세를 기준으로 한 관절 목표. 모터에 보내기 전에 관절 범위 안으로 자른다."""

    def __post_init__(self) -> None:
        """MJLab의 자르기 설정과 기본 자세를 빼는 설정을 막는다. 자르기는 이 action이 직접 한다."""
        super().__post_init__()
        if self.clip is not None:
            raise ValueError("This action cuts joint targets at the joint limits; leave clip unset")
        if not self.use_default_offset:
            raise ValueError("This action requires the default-pose offset")

    def build(self, env: ManagerBasedRlEnv) -> DefaultOffsetJointPositionAction:
        """이 설정으로 관절 action을 만든다."""
        return DefaultOffsetJointPositionAction(self, env)


class DefaultOffsetJointPositionAction(JointPositionAction):
    """``관절 목표 = 기본 자세 + 정책 출력``. 관절 순서는 ``WALK_JOINT_ORDER``이다.

    모터에는 관절이 움직일 수 있는 범위 안으로 자른 목표를 보낸다. 자르지 않으면 정책이 한계 너머로
    명령해서 관절이 한계에 세게 부딪힌다(킥의 hip yaw가 한계 57도에 약 20 rad/s로 부딪혔다).
    B-Human도 학습과 실제 로봇에서 똑같이 자른다(``t1_ball.py``의 ``dof_targets``). **배포도 이렇게
    잘라야 한다.**
    """

    def __init__(self, cfg: DefaultOffsetJointPositionActionCfg, env: ManagerBasedRlEnv) -> None:
        """자르기 전의 관절 목표를 따로 저장할 공간을 만든다."""
        super().__init__(cfg, env)
        self._unclipped_target = torch.zeros_like(self._processed_actions)

    def _find_targets(
        self, cfg: DefaultOffsetJointPositionActionCfg
    ) -> tuple[list[int], list[str]]:
        """정책의 관절 순서대로 관절 번호를 찾는다."""
        # MJLab은 preserve_order=True여도 모터 순서로 돌려주므로 직접 정렬한다.
        actuated_ids, actuated_names = self._entity.find_joints_by_actuator_names(
            cfg.actuator_names
        )
        if set(actuated_names) != set(WALK_JOINT_ORDER):
            raise ValueError("The policy must control exactly the 20 arm/leg joints")
        by_name = dict(zip(actuated_names, actuated_ids, strict=True))
        return [by_name[name] for name in WALK_JOINT_ORDER], list(WALK_JOINT_ORDER)

    @property
    def position_target(self) -> torch.Tensor:
        """자르기 전의 관절 목표(rad). 목표가 한계를 넘었는지 세는 벌점이 쓴다(B-Human과 같다)."""
        return self._unclipped_target

    def process_actions(self, actions: torch.Tensor) -> None:
        """정책 출력에 로봇별 기본 자세를 더하고, 모터에 보낼 목표를 관절 범위의 90% 안으로 자른다."""
        # 관절 영점 랜덤화가 기본 자세를 바꾸므로 매번 새로 읽는다. 관측도 같은 값을 뺀다.
        self._offset = self._entity.data.default_joint_pos[:, self._target_ids]
        super().process_actions(actions)
        self._unclipped_target = self._processed_actions
        # [제안] 관절 범위의 90%에서 자른다(soft_joint_pos_limit_factor=0.9, robots/k1/goalkeeper.py).
        # 100%로 자르면 차는 다리 Hip_Yaw가 한계에 부딪힌다(34000: 헛발질 100%, 최대 7 rad/s).
        limits = self._entity.data.soft_joint_pos_limits[:, self._target_ids]
        self._processed_actions = torch.clamp(
            self._unclipped_target, min=limits[..., 0], max=limits[..., 1]
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """선택한 로봇의 관절 목표를 기본 자세로 되돌린다."""
        self.continue_from(slice(None) if env_ids is None else env_ids, 0.0)

    @torch.inference_mode()  # rollout이 바꿔 둔 tensor에도 밖에서 쓸 수 있게 한다(``command.py``).
    def continue_from(self, ids: torch.Tensor | slice, action: torch.Tensor | float) -> None:
        """``ids``의 로봇이 직전에 ``action``(관절 20개)을 낸 것처럼 만든다. 0이면 기본 자세이다."""
        self._raw_actions[ids] = action
        data = self._entity.data
        target = data.default_joint_pos[ids][:, self._target_ids] + self._raw_actions[ids]
        limits = data.soft_joint_pos_limits[ids][:, self._target_ids]
        self._unclipped_target[ids] = target
        self._processed_actions[ids] = target.clamp(limits[..., 0], limits[..., 1])
        # MJLab은 reset 중 action을 적용하기 전에 모터 명령을 한 번 쓴다. 실제 목표도 맞춰 둔다.
        self._entity.set_joint_position_target(
            self._processed_actions[ids],
            joint_ids=self._target_ids,
            env_ids=ids,
        )


@dataclass(kw_only=True)
class GaitFrequencyActionCfg(ActionTermCfg):
    """걸음 박자 action 설정. B-Human ``target_frequence``와 ``action_frequence_limit``."""

    nominal: float = 1.5  # 정책 출력이 0일 때의 박자(Hz)
    max_offset: float = 0.5  # 정책이 바꿀 수 있는 최대 폭(Hz)

    def build(self, env: ManagerBasedRlEnv) -> GaitFrequencyAction:
        """이 설정으로 박자 action을 만든다."""
        return GaitFrequencyAction(self, env)


class GaitFrequencyAction(ActionTerm):
    """``박자 = 1.5 + 정책 출력``을 1.0~2.0 Hz로 자른다. 모터를 직접 움직이지는 않는다.

    박자는 ``command.py``가 읽어 걸음 위상을 나아가게 한다.
    """

    cfg: GaitFrequencyActionCfg

    def __init__(self, cfg: GaitFrequencyActionCfg, env: ManagerBasedRlEnv) -> None:
        """정책 출력을 저장할 공간을 만든다."""
        super().__init__(cfg, env)
        self._raw_actions = torch.zeros((self.num_envs, 1), device=self.device)

    @property
    def action_dim(self) -> int:
        """정책 출력 중 이 action이 쓰는 개수."""
        return 1

    @property
    def raw_action(self) -> torch.Tensor:
        """자르기 전의 정책 출력 ``(N, 1)``."""
        return self._raw_actions

    @property
    def frequency(self) -> torch.Tensor:
        """정책이 고른 걸음 박자(Hz) ``(N,)``."""
        offset = self._raw_actions[:, 0].clamp(-self.cfg.max_offset, self.cfg.max_offset)
        return self.cfg.nominal + offset

    @property
    def excess(self) -> torch.Tensor:
        """허용 폭을 넘은 크기(Hz) ``(N,)``. 박자 범위 벌점이 쓴다."""
        return (self._raw_actions[:, 0].abs() - self.cfg.max_offset).clamp_min(0.0)

    def process_actions(self, actions: torch.Tensor) -> None:
        """이번 step의 정책 출력을 저장한다."""
        self._raw_actions[:] = actions

    def apply_actions(self) -> None:
        """모터에 쓸 값이 없으므로 아무것도 하지 않는다."""

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """선택한 로봇의 박자를 기본값으로 되돌린다."""
        self._raw_actions[slice(None) if env_ids is None else env_ids] = 0.0

    def continue_from(self, ids: torch.Tensor, frequency: torch.Tensor) -> None:
        """``ids``의 로봇이 직전에 박자 ``frequency``(Hz)를 고른 것처럼 만든다."""
        self._raw_actions[ids, 0] = frequency - self.cfg.nominal
