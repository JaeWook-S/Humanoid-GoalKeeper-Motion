"""MJLab runtime support for the K1 physical torque-speed curve."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.entity import Entity, EntityCfg
from mjlab.managers.event_manager import requires_model_fields

from goalkeeper_mjlab.robots.k1.actuators import K1PositionActuatorCfg

if TYPE_CHECKING:
    from mjlab.actuator.builtin_actuator import BuiltinPositionActuator
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.sim.sim import ModelBridge


class TorqueSpeedLimits: # 현재 관절 속도에 따른 최대 허용 토크를 실시간으로 계산
    """Combine a controller cap with the physical motor torque-speed curve."""

    def __init__(self, actuators: list[BuiltinPositionActuator]) -> None:
        self.target_ids = torch.cat([actuator.target_ids for actuator in actuators])
        self.ctrl_ids = torch.cat([actuator.global_ctrl_ids for actuator in actuators])
        
        physical_peaks: list[float] = [] # 모터의 물리적 최대 힘
        controller_caps: list[float] = [] # SW에서 설정한 최대 힘
        speeds: list[float] = [] # 모터 최고 속도
        widths: list[float] = [] # 힘이 떨어지기 시작하는 속도 구간의 길이

        for actuator in actuators:
            cfg = actuator.cfg
            if not isinstance(cfg, K1PositionActuatorCfg):
                raise TypeError("Expected K1PositionActuatorCfg")

            speed = cfg.motor.velocity_limit
            if speed <= 0.0 or not math.isfinite(speed):
                raise ValueError(f"Invalid K1 velocity_limit: {speed}")
            knee = cfg.motor.effective_knee_point_velocity
            width = max(speed - knee, 1e-6)
            count = actuator.target_ids.numel() # 현재 이 액추에이터가 담당하고 있는 타겟 관절(joint)이 총 몇 개인가?
            physical_peaks.extend([cfg.motor.peak_effort] * count)
            controller_caps.extend([cfg.controller.effort_limit] * count)
            speeds.extend([speed] * count)
            widths.extend([width] * count)

        device = self.target_ids.device
        self.physical_peak = torch.tensor(physical_peaks, device=device)
        self.controller_cap = torch.tensor(controller_caps, device=device)
        self.speed = torch.tensor(speeds, device=device)
        self.width = torch.tensor(widths, device=device)

    def max_effort(self, velocity: torch.Tensor) -> torch.Tensor:
        """Return ``min(B-Human cap, physical curve)`` for each joint."""
        # fraction: 현재 낼 수 있는 힘의 비율 (0.0 ~ 1.0)
        fraction = ((self.speed - velocity.abs()) / self.width).clamp(0.0, 1.0)
        motor_limit = self.physical_peak * fraction # 물리적 최대 한계치 계산
        return torch.minimum(self.controller_cap, motor_limit)

    def update(self, entity: K1Entity, model: ModelBridge) -> None:
        limit = self.max_effort(entity.data.joint_vel[:, self.target_ids])
        model.actuator_forcerange[:, self.ctrl_ids, :] = torch.stack((-limit, limit), -1)


@dataclass
class K1EntityCfg(EntityCfg):
    """K1 entity that applies the torque-speed curve before each physics step."""

    def build(self) -> K1Entity:
        return K1Entity(self)


class K1Entity(Entity):
    _torque_speed_limits: TorqueSpeedLimits | None = None
    _torque_speed_model: ModelBridge | None = None

    def write_data_to_sim(self) -> None:
        if self._torque_speed_limits is None or self._torque_speed_model is None:
            raise RuntimeError("K1Entity requires initialize_torque_speed_limits as a startup event")
        super().write_data_to_sim()
        # 물리 엔진이 "다음 스텝"으로 넘어가기 직전에, 
        # 우리가 만든 update 함수를 호출해서 모터의 낼 수 있는 최대 힘을 실시간으로 갱신
        self._torque_speed_limits.update(self, self._torque_speed_model)

# "이 함수를 쓰려면 물리 엔진 속성에 actuator_forcerange를 수정할 수 있는 권한을 열어둬라" 라고 프레임워크 쪽에 선언하는 어노테이션
@requires_model_fields("actuator_forcerange")
def initialize_torque_speed_limits(env: ManagerBasedRlEnv, 
                                   env_ids: torch.Tensor | None) -> None:
    """Connect K1 motor curves to MJLab's expanded actuator force ranges."""
    del env_ids

    for entity in env.scene.entities.values():
        actuators = [actuator for actuator in entity.actuators
                        if isinstance(actuator.cfg, K1PositionActuatorCfg)]
        if not actuators:
            continue
        if not isinstance(entity, K1Entity):
            raise TypeError("K1PositionActuatorCfg requires K1EntityCfg")
        
        entity._torque_speed_limits = TorqueSpeedLimits(actuators)
        entity._torque_speed_model = env.sim.model
