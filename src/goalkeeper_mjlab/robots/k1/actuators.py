"""Bind K1 motor physics and B-Human control settings to MJLab actuators."""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.actuator.actuator import TransmissionType

# Controller values come from B-Human fast get-up.  Motor values imported
# below come independently from the JY_train/Booster hardware references.
from goalkeeper_mjlab.robots.k1.controller_profiles import (
    BHUMAN_FAST_ANKLE,
    BHUMAN_FAST_ARM,
    BHUMAN_FAST_HEAD,
    BHUMAN_FAST_HIP_PITCH,
    BHUMAN_FAST_HIP_ROLL,
    BHUMAN_FAST_HIP_YAW,
    BHUMAN_FAST_KNEE,
    ControllerParameters,
)
from goalkeeper_mjlab.robots.k1.motor_parameters import (
    ANKLE_MOTOR,
    ARM_MOTOR,
    HEAD_MOTOR,
    HIP_PITCH_MOTOR,
    HIP_ROLL_MOTOR,
    HIP_YAW_MOTOR,
    KNEE_MOTOR,
    MotorParameters,
)

NO_COMMAND_DELAY = {
    "delay_min_lag": 0,
    "delay_max_lag": 0,
    "delay_hold_prob": 0.0,
}
BOOSTER_REFERENCE_COMMAND_DELAY = {
    "delay_min_lag": 2,
    "delay_max_lag": 8,
    "delay_hold_prob": 0.3,
}
BHUMAN_REFERENCE_COMMAND_DELAY = {
    "delay_min_lag": 0,
    "delay_max_lag": 9,
    "delay_hold_prob": 0.3,
}

@dataclass(kw_only=True)
class K1PositionActuatorCfg(BuiltinPositionActuatorCfg):
    """MJLab position actuator with separate motor and controller records."""

    motor: MotorParameters
    controller: ControllerParameters

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.transmission_type != TransmissionType.JOINT:
            raise ValueError("K1 torque-speed limits require joint transmission")
        if self.effort_limit is None:
            raise ValueError("K1 torque-speed limits require effort_limit")


def position_actuator(
    joint_patterns: tuple[str, ...],
    motor: MotorParameters,
    controller: ControllerParameters,
) -> K1PositionActuatorCfg:
    """Create one actuator without mixing hardware and controller values."""

    # MJLab's static range must never exceed either the B-Human controller cap
    # or the physical motor peak. torque_speed.py reduces it further at speed.
    low_speed_limit = min(controller.effort_limit, motor.peak_effort)
    return K1PositionActuatorCfg(
        motor=motor,
        controller=controller,
        target_names_expr=joint_patterns,
        effort_limit=low_speed_limit,
        armature=motor.armature,
        stiffness=controller.stiffness,
        damping=controller.damping,
        **BHUMAN_REFERENCE_COMMAND_DELAY, # delay 방식 변경해보면서 하기
    )


K1_KNEE_ACTUATOR = position_actuator((r".*_Knee_Pitch",), KNEE_MOTOR, BHUMAN_FAST_KNEE)
K1_HIP_YAW_ACTUATOR = position_actuator((r".*_Hip_Yaw",), HIP_YAW_MOTOR, BHUMAN_FAST_HIP_YAW)
K1_ANKLE_ACTUATOR = position_actuator((r".*_Ankle_.*",), ANKLE_MOTOR, BHUMAN_FAST_ANKLE)
K1_HIP_PITCH_ACTUATOR = position_actuator((r".*_Hip_Pitch",), HIP_PITCH_MOTOR, BHUMAN_FAST_HIP_PITCH)
K1_HIP_ROLL_ACTUATOR = position_actuator((r".*_Hip_Roll",), HIP_ROLL_MOTOR, BHUMAN_FAST_HIP_ROLL)
K1_ARM_ACTUATOR = position_actuator((r".*_Shoulder_.*", r".*_Elbow_.*"), ARM_MOTOR, BHUMAN_FAST_ARM)
K1_HEAD_ACTUATOR = position_actuator((r"Head_.*",), HEAD_MOTOR, BHUMAN_FAST_HEAD)

K1_ACTUATORS = (
    K1_KNEE_ACTUATOR,
    K1_HIP_YAW_ACTUATOR,
    K1_ANKLE_ACTUATOR,
    K1_HIP_PITCH_ACTUATOR,
    K1_HIP_ROLL_ACTUATOR,
    K1_ARM_ACTUATOR,
    K1_HEAD_ACTUATOR,
)
