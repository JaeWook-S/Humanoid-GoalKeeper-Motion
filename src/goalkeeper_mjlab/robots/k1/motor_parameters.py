"""Physical K1 motor data from the JY_train/Booster references.

This module deliberately contains no controller gains and no MJLab runtime
code. The numbers describe motor hardware, not a walking or get-up policy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MotorParameters:
    """Physical parameters of one K1 motor type."""

    armature: float
    peak_effort: float          # 모터가 낼 수 있는 가장 강한 회전력(Torque, 힘)
    velocity_limit: float       # 모터가 낼 수 있는 절대적인 최고 속도
    knee_point_velocity: float  # 토크 저하 시작 속도 - 모터가 풀파워를 내지 못하고 힘이 빠진다

    @property
    def effective_knee_point_velocity(self) -> float:
        """Keep the torque-curve knee inside the valid motor-speed range."""

        return min(max(self.knee_point_velocity, 0.0), self.velocity_limit)


# The torque-speed curve is flat up to knee_point_velocity and then falls
# linearly to zero at velocity_limit.
KNEE_MOTOR = MotorParameters(
    armature=0.095625,
    peak_effort=112.0,
    velocity_limit=12.57,
    knee_point_velocity=2.09,
)
HIP_YAW_MOTOR = MotorParameters(
    armature=0.0282528,
    peak_effort=38.3,
    velocity_limit=17.59,
    knee_point_velocity=7.85,
)
HIP_PITCH_MOTOR = MotorParameters(
    armature=0.0478125,
    peak_effort=68.0,
    velocity_limit=14.66,
    knee_point_velocity=1.88,
)
HIP_ROLL_MOTOR = MotorParameters(
    armature=0.0339552,
    peak_effort=76.0,
    velocity_limit=12.57,
    knee_point_velocity=2.62,
)
ARM_MOTOR = MotorParameters(
    armature=0.001,
    peak_effort=14.0,
    velocity_limit=33.51,
    knee_point_velocity=5.24,
)
HEAD_MOTOR = MotorParameters(
    armature=0.001,
    peak_effort=6.0,
    velocity_limit=7.85,
    # The source knee speed is above no-load speed, so the property clamps it.
    knee_point_velocity=10.47,
)
# The serial MJCF represents the parallel ankle linkage as one joint actuator.
# JY_train/Booster uses the E4310 curve and twice its armature for this model.
# 관성(armature)을 2배로 곱함으로써, 현실에서 모터 2개가 동시에 돌아갈 때 느껴지는 뻑뻑함을 물리 엔진에 똑같이 구현
ANKLE_MOTOR = MotorParameters(
    armature=HIP_YAW_MOTOR.armature * 2.0,
    peak_effort=HIP_YAW_MOTOR.peak_effort,
    velocity_limit=HIP_YAW_MOTOR.velocity_limit,
    knee_point_velocity=HIP_YAW_MOTOR.knee_point_velocity,
)
