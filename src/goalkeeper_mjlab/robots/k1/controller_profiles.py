"""Controller settings used by B-Human's fast K1 get-up runtime."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class ControllerParameters:
    """PD gains and controller-side torque cap for one joint group."""
    stiffness: float
    damping: float
    effort_limit: float


# GetUpEngine selects the ``low`` mapping from motorParameters_k1.cfg while
# running the fast get-up policy. Keep these values separate from motor specs.
BHUMAN_FAST_HEAD = ControllerParameters(stiffness=10.0, damping=1.2, effort_limit=7.0)
BHUMAN_FAST_ARM = ControllerParameters(stiffness=10.0, damping=1.0, effort_limit=14.0)

BHUMAN_FAST_HIP_PITCH = ControllerParameters(stiffness=50.0, damping=4.0, effort_limit=40.0)
BHUMAN_FAST_HIP_ROLL = ControllerParameters(stiffness=50.0, damping=4.0, effort_limit=50.0)
BHUMAN_FAST_HIP_YAW = ControllerParameters(stiffness=50.0, damping=4.0, effort_limit=36.0)

BHUMAN_FAST_KNEE = ControllerParameters(stiffness=50.0, damping=4.0, effort_limit=56.0)
BHUMAN_FAST_ANKLE = ControllerParameters(stiffness=25.0, damping=2.0, effort_limit=36.0)


BHUMAN_FAST_LOW = {
    "head": BHUMAN_FAST_HEAD,
    "arm": BHUMAN_FAST_ARM,
    "hip_pitch": BHUMAN_FAST_HIP_PITCH,
    "hip_roll": BHUMAN_FAST_HIP_ROLL,
    "hip_yaw": BHUMAN_FAST_HIP_YAW,
    "knee": BHUMAN_FAST_KNEE,
    "ankle": BHUMAN_FAST_ANKLE,
}
