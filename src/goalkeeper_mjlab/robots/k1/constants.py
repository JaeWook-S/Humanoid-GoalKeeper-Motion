"""K1 serial-ankle model and its canonical 22-joint order."""

from pathlib import Path

import mujoco
from mjlab.entity import EntityCfg
from mjlab.entity.entity import EntityArticulationInfoCfg
from mjlab.utils.spec_config import CollisionCfg

from goalkeeper_mjlab import GOALKEEPER_MJLAB_SRC_PATH
from goalkeeper_mjlab.robots.k1.actuators import K1_ACTUATORS
from goalkeeper_mjlab.robots.k1.torque_speed import K1EntityCfg

K1_XML: Path = GOALKEEPER_MJLAB_SRC_PATH / "robots" / "k1" / "xmls" / "k1.xml"
if not K1_XML.is_file():
    raise FileNotFoundError(f"K1 MJCF is missing: {K1_XML}")


K1_JOINT_ORDER: tuple[str, ...] = (
    "Head_Yaw",
    "Head_Pitch",
    "Left_Shoulder_Pitch",
    "Left_Shoulder_Roll",
    "Left_Elbow_Pitch",
    "Left_Elbow_Yaw",
    "Right_Shoulder_Pitch",
    "Right_Shoulder_Roll",
    "Right_Elbow_Pitch",
    "Right_Elbow_Yaw",
    "Left_Hip_Pitch",
    "Left_Hip_Roll",
    "Left_Hip_Yaw",
    "Left_Knee_Pitch",
    "Left_Ankle_Pitch",
    "Left_Ankle_Roll",
    "Right_Hip_Pitch",
    "Right_Hip_Roll",
    "Right_Hip_Yaw",
    "Right_Knee_Pitch",
    "Right_Ankle_Pitch",
    "Right_Ankle_Roll",
)


# The new INHA policy is trained from scratch, so its joint-position
# observation is centered on this MJCF's actual standing HOME.  Keep this as
# the single source of truth for both HOME_KEYFRAME and the policy reference.
HOME_JOINT_REFERENCE: tuple[float, ...] = (
    0.0,
    0.0,
    0.0,
    -1.4,
    0.0,  # Left_Elbow_Pitch: upper-arm yaw, motor 4 in the hardware diagram.
    -0.4,  # Left_Elbow_Yaw: actual elbow flexion, motor 5.
    0.0,
    1.4,
    0.0,  # Right_Elbow_Pitch: upper-arm yaw, motor 8.
    0.4,  # Right_Elbow_Yaw: mirrored elbow flexion, motor 9.
    -0.2,
    0.0,
    0.0,
    0.4,
    -0.2,
    0.0,
    -0.2,
    0.0,
    0.0,
    0.4,
    -0.2,
    0.0,
)
HOME_JOINT_REFERENCE_BY_JOINT = dict(zip(K1_JOINT_ORDER, HOME_JOINT_REFERENCE, strict=True))


HOME_KEYFRAME = EntityCfg.InitialStateCfg(
    # Root height is a simulator reset value and is not part of the 22-joint
    # observation reference.
    pos=(0.0, 0.0, 0.546),
    joint_pos=dict(HOME_JOINT_REFERENCE_BY_JOINT),
    joint_vel={".*": 0.0},
)

# solref - 0.01: 0.01초라는 매우 짧은 시간 내에 접촉 제약을 해결하라는 뜻으로, 충돌 시 물체가 파고드는 현상을 아주 빠르게 밀어냄(딱딱함).
#           1.0: 임계 감쇠(Critical Damping)를 의미하며, 바닥에 부딪혔을 때 탱탱볼처럼 통통 튕기는 진동 현상 없이 딱 달라붙게 만듦
FULL_COLLISION = CollisionCfg(
    geom_names_expr=(r".*_collision",),
    contype=1,
    conaffinity=1,
    solref=(0.01, 1.0),
    condim=3,
    priority=0,
    solmix=0.001,
    friction={r"^(left|right)_foot_collision$": (1.0,), r".*": (0.45,)},
)


K1_ARTICULATION = EntityArticulationInfoCfg(
    actuators=K1_ACTUATORS,
    soft_joint_pos_limit_factor=0.9,
)


def get_spec() -> mujoco.MjSpec:
    """Load a fresh K1 specification for each environment configuration."""

    spec = mujoco.MjSpec.from_file(str(K1_XML))
    for geom in spec.geoms:
        if geom.name and "_collision" in geom.name.lower():
            geom.group = 3
    return spec


def get_k1_robot_cfg() -> K1EntityCfg:
    """Return an independent K1 entity configuration."""

    return K1EntityCfg(
        init_state=HOME_KEYFRAME,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=K1_ARTICULATION,
    )


def mjcf_joint_order(model: mujoco.MjModel) -> tuple[str, ...]:
    """Read the 22 hinge-joint names from a compiled MuJoCo model."""

    names: list[str] = []
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name is None:
            raise ValueError(f"Joint {joint_id} does not have a name")
        names.append(name)
    return tuple(names)


def validate_mjcf_contract() -> mujoco.MjModel:
    """Compile the MJCF and verify the joint layout used by the policy."""

    model = mujoco.MjModel.from_xml_path(str(K1_XML))
    actual_order = mjcf_joint_order(model)
    if actual_order != K1_JOINT_ORDER:
        raise ValueError(
            "K1 MJCF joint order differs from K1_JOINT_ORDER:\n"
            f"expected={K1_JOINT_ORDER}\nactual={actual_order}"
        )
    if model.nq != 7 + len(K1_JOINT_ORDER): # 몸통 7 + 관절 22
        raise ValueError(f"Expected nq=29, got nq={model.nq}")
    return model


if __name__ == "__main__":
    compiled = validate_mjcf_contract()
    print(
        "K1 MJCF OK:",
        f"nq={compiled.nq}",
        f"nv={compiled.nv}",
        f"joints={len(K1_JOINT_ORDER)}",
    )
