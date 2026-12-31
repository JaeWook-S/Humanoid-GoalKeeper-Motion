"""골키퍼가 쓰는 20관절 K1 로봇과 모터, 그리고 공.

로봇과 모터는 ``walk_kick_v3``의 것이고 명령 지연 범위만 다르다. 시작 정책(29999)에서 이어서
학습하므로 게인과 접촉 설정이 다르면 시작부터 걷지 못한다. 공은 파일 끝에 있다.

1. PD 게인: 시작 정책(29999)이 학습된 다리 kd 4, 발목 kp 50.
2. 명령 지연: 0~36 ms.
3. 관절 토크 손실: 모터가 낸 토크 일부가 사라지는 것을 흉내 낸다(B-Human ``dof_friction``). 시작할 때
   뽑은 값은 그대로 두고, 학습 처음에는 그 값에 0에서 1로 오르는 배율을 곱해 쓴다
   (``mdp/events_robot.py``의 ``scale_torque_loss``).

모터의 물리 한계는 ``motor_parameters.py``, 토크 상한은 get-up과 같은 값이다.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import IdealPdActuator, IdealPdActuatorCfg, pd_torque
from mjlab.entity import Entity, EntityCfg
from mjlab.entity.entity import EntityArticulationInfoCfg
from mjlab.utils.lab_api.math import quat_apply
from mjlab.utils.spec_config import CollisionCfg

from .constants import HOME_JOINT_REFERENCE_BY_JOINT, K1_JOINT_ORDER, K1_XML
from .motor_parameters import (
    ANKLE_MOTOR,
    ARM_MOTOR,
    HIP_PITCH_MOTOR,
    HIP_ROLL_MOTOR,
    HIP_YAW_MOTOR,
    KNEE_MOTOR,
    MotorParameters,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# action, 관측, 내보내기가 모두 쓰는 관절 순서. 목 두 관절은 고정이라 들어 있지 않다.
WALK_JOINT_ORDER = tuple(name for name in K1_JOINT_ORDER if not name.startswith("Head_"))
WALK_ARM_JOINTS = tuple(name for name in WALK_JOINT_ORDER if "Shoulder" in name or "Elbow" in name)
WALK_LEG_JOINTS = tuple(name for name in WALK_JOINT_ORDER if name not in WALK_ARM_JOINTS)
WALK_HOME_JOINT_REFERENCE_BY_JOINT = {
    name: HOME_JOINT_REFERENCE_BY_JOINT[name] for name in WALK_JOINT_ORDER
}

WALK_ROOT_HEIGHT = 0.58  # 시작 높이(m). 보상의 목표 높이는 0.52 m이다.

# 이 task에서만 쓰는 제어 값. get-up 설정에는 영향을 주지 않는다.
WALK_LEG_STIFFNESS = 80.0
WALK_LEG_DAMPING = 4.0  # 시작 정책 29999의 값
WALK_ANKLE_STIFFNESS = 50.0  # 시작 정책 29999의 값
WALK_ANKLE_DAMPING = 2.0
WALK_ARM_STIFFNESS = 10.0  # 기존 INHA 팔 게인
WALK_ARM_DAMPING = 1.0

# Recovery/get-up의 controller_profiles.py와 동일한 소프트웨어 토크 상한.
# 하드웨어 peak_effort는 그대로 두고 최종 한계 = min(물리 곡선, 이 상한).
WALK_HIP_PITCH_EFFORT_LIMIT = 40.0
WALK_HIP_ROLL_EFFORT_LIMIT = 50.0
WALK_HIP_YAW_EFFORT_LIMIT = 36.0
WALK_KNEE_EFFORT_LIMIT = 56.0
WALK_ANKLE_EFFORT_LIMIT = 36.0
WALK_ARM_EFFORT_LIMIT = 14.0
# 로봇 한 대의 20관절이 같은 지연을 쓰고, reset마다 한 번 뽑아 episode 동안 유지한다.
# 단위는 2 ms physics step이다. [사용자] 0~36 ms.
# 0을 빼면 안 된다. Play와 배포 MuJoCo는 지연이 없는데, 8~12 ms로만 학습했더니 거기서 심하게 떨었다.
WALK_MIN_DELAY = 0
WALK_MAX_DELAY = 18


def walking_torque_limit(
    velocity: torch.Tensor,
    motor: MotorParameters,
    effort_limit: float | torch.Tensor,
) -> torch.Tensor:
    """속도에 따라 줄어드는 모터 한계. 낮은 속도에서는 일정하고, 빨라지면 0까지 줄어든다."""
    width = max(motor.velocity_limit - motor.effective_knee_point_velocity, 1.0e-6)
    physical = motor.peak_effort * ((motor.velocity_limit - velocity.abs()) / width).clamp(0.0, 1.0)
    cap = torch.as_tensor(effort_limit, device=velocity.device, dtype=velocity.dtype)
    return torch.minimum(physical, cap)


def reduce_torque(torque: torch.Tensor, loss: torch.Tensor) -> torch.Tensor:
    """토크 크기를 ``loss``(Nm)만큼 줄인다. 방향은 바뀌지 않고, 손실보다 작은 토크는 0이 된다."""
    return torch.sign(torque) * (torque.abs() - loss).clamp_min(0.0)


@dataclass(kw_only=True)
class WalkingPdActuatorCfg(IdealPdActuatorCfg):
    """PD 게인, 모터 종류, 지연 범위를 담는 모터 묶음 설정."""

    motor: MotorParameters

    def build(
        self, entity: Entity, target_ids: list[int], target_names: list[str]
    ) -> WalkingPdActuator:
        """이 설정으로 모터 묶음을 만든다."""
        return WalkingPdActuator(self, entity, target_ids, target_names)


class WalkingPdActuator(IdealPdActuator[WalkingPdActuatorCfg]):
    """관절 목표를 PD 토크로 바꾸는 모터. 500 Hz로 계산하고 목표만 늦춘다."""

    torque_loss: torch.Tensor | None = None
    """지금 쓰는 환경별, 관절별 토크 손실(Nm). ``None``이면 손실이 없다(Play)."""
    torque_loss_drawn: torch.Tensor | None = None
    """시작할 때 뽑은 토크 손실(Nm). 학습 내내 그대로이다.

    ``torque_loss``는 reset마다 이 값에 지금 단계의 배율을 곱해 다시 정한다
    (``mdp/events_robot.py``의 ``scale_torque_loss``).
    """

    def compute(self, cmd: ActuatorCmd) -> torch.Tensor:
        """PD 토크를 계산하고 손실을 뺀 뒤, 속도에 따른 모터 한계로 자른다."""
        assert self.stiffness is not None and self.damping is not None
        assert self.force_limit is not None
        torque = pd_torque(self.stiffness, self.damping, cmd)
        if self.torque_loss is not None:
            # B-Human과 같은 순서: PD 토크에서 손실을 먼저 빼고 모터 한계로 자른다.
            torque = reduce_torque(torque, self.torque_loss)
        limit = walking_torque_limit(cmd.vel, self.cfg.motor, self.force_limit)
        # 모터가 실제로 낼 수 있는 한계이다. 여기서는 토크만 자른다(관절 목표는 mdp/actions.py가 자른다).
        return torch.clamp(torque, min=-limit, max=limit)

    def apply_delay(self, cmd: ActuatorCmd) -> ActuatorCmd:
        """관절 명령을 reset 때 뽑은 시간만큼 늦춰서 돌려준다."""
        if getattr(self.entity, "walk_reset_write", False):
            # reset 직후의 쓰기는 시간이 흐른 것이 아니므로 지연 기록을 밀지 않는다.
            if self._delay_buffer is None or not self._delay_buffer.is_initialized:
                return cmd
            previous = self._delay_buffer.peek()
            reset_rows = self.entity.walk_reset_envs[:, None]
            return replace(
                cmd,
                position_target=torch.where(reset_rows, cmd.position_target, previous[..., 0]),
                velocity_target=torch.where(reset_rows, cmd.velocity_target, previous[..., 1]),
                effort_target=torch.where(reset_rows, cmd.effort_target, previous[..., 2]),
            )
        if self._delay_buffer is None:
            return cmd
        self._delay_buffer.append(
            torch.stack((cmd.position_target, cmd.velocity_target, cmd.effort_target), dim=-1)
        )
        # peek()은 reset 때 뽑은 지연을 그대로 쓴다. compute()는 모터마다 다시 뽑아 버린다.
        delayed = self._delay_buffer.peek()
        return replace(
            cmd,
            position_target=delayed[..., 0],
            velocity_target=delayed[..., 1],
            effort_target=delayed[..., 2],
        )


def _walking_actuator(
    patterns: tuple[str, ...],
    motor: MotorParameters,
    kp: float,
    kd: float,
    *,
    effort_limit: float,
) -> WalkingPdActuatorCfg:
    """모터 한 종류의 게인, 토크 상한, 지연 범위를 묶어 설정으로 만든다."""
    return WalkingPdActuatorCfg(
        target_names_expr=patterns,
        motor=motor,
        stiffness=kp,
        damping=kd,
        effort_limit=min(effort_limit, motor.peak_effort),
        armature=motor.armature,
        delay_min_lag=WALK_MIN_DELAY,
        delay_max_lag=WALK_MAX_DELAY,
        delay_hold_prob=0.0,
    )


def _walking_actuators() -> tuple[WalkingPdActuatorCfg, ...]:
    """팔, hip 세 축, 무릎, 발목의 모터 설정을 모두 만든다."""
    # 게인과 한계는 모터 종류마다 다르고, 지연은 모든 관절이 같이 쓴다.
    return (
        _walking_actuator(
            (r".*_Shoulder_.*", r".*_Elbow_.*"),
            ARM_MOTOR,
            WALK_ARM_STIFFNESS,
            WALK_ARM_DAMPING,
            effort_limit=WALK_ARM_EFFORT_LIMIT,
        ),
        *(
            _walking_actuator(
                (pattern,),
                motor,
                WALK_LEG_STIFFNESS,
                WALK_LEG_DAMPING,
                effort_limit=cap,
            )
            for pattern, motor, cap in (
                (r".*_Hip_Pitch", HIP_PITCH_MOTOR, WALK_HIP_PITCH_EFFORT_LIMIT),
                (r".*_Hip_Roll", HIP_ROLL_MOTOR, WALK_HIP_ROLL_EFFORT_LIMIT),
                (r".*_Hip_Yaw", HIP_YAW_MOTOR, WALK_HIP_YAW_EFFORT_LIMIT),
                (r".*_Knee_Pitch", KNEE_MOTOR, WALK_KNEE_EFFORT_LIMIT),
            )
        ),
        _walking_actuator(
            (r".*_Ankle_.*",),
            ANKLE_MOTOR,
            WALK_ANKLE_STIFFNESS,
            WALK_ANKLE_DAMPING,
            effort_limit=WALK_ANKLE_EFFORT_LIMIT,
        ),
    )


def reset_walking_actuator_delays(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
) -> None:
    """로봇마다 지연 하나를 뽑아 20관절에 똑같이 적용한다."""
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    # 환경마다 하나만 샘플링하므로 같은 로봇의 20관절은 항상 같은 lag를 쓴다.
    # 부분 reset에서는 지정한 환경만 바꾸고 다른 로봇의 지연은 유지한다.
    shared_lags = torch.randint(
        WALK_MIN_DELAY,
        WALK_MAX_DELAY + 1,
        (len(ids),),
        device=env.device,
    )
    for actuator in env.scene["robot"].actuators:
        if isinstance(actuator.cfg, WalkingPdActuatorCfg):
            actuator.set_lags(shared_lags, ids)


def randomize_walking_torque_loss(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    loss_range: tuple[float, float],
) -> None:
    """다리 관절마다 토크 손실(Nm)을 뽑는다. 팔은 손실을 주지 않는다.

    B-Human도 다리에만 준다. 팔은 kp가 10이라 각도 오차가 0.2 rad여도 2 Nm밖에 내지 못한다.
    같은 손실을 주면 팔이 거의 움직이지 않는다.

    뽑은 값은 ``torque_loss_drawn``에 따로 남긴다. reset마다 ``scale_torque_loss``가 그 값에 지금
    단계의 배율을 곱해 ``torque_loss``를 다시 정한다.
    """
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    for actuator in env.scene["robot"].actuators:
        if not isinstance(actuator.cfg, WalkingPdActuatorCfg):
            continue
        names = actuator.target_names
        if not all(name in WALK_LEG_JOINTS for name in names):
            continue
        if actuator.torque_loss is None:
            actuator.torque_loss = torch.zeros((env.num_envs, len(names)), device=env.device)
        if actuator.torque_loss_drawn is None:
            actuator.torque_loss_drawn = actuator.torque_loss.clone()
        drawn = torch.empty((len(ids), len(names)), device=env.device).uniform_(*loss_range)
        actuator.torque_loss_drawn[ids] = drawn
        actuator.torque_loss[ids] = drawn


@dataclass
class WalkingEntityCfg(EntityCfg):
    """``WalkingEntity``를 만드는 로봇 설정."""

    def build(self) -> WalkingEntity:
        """이 설정으로 로봇을 만든다."""
        return WalkingEntity(self)


class WalkingEntity(Entity):
    """몸통 기준으로 저장한 외력을 매 physics step마다 world 방향으로 돌려 가하는 로봇."""

    walk_local_push_forces: torch.Tensor | None = None  # 각 몸체의 로컬 좌표계로 저장한 외력
    walk_local_push_torques: torch.Tensor | None = None  # 로컬 좌표계로 저장한 외부 토크
    walk_reset_envs: torch.Tensor | None = None  # 이번에 reset된 병렬 환경
    walk_reset_write: bool = False  # 다음 simulator 쓰기가 reset 직후 처리인지 표시
    walk_reset_pending: bool = False  # 현재 reset 직후 simulator 쓰기를 실행 중인지 표시

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """로봇을 reset하고, 이번에 reset된 환경을 표시해 지연 기록이 섞이지 않게 한다."""
        super().reset(env_ids)
        if self.walk_reset_envs is None:
            self.walk_reset_envs = torch.zeros(
                self.data.joint_pos.shape[0],
                device=self.data.joint_pos.device,
                dtype=torch.bool,
            )
        self.walk_reset_envs[slice(None) if env_ids is None else env_ids] = True
        self.walk_reset_pending = True

    def write_data_to_sim(self) -> None:
        """외력과 관절 명령을 시뮬레이터에 쓴다."""
        # 힘의 방향은 몸통 기준이다. 몸통이 도는 것을 따라가도록 500 Hz로 돌려 준다.
        if self.walk_local_push_forces is not None:
            assert self.walk_local_push_torques is not None
            orientation = self.data.body_link_quat_w
            self.write_external_wrench_to_sim(
                quat_apply(orientation, self.walk_local_push_forces),
                quat_apply(orientation, self.walk_local_push_torques),
            )
        self.walk_reset_write = self.walk_reset_pending
        try:
            super().write_data_to_sim()
        finally:
            self.walk_reset_write = False
            if self.walk_reset_pending and self.walk_reset_envs is not None:
                self.walk_reset_envs.zero_()
            self.walk_reset_pending = False


def get_goalkeeper_spec() -> mujoco.MjSpec:
    """INHA K1 모델에서 목 두 관절만 고정한 로봇을 만든다."""
    spec = mujoco.MjSpec.from_file(str(K1_XML))
    for name in ("Head_Yaw", "Head_Pitch"):
        # 관절만 지우고 머리의 질량과 충돌 모양은 남긴다. 목은 0도로 고정된다.
        spec.delete(spec.joint(name))
    for name, sensor_type in (
        ("walk_trunk_lin_acc", mujoco.mjtSensor.mjSENS_FRAMELINACC),
        ("walk_trunk_ang_acc", mujoco.mjtSensor.mjSENS_FRAMEANGACC),
    ):
        # 몸통 가속도 센서 추가
        spec.add_sensor(
            name=name, type=sensor_type, objtype=mujoco.mjtObj.mjOBJ_BODY, objname="Trunk"
        )
    for geom in spec.geoms:
        if geom.name and "_collision" in geom.name:
            geom.group = 3
    return spec


def get_goalkeeper_robot_cfg(*, play: bool = False) -> WalkingEntityCfg:
    """20관절 걷기 로봇 설정을 만든다. ``play``면 명령 지연이 없다."""
    actuators = _walking_actuators()
    if play:
        # 배포 코드는 목표를 바로 적용하므로 지연은 학습에서만 넣는다.
        for actuator in actuators:
            actuator.delay_min_lag = 0
            actuator.delay_max_lag = 0
    return WalkingEntityCfg(
        spec_fn=get_goalkeeper_spec,
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, WALK_ROOT_HEIGHT),
            joint_pos=dict(WALK_HOME_JOINT_REFERENCE_BY_JOINT),
            joint_vel={".*": 0.0},
        ),
        articulation=EntityArticulationInfoCfg(
            actuators=actuators,
            soft_joint_pos_limit_factor=0.9,
        ),
        sort_actuators=True,
        collisions=(
            CollisionCfg(
                geom_names_expr=(r".*_collision",),
                contype=1,
                conaffinity=1,
                # 학습은 booster_mjlab의 접촉 값, Play는 booster_deploy 모델의 값을 쓴다.
                solref=(0.001, 1.0) if play else (0.01, 1.0),
                solimp=(0.90, 0.95, 0.001, 0.5, 2.0) if play else None,
                solmix=1.0 if play else 0.001,
                friction=(
                    (1.0, 0.005, 0.0001)
                    if play
                    else {r"^(left|right)_foot_collision$": (1.0,), ".*": (0.45,)}
                ),
                condim=3,
                priority=0,
            ),
        ),
    )


def get_goalkeeper_terrain_collisions(*, play: bool = False) -> tuple[CollisionCfg, ...]:
    """바닥의 접촉 설정. MuJoCo는 로봇과 바닥 중 큰 마찰 값을 쓴다."""
    return (
        CollisionCfg(
            geom_names_expr=(".*",),
            contype=1,
            conaffinity=1,
            condim=1 if play else 3,
            priority=0,
            # Play: 바닥 0.4, 로봇 1.0이라 1.0이 된다.
            # 학습: 바닥을 0으로 두어야 로봇 쪽의 낮은 마찰 값이 그대로 쓰인다.
            friction=(0.4, 0.005, 0.0001) if play else (0.0, 0.0, 0.0),
            solref=(0.001, 1.0) if play else None,
            solimp=(0.90, 0.95, 0.001, 0.5, 2.0) if play else None,
            solmix=1.0,
        ),
    )


# --- 공 --------------------------------------------------------------------------------------

# [사용자 결정] 실제로 차는 4호 공. 값은 booster_mjlab environment/ball의 4호와 같다(10.3 cm, 370 g).
# B-Human은 9.5 cm, 290 g이다. 공마다 반지름 ±1 cm, 질량 ±10 g을 바꾼다(event_cfgs.py).
BALL_RADIUS = 0.103
BALL_MASS = 0.370
# [booster_mjlab] environment/ball. B-Human의 값은 PhysX용이라 MuJoCo에 그대로 쓸 수 없다.
BALL_SLIDING_FRICTION = 0.5
BALL_SOLREF = (0.05, 0.15)  # 발에 눌렸다가 튀어 나가는 정도


def get_goalkeeper_ball_spec() -> mujoco.MjSpec:
    """자유롭게 구르는 공 하나를 만든다.

    접촉 우선순위가 1이라서 바닥이나 발과 닿을 때 공 쪽 마찰과 탄성이 쓰인다. 로봇과 바닥 사이의
    접촉은 학습 1과 똑같이 남는다. 구르는 저항은 접촉이 아니라 ``mdp/ball.py``가 준다.
    """
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="ball")
    body.add_freejoint(name="ball_free")
    body.add_geom(
        name="ball_collision",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=(BALL_RADIUS, 0.0, 0.0),
        mass=BALL_MASS,
        typeinertia=mujoco.mjtGeomInertia.mjINERTIA_SHELL,  # 속이 빈 공
        friction=(BALL_SLIDING_FRICTION, 0.005, 0.0001),
        solref=BALL_SOLREF,
        condim=3,
        priority=1,
        group=2,  # 화면에 보이면서, 지형(group 0)만 재는 발밑 높이 센서에는 잡히지 않는다.
        rgba=(1.0, 0.55, 0.1, 1.0),
    )
    return spec


def get_goalkeeper_ball_cfg() -> EntityCfg:
    """공 설정. 슛이 없을 때는 로봇에서 멀리 치워 둔다(``events_reset.park_ball``)."""
    return EntityCfg(
        spec_fn=get_goalkeeper_ball_spec,
        init_state=EntityCfg.InitialStateCfg(pos=(9.4, 9.4, BALL_RADIUS)),
    )
