"""로봇, 바닥, 공의 물성을 무작위로 바꾸는 함수: 마찰, 접촉, 질량, 게인, 관절 영점, 토크 손실의 배율.

실제 로봇과 시뮬레이터의 차이를 견디게 하는 domain randomization이다. 범위는
``config/k1/event_cfgs.py``에 있다. 명령 지연과 토크 손실을 뽑는 함수는 모터 계산의 일부라서
``robots/k1/goalkeeper.py``에 있다.

관절 오차 셋(영점 오차, 게인 폭, 토크 손실)은 학습 처음 500번 동안 0에서 v3 값까지 올린다
(DESIGN.md 11.1절, 12.1절). 그 배율은 명령의 ``stage.joint_error_scale``이고, 읽는 순간의 iteration으로
계산한 값이다.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch
from mjlab.envs.mdp.dr._core import Ranges, _get_entity_indices, _randomize_model_field
from mjlab.envs.mdp.dr.geom import geom_size
from mjlab.managers.event_manager import RecomputeLevel, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import WalkingPdActuator

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

_ROBOT = SceneEntityCfg("robot")
Range = tuple[float, float]


def all_env_ids(env: ManagerBasedRlEnv, env_ids: torch.Tensor | slice | None) -> torch.Tensor:
    """``None``이나 slice로 들어온 환경 선택을 번호 목록으로 바꾼다."""
    ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if env_ids is None:
        return ids
    if isinstance(env_ids, slice):
        return ids[env_ids]
    return env_ids.to(device=env.device, dtype=torch.long)


@requires_model_fields("geom_friction")
def randomize_sliding_friction(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    dynamic_friction_range: tuple[float, float],
    num_buckets: int = 64,
) -> None:
    """로봇의 충돌 부위마다 미끄럼 마찰 계수를 뽑는다. 좌우 발도 서로 다른 값을 받는다."""
    if num_buckets <= 0:
        raise ValueError("num_buckets must be positive")
    asset = env.scene[asset_cfg.name]
    ids = all_env_ids(env, env_ids)
    geom_ids = _get_entity_indices(asset.indexing, asset_cfg, "geom", False)
    table = torch.empty(num_buckets, device=env.device).uniform_(*dynamic_friction_range)
    buckets = torch.randint(num_buckets, (len(ids), len(geom_ids)), device=env.device)
    # 미끄럼 마찰만 바꾼다. 접촉의 감쇠는 바닥 쪽 랜덤화가 정한다.
    env.sim.model.geom_friction[ids[:, None], geom_ids, 0] = table[buckets]


@requires_model_fields("geom_solref", "geom_solimp")
def randomize_terrain_contact(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    solref_ranges: Ranges,
    solimp_ranges: Ranges,
    shared_random: bool = True,
) -> None:
    """환경마다 바닥 접촉의 단단함과 감쇠를 뽑는다. 값은 booster_mjlab의 범위이다."""
    # 한 환경의 바닥은 모두 같은 값을 쓴다. 적힌 축만 바꾸고 나머지는 기본값을 둔다.
    for field, ranges, axes in (
        ("geom_solref", solref_ranges, [0, 1]),
        ("geom_solimp", solimp_ranges, [0, 1, 2, 3, 4]),
    ):
        _randomize_model_field(
            env,
            env_ids,
            field,
            entity_type="geom",
            ranges=ranges,
            operation="abs",
            asset_cfg=asset_cfg,
            shared_random=shared_random,
            valid_axes=axes,
        )


@requires_model_fields("body_mass", "body_ipos", "body_inertia", recompute=RecomputeLevel.set_const)
def randomize_body_mass_com(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    trunk_mass_scale: Range,
    trunk_com_x: Range,
    trunk_com_yz: Range,
    link_mass_scale: Range,
    link_com: Range,
    trunk_name: str = "Trunk",
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """모든 부위의 질량과 무게중심을 바꾼다. 몸통은 크게, 나머지 부위는 조금만 바꾼다.

    질량이 바뀐 만큼 관성도 같은 비율로 바꾼다. critic이 볼 수 있도록 몸통의 값은
    ``env.base_mass_scaled``에 ``[무게중심 이동 x, y, z, 질량 배율]``로 저장한다.
    """
    asset = env.scene[asset_cfg.name]
    ids = all_env_ids(env, env_ids)
    bodies = asset.indexing.body_ids.to(env.device, dtype=torch.long)
    trunk = list(asset.body_names).index(trunk_name)
    count = len(bodies)

    def uniform(value_range: Range, *shape: int) -> torch.Tensor:
        """범위 안에서 환경마다 따로 뽑는다."""
        return torch.empty((len(ids), *shape), device=env.device).uniform_(*value_range)

    scale = uniform(link_mass_scale, count)
    offset = uniform(link_com, count, 3)
    scale[:, trunk] = uniform(trunk_mass_scale)
    offset[:, trunk, 0] = uniform(trunk_com_x)
    offset[:, trunk, 1:] = uniform(trunk_com_yz, 2)

    model, rows = env.sim.model, ids[:, None]
    mass, com, inertia = (
        env.sim.get_default_field(name)[bodies].unsqueeze(0)
        for name in ("body_mass", "body_ipos", "body_inertia")
    )
    model.body_mass[rows, bodies] = mass * scale
    model.body_ipos[rows, bodies] = com + offset
    model.body_inertia[rows, bodies] = inertia * scale.unsqueeze(-1)

    if not hasattr(env, "base_mass_scaled"):
        env.base_mass_scaled = torch.zeros((env.num_envs, 4), device=env.device)
    env.base_mass_scaled[ids] = torch.cat((offset[:, trunk], scale[:, trunk, None]), dim=-1)


def _joint_error_scale(env: ManagerBasedRlEnv, command_name: str) -> float:
    """지금 단계에서 관절 오차(영점 오차, 게인 폭, 토크 손실)에 곱하는 배율(0~1)을 읽는다."""
    return env.command_manager.get_term(command_name).stage.joint_error_scale


def randomize_joint_calibration(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    std: float,
    command_name: str = "motion",
) -> None:
    """관절 영점이 조금씩 틀어진 로봇을 흉내 낸다. 원래 자세에 정규분포 오차(rad)를 더한다.

    정책 출력의 기준과 관절 각도 관측의 기준이 함께 움직이므로, 정책은 틀어진 것을 모른 채
    걸어야 한다. 매번 원래 자세에서 다시 뽑으므로 오차가 쌓이지 않는다. 오차의 폭은
    ``std x 지금 단계의 배율``이다. 배율이 0이면 원래 자세 그대로이다.
    """
    asset = env.scene[asset_cfg.name]
    ids = all_env_ids(env, env_ids)
    joint_ids = torch.arange(asset.num_joints, device=env.device)[asset_cfg.joint_ids]
    if not hasattr(asset.data, "default_joint_pos_nominal"):
        asset.data.default_joint_pos_nominal = asset.data.default_joint_pos[0].clone()
    nominal = asset.data.default_joint_pos_nominal[joint_ids].expand(len(ids), -1)
    error = std * _joint_error_scale(env, command_name) * torch.randn_like(nominal)
    asset.data.default_joint_pos[ids[:, None], joint_ids] = nominal + error


def randomize_actuator_gains(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    ranges: tuple[tuple[str, Range, Range], ...],
    asset_cfg: SceneEntityCfg = _ROBOT,
    command_name: str = "motion",
) -> None:
    """관절마다 PD 게인에 배율을 곱한다.

    ``ranges``는 ``(관절 이름 정규식, kp 배율 범위, kd 배율 범위)``의 목록이고, 처음 맞는 줄을 쓴다.
    뽑은 배율은 지금 단계의 관절 오차 배율만큼만 1에서 벗어난다(``1 + (뽑은 값 - 1) x 배율``).
    배율이 0이면 기본 게인 그대로이다.
    """
    ids = all_env_ids(env, env_ids)
    scale = _joint_error_scale(env, command_name)
    for actuator in env.scene[asset_cfg.name].actuators:
        kp, kd = [], []
        for name in actuator.target_names:
            _, kp_range, kd_range = next(row for row in ranges if re.fullmatch(row[0], name))
            for values, value_range in ((kp, kp_range), (kd, kd_range)):
                drawn = torch.empty(len(ids), device=env.device).uniform_(*value_range)
                values.append(1.0 + (drawn - 1.0) * scale)
        actuator.set_gains(
            ids,
            kp=actuator.default_stiffness[ids] * torch.stack(kp, dim=-1),
            kd=actuator.default_damping[ids] * torch.stack(kd, dim=-1),
        )


def scale_torque_loss(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    command_name: str = "motion",
) -> None:
    """토크 손실을 ``시작할 때 뽑은 값 x 지금 단계의 배율``로 다시 정한다. reset마다 부른다.

    시작할 때 뽑은 값(``torque_loss_drawn``)은 바꾸지 않으므로 여러 번 불러도 배율이 쌓이지 않는다.
    손실을 뽑지 않은 모터(팔)는 건드리지 않는다.
    """
    ids = all_env_ids(env, env_ids)
    scale = _joint_error_scale(env, command_name)
    for actuator in env.scene["robot"].actuators:
        if not isinstance(actuator, WalkingPdActuator) or actuator.torque_loss_drawn is None:
            continue
        assert actuator.torque_loss is not None
        actuator.torque_loss[ids] = actuator.torque_loss_drawn[ids] * scale


@requires_model_fields(
    "geom_size",
    "geom_rbound",
    "geom_aabb",
    "body_mass",
    "body_inertia",
    recompute=RecomputeLevel.set_const,
)
def randomize_ball(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    radius_offset: Range,
    mass_offset: Range,
    asset_cfg: SceneEntityCfg,
    command_name: str = "motion",
) -> None:
    """공의 반지름(m)과 질량(kg)을 조금씩 바꾼다. 관성도 속이 빈 공에 맞게 함께 바꾼다.

    뽑은 반지름은 ``command_name`` 명령의 진짜 공(``keeper.ball.radius``)에도 적는다. 공을 놓을 높이와
    슛을 정할 때, 구르는 공인지와 예측 통과점, 골라인 앞의 공인지를 볼 때 그 공의 크기를 쓴다.
    """
    ids = all_env_ids(env, env_ids)
    geom_size(env, ids, ranges=radius_offset, asset_cfg=asset_cfg, operation="add", axes=[0])
    asset = env.scene[asset_cfg.name]
    bodies = _get_entity_indices(asset.indexing, asset_cfg, "body", False)
    geoms = _get_entity_indices(asset.indexing, asset_cfg, "geom", False)
    model, rows = env.sim.model, ids[:, None]
    mass = env.sim.get_default_field("body_mass")[bodies].unsqueeze(0)
    mass = mass + torch.empty((len(ids), len(bodies)), device=env.device).uniform_(*mass_offset)
    radius = model.geom_size[rows, geoms, 0]
    model.body_mass[rows, bodies] = mass
    model.body_inertia[rows, bodies] = (2.0 / 3.0 * mass * radius.square()).unsqueeze(-1)
    env.command_manager.get_term(command_name).keeper.ball.radius[ids] = radius[:, 0]
