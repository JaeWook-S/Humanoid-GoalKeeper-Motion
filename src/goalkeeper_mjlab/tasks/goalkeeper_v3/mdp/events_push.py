"""걷는 로봇을 방해하는 외란: 순간 충격과 지속해서 미는 힘."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from .events_robot import all_env_ids

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg

_ROBOT = SceneEntityCfg("robot")


def shove_by_velocity(
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    horizontal_std: float,
    vertical_std: float,
    angular_std: float,
    asset_cfg: SceneEntityCfg = _ROBOT,
) -> None:
    """몸통의 속도를 한순간에 바꿔 부딪힌 것처럼 만든다. 크기는 평균 0인 정규분포이다."""
    asset = env.scene[asset_cfg.name]
    ids = all_env_ids(env, env_ids)
    # 몸통의 무게중심을 옮긴 로봇도 있으므로 무게중심 속도를 읽고 쓴다.
    velocity = asset.data.root_com_vel_w[ids].clone()
    std = velocity.new_tensor((horizontal_std,) * 2 + (vertical_std,) + (angular_std,) * 3)
    asset.write_root_com_velocity_to_sim(velocity + std * torch.randn_like(velocity), env_ids=ids)


class LongPush:
    """몸통을 일정 시간 동안 계속 밀고 비튼다. 모든 로봇이 같은 시각에 시작하고 끝난다.

    매 step 부르는 event로 등록해야 시작과 끝을 놓치지 않는다. 힘은 몸통 기준 방향이고, 크기와
    방향은 평균 0인 정규분포로 세 축을 따로 뽑는다.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
        """힘과 토크를 저장할 공간을 만들고 로봇과 연결한다."""
        self._env = env
        self._asset_cfg: SceneEntityCfg = cfg.params["asset_cfg"]
        self._asset = env.scene[self._asset_cfg.name]
        self._body_ids = torch.arange(self._asset.num_bodies, device=env.device)[
            self._asset_cfg.body_ids
        ]
        env.pushing_forces = torch.zeros(
            (env.num_envs, self._asset.num_bodies, 3), device=env.device
        )
        env.pushing_torques = torch.zeros_like(env.pushing_forces)
        # 로봇은 이 값을 몸통 기준으로 기억하고 매 physics step world 방향으로 돌려 가한다.
        # critic은 몸통 기준 값을 그대로 본다.
        self._asset.walk_local_push_forces = env.pushing_forces
        self._asset.walk_local_push_torques = env.pushing_torques

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor | None,
        interval_s: float,
        duration_s: float,
        force_std: float,
        torque_std: float,
        asset_cfg: SceneEntityCfg,
    ) -> None:
        """``interval_s``마다 새 힘을 뽑고 ``duration_s``가 지나면 없앤다."""
        del asset_cfg
        ids = all_env_ids(env, env_ids)
        interval = max(1, round(interval_s / env.step_dt))
        duration = max(1, round(duration_s / env.step_dt))
        if duration >= interval:
            raise ValueError("Push duration must be shorter than its interval")
        phase = int(env.common_step_counter) % interval
        rows = ids[:, None]
        if phase == 0:
            shape = (len(ids), len(self._body_ids), 3)
            env.pushing_forces[rows, self._body_ids] = force_std * torch.randn(
                shape, device=env.device
            )
            env.pushing_torques[rows, self._body_ids] = torque_std * torch.randn(
                shape, device=env.device
            )
        elif phase >= duration:
            env.pushing_forces[rows, self._body_ids] = 0.0
            env.pushing_torques[rows, self._body_ids] = 0.0
        self._write(ids)

    def _write(self, ids: torch.Tensor) -> None:
        """저장한 힘을 world 방향으로 돌려 시뮬레이터에 쓴다."""
        env = self._env
        orientation = self._asset.data.body_link_quat_w[ids[:, None], self._body_ids]
        forces = quat_apply(orientation, env.pushing_forces[ids[:, None], self._body_ids])
        torques = quat_apply(orientation, env.pushing_torques[ids[:, None], self._body_ids])
        self._asset.write_external_wrench_to_sim(
            forces,
            torques,
            env_ids=ids,
            body_ids=self._body_ids.tolist(),
        )

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """새 episode에 이전의 힘이 남지 않게 지운다."""
        ids = all_env_ids(self._env, env_ids)
        self._env.pushing_forces[ids[:, None], self._body_ids] = 0.0
        self._env.pushing_torques[ids[:, None], self._body_ids] = 0.0
        self._write(ids)
