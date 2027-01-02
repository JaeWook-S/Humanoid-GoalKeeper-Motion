"""접촉, 착지, 방향을 읽는 공용 계산.

보상 파일 셋과 기록(``metrics.py``)이 함께 쓴다. "이 발이 땅에 닿았다"의 기준이 파일마다 달라지지 않게
여기에 한 번만 둔다. 이 파일은 보상 파일을 import하지 않는다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

# [B] 발의 위아래 속도를 부드럽게 기억할 때 새 값에 주는 비중. 걷기의 착지 벌점이 쓴다.
LANDING_NEW_WEIGHT = 0.3


def yaw_from_quat(quat: torch.Tensor) -> torch.Tensor:
    """quaternion(wxyz)에서 yaw(rad)를 구한다."""
    qw, qx, qy, qz = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def contact_mask(env: ManagerBasedRlEnv, sensor_name: str, threshold: float) -> torch.Tensor:
    """부위마다 센서가 기억하는 최근 physics step 안에 ``threshold``(N)보다 세게 닿았는지 본다."""
    # [환경, 부위, 최근 step, xyz]에서 최근 step 중 가장 큰 힘을 본다.
    history = env.scene.sensors[sensor_name].data.force_history
    return torch.linalg.vector_norm(history, dim=-1).amax(dim=-1) > threshold


def feet_contact_mask(env: ManagerBasedRlEnv, sensor_name: str, threshold: float) -> torch.Tensor:
    """``[왼발, 오른발]`` 순서로 땅에 닿았는지 본다."""
    names = [name.rsplit("/", 1)[-1] for name in env.scene.sensors[sensor_name].primary_names]
    # 센서의 발 순서는 모델에 따라 다를 수 있으므로 이름으로 [왼발, 오른발]을 맞춘다.
    order = [names.index(name) for name in ("left_foot_link", "right_foot_link")]
    return contact_mask(env, sensor_name, threshold)[:, order]


class FeetLanding:
    """두 발 ``[왼발, 오른발]``의 착지를 찾는 기억. 착지 벌점들과 기록이 하나씩 가진다.

    땅에서 떨어져 있던 발이 닿은 step을 착지로 본다(``landed``). 발이 땅에 닿은 것을 아는 step에는
    발이 이미 느려져 있으므로, 착지의 세기는 매 step 적어 둔 발의 위아래 속도(``remember``)로 잰다.
    적어 둔 속도는 두 가지로 읽을 수 있다.

    - ``falling_speed``: 부드럽게 기억한 하강 속도. 걷기의 착지 벌점이 쓴다. 자유 낙하처럼 빨라지는
      발은 약 0.5 m/s 늦게 따라간다.
    - ``last_falling_speed``: 가장 최근에 적은 step의 하강 속도 그대로. 점프 착지 벌점과 기록이 쓴다.

    매 step 두 함수를 한 번씩 부른다. 어느 쪽을 먼저 부르는지는 쓰는 쪽이 정한다: ``remember``가
    먼저면 닿은 step의 속도까지 들어간 값을, ``landed``가 먼저면 닿기 직전 step까지의 값을 읽는다.

    두 함수에 ``rows``(볼 로봇 ``(N,)``)를 주면 나머지 로봇의 기억은 그대로 둔다. 상태는 처음에 만든
    tensor에 제자리로 적는다. 새 tensor로 바꾸면 rollout의 inference mode 밖에서 reset할 수 없다.
    """

    def __init__(self, env: ManagerBasedRlEnv) -> None:
        """발마다 기억할 속도와 직전 접촉 여부를 준비한다. 두 발이 땅에 닿은 채로 시작한다."""
        self._velocity = torch.zeros((env.num_envs, 2), device=env.device)
        self._last_velocity = torch.zeros((env.num_envs, 2), device=env.device)
        self._was_touching = torch.ones((env.num_envs, 2), dtype=torch.bool, device=env.device)

    @property
    def falling_speed(self) -> torch.Tensor:
        """부드럽게 기억해 둔 하강 속도 ``(N, 2)``(m/s). 발이 올라가는 중이면 음수이다."""
        return -self._velocity

    @property
    def last_falling_speed(self) -> torch.Tensor:
        """가장 최근에 ``remember``로 적은 step의 하강 속도 그대로 ``(N, 2)``(m/s).

        이번 step의 ``remember``를 부르기 전에 읽으면 직전 step의 속도이다. 발이 올라가는 중이면
        음수이다.
        """
        return -self._last_velocity

    def remember(
        self,
        vertical_velocity: torch.Tensor,
        new_weight: float = LANDING_NEW_WEIGHT,
        rows: torch.Tensor | None = None,
    ) -> None:
        """이번 step의 발 위아래 속도 ``(N, 2)``(m/s, 위가 +)를 적는다.

        부드럽게 기억하는 값에는 ``new_weight``의 비중으로 섞고, 그대로의 값도 따로 적어 둔다.
        """
        mixed = new_weight * vertical_velocity + (1.0 - new_weight) * self._velocity
        if rows is not None:
            mixed = torch.where(rows.unsqueeze(-1), mixed, self._velocity)
            vertical_velocity = torch.where(
                rows.unsqueeze(-1), vertical_velocity, self._last_velocity
            )
        self._velocity[:] = mixed
        self._last_velocity[:] = vertical_velocity

    def landed(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        threshold: float,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """이번 step에 땅에 닿은 발 ``(N, 2)``. 직전 step에는 떨어져 있던 발이다.

        부를 때마다 직전 접촉을 새로 적으므로 한 step에 한 번만 부른다. ``rows``가 아닌 로봇은
        착지가 아니고, 적어 둔 직전 접촉도 그대로이다.
        """
        touching = feet_contact_mask(env, sensor_name, threshold)
        if rows is not None:
            touching = torch.where(rows.unsqueeze(-1), touching, self._was_touching)
        landed = touching & ~self._was_touching
        self._was_touching[:] = touching
        return landed

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """새 episode의 첫 접촉은 착지로 세지 않는다. 기억한 속도도 지운다."""
        ids = slice(None) if env_ids is None else env_ids
        self._velocity[ids] = 0.0
        self._last_velocity[ids] = 0.0
        self._was_touching[ids] = True
