"""막기, 멈추기, 걷어내기 보상과, 걷기 보상을 끄는 조건(docs/PLAN_V3.md 7장).

판정은 ``keeper.py``와 ``judges.py``가 하고 여기서는 그 결과를 점수로 돌려준다. 가중치는
``config/k1/reward_cfgs.py``에 있다.

| 이름 | 내용 |
|---|---|
| ``goal_conceded``, ``ball_saved``, ``ball_trap``, ``wrong_touch`` | 일이 일어난 step에 한 번만 준다. |
| ``intercept_cover`` | 예측 통과점을 막아도 되는 부위로 가린 정도 |
| ``ball_direction``, ``ball_speed``, ``ball_strong`` | 걷어낸 공의 점수 |
| ``clear_time``, ``far_ball_approach`` | 가까운 공을 걷어내지 못한 시간, 먼 공 쪽으로 다가간 속도 |
| ``JumpLandingPenalty`` | 점프한 뒤 발을 세게 내려 디딘 만큼 |
| ``*_soon``, ``*_coming``, ``blocking_moment`` | 공이 올 때 걷기 보상을 끄는 조건 |

한 번만 주는 보상과 걷어낸 공의 점수는 차례(``Phase``)로 가리지 않는다. 이벤트를 끝내는 판정은 그 step에
마무리로 넘어간 뒤에 보상이 읽는다. 조건 함수는 ``rewards_body``와 ``rewards_feet``가 불러 쓰므로, 이
파일은 그 두 파일을 import하지 않는다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.utils.lab_api.math import quat_apply

from .state import FeetLanding

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg
    from mjlab.managers.scene_entity_config import SceneEntityCfg

    from .keeper import Keeper

# [사용자] 막아도 되는 부위. 높이 구분에 맞는 부위로 가려야 ``intercept_cover``를 받는다.
BLOCKERS: dict[str, tuple[str, ...]] = {
    "low": ("left_foot_link", "right_foot_link", "Left_Shank", "Right_Shank"),  # 발, 정강이
    "mid": ("Trunk", "Left_Hip_Yaw", "Right_Hip_Yaw"),  # 몸통, 허벅지
    "arm": ("Left_Arm_3", "Right_Arm_3", "left_hand_link", "right_hand_link"),  # 팔뚝, 손
    "head": ("Head_2",),  # 머리
}
_BLOCKER_NAMES = tuple(name for names in BLOCKERS.values() for name in names)
# 몸통은 body 원점 대신 충돌 박스(k1.xml의 trunk_collision)의 중심을 쓴다. 원점에서 몸통의 위쪽으로 이만큼(m)
TRUNK_CENTER_HEIGHT = 0.1

# [v1] 공이 로봇에서 이 수평 거리(m) 안에서 이 수평 속도(m/s)보다 빨리 움직이면 막는 순간이다.
BLOCKING_DISTANCE = 1.0
BLOCKING_BALL_SPEED = 1.0


def _keeper(env: ManagerBasedRlEnv, command_name: str) -> Keeper:
    """공과 판정 결과를 가진 객체를 찾는다."""
    return env.command_manager.get_term(command_name).keeper


def _once(env: ManagerBasedRlEnv, happened: torch.Tensor) -> torch.Tensor:
    """일이 일어난 step에만 주는 값. 가중치가 그대로 한 번의 점수가 된다.

    환경이 모든 보상에 step 시간을 곱하므로 미리 그 시간으로 나눈다.
    """
    return happened.float() / env.step_dt


# --- 한 번만 주는 보상 ----------------------------------------------------------------------


def goal_conceded(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """실점한 step에 한 번만 준다. 로봇이 밀어 넣은 공도 같다."""
    return _once(env, _keeper(env, command_name).conceded)


def ball_saved(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """막은 step에 한 번만 준다. 골대로 가던 공이 로봇에 닿은 뒤 0.2초 동안 골대로 가지 않게 된 때이다."""
    return _once(env, _keeper(env, command_name).save.saved)


def ball_trap(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """정면의 빠른 땅볼을 느리게 만든 정도(0~1). 닿고 0.3초 뒤에 한 번만 준다."""
    return _once(env, _keeper(env, command_name).stop.score)


def wrong_touch(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """멈춰 있거나 느린 공을 건드리고 걷어내지 못한 step에 한 번만 준다.

    오는 공을 막은 것과, 막은 공이 발에 닿아 멈춰 있는 것은 ``Keeper.wrong_touch``가 이미 뺐다.
    """
    return _once(env, _keeper(env, command_name).wrong_touch)


# --- 예측 통과점 가리기 ---------------------------------------------------------------------


def _blocker_points(asset: Entity) -> torch.Tensor:
    """막아도 되는 부위의 world 위치 ``(N, 부위 수, 3)``. 부위는 ``_BLOCKER_NAMES``의 순서이다.

    몸통은 충돌 박스의 중심이고 나머지는 body 원점이다.
    """
    # body 번호는 한 번만 찾아 로봇에 적어 둔다.
    ids = getattr(asset, "_keeper_blocker_ids", None)
    if ids is None:
        ids = asset.find_bodies(_BLOCKER_NAMES, preserve_order=True)[0]
        asset._keeper_blocker_ids = ids
    points = asset.data.body_link_pos_w[:, ids]
    trunk = _BLOCKER_NAMES.index("Trunk")
    up = torch.zeros_like(points[:, trunk])
    up[:, 2] = TRUNK_CENTER_HEIGHT
    # 몸통이 기울면 충돌 박스의 중심도 함께 움직인다.
    points[:, trunk] += quat_apply(asset.data.body_link_quat_w[:, ids[trunk]], up)
    return points


def _blocker_shares(arm_share: float) -> list[list[float]]:
    """높이 구분 ``[땅볼, 중간, 높은 공]``마다 부위가 받는 몫. 부위는 ``_BLOCKER_NAMES``의 순서이다."""
    allowed_by_class = (
        {"low": 1.0},
        {"mid": 1.0, "arm": arm_share},  # 중간 공은 몸통이 기본이고 팔은 일부만 받는다.
        {"head": 1.0, "arm": 1.0},
    )
    return [
        [allowed.get(group, 0.0) for group, names in BLOCKERS.items() for _ in names]
        for allowed in allowed_by_class
    ]


def intercept_cover(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sigma: float,
    arm_share: float,
) -> torch.Tensor:
    """예측 통과점을 막아도 되는 부위로 가린 정도 ``[0, 1]``. 이벤트 동안 통과점이 있을 때만 준다 [v1].

    통과점의 높이로 구분해서(0.3 m 아래는 땅볼, 0.9 m 아래는 중간, 그 위는 높은 공) 그 구분의 부위
    (``BLOCKERS``)마다 ``exp(-(거리 / sigma)^2)``를 구하고 가장 큰 값을 쓴다. 중간 공을 팔뚝이나
    손으로 가린 값에는 ``arm_share``를 곱한다. 몸통이 닿을 수 있으면 몸통을 옮기는 쪽이 점수가 높다.
    """
    keeper = _keeper(env, command_name)
    crossing = keeper.crossing
    points = _blocker_points(env.scene[asset_cfg.name])
    distance = torch.linalg.vector_norm(points - crossing.point_w.unsqueeze(1), dim=-1)
    cover = torch.exp(-torch.square(distance / sigma))
    mid_from, high_from = keeper.cfg.sampling.mid_height
    height_class = (crossing.height >= mid_from).long() + (crossing.height >= high_from).long()
    shares = cover.new_tensor(_blocker_shares(arm_share))[height_class]
    return torch.where(
        keeper.event_running & crossing.valid, (cover * shares).amax(dim=-1), 0.0
    )


# --- 걷어내기 -------------------------------------------------------------------------------


def ball_direction(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """공이 걷어낼 방향으로 나간 정도. 30도 안이면 1, 75도에서 0이고 그보다 틀리면 음수이다."""
    return _keeper(env, command_name).clear.direction_score


def ball_speed(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """걷어낸 공의 속도가 목표(5.0 m/s)에 가까운 정도. 방향 점수를 곱한 값이다."""
    return _keeper(env, command_name).clear.speed_score


def ball_strong(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """걷어낸 공의 속도(m/s)에 방향 점수를 곱한 값. 강하고 정확하게 걷어낼수록 크다."""
    return _keeper(env, command_name).clear.strong_score


def clear_time(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """공이 로봇에서 0.8 m 안에 있고 골문으로 오는 중이 아닌데 아직 걷어내지 못한 동안 1이다."""
    keeper = _keeper(env, command_name)
    waiting = keeper.event_running & ~keeper.clear.kicked
    return (waiting & keeper.ball_near & ~keeper.incoming).float()


def far_ball_approach(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """골문으로 오지 않는 0.8 m 밖의 공 쪽으로 다가가는 속도(m/s, 0 이상). 음수 가중치로 쓴다."""
    velocity = env.scene["robot"].data.root_link_lin_vel_w[:, :2]
    return _keeper(env, command_name).far_ball_approach(velocity)


# --- 점프 착지 ------------------------------------------------------------------------------


class JumpLandingPenalty:
    """발이 땅에 닿는 순간, 내려오던 속도가 ``limit``(m/s)을 넘은 만큼을 착지한 발마다 한 번 준다 [v1].

    닿은 것을 아는 step에는 발이 이미 땅에 눌려 느려져 있으므로 **닿기 직전 step의 하강 속도
    그대로**를 쓴다. 걷기의 착지 벌점처럼 부드럽게 기억한 값은 자유 낙하로 빨라지는 발을 약
    0.5 m/s 늦게 따라간다.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        """발마다 직전 step의 하강 속도와 접촉 여부를 준비한다."""
        del cfg
        self._feet = FeetLanding(env)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        sensor_name: str,
        threshold: float,
        limit: float,
    ) -> torch.Tensor:
        """이번 step에 땅에 닿은 발마다, 닿기 직전 step의 하강 속도가 ``limit``을 넘은 만큼을 더한다.

        한 번의 사건이므로 step 시간으로 나눈다. 가중치가 1 m/s 넘은 착지 한 번의 점수가 된다.
        ``asset_cfg``는 ``[왼발, 오른발]``이다.
        """
        landed = self._feet.landed(env, sensor_name, threshold)
        # 이번 step의 속도를 적기 전에 읽는다. 그래서 닿기 직전 step의 속도이다.
        over = (landed * (self._feet.last_falling_speed - limit).clamp_min(0.0)).sum(dim=-1)
        velocity = env.scene[asset_cfg.name].data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2]
        self._feet.remember(velocity)
        return over / env.step_dt

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """새 episode의 첫 접촉은 착지로 세지 않는다. 적어 둔 속도도 지운다."""
        self._feet.reset(env_ids)


# --- 걷기 보상을 끄는 조건(7.2절의 표) ------------------------------------------------------


def _crossing_above(env: ManagerBasedRlEnv, command_name: str, height: float) -> torch.Tensor:
    """이벤트 동안 공이 로봇 면을 ``height``(m) 이상으로 지나게 오고 있는가 ``(N,)``."""
    keeper = _keeper(env, command_name)
    crossing = keeper.crossing
    return keeper.event_running & crossing.valid & (crossing.height >= height)


def ground_ball_soon(
    env: ManagerBasedRlEnv, command_name: str, within_s: float = 1.0
) -> torch.Tensor:
    """땅볼(통과 높이 0.3 m 아래)이 로봇 면에 ``within_s``초 안에 오는가 ``(N,)``."""
    keeper = _keeper(env, command_name)
    low = keeper.crossing.height < keeper.cfg.sampling.mid_height[0]
    return keeper.event_running & low & (keeper.time_to_plane <= within_s)


def front_fast_soon(
    env: ManagerBasedRlEnv, command_name: str, within_s: float = 1.0
) -> torch.Tensor:
    """정면의 빠른 땅볼이 로봇 면에 ``within_s``초 안에 오는가 ``(N,)``."""
    keeper = _keeper(env, command_name)
    return keeper.event_running & keeper.front_fast & (keeper.time_to_plane <= within_s)


def upper_ball_coming(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """중간이나 높은 공(통과 높이 0.3 m 이상)이 오는 중인가 ``(N,)``. 팔을 써야 하는 동안이다."""
    mid_from = _keeper(env, command_name).cfg.sampling.mid_height[0]
    return _crossing_above(env, command_name, mid_from)


def high_ball_coming(
    env: ManagerBasedRlEnv, command_name: str, within_s: float = float("inf")
) -> torch.Tensor:
    """높은 공(통과 높이 0.9 m 이상)이 로봇 면에 ``within_s``초 안에 오는가 ``(N,)``."""
    keeper = _keeper(env, command_name)
    high = _crossing_above(env, command_name, keeper.cfg.sampling.mid_height[1])
    return high & (keeper.time_to_plane <= within_s)


def blocking_moment(
    env: ManagerBasedRlEnv, command_name: str, within_s: float = 0.6
) -> torch.Tensor:
    """공을 막는 순간인가 ``(N,)``. 그동안은 발을 들지 않아도 된다 [v1].

    공이 ``within_s``초 안에 로봇 면에 오거나, 로봇에서 1 m 안에서 1 m/s보다 빨리 움직일 때이다.
    거리와 속도는 모두 수평 성분이다.
    """
    keeper = _keeper(env, command_name)
    distance = torch.linalg.vector_norm(keeper.ball_b[:, :2], dim=-1)
    speed = torch.linalg.vector_norm(keeper.ball.velocity[:, :2], dim=-1)
    loose = (distance < BLOCKING_DISTANCE) & (speed > BLOCKING_BALL_SPEED)
    return (keeper.time_to_plane <= within_s) | loose
