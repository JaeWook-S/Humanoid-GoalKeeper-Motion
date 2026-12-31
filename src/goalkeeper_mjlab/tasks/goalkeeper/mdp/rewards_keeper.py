"""골키퍼 보상. 판정은 ``keeper_signal.py``가 하고, 여기서는 그 결과를 점수로 돌려준다.

값과 이유는 DESIGN.md 8.2절에 있고, 가중치는 ``config/k1/reward_cfgs.py``에 있다.

| 이름 | 내용 |
|---|---|
| ``goal_conceded``, ``ball_saved``, ``ball_trap``, ``wrong_touch`` | 일이 일어난 step에 한 번만 준다. |
| ``intercept_cover`` | 예측 통과점을 막아도 되는 부위로 가린 정도 |
| ``ball_direction``, ``ball_speed``, ``ball_strong`` | 걷어낸 공의 점수(v3의 킥 보상) |
| ``clear_time``, ``far_ball_approach`` | 가까운 공을 걷어내지 못한 시간, 먼 공 쪽으로 다가간 속도 |
| ``JumpLandingPenalty`` | 점프한 뒤 발을 세게 내려 디딘 만큼 |
| ``keeper_share``, ``upper_ball_coming``, ``high_ball_soon``, ``blocking_moment`` | 걷기 보상을 바꾸는 조건 |

한 번만 주는 보상과 걷어낸 공의 점수는 신호(``active``)로 가리지 않는다. 빠르게 튕겨 낸 공은 막음
판정이 이벤트가 끝나는 step에 나오고, 그때 신호는 이미 0이다.

맨 아래의 조건 함수는 걷기 보상(``rewards_body``, ``rewards_feet``, ``rewards_goal``)이 불러 쓰는
것이다. 그래서 이 파일은 그 세 파일을 import하지 않는다(서로를 import하게 된다). 걷기의 착지 벌점과
함께 쓰는 발 접촉과 착지 판단은 보상 파일들이 모두 가져다 쓸 수 있는 ``state.py``에 있다.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from .state import FeetLanding, terrain_height

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.reward_manager import RewardTermCfg

    from .keeper_signal import KeeperSignal

# [사용자] 막아도 되는 부위. 높이 구분에 맞는 부위로 가려야 ``intercept_cover``를 받는다. DESIGN.md 8.2절
BLOCKERS: dict[str, tuple[str, ...]] = {
    "low": ("left_foot_link", "right_foot_link", "Left_Shank", "Right_Shank"),  # 발, 정강이
    "mid": ("Trunk", "Left_Hip_Yaw", "Right_Hip_Yaw"),  # 몸통, 허벅지
    "arm": ("Left_Arm_3", "Right_Arm_3", "left_hand_link", "right_hand_link"),  # 팔뚝, 손
    "head": ("Head_2",),  # 머리
}
_BLOCKER_NAMES = tuple(name for names in BLOCKERS.values() for name in names)
# 몸통은 body 원점 대신 충돌 박스(k1.xml의 trunk_collision)의 중심을 쓴다. 원점에서 몸통의 위쪽으로 이만큼(m)
TRUNK_CENTER_HEIGHT = 0.1

# [제안] 공이 로봇에서 이 수평 거리(m) 안에서 이 수평 속도(m/s)보다 빨리 움직이면 막는 순간이다.
# 높이와 위아래 속도는 넣지 않는다. DESIGN.md 8.2절
BLOCKING_DISTANCE = 1.0
BLOCKING_BALL_SPEED = 1.0


def _keeper(env, command_name: str) -> KeeperSignal:
    """골키퍼 신호와 판정 결과를 가진 객체를 찾는다."""
    return env.command_manager.get_term(command_name).keeper


def _height_limits(keeper: KeeperSignal) -> tuple[float, float]:
    """예측 통과점의 높이 구분이 바뀌는 높이 ``(중간이 시작하는 높이, 높은 공이 시작하는 높이)``(m).

    이 아래면 땅볼, 그 사이면 중간, 그 위면 높은 공이다(DESIGN.md 8.1절의 0.3 m와 0.9 m). 발밑 땅에서
    잰 높이이다. 값은 여기에 따로 적지 않고, 이 신호가 슛을 만들 때 쓰는 설정(``shots.ShotCfg``)에서
    중간 슛과 높은 슛의 통과 높이가 시작하는 값을 읽는다. 그래서 만든 슛의 종류와 보상의 높이 구분이
    어긋나지 않는다.
    """
    shot = keeper.cfg.sampling.shot
    return shot.mid_height[0], shot.high_height[0]


def _once(env, happened: torch.Tensor) -> torch.Tensor:
    """일이 일어난 step에만 주는 값. 가중치가 그대로 한 번의 점수가 된다.

    환경이 모든 보상에 step 시간을 곱하므로 미리 그 시간으로 나눈다.
    """
    return happened.float() / env.step_dt


# --- 한 번만 주는 보상 ----------------------------------------------------------------------


def goal_conceded(env, command_name: str) -> torch.Tensor:
    """실점한 step에 한 번만 준다. 로봇이 밀어 넣은 공도 같다."""
    return _once(env, _keeper(env, command_name).conceded)


def ball_saved(env, command_name: str) -> torch.Tensor:
    """막은 step에 한 번만 준다. 골대로 가던 공이 로봇에 닿은 뒤 0.2초 동안 골대로 가지 않게 된 때이다."""
    return _once(env, _keeper(env, command_name).save.saved)


def ball_trap(env, command_name: str) -> torch.Tensor:
    """빠르게 오던 땅볼을 발 앞에 멈춘 step에 한 번만 준다."""
    return _once(env, _keeper(env, command_name).save.trapped)


def wrong_touch(env, command_name: str) -> torch.Tensor:
    """멈춰 있거나 느린 공을 건드리고 걷어내지 못한 step에 한 번만 준다.

    오는 공을 막은 것과, 막은 공이 발에 닿아 멈춰 있는 것은 ``keeper.wrong_touch``가 이미 뺐다.
    """
    return _once(env, _keeper(env, command_name).wrong_touch)


# --- 예측 통과점 가리기 ---------------------------------------------------------------------


def _blocker_points(env, asset: Entity, height_sensor: str) -> torch.Tensor:
    """막아도 되는 부위의 위치 ``(N, 부위 수, 3)``. 부위는 ``_BLOCKER_NAMES``의 순서이다.

    x와 y는 world이고, z는 예측 통과점과 같이 발밑 땅에서 잰 높이이다. 몸통은 충돌 박스의 중심이고
    나머지는 body 원점이다.
    """
    # body 번호는 한 번만 찾아 로봇에 적어 둔다.
    ids = getattr(asset, "_goalkeeper_blocker_ids", None)
    if ids is None:
        ids = asset.find_bodies(_BLOCKER_NAMES, preserve_order=True)[0]
        asset._goalkeeper_blocker_ids = ids
    points = asset.data.body_link_pos_w[:, ids]
    trunk = _BLOCKER_NAMES.index("Trunk")
    up = torch.zeros_like(points[:, trunk])
    up[:, 2] = TRUNK_CENTER_HEIGHT
    # 몸통이 기울면 충돌 박스의 중심도 함께 움직인다.
    points[:, trunk] += quat_apply(asset.data.body_link_quat_w[:, ids[trunk]], up)
    points[..., 2] -= terrain_height(env, SceneEntityCfg(height_sensor))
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
    env,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sigma: float = 0.2,
    arm_share: float = 0.5,
) -> torch.Tensor:
    """예측 통과점 ``P``를 막아도 되는 부위로 가린 정도 ``[0, 1]``. 신호가 1이고 ``P``가 있는 동안만 준다.

    ``P``의 높이로 구분해서(0.3 m 아래는 땅볼, 0.9 m 아래는 중간, 그 위는 높은 공) 그 구분의 부위
    (``BLOCKERS``)마다 ``exp(-(거리 / sigma)^2)``를 구하고 가장 큰 값을 쓴다. 두 경계는 슛 설정에서
    읽는다(``_height_limits``). 땅볼은 발과 정강이, 중간 공은 몸통과 허벅지, 높은 공은 머리와 팔뚝과
    손이다. 중간 공을 팔뚝이나 손으로 가린 값에는 ``arm_share``를 곱한다. 몸통이 닿을 수 있으면
    몸통을 옮기는 쪽이 점수가 높게 하려는 것이다. ``sigma`` 0.2 m와 ``arm_share`` 0.5는 [제안]이다.
    """
    keeper = _keeper(env, command_name)
    crossing = keeper.crossing
    points = _blocker_points(env, env.scene[asset_cfg.name], keeper.cfg.height_sensor)
    distance = torch.linalg.vector_norm(points - crossing.point_w.unsqueeze(1), dim=-1)
    cover = torch.exp(-torch.square(distance / sigma))
    # 높이 구분: 0은 땅볼, 1은 중간, 2는 높은 공
    mid_from, high_from = _height_limits(keeper)
    height_class = (crossing.height >= mid_from).long()
    height_class += (crossing.height >= high_from).long()
    shares = cover.new_tensor(_blocker_shares(arm_share))[height_class]
    return torch.where(keeper.active & crossing.valid, (cover * shares).amax(dim=-1), 0.0)


# --- 걷어내기 -------------------------------------------------------------------------------


def ball_direction(env, command_name: str) -> torch.Tensor:
    """공이 걷어낼 방향으로 나간 정도. 정확하면 1, 크게 틀리면 음수이다."""
    return _keeper(env, command_name).clear.direction_score


def ball_speed(env, command_name: str) -> torch.Tensor:
    """걷어낸 공의 속도가 목표(5.0 m/s)에 가까운 정도. 방향 점수를 곱한 값이다."""
    return _keeper(env, command_name).clear.speed_score


def ball_strong(env, command_name: str) -> torch.Tensor:
    """걷어낸 공의 속도(m/s)에 방향 점수를 곱한 값. 강하고 정확하게 걷어낼수록 크다."""
    return _keeper(env, command_name).clear.strong_score


def clear_time(env, command_name: str) -> torch.Tensor:
    """공이 로봇에서 1.5 m 안에 있는데 아직 걷어내지 못한 동안 1이다. 빨리 걷어낼수록 벌점이 작다."""
    keeper = _keeper(env, command_name)
    return (keeper.waiting & keeper.ball_near).float()


def far_ball_approach(env, command_name: str) -> torch.Tensor:
    """먼 공 쪽으로 다가가는 속도(m/s, 0 이상). 음수 가중치로 쓴다.

    공이 로봇에서 1.5 m보다 멀 때부터 커지고 2 m부터 전부 센다. 옆이나 골대 쪽으로 움직이는 것은
    0이다. 계산은 ``KeeperSignal.far_ball_approach``가 한다.
    """
    velocity = env.scene["robot"].data.root_link_lin_vel_w[:, :2]
    return _keeper(env, command_name).far_ball_approach(velocity)


# --- 점프 착지 ------------------------------------------------------------------------------


class JumpLandingPenalty:
    """발이 땅에 닿는 순간, 내려오던 속도가 ``limit``(m/s)을 넘은 만큼을 착지한 발마다 한 번 준다.

    점프한 뒤 쿵 내려 디디는 것을 줄인다. ``limit`` 2.0 m/s는 [제안]이고, 17 cm 점프의 착지는 약
    1.8 m/s여서 벌점이 없다(DESIGN.md 8.2절). 착지는 ``rewards_feet.LandingSpeedPenalty``와 같은
    것(``state.FeetLanding``)으로 찾는다: 땅에서 떨어져 있던 발이 닿은 step이 착지이고, 접촉의 기준도
    그래서 같다.

    속도는 걷기의 착지 벌점과 다르게 잰다. 닿은 것을 아는 step에는 발이 이미 땅에 눌려 느려져
    있으므로 **닿기 직전 step의 하강 속도 그대로**를 쓴다. 걷기처럼 부드럽게 기억한 값은 쓰지 않는다.
    그 값은 자유 낙하로 빨라지는 발을 약 0.5 m/s 늦게 따라가서, 2.6 m/s 착지부터 벌점이 시작됐다.
    직전 step의 값은 진짜 착지 속도보다 한 step만큼(0.2 m/s까지) 낮을 수 있다.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv) -> None:
        """발마다 직전 step의 하강 속도와 접촉 여부를 준비한다."""
        del cfg
        self._feet = FeetLanding(env)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        asset_cfg: SceneEntityCfg,
        sensor_name: str = "feet_ground",
        threshold: float = 1.0,
        limit: float = 2.0,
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


# --- 신호 1에서 걷기 보상을 바꾸는 조건 (DESIGN.md 8.2절의 표) ------------------------------


def keeper_share(env, command_name: str, share: float) -> torch.Tensor:
    """신호가 1이면 ``share``, 0이면 1이다. 신호 1에서 줄이는 걷기 보상에 곱한다."""
    return torch.where(_keeper(env, command_name).active, share, 1.0)


def upper_ball_coming(env, command_name: str) -> torch.Tensor:
    """신호 1에서 중간이나 높은 공이 오는 중인가 ``(N,)``. 팔을 써야 하는 동안이다.

    예측 통과점이 있고 그 높이가 중간 공이 시작하는 높이(0.3 m, ``_height_limits``) 이상일 때이다.
    """
    keeper = _keeper(env, command_name)
    crossing = keeper.crossing
    mid_from, _ = _height_limits(keeper)
    return keeper.active & crossing.valid & (crossing.height >= mid_from)


def high_ball_soon(env, command_name: str, within_s: float = 1.0) -> torch.Tensor:
    """신호 1에서 높은 공이 ``within_s``초 안에 오는가 ``(N,)``. 그때만 점프를 허용한다.

    예측 통과점의 높이가 높은 공이 시작하는 높이(0.9 m, ``_height_limits``) 이상이고 거기까지 남은
    시간이 ``within_s`` 이하일 때이다. 1초는 [제안]이다.
    """
    keeper = _keeper(env, command_name)
    crossing = keeper.crossing
    _, high_from = _height_limits(keeper)
    high = crossing.valid & (crossing.height >= high_from)
    return keeper.active & high & (crossing.time <= within_s)


def blocking_moment(env, command_name: str, within_s: float = 0.6) -> torch.Tensor:
    """신호 1에서 공을 막는 순간인가 ``(N,)``. 그동안은 발을 들지 않아도 된다.

    공이 ``within_s``초 안에 로봇 면에 오거나, 로봇에서 1 m 안에서 1 m/s보다 빨리 움직일 때이다.
    1 m는 로봇 중심에서 공 중심까지의 수평 거리이고 1 m/s는 공의 수평 속도이다(DESIGN.md 8.2절).
    공의 높이와 위아래 속도는 넣지 않으므로, 로봇 가까이에서 위아래로만 튀는 공은 막는 순간이
    아니다. ``ball_near``의 1.5 m도 같은 수평 거리이다. 0.6초도 [제안]이다.
    """
    keeper = _keeper(env, command_name)
    crossing = keeper.crossing
    arriving = crossing.valid & (crossing.time <= within_s)
    distance = torch.linalg.vector_norm(keeper.ball_b[:, :2], dim=-1)
    speed = torch.linalg.vector_norm(keeper.ball.velocity[:, :2], dim=-1)
    loose = (distance < BLOCKING_DISTANCE) & (speed > BLOCKING_BALL_SPEED)
    return keeper.active & (arriving | loose)
