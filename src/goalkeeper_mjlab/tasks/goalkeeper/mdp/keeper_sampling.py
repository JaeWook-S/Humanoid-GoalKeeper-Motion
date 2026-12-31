"""학습에서 줄 공 상황(이벤트)을 뽑는다: 골문과 홈, 공의 종류와 위치와 속도, 걷어낼 방향, 신호 시각.

실제로는 BT가 공 좌표와 걷어낼 방향을 주고 신호를 켠다. 여기서는 그 상황을 무작위로 만든다.
시뮬레이터가 필요 없는 계산이다. 값과 이유는 DESIGN.md 5.2절(목표), 5.3절(신호 규칙), 7.2절(골대),
7.3절(이벤트 종류), 7.4절(슛), 11.4절(단계)에 있다.

| 이름 | 역할 |
|---|---|
| ``sample_goal_mouth`` | episode를 시작할 때 로봇 뒤에 골문을 두고 홈을 정한다. |
| ``sample_events`` | 지금 단계의 비율로 이벤트 하나를 뽑는다. |
| ``sample_passing_balls`` | 신호 0인 채로 로봇 옆을 지나가는 공을 뽑는다. |
| ``sample_home_goals`` | 이벤트 사이에 돌아갈 홈 근처의 걷기 목표를 뽑는다. |
| ``goal_near_ball`` | 공 뒤쪽의 목표(신호 1에서 BT가 주는 목표 칸)를 만든다. |

위치와 방향은 world 기준이다. 공의 높이 z만 바닥에서 공 중심까지의 높이이고(``shots.py``와 같다),
로봇 발밑 땅의 높이는 공을 놓는 ``keeper_signal.py``가 더한다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import NamedTuple

import torch

from .goal_tracking import wrap_to_pi
from .keeper_levels import BallKind, KeeperProgress
from .shots import GoalMouth, ShotCfg, flight_velocity, ground_launch_speed, sample_shots

_ROLLING_SHARE = 0.5  # 가까운 공과 먼 공 가운데 구르는 공의 비율. DESIGN.md 7.3절의 "절반"
# 홈 쪽으로 당겨 넣은 공을 경계(홈 near_radius, 골라인 앞 반지름)에서 이만큼 안쪽에 둔다(m).
# 부동소수 오차로 경계 밖이 되지 않게 하는 여유이다.
_EDGE_SLACK = 1e-3


@dataclass
class KeeperSamplingCfg:
    """이벤트의 비율, 거리, 시간. 출처를 따로 적지 않은 값은 DESIGN.md의 [제안]이다."""

    # [v3] 신호가 켜진 뒤 이 시간(초) 안에 끝내지 못하면 실패로 센다. 켜지지 못한 채 지나면 세지 않고 끝낸다.
    time_limit_s: float = 8.0
    signal_off_s: tuple[float, float] = (0.0, 0.3)  # [v3] 걷어낸 것을 확인한 뒤 신호가 0이 되기까지
    cancel_share: float = 0.1  # [v3] 도중에 신호가 꺼지는 이벤트의 비율
    cancel_time_s: tuple[float, float] = (0.2, 4.0)  # 신호가 켜진 뒤 취소되는 때(초)
    cancel_stop_share: float = 0.5  # 이벤트가 끝난 뒤 0 0 0을 받는 비율. 나머지는 홈 근처로 걷는다.
    goal_behind: tuple[float, float] = (0.25, 0.45)  # [v3] BT가 주는 목표: 공 뒤쪽 이 거리(m)
    goal_side: float = 0.05  # 그 목표가 옆으로 벗어나는 최대 거리(m)
    # [제안] 걷어낼 방향은 골대 바깥 방향에서 이 각도 안이다.
    clear_spread: float = math.radians(60)
    t_on_s: tuple[float, float] = (1.0, 2.0)  # [제안] 공이 골라인까지 이 시간 안이면 신호가 켜진다.
    late_share: float = 0.1  # 늦게 켜지는 신호의 비율. 5단계부터(11.4절)
    late_t_on_s: tuple[float, float] = (0.4, 1.0)  # 늦게 켜지는 신호의 시간(초)
    near_radius: float = 1.5  # 홈에서 이 안의 공은 신호를 켠다
    near_speed: float = 0.5  # 가까운 공이 구르는 속도는 이보다 느리다(m/s).
    far_distance: tuple[float, float] = (2.0, 3.0)  # 먼 공을 놓는 곳: 홈에서의 거리(m)
    far_speed: tuple[float, float] = (0.5, 1.5)  # 먼 공이 골대 쪽으로 구르는 속도(m/s)
    # 로봇이 닿지 않은 공이 위협이 아닌 채로 이 시간(초)이 지나면 신호가 꺼진다.
    idle_off_s: tuple[float, float] = (2.0, 4.0)
    wide_margin: float = 0.3  # 공이 가는 길이 골문을 이보다 많이 벗어나면 빗나간 것이다(m).
    home_distance: tuple[float, float] = (0.3, 1.0)  # 홈: 골라인 중앙에서 앞으로 이 거리(m)
    home_radius: float = 0.6  # 이벤트 사이의 걷기 목표는 홈에서 이 안이다(m).
    home_heading: float = 0.3  # 그 목표가 골대 바깥 방향에서 벗어나는 최대 각도(rad)
    goal_yaw_spread: float = 0.35  # [제안] 시작할 때 골대 바깥 방향과 로봇 방향의 차이(약 20도)
    # 골문 폭 x 높이(m). 앞이 중형, 뒤가 대형이다. [사용자: booster_mjlab의 크기]
    goal_sizes: tuple[tuple[float, float], ...] = ((2.4, 1.6), (3.0, 2.0))
    large_goal_share: float = 0.3  # 대형 골문의 비율
    anywhere_share: float = 0.1  # 5단계부터. 골문 안 아무 곳으로 오는 슛
    bounce_share: float = 0.15  # 5단계부터. 중간 슛 가운데 한 번 튀는 슛의 비율
    # 한 번 튀는 슛이 땅에 닿는 곳: 로봇 앞 이 거리(m). 7.4절
    bounce_distance: tuple[float, float] = (0.5, 2.0)
    # [v3] 공이 지형 한 칸(20 x 20 m)의 중심에서 이보다 멀어지면 이벤트를 끝낸다(m). 5.3절 꺼짐 7
    patch_half_size: float = 10.0
    walking_share: float = 0.2  # 5단계부터. 걷는 중에 오는 슛
    passing_share: float = 0.1  # 5단계부터, 이벤트 사이. 신호 0인 채로 지나가는 공
    # 지나가는 공이 로봇 면을 지나는 곳: 로봇 중심에서 좌우로 이 거리(m) 안. 7.3절
    passing_reach: float = 1.0
    second_shot_s: tuple[float, float] = (1.0, 3.0)  # 5단계부터. 연속 슛이 오기까지(초)
    min_ball_gap: float = 0.3  # 공을 로봇 중심에서 이보다 가깝게 놓지 않는다
    shot: ShotCfg = field(default_factory=ShotCfg)


class SampledEvents(NamedTuple):
    """뽑은 이벤트. 위치와 방향은 world 기준이고 공의 z는 바닥에서 잰 높이이다."""

    kind: torch.Tensor  # (N,) BallKind
    ball_position: torch.Tensor  # (N, 3)
    ball_velocity: torch.Tensor  # (N, 3)
    direction: torch.Tensor  # (N,) 걷어낼 방향
    # (N, 2) 걷어낼 방향을 x로 하는 ``[뒤로 떨어진 거리, 왼쪽으로 벗어난 거리]``
    goal_offset: torch.Tensor
    t_on: torch.Tensor  # (N,) 슛의 신호가 켜지는 기준: 골라인까지 남은 시간(초)
    cancel_after_s: torch.Tensor  # (N,) 신호가 켜진 뒤 취소되는 때(초). 취소하지 않으면 inf
    side: torch.Tensor  # (N,) 성공률을 나누는 좌우. 왼쪽이 +1, 오른쪽이 -1
    speed: torch.Tensor  # (N,) 슛은 뽑은 도착 속도, 나머지는 공을 굴린 속도(m/s)


def _unit(angle: torch.Tensor) -> torch.Tensor:
    """각도(rad) ``(N,)``가 가리키는 단위 벡터 ``(N, 2)``."""
    return torch.stack((angle.cos(), angle.sin()), dim=-1)


def sample_goal_mouth(pose: torch.Tensor, cfg: KeeperSamplingCfg) -> tuple[GoalMouth, torch.Tensor]:
    """로봇마다 골문과 홈을 정한다. 골문과 홈 ``(N, 2)``를 돌려준다(DESIGN.md 7.2절).

    ``pose``는 로봇의 ``[x, y, yaw]``이다. 홈은 로봇이 서 있는 자리이고, 골대 바깥 방향은 로봇이 보는
    방향에서 ``±goal_yaw_spread`` 안이다. 골라인 중앙은 홈에서 바깥 방향의 반대쪽으로
    ``home_distance``만큼 떨어진 곳이다. ``large_goal_share``의 확률로 대형 골문이다.
    """
    count, device = len(pose), pose.device

    def uniform(low: float, high: float) -> torch.Tensor:
        """``[low, high)``에서 로봇마다 하나씩 뽑는다."""
        return torch.empty(count, device=device).uniform_(low, high)

    outward_yaw = wrap_to_pi(pose[:, 2] + cfg.goal_yaw_spread * uniform(-1.0, 1.0))
    home = pose[:, :2].clone()
    center = home - uniform(*cfg.home_distance).unsqueeze(-1) * _unit(outward_yaw)
    sizes = torch.tensor(cfg.goal_sizes, device=device)
    large = uniform(0.0, 1.0) < cfg.large_goal_share
    width, height = sizes[torch.where(large, len(sizes) - 1, 0)].unbind(-1)
    return GoalMouth(center, outward_yaw, width, height), home


def sample_events(
    pose: torch.Tensor,
    home: torch.Tensor,
    goal: GoalMouth,
    progress: KeeperProgress,
    radius: torch.Tensor,
    cfg: KeeperSamplingCfg,
) -> SampledEvents:
    """로봇마다 이벤트 하나를 뽑는다(DESIGN.md 7.3절, 7.4절, 11.4절).

    ``pose``는 로봇의 ``[x, y, yaw]``, ``home``과 ``goal``은 그 로봇의 홈과 골문, ``radius``는 공의
    반지름이다. 종류는 지금 단계의 비율로 뽑는다.

    - **가까운 공**: 로봇에서 ``level.near_distance``, 정면에서 ``±level.near_bearing``인 곳의 바닥에
      놓는다. 홈에서 ``near_radius`` 안이고 골라인 앞(공 중심이 골라인에서 반지름 이상 앞)이어야
      한다(``sample_near_spots``). 홈에서 그보다 먼 공은 위협 없음 규칙으로 신호가 꺼지고, 골라인 뒤의 공은
      경기에서 이미 죽은 공이다. 절반은 ``near_speed``보다 느리게 아무 방향으로 구른다. 1단계의 공은
      모두 멈춰 있다.
    - **먼 공**: 홈에서 골대 바깥 방향 ``±shot.bearing``(35도)으로 ``far_distance``인 곳에 놓는다.
      절반은 멈춰 있고 절반은 ``far_speed``로 골라인 중앙을 향해 구른다.
    - **슛**: 도착 속도를 ``progress.sample_speed``로 뽑고 ``sample_shots``로 만든다. 5단계부터
      (``level.real_match``) ``anywhere_share``는 골문 안 아무 곳으로 오고, 중간 슛의
      ``bounce_share``는 한 번 튀는 슛이다(``_aim_at_floor``). 높은 슛은 통과 높이가 뜻이어서 튀는
      슛으로 바꾸지 않는다.
    - 걷어낼 방향은 골대 바깥 방향에서 ``±clear_spread`` 안이다.
    - 슛의 신호가 켜지는 기준 ``t_on``은 ``t_on_s``에서 뽑는다. 5단계부터 ``late_share``는 늦게
      켜진다(``late_t_on_s``).
    - 좌우(``side``)는 슛이면 로봇 면에서 겨눈 쪽, 나머지는 로봇이 볼 때 공이 놓인 쪽이다. 놓인
      쪽은 아래의 밀어내기까지 끝난 마지막 자리로 정한다. 밀려난 가까운 공은 로봇의 반대쪽 옆으로
      넘어갈 수 있다.
    - 모든 공은 로봇 중심에서 ``min_ball_gap`` 이상 떨어뜨린다. 가까운 공은 골대 바깥 방향으로 밀어서
      골라인 앞에 그대로 둔다. 로봇이 홈 ``home_radius`` 안에 있으면 밀려난 공도 홈 ``near_radius``
      안이다(0.6 + 0.3 m). 이 규칙이 가장 나중이어서, 로봇이 홈 ``near_radius``의 경계에 서 있으면
      가까운 공이 그 밖으로 밀려날 수 있다. 이벤트는 로봇이 홈 근처에 있을 때 시작한다.
    """
    count, device = len(pose), pose.device
    level = progress.level
    robot_xy, yaw = pose[:, :2], pose[:, 2]

    def uniform(low: float, high: float) -> torch.Tensor:
        """``[low, high)``에서 로봇마다 하나씩 뽑는다."""
        return torch.empty(count, device=device).uniform_(low, high)

    def chance(share: float) -> torch.Tensor:
        """``share``의 확률로 True인 값을 로봇마다 하나씩 뽑는다."""
        return torch.rand(count, device=device) < share

    kind = progress.sample_kind(count, device)
    near = kind == BallKind.NEAR
    is_shot = (kind >= BallKind.GROUND) & (kind <= BallKind.HIGH)

    # 가까운 공: 로봇 기준으로, 홈 near_radius 안과 골라인 앞에 놓는다. 1단계의 공은 멈춰 있다(11.4절).
    near_xy = sample_near_spots(pose, home, goal, radius, level.near_distance, level.near_bearing, cfg)
    near_rolls = chance(_ROLLING_SHARE) & (progress.level_index > 0)
    near_speed = torch.where(near_rolls, cfg.near_speed * uniform(0.0, 1.0), 0.0)
    near_velocity = near_speed.unsqueeze(-1) * _unit(uniform(-math.pi, math.pi))

    # 먼 공: 홈 기준으로 놓는다. 구르는 공은 골라인 중앙을 향한다.
    far_xy = home + uniform(*cfg.far_distance).unsqueeze(-1) * _unit(
        goal.outward_yaw + cfg.shot.bearing * uniform(-1.0, 1.0)
    )
    far_speed = torch.where(chance(_ROLLING_SHARE), uniform(*cfg.far_speed), 0.0)
    to_goal = torch.nn.functional.normalize(goal.center - far_xy, dim=-1)
    far_velocity = far_speed.unsqueeze(-1) * to_goal

    flat = torch.where(near.unsqueeze(-1), near_xy, far_xy)
    flat_velocity = torch.where(near.unsqueeze(-1), near_velocity, far_velocity)
    position = torch.cat((flat, radius.unsqueeze(-1)), dim=-1)
    velocity = torch.cat((flat_velocity, torch.zeros_like(radius).unsqueeze(-1)), dim=-1)
    speed = torch.where(near, near_speed, far_speed)
    aimed = torch.zeros_like(speed)  # 슛이 로봇 면에서 겨눈 좌우(m). 왼쪽이 +

    # 슛: 5단계부터 늦게 켜지는 신호, 골문 안 아무 곳, 한 번 튀는 슛이 섞인다.
    late = chance(cfg.late_share) & level.real_match
    t_on = torch.where(late, uniform(*cfg.late_t_on_s), uniform(*cfg.t_on_s))
    anywhere = chance(cfg.anywhere_share) & level.real_match
    bounces = chance(cfg.bounce_share) & level.real_match & (kind == BallKind.MID)
    bounce_distance = uniform(*cfg.bounce_distance)
    arrival_speed = progress.sample_speed(kind)
    ids = is_shot.nonzero(as_tuple=False).flatten()
    if len(ids) > 0:
        shots = sample_shots(
            robot_xy[ids],
            GoalMouth(*(value[ids] for value in goal)),
            kind[ids],
            arrival_speed[ids],
            t_on[ids],
            level.reach_scale,
            anywhere[ids],
            radius[ids],
            cfg.shot,
        )
        floor_position, floor_velocity = _aim_at_floor(
            shots.position, shots.velocity, robot_xy[ids], radius[ids], bounce_distance[ids]
        )
        bounced = bounces[ids].unsqueeze(-1)
        position[ids] = torch.where(bounced, floor_position, shots.position)
        velocity[ids] = torch.where(bounced, floor_velocity, shots.velocity)
        speed[ids] = arrival_speed[ids]
        aimed[ids] = shots.lateral

    # 공이 로봇과 겹치지 않게 한다. 너무 가까운 공만 밀어내고, 로봇과 같은 자리이면 로봇의 앞으로 민다.
    offset = position[:, :2] - robot_xy
    gap = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
    toward = torch.where(gap > 1e-6, offset / gap.clamp_min(1e-6), _unit(yaw))
    pushed = robot_xy + toward * cfg.min_ball_gap
    # 가까운 공은 로봇에서 멀어지는 쪽이 아니라 골대 바깥 방향으로 민다. 골라인에서 더 멀어지기만 하므로
    # 골라인 앞에 놓은 공이 뒤로 넘어가지 않는다.
    outward = _unit(goal.outward_yaw)
    across = offset - (offset * outward).sum(dim=-1, keepdim=True) * outward
    out = (cfg.min_ball_gap**2 - across.square().sum(dim=-1, keepdim=True)).clamp_min(0.0).sqrt()
    pushed = torch.where(near.unsqueeze(-1), robot_xy + across + out * outward, pushed)
    position[:, :2] = torch.where(gap < cfg.min_ball_gap, pushed, position[:, :2])

    # 좌우: 가까운 공과 먼 공은 밀어내기까지 끝난 자리가 로봇의 어느 쪽인지로 정한다. 가까운 공은
    # 골대 바깥 방향으로 밀리므로, 밀기 전의 자리로 정하면 놓인 쪽과 다를 수 있다.
    placed = position[:, :2] - robot_xy
    placed_left = -yaw.sin() * placed[:, 0] + yaw.cos() * placed[:, 1]  # 로봇이 볼 때 왼쪽이 +
    lateral = torch.where(is_shot, aimed, placed_left)

    cancelled = chance(cfg.cancel_share)
    return SampledEvents(
        kind=kind,
        ball_position=position,
        ball_velocity=velocity,
        direction=wrap_to_pi(goal.outward_yaw + cfg.clear_spread * uniform(-1.0, 1.0)),
        goal_offset=torch.stack(
            (uniform(*cfg.goal_behind), cfg.goal_side * uniform(-1.0, 1.0)), dim=-1
        ),
        t_on=t_on,
        cancel_after_s=torch.where(cancelled, uniform(*cfg.cancel_time_s), math.inf),
        side=torch.where(lateral >= 0.0, 1.0, -1.0),
        speed=speed,
    )


def sample_near_spots(
    pose: torch.Tensor,
    home: torch.Tensor,
    goal: GoalMouth,
    radius: torch.Tensor,
    distance: tuple[float, float],
    bearing: float,
    cfg: KeeperSamplingCfg,
) -> torch.Tensor:
    """가까운 공을 놓을 자리 ``(N, 2)``(world): 로봇 기준으로 뽑되 홈 근처이고 골라인 앞이다.

    로봇(``pose``의 ``[x, y, yaw]``)에서 거리 ``distance``, 정면에서 ``±bearing``인 후보를 로봇마다
    ``cfg.shot.tries``(16)개 만들어, 아래 두 조건에 모두 맞는 첫 후보를 쓴다(DESIGN.md 5.3절).

    - 홈(``home``)에서 ``near_radius`` 안이다. 그 밖의 공은 위협 없음 규칙으로 신호가 꺼진다.
    - 골라인 앞이다: 공 중심이 골라인(``goal``)에서 골대 바깥 방향으로 공의 반지름 ``radius`` 이상
      앞에 있다. 공 전체가 골라인 앞이라는 뜻이다. 골라인 뒤의 공은 경기에서 이미 죽은 공이다.

    맞는 후보가 없으면 첫 후보를 홈 쪽으로 당겨 두 조건의 바로 안쪽에 넣는다. 홈은 골라인에서
    ``home_distance``(0.3 m 이상) 앞이어서 홈 쪽으로 당기면 두 조건이 함께 맞는다. 로봇이 홈 근처에
    있으면 거의 언제나 맞는 후보가 있다.
    """
    count, tries = len(pose), cfg.shot.tries
    low, high = distance
    reach = torch.empty(count, tries, device=pose.device).uniform_(low, high)
    turn = bearing * torch.empty(count, tries, device=pose.device).uniform_(-1.0, 1.0)
    spots = pose[:, None, :2] + reach.unsqueeze(-1) * _unit(pose[:, 2:3] + turn)
    outward = _unit(goal.outward_yaw)
    # 골라인에서 골대 바깥 방향으로 떨어진 거리(m). 음수이면 골라인 뒤이다.
    ahead = ((spots - goal.center.unsqueeze(1)) * outward.unsqueeze(1)).sum(dim=-1)
    near_home = torch.linalg.vector_norm(spots - home.unsqueeze(1), dim=-1) <= cfg.near_radius
    fits = near_home & (ahead >= radius.unsqueeze(-1))
    first = fits.float().argmax(dim=-1)  # 맞는 후보가 없으면 0이다.
    rows = torch.arange(count, device=pose.device)
    spot, ahead = spots[rows, first], ahead[rows, first]

    # 홈 쪽으로 당긴다: 홈에서 near_radius 바로 안까지, 그리고 골라인 앞 반지름 바로 위까지.
    from_home = spot - home
    far = torch.linalg.vector_norm(from_home, dim=-1)
    into_circle = (cfg.near_radius - _EDGE_SLACK) / far.clamp_min(1e-6)
    line = radius + _EDGE_SLACK
    home_ahead = ((home - goal.center) * outward).sum(dim=-1)
    over_line = (home_ahead - line) / (home_ahead - ahead).clamp_min(1e-6)
    keep = torch.minimum(into_circle, torch.where(ahead < line, over_line, 1.0)).clamp(0.0, 1.0)
    pulled = home + from_home * keep.unsqueeze(-1)
    return torch.where(fits.any(dim=-1, keepdim=True), spot, pulled)


def _aim_at_floor(
    position: torch.Tensor,
    velocity: torch.Tensor,
    robot_xy: torch.Tensor,
    radius: torch.Tensor,
    bounce_distance: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """뜬 슛을 로봇 앞 ``bounce_distance``(m)의 바닥에 떨어져 한 번 튀는 슛으로 바꾼다(DESIGN.md 7.4절).

    ``position``과 ``velocity``는 ``sample_shots``가 만든 뜬 슛 ``(N, 3)``이고, 바꾼 위치와 속도를
    돌려준다. 수평으로 가는 길과 수평 속도, 출발 높이는 그대로 둔다. 출발 위치를 그 길을 따라
    ``bounce_distance``만큼 뒤로 옮기고, 원래 슛이 로봇 면에 닿던 시간에 바닥에 닿도록 수직 속도를
    다시 정한다. 통과 높이는 정하지 않는다.

    로봇 면에는 원래 슛보다 늦게 닿으므로, 원래 슛에서 뽑은 좌우는 막을 수 있는 범위 안에 그대로
    있다. 가는 길이 같아서 골문 안으로 가는 것도 그대로이다.
    """
    flat = velocity[:, :2]
    speed = torch.linalg.vector_norm(flat, dim=-1)
    heading = flat / speed.clamp_min(1e-6).unsqueeze(-1)
    to_plane = ((robot_xy - position[:, :2]) * heading).sum(dim=-1)  # 로봇 면까지 가는 거리
    flight_time = to_plane / speed.clamp_min(1e-6)
    start = position[:, :2] - bounce_distance.unsqueeze(-1) * heading
    _, climb = flight_velocity(speed, flight_time.clamp_min(1e-6), position[:, 2], radius)
    return (
        torch.cat((start, position[:, 2:]), dim=-1),
        torch.cat((flat, climb.unsqueeze(-1)), dim=-1),
    )


def sample_passing_balls(
    pose: torch.Tensor,
    goal: GoalMouth,
    progress: KeeperProgress,
    radius: torch.Tensor,
    cfg: KeeperSamplingCfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    """신호 0인 채로 로봇 옆을 지나가는 공의 위치와 속도 ``(N, 3)``를 뽑는다(DESIGN.md 7.3절).

    ``pose``는 로봇의 ``[x, y, yaw]``, ``goal``은 그 로봇의 골문, ``radius``는 공의 반지름이다.
    땅볼 슛을 만드는 방법(7.4절)을 그대로 쓴다. 공은 골대 바깥 방향에서 ``±shot.bearing`` 안의
    방향에서 오고, 로봇 면에서 ``shot.ground_distance``만큼 떨어진 곳에서 출발하며, 로봇 면에서의
    속도는 땅볼 슛의 속도 상한으로 뽑는다(``progress.sample_speed``).

    슛과 다른 것은 좌우뿐이다. 막을 수 있는 범위 대신 로봇 면에서 로봇 중심의 좌우
    ``passing_reach``(1 m) 안을 고르게 뽑고, 골문 안으로 가는지는 보지 않는다. 이벤트가 아니어서
    신호를 켜지 않고 성공률에도 넣지 않는다. 공을 놓는 것은 ``KeeperSignal.pass_by``가 한다.
    """
    count, device = len(pose), pose.device

    def uniform(low: float, high: float) -> torch.Tensor:
        """``[low, high)``에서 로봇마다 하나씩 뽑는다."""
        return torch.empty(count, device=device).uniform_(low, high)

    kind = torch.full((count,), int(BallKind.GROUND), dtype=torch.long, device=device)
    arrival_speed = progress.sample_speed(kind)
    distance = uniform(*cfg.shot.ground_distance)
    heading = -_unit(goal.outward_yaw + cfg.shot.bearing * uniform(-1.0, 1.0))  # 공이 가는 방향
    left = torch.stack((heading[:, 1], -heading[:, 0]), dim=-1)  # 공을 마주 본 로봇의 왼쪽
    lateral = cfg.passing_reach * uniform(-1.0, 1.0)
    start = pose[:, :2] + lateral.unsqueeze(-1) * left - distance.unsqueeze(-1) * heading
    launch_speed = ground_launch_speed(arrival_speed, distance)
    position = torch.cat((start, radius.unsqueeze(-1)), dim=-1)
    velocity = torch.cat(
        (launch_speed.unsqueeze(-1) * heading, torch.zeros_like(radius).unsqueeze(-1)), dim=-1
    )
    return position, velocity


def sample_home_goals(
    pose: torch.Tensor, home: torch.Tensor, goal: GoalMouth, cfg: KeeperSamplingCfg
) -> torch.Tensor:
    """이벤트 사이에 돌아갈 홈 근처의 걷기 목표 ``[x, y, theta]``(world)를 로봇마다 하나 뽑는다.

    위치는 홈에서 ``home_radius`` 안의 한 점을 넓이에 고르게 뽑고, 방향은 골대 바깥 방향에서
    ``±home_heading`` 안이다(DESIGN.md 5.3절, 11.3절). 목표는 로봇이 지금 어디에 있든 홈 기준이어서
    ``pose``(로봇의 ``[x, y, yaw]``)는 쓰지 않는다. 다른 뽑기 함수와 인자를 맞춘 것이다.
    """
    count, device = len(home), home.device

    def uniform(low: float, high: float) -> torch.Tensor:
        """``[low, high)``에서 로봇마다 하나씩 뽑는다."""
        return torch.empty(count, device=device).uniform_(low, high)

    distance = cfg.home_radius * uniform(0.0, 1.0).sqrt()
    xy = home + distance.unsqueeze(-1) * _unit(uniform(-math.pi, math.pi))
    theta = wrap_to_pi(goal.outward_yaw + cfg.home_heading * uniform(-1.0, 1.0))
    return torch.cat((xy, theta.unsqueeze(-1)), dim=-1)


def goal_near_ball(
    ball: torch.Tensor, direction: torch.Tensor, goal_offset: torch.Tensor
) -> torch.Tensor:
    """공과 걷어낼 방향으로 목표 ``[x, y, theta]``를 만든다 [v3]. ``ball``과 같은 좌표계를 쓴다.

    ``ball``은 공의 ``[x, y]``이다. 목표는 걷어낼 방향의 반대쪽으로 ``goal_offset``의 첫 값만큼,
    왼쪽으로 둘째 값만큼 떨어진 곳이고 방향은 걷어낼 방향이다(DESIGN.md 5.2절).
    """
    cos, sin = torch.cos(direction), torch.sin(direction)
    behind, side = goal_offset.unbind(-1)
    x = ball[:, 0] - behind * cos - side * sin
    y = ball[:, 1] - behind * sin + side * cos
    return torch.stack((x, y, direction), dim=-1)
