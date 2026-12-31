"""목표를 정책 입력으로 바꾸는 계산: 오차, 흔들림, 필터, 도착 판단, 기준 속도.

시뮬레이터가 필요 없는 계산만 모았다. 배포할 때도 ``GoalFilter`` → ``body_error`` →
``ArrivalSwitch`` → ``limit_distance`` 순서로 똑같이 계산해야 한다. 값은 position_walk와 같다.

환경별 상태를 갖는 클래스의 ``update``/``observe``는 ``dt``(환경별 경과 시간)와 ``fresh``(이번에
새 목표를 받은 환경)를 받는다. ``dt == 0``이고 ``fresh``가 아닌 환경의 상태는 바뀌지 않으므로,
일부 환경만 reset해도 나머지 환경에 영향이 없다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


def wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """각도를 ``[-pi, pi)`` 범위로 바꾼다."""
    return (angle + torch.pi) % (2.0 * torch.pi) - torch.pi


def body_error(goal_w: torch.Tensor, pose_w: torch.Tensor) -> torch.Tensor:
    """목표와 현재 위치의 차이를 로봇 기준 오차로 바꾼다.

    입력은 world 기준 ``[x, y, theta]``이고, 출력은 로봇 앞쪽을 x, 왼쪽을 y로 하는
    ``[ex, ey, e_theta]``이다. 예: 로봇 (-1, 0, 0), 목표 (3, 0, 0)이면 (4, 0, 0).
    """
    delta = goal_w[:, :2] - pose_w[:, :2]
    cos, sin = torch.cos(pose_w[:, 2]), torch.sin(pose_w[:, 2])
    return torch.stack(
        (
            cos * delta[:, 0] + sin * delta[:, 1],
            -sin * delta[:, 0] + cos * delta[:, 1],
            wrap_to_pi(goal_w[:, 2] - pose_w[:, 2]),
        ),
        dim=-1,
    )


def limit_distance(error: torch.Tensor, max_distance: float) -> torch.Tensor:
    """오차의 방향과 각도는 그대로 두고 거리만 ``max_distance`` 이하로 줄인다."""
    distance = torch.linalg.vector_norm(error[:, :2], dim=-1, keepdim=True)
    scale = (max_distance / distance.clamp_min(1e-6)).clamp_max(1.0)
    return torch.cat((error[:, :2] * scale, error[:, 2:]), dim=-1)


# 보상이 "지금 얼마나 빨리 걸어야 하는가"를 볼 때 쓰는 값. 정책 입력에는 넣지 않는다.
# position_walk 길잡이의 비례항(kp 4)과 속도 한계를 그대로 쓴다.
DESIRED_VELOCITY_GAIN = 4.0
DESIRED_VELOCITY_LOWER = (-1.0, -1.0, -1.5)  # vx, vy (m/s), yaw rate (rad/s)
DESIRED_VELOCITY_UPPER = (1.5, 1.0, 1.5)


def desired_velocity(error: torch.Tensor, arrived: torch.Tensor) -> torch.Tensor:
    """남은 오차로 기준 속도 ``[vx, vy, yaw_rate]``를 만든다. 도착했으면 0이다.

    B-Human의 속도 명령 자리를 대신한다. feet_swing을 빠를 때 줄이거나, 걸을 때만 발 간격을
    보는 보상이 이 크기를 쓴다.
    """
    lower, upper = error.new_tensor(DESIRED_VELOCITY_LOWER), error.new_tensor(DESIRED_VELOCITY_UPPER)
    velocity = torch.clamp(DESIRED_VELOCITY_GAIN * error, lower, upper)
    return torch.where(arrived.unsqueeze(-1), 0.0, velocity)


@dataclass
class GoalNoiseCfg:
    """정책이 보는 목표의 흔들림 크기. position_walk와 같은 값이다.

    값이 두 개인 항목은 ``(상수, 거리 1 m당 증가량)``이며 단위는 m이다.
    """

    scale_range: tuple[float, float] = (0.0, 2.0)  # 목표마다 뽑는 전체 배율
    bias: tuple[float, float] = (0.05, 0.05)  # 한쪽으로 치우친 오차의 최대 크기
    jitter: tuple[float, float] = (0.015, 0.01)  # 갱신마다 달라지는 떨림의 표준편차
    sway: tuple[float, float] = (0.02, 0.02)  # 걸음에 맞춰 흔들리는 최대 진폭
    heading_bias: float = 0.03
    heading_jitter: float = 0.03
    refresh_s: float = 0.04  # 목표 갱신 주기. 사이에는 직전 값을 유지한다.
    distance_cap: float = 10.0  # 이보다 멀어도 흔들림은 더 커지지 않는다.


class GoalNoise:
    """정책이 보는 목표에 치우침, 떨림, 걸음 흔들림을 더한다.

    로봇 위치 추정이 틀리는 것도 오차 입력에는 목표가 옮겨진 것과 같으므로 여기서 함께
    다룬다. reward와 critic은 이 값을 쓰지 않는다.
    """

    def __init__(self, num_envs: int, device: str, cfg: GoalNoiseCfg) -> None:
        """환경별 흔들림 상태를 0으로 만든다."""
        self.cfg = cfg
        self._scale = torch.zeros(num_envs, 1, device=device)
        self._bias = torch.zeros(num_envs, 3, device=device)
        self._sway_direction = torch.zeros(num_envs, 2, device=device)
        self._sway_phase = torch.zeros(num_envs, device=device)
        self._held = torch.zeros(num_envs, 3, device=device)
        self._since_refresh = torch.zeros(num_envs, device=device)

    def resample(self, env_ids: torch.Tensor) -> None:
        """새 목표를 받은 환경의 배율, 치우침 방향, 걸음 흔들림 방향과 위상을 다시 뽑는다."""
        count = len(env_ids)
        self._scale[env_ids] = self._scale.new_empty(count, 1).uniform_(*self.cfg.scale_range)
        self._bias[env_ids] = self._bias.new_empty(count, 3).uniform_(-1.0, 1.0)
        angle = self._sway_phase.new_empty(count).uniform_(-math.pi, math.pi)
        amplitude = torch.rand_like(angle)
        self._sway_direction[env_ids] = torch.stack(
            (amplitude * torch.cos(angle), amplitude * torch.sin(angle)), dim=-1
        )
        self._sway_phase[env_ids] = torch.rand_like(angle)

    def clear_bias(self, env_ids: torch.Tensor) -> None:
        """치우침을 없앤다. 0 0 0은 로봇이 있다고 믿는 바로 그 자리가 목표라서 치우칠 수 없다."""
        self._bias[env_ids] = 0.0

    def observe(
        self,
        goal_w: torch.Tensor,
        distance: torch.Tensor,
        gait_phase: torch.Tensor,
        walking: torch.Tensor,
        dt: torch.Tensor,
        fresh: torch.Tensor,
    ) -> torch.Tensor:
        """흔들린 목표 ``[x, y, theta]``를 돌려준다. 갱신 주기 사이에는 직전 값을 유지한다.

        ``distance``가 클수록 크게 흔들리고, 걸음 흔들림은 ``walking``인 환경에만 있다.
        """
        cfg = self.cfg
        self._since_refresh += dt
        refresh = fresh | (self._since_refresh >= cfg.refresh_s - 1e-6)
        distance = distance.clamp_max(cfg.distance_cap).unsqueeze(-1)

        def size(term: tuple[float, float]) -> torch.Tensor:
            """``상수 + 증가량 * 거리``로 현재 거리의 흔들림 크기를 계산한다."""
            return term[0] + term[1] * distance

        wave = torch.sin(2.0 * torch.pi * (gait_phase + self._sway_phase)) * walking
        offset_xy = (
            size(cfg.bias) * self._bias[:, :2]
            + size(cfg.jitter) * torch.randn_like(self._sway_direction)
            + size(cfg.sway) * self._sway_direction * wave.unsqueeze(-1)
        )
        offset_heading = cfg.heading_bias * self._bias[
            :, 2:
        ] + cfg.heading_jitter * torch.randn_like(self._scale)
        noisy = goal_w + self._scale * torch.cat((offset_xy, offset_heading), dim=-1)
        self._held = torch.where(refresh.unsqueeze(-1), noisy, self._held)
        self._since_refresh = torch.where(refresh, 0.0, self._since_refresh)
        return self._held


class GoalFilter:
    """흔들리는 목표를 부드럽게 만든다. 배포할 때도 오차를 구하기 전에 똑같이 쓴다."""

    def __init__(
        self,
        num_envs: int,
        device: str,
        time_constant: float = 0.2,
        jump_distance: float = 0.5,
    ) -> None:
        """시정수와, 실제로 목표가 옮겨졌다고 볼 거리(m)를 저장한다. position_walk와 같은 값."""
        self.time_constant = time_constant
        self.jump_distance = jump_distance
        self._goal = torch.zeros(num_envs, 3, device=device)

    def update(
        self, observed_goal: torch.Tensor, dt: torch.Tensor, fresh: torch.Tensor
    ) -> torch.Tensor:
        """1차 저역 필터를 한 번 적용한 목표를 돌려준다.

        새 목표이거나 ``jump_distance`` 이상 떨어지면 늦추지 않고 바로 새 값에서 시작한다.
        각도는 가까운 쪽으로 돌도록 차이를 wrap해서 필터링한다.
        """
        change = observed_goal - self._goal
        change[:, 2] = wrap_to_pi(change[:, 2])
        jumped = torch.linalg.vector_norm(change[:, :2], dim=-1) > self.jump_distance
        smoothed = self._goal + change * (dt / (self.time_constant + dt)).unsqueeze(-1)
        smoothed[:, 2] = wrap_to_pi(smoothed[:, 2])
        restart = fresh | (jumped & (dt > 0))
        self._goal = torch.where(restart.unsqueeze(-1), observed_goal, smoothed)
        return self._goal


@dataclass
class ArrivalCfg:
    """도착과 재출발 기준. position_walk와 같고, 배포 코드도 같은 값을 쓴다."""

    enter_distance: float = 0.05
    exit_distance: float = 0.15
    enter_heading: float = 0.12
    exit_heading: float = 0.25
    exit_delay_s: float = 0.3


class ArrivalSwitch:
    """허용 오차 안에 들어오면 멈추고, 확실히 벗어났을 때만 다시 걷게 한다.

    정책은 직전 상태를 기억하지 못하므로, 흔들리는 오차 때문에 멈춤과 걷기를 반복하지
    않도록 이 스위치가 대신 기억한다. 배포할 때도 똑같이 쓴다.
    """

    def __init__(self, num_envs: int, device: str, cfg: ArrivalCfg) -> None:
        """모든 환경을 걷는 상태로 시작한다."""
        self.cfg = cfg
        self.arrived = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._outside_s = torch.zeros(num_envs, device=device)

    def update(self, error: torch.Tensor, dt: torch.Tensor, fresh: torch.Tensor) -> torch.Tensor:
        """현재 오차로 도착 상태를 갱신해 돌려준다.

        거리와 각도가 모두 진입 기준 안이면 도착이다. 도착한 뒤에는 해제 기준을
        ``exit_delay_s`` 동안 계속 벗어나야 다시 걷는다. 새 목표를 받으면 즉시 다시 판단한다.
        """
        cfg = self.cfg
        distance = torch.linalg.vector_norm(error[:, :2], dim=-1)
        heading = error[:, 2].abs()
        inside = (distance < cfg.enter_distance) & (heading < cfg.enter_heading)
        outside = (distance > cfg.exit_distance) | (heading > cfg.exit_heading)
        previous = self.arrived & ~fresh
        active = (dt > 0) | fresh
        outside_s = torch.where(previous & outside, self._outside_s + dt, 0.0)
        leave = outside_s >= cfg.exit_delay_s - 1e-6
        arrived = torch.where(previous, ~leave, inside)
        self._outside_s = torch.where(active, outside_s, self._outside_s)
        self.arrived = torch.where(active, arrived, self.arrived)
        return self.arrived

    def keep_walking(self, kicking: torch.Tensor) -> torch.Tensor:
        """킥 신호가 1인 로봇은 목표에 닿아도 멈추지 않고 계속 발을 구르게 한다."""
        self.arrived = self.arrived & ~kicking
        return self.arrived
