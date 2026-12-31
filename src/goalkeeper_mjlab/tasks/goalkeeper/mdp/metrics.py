"""학습 중에 걷기가 나빠지는지 보려고 재는 값(DESIGN.md 9.3절 [제안]).

한 번에 학습하므로 서 있는 자세와 착지를 학습 도중에 볼 수 있어야 한다. ``WalkMetrics``가 로봇마다
더해 두었다가, episode가 끝날 때 명령(``goal_command.py``의 ``WalkGoalCommand.reset``)이 평균을 꺼내
로그로 돌려준다. MJLab이 ``Metrics/motion/<이름>``으로 tensorboard에 남긴다.

| 이름 | 뜻 | 평균하는 기준 |
|---|---|---|
| ``stand_height_m`` | 서 있을 때 발밑 땅에서 잰 몸통 높이(m) | 서 있은 시간 |
| ``stand_yaw_rate_deg_s`` | 서 있을 때 몸통 yaw 각속도의 크기(도/초). 좌우 흔들림까지 들어간다 | 서 있은 시간 |
| ``stand_yaw_drift_deg_s`` | 서 있는 동안 한쪽으로 돈 속도(도/초). 흔들림은 상쇄된다 | 서 있은 시간 |
| ``landing_speed_m_s`` | 발이 닿기 직전 step의 하강 속도(m/s) | 착지 횟수 |
| ``landing_foot_yaw_deg`` | 닿은 step에 발이 몸통에서 돌아가 있는 각도의 크기(도) | 착지 횟수 |

회전 속도를 둘 남기는 이유: ``stand_yaw_rate_deg_s``는 각속도의 크기를 평균하므로 좌우로 흔들리는
것까지 들어가서(29999의 학습 조건 실측 초당 10~27도), 천천히 한쪽으로 도는 것(DESIGN.md 9.2절)은
보이지 않는다. ``stand_yaw_drift_deg_s``는 서 있는 동안의 yaw 각속도 x dt를 로봇마다 부호 그대로 더해
두고, 꺼낼 때 ``sum(|로봇별 합|) / 서 있은 시간의 합``으로 낸다. 한 로봇 안에서는 좌우가 상쇄되고,
로봇끼리는 상쇄하지 않는다(왼쪽으로 돈 로봇과 오른쪽으로 돈 로봇은 둘 다 돈 것이다).

값을 읽는 일(서 있는지, 높이, 착지 찾기)은 명령이 한다. 이 파일은 받은 값을 더하고 평균만 낸다.
"""

from __future__ import annotations

import math

import torch


class WalkMetrics:
    """서 있는 높이와 회전, 착지 속도와 발 각도를 재서 episode마다 평균을 낸다."""

    def __init__(self, num_envs: int, device: str) -> None:
        """로봇마다 더해 둘 값을 0으로 준비한다."""

        def zeros() -> torch.Tensor:
            """로봇마다 하나씩인 0."""
            return torch.zeros(num_envs, device=device)

        self._stand_s = zeros()  # 서 있은 시간(초)
        self._height_s = zeros()  # 몸통 높이 x 서 있은 시간(m·s)
        self._turned = zeros()  # yaw 각속도의 크기 x 서 있은 시간(rad)
        self._drifted = zeros()  # yaw 각속도 x 서 있은 시간을 부호 그대로 더한 합(rad, 왼쪽이 +)
        self._landings = zeros()  # 착지 횟수(두 발을 따로 센다)
        self._landing_speed = zeros()  # 착지 속도의 합(m/s)
        self._landing_yaw = zeros()  # 착지한 발 각도 크기의 합(rad)

    def update(
        self,
        *,
        standing: torch.Tensor,
        base_height: torch.Tensor,
        yaw_rate: torch.Tensor,
        landed: torch.Tensor,
        landing_speed: torch.Tensor,
        foot_yaw: torch.Tensor,
        dt: torch.Tensor,
    ) -> None:
        """한 step의 값을 더한다. step마다 한 번만 부른다.

        ``standing``(서 있는가), ``base_height``(m), ``yaw_rate``(rad/s), ``dt``(초)는 ``(N,)``이고,
        ``landed``(이번 step에 닿은 발), ``landing_speed``(m/s), ``foot_yaw``(rad)는 ``[왼발, 오른발]``
        ``(N, 2)``이다. 높이와 회전은 서 있는 로봇의 것만, 착지 속도와 발 각도는 닿은 발의 것만 읽는다.
        회전은 두 가지로 더한다: 방향을 보지 않은 크기와, 부호를 그대로 둔 값(한쪽으로 돈 각도)이다.
        발 각도는 크기만 더한다. ``dt``가 0인 로봇에는 아무것도 더하지 않는다.
        """
        stood = torch.where(standing, dt, 0.0)
        self._stand_s += stood
        self._height_s += torch.where(standing, base_height, 0.0) * stood
        self._turned += torch.where(standing, yaw_rate.abs(), 0.0) * stood
        self._drifted += torch.where(standing, yaw_rate, 0.0) * stood
        counted = landed & (dt > 0).unsqueeze(-1)
        self._landings += counted.sum(dim=-1)
        self._landing_speed += torch.where(counted, landing_speed, 0.0).sum(dim=-1)
        self._landing_yaw += torch.where(counted, foot_yaw.abs(), 0.0).sum(dim=-1)

    def pop(self, env_ids: torch.Tensor) -> dict[str, float]:
        """``env_ids`` 로봇들의 평균을 돌려주고 그 로봇들의 값을 지운다.

        높이와 회전 속도는 그 로봇들이 서 있은 시간을 모두 합쳐서, 착지 속도와 발 각도는 그 로봇들의
        착지를 모두 합쳐서 평균한다. 한쪽으로 돈 속도(``stand_yaw_drift_deg_s``)는 로봇마다 부호
        그대로 더해 둔 각도의 크기를 낸 뒤에 합쳐서, 서 있은 시간의 합으로 나눈다(로봇끼리는 상쇄하지
        않는다). 잰 것이 없는 값은 키를 넣지 않는다: 서 있은 적이 없으면 ``stand_*`` 셋이, 착지가
        없었으면 ``landing_*`` 둘이 없다. 0을 넣으면 RSL-RL의 logger가 그 0까지 평균해서 값이 실제보다
        작게 기록된다.
        """
        averages: dict[str, float] = {}
        stood = self._stand_s[env_ids].sum().item()
        if stood > 0.0:
            averages["stand_height_m"] = self._height_s[env_ids].sum().item() / stood
            turned = self._turned[env_ids].sum().item()
            averages["stand_yaw_rate_deg_s"] = math.degrees(turned / stood)
            drifted = self._drifted[env_ids].abs().sum().item()
            averages["stand_yaw_drift_deg_s"] = math.degrees(drifted / stood)
        landings = self._landings[env_ids].sum().item()
        if landings > 0.0:
            averages["landing_speed_m_s"] = self._landing_speed[env_ids].sum().item() / landings
            yaw = self._landing_yaw[env_ids].sum().item()
            averages["landing_foot_yaw_deg"] = math.degrees(yaw / landings)
        for total in (
            self._stand_s,
            self._height_s,
            self._turned,
            self._drifted,
            self._landings,
            self._landing_speed,
            self._landing_yaw,
        ):
            total[env_ids] = 0.0
        return averages
