"""걷는 정책(35100)을 이 환경에서 움직인다. ``swap`` 시험만 쓴다.

걷는 정책은 다른 저장소의 task에서 학습했다. 그 코드를 import하지 않고, 입력 516개의 배치와 그 값을
만드는 계산을 여기에 따로 적는다.

| 자리 | 입력 | 개수 |
|---:|---|---:|
| 0 | 걸음 박자(Hz). 서 있으면 0 | 1 |
| 1~2 | 걸음 위상(cos, sin). 서 있으면 위상 0 | 2 |
| 3~32 | 중력 방향 x 10프레임 | 30 |
| 33~62 | 각속도 x 10프레임 | 30 |
| 63~262 | 관절 각도 x 10프레임 | 200 |
| 263~282 | 관절 속도(지금) | 20 |
| 283~482 | 직전 관절 출력 x 10프레임 | 200 |
| 483~485 | 로봇 기준 목표 x, y(m, 3 m에서 자름), 방향(rad). 서 있으면 0 | 3 |
| 486~495 | 킥 신호 x 10프레임 | 10 |
| 496~515 | 로봇 기준 공 x, y x 10프레임 | 20 |

10프레임은 오래된 것이 앞이다. 여기서는 걷기만 하므로 킥 신호와 공은 늘 0이다. 관절 순서, 출력 21개,
기본 자세, 90% 자르기는 키퍼와 같아서 출력을 그대로 이 환경에 넣는다. 시뮬레이터의 값을 잡음 없이 쓴다.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from mjlab.envs import mdp as builtin_mdp
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import wrap_to_pi

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from ..mdp.command import KeeperCommand

WALK_OBS_DIM = 516
_KICK_AND_BALL = 30  # 킥 신호 10개와 공 20개
_FRAMES = 10
_NORMALIZER_EPS = 1e-2  # RSL-RL의 정규화가 폭에 더하는 값
_ACTION_LIMIT = 2.0  # 걷는 정책도 키퍼처럼 출력을 ±2에서 자른다.
_GOAL_LIMIT = 3.0  # 이보다 먼 목표의 거리는 3 m로 줄여 넣는다.
# 도착하면 서고, 확실히 벗어났을 때만 다시 걷는다: 거리(m), 방향(rad), 벗어난 시간(초)
_ENTER, _EXIT, _EXIT_S = (0.05, 0.12), (0.15, 0.25), 0.3


class WalkPolicy:
    """로봇마다의 목표, 서 있는가, 10프레임 기록을 들고 걷는 정책의 출력을 낸다.

    ``act``로 출력을 얻어 환경을 한 step 움직인 뒤 ``after_step``을 부른다. 기록은 키퍼가 움직이는
    동안에도 이어진다. 실제 로봇에서도 두 정책이 같은 기록을 쓴다(10장).
    """

    def __init__(self, env: ManagerBasedRlEnv, command: KeeperCommand, checkpoint: Path) -> None:
        """정책을 읽고, 모든 로봇을 지금 자리에 세우고, 기록을 지금 값으로 채운다."""
        self._env, self._command = env, command
        self._layers, self._mean, self._std = _load_actor(checkpoint, env.device)
        self._joints = SceneEntityCfg("robot", joint_names=WALK_JOINT_ORDER, preserve_order=True)
        self._joints.resolve(env.scene)
        n, device = env.num_envs, env.device
        self.standing = torch.ones(n, dtype=torch.bool, device=device)
        """목표에 도착해 서 있는가."""
        self._goal = command.robot_pose()  # world [x, y, yaw]
        self._outside_s = torch.zeros(n, device=device)
        self._history = [frame.unsqueeze(1).repeat(1, _FRAMES, 1) for frame in self._read()]

    def set_goal(self, rows: torch.Tensor, goal_b: torch.Tensor) -> None:
        """``rows``인 로봇에 로봇 기준 목표 ``[x, y, yaw]`` ``(N, 3)``을 준다. 0이면 그 자리에 선다."""
        pose = self._command.robot_pose()
        cos, sin = pose[:, 2].cos(), pose[:, 2].sin()
        x, y, turn = goal_b.unbind(-1)
        goal = pose + torch.stack((cos * x - sin * y, sin * x + cos * y, turn), dim=-1)
        self._goal = torch.where(rows.unsqueeze(-1), goal, self._goal)
        self.standing = torch.where(rows, self._within(*_ENTER), self.standing)
        self._outside_s = torch.where(rows, 0.0, self._outside_s)

    def act(self) -> torch.Tensor:
        """지금 상태로 계산한 출력 ``(N, 21)``."""
        values = (self.observations() - self._mean) / (self._std + _NORMALIZER_EPS)
        for number, (weight, bias) in enumerate(self._layers):
            values = values if number == 0 else torch.nn.functional.elu(values)
            values = torch.nn.functional.linear(values, weight, bias)
        return values.clamp(-_ACTION_LIMIT, _ACTION_LIMIT)

    def observations(self) -> torch.Tensor:
        """걷는 정책의 입력 ``(N, 516)``."""
        command, walking = self._command, ~self.standing
        phase = 2.0 * math.pi * command.gait_process * walking
        gravity, ang_vel, joint_pos, last_action = (h.flatten(1) for h in self._history)
        goal = self._goal_error()
        distance = torch.linalg.vector_norm(goal[:, :2], dim=-1, keepdim=True)
        goal[:, :2] *= (_GOAL_LIMIT / distance.clamp_min(1e-6)).clamp_max(1.0)
        return torch.cat(
            (
                (command.gait_frequency * walking).unsqueeze(-1),
                torch.stack((phase.cos(), phase.sin()), dim=-1),
                gravity,
                ang_vel,
                joint_pos,
                builtin_mdp.joint_vel_rel(self._env, asset_cfg=self._joints),
                last_action,
                goal * walking.unsqueeze(-1),
                goal.new_zeros((len(goal), _KICK_AND_BALL)),
            ),
            dim=-1,
        )

    def after_step(self, driving: torch.Tensor) -> None:
        """환경이 한 step 움직인 뒤 기록에 지금 값을 넣고, 도착과 재출발을 정한다.

        ``driving``은 걷는 정책이 움직이는 로봇이다. 서 있는 로봇의 걸음 위상은 0으로 둔다. 그래서
        키퍼는 학습에서 서서 시작할 때와 같이 위상 0에서 이어받는다.
        """
        self._history = [
            torch.cat((kept[:, 1:], frame.unsqueeze(1)), dim=1)
            for kept, frame in zip(self._history, self._read(), strict=True)
        ]
        away = self.standing & ~self._within(*_EXIT)
        self._outside_s = torch.where(away, self._outside_s + self._env.step_dt, 0.0)
        stays = self._outside_s < _EXIT_S - 1e-6
        standing = torch.where(self.standing, stays, self._within(*_ENTER))
        self.standing = torch.where(driving, standing, self.standing)
        phase = self._command.gait_process
        phase[:] = torch.where(driving & self.standing, 0.0, phase)

    def _read(self) -> tuple[torch.Tensor, ...]:
        """기록하는 네 값의 지금 프레임: 중력 방향, 각속도, 관절 각도, 직전 관절 출력."""
        env = self._env
        return (
            builtin_mdp.projected_gravity(env),
            builtin_mdp.base_ang_vel(env),
            builtin_mdp.joint_pos_rel(env, asset_cfg=self._joints),
            builtin_mdp.last_action(env, action_name="joint_pos"),
        )

    def _goal_error(self) -> torch.Tensor:
        """로봇에서 본 목표 ``[x, y, yaw]``."""
        pose = self._command.robot_pose()
        dx, dy = (self._goal[:, :2] - pose[:, :2]).unbind(-1)
        cos, sin = pose[:, 2].cos(), pose[:, 2].sin()
        turn = wrap_to_pi(self._goal[:, 2] - pose[:, 2])
        return torch.stack((cos * dx + sin * dy, cos * dy - sin * dx, turn), dim=-1)

    def _within(self, distance: float, heading: float) -> torch.Tensor:
        """목표까지의 거리와 방향이 모두 이 안인가."""
        error = self._goal_error()
        near = torch.linalg.vector_norm(error[:, :2], dim=-1) <= distance
        return near & (error[:, 2].abs() <= heading)


def _load_actor(
    path: Path, device: str
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
    """checkpoint에서 층마다의 (가중치, bias)와 입력 정규화의 평균, 폭을 읽는다."""
    actor = torch.load(path, map_location=device, weights_only=True)["actor_state_dict"]
    numbers = sorted(int(name.split(".")[1]) for name in actor if name.endswith(".weight"))
    layers = [(actor[f"mlp.{i}.weight"], actor[f"mlp.{i}.bias"]) for i in numbers]
    if layers[0][0].shape[1] != WALK_OBS_DIM:
        raise ValueError(
            f"{path}: 입력이 {layers[0][0].shape[1]}개입니다. {WALK_OBS_DIM}개여야 합니다."
        )
    return layers, actor["obs_normalizer._mean"], actor["obs_normalizer._std"]
