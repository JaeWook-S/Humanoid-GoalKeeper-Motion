"""Episode의 20%를 35100이 걷던 순간에서 시작한다(docs/PLAN_V3.md 5장 1번).

실제로는 걷는 정책(35100)이 걷는 도중에 이 정책으로 바뀌고, 정책이 보는 10프레임 기록은 끊기지 않는다.
그래서 자세와 속도뿐 아니라 그때까지의 기록도 함께 넣는다. 기록은 35100을 학습과 같은 랜덤화로 걷게 해서
모은 4096개의 순간(``checkpoints/walk_start.pt``)이다.

**넣는 순서.** MJLab이 reset 한 번에 하는 일이 정해져 있어서 세 번에 나눠 넣는다.

| 때 | 부르는 곳 | 넣는 것 |
|---|---|---|
| 1. reset event | ``WalkStart.__call__`` | 몸통 높이, 기울기(방향은 무작위), 속도, 관절, 관절 영점 |
| 2. 모든 manager의 reset 뒤 | ``WalkStart.reset`` | 직전 action, 걸음 위상과 박자, 짧은 기다림 표시 |
| 3. 첫 관측을 계산한 뒤 | ``WalkHistory.record_post_reset`` | 정책 입력의 10프레임 기록 네 블록 |

- 2번을 1번과 나눈 것은 action manager와 명령의 reset이 1번 뒤에 그 값들을 지우기 때문이다.
- 3번이 첫 관측보다 늦은 것은, 밖에서 부른 ``env.reset()``이 기록 전체를 지금 프레임 하나로 덮어쓰기
  때문이다(``CircularBuffer.backfill``). MJLab의 recorder는 관측을 계산하고 돌려주기 직전에 불리므로,
  거기서 쓰면 step 안의 reset과 밖의 reset이 똑같이 된다.

**관절 영점.** 정책이 보는 관절 각도는 영점 오차가 섞인 기본 자세에서 벗어난 각도이다. 모을 때의 로봇과
영점이 다르면 기록의 마지막 프레임과 다음 프레임 사이에서 각도가 튄다. 그래서 이 로봇의 영점은 새로 뽑지
않고 모을 때의 것(``joint_pos - joint_pos_rel의 마지막 프레임``)을 쓴다. 폭은 새로 뽑는 것과 같다.

**MJLab의 안쪽을 만지는 곳.** 관측 기록은 ``ObservationManager._group_obs_term_history_buffer``의
``CircularBuffer``에 있고 밖에서 쓰는 함수가 없다. ``_write_history``가 ``_buffer``(시간, 로봇, 값)에
오래된 것부터 차례대로 쓴다. 가장 오래된 프레임의 자리는 ``_pointer + 1``이다. ``_num_pushes``도 10으로
맞춰야 다음 ``append``가 기록을 첫 프레임으로 덮지 않는다. 이미 계산한 첫 관측(``env.obs_buf``)의 같은
자리도 함께 고친다. Action manager의 ``_action``, ``_prev_action``, ``_prev_prev_action``도 직접 쓴다.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from mjlab.managers.recorder_manager import RecorderTerm
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.managers.event_manager import EventTermCfg
    from mjlab.utils.buffers import CircularBuffer

WALK_MOMENTS = Path(__file__).resolve().parents[1] / "checkpoints" / "walk_start.pt"
# 정책 입력의 이름(``observation_cfgs.py``)과 파일 안의 이름
_HISTORY = {
    "projected_gravity": "gravity",
    "base_ang_vel": "ang_vel",
    "joint_pos": "joint_pos_rel",
    "last_action": "last_action",
}
_FRAMES = 10


class WalkStart:
    """걷던 순간에서 시작할 로봇을 뽑아 그 순간의 상태를 넣는 reset event."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv) -> None:
        """모아 둔 순간들을 읽는다."""
        del cfg
        self._env = env
        moments = torch.load(WALK_MOMENTS, map_location=env.device, weights_only=True)
        self.moments: dict[str, torch.Tensor] = {k: v.float() for k, v in moments.items()}
        """순간마다의 값. 기록 네 블록은 ``(순간, 10, 값)``이고 오래된 프레임이 앞이다."""
        for name in _HISTORY.values():
            self.moments[name] = self.moments[name].unflatten(-1, (_FRAMES, -1))
        self.picked = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        """이번 episode를 시작한 순간의 번호. 서서 시작한 로봇은 -1이다."""

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        share: float,
        position_range: float,
        asset_cfg: SceneEntityCfg,
    ) -> None:
        """``share``의 로봇을 뽑아 몸 상태를 쓴다. 서서 시작하는 상태를 쓴 event들보다 뒤에 불러야 한다."""
        count = len(self.moments["height"])
        number = torch.randint(count, (len(env_ids),), device=env.device)
        chosen = torch.rand(len(env_ids), device=env.device) < share
        self.picked[env_ids] = torch.where(chosen, number, -1)
        ids, moment = env_ids[chosen], number[chosen]
        robot, seen = env.scene[asset_cfg.name], {k: v[moment] for k, v in self.moments.items()}

        zero = torch.zeros(len(ids), device=env.device)
        turn = quat_from_euler_xyz(zero, zero, zero.clone().uniform_(-math.pi, math.pi))
        position = env.scene.env_origins[ids].clone()
        position[:, :2] += position_range * (2.0 * torch.rand_like(position[:, :2]) - 1.0)
        position[:, 2] = seen["height"]
        orientation = quat_mul(turn, seen["quat_no_yaw"])
        orientation = orientation / torch.linalg.vector_norm(orientation, dim=-1, keepdim=True)
        velocity = (quat_apply(turn, seen["lin_vel_yaw"]), quat_apply(turn, seen["ang_vel_yaw"]))
        robot.write_root_link_pose_to_sim(torch.cat((position, orientation), -1), env_ids=ids)
        robot.write_root_link_velocity_to_sim(torch.cat(velocity, -1), env_ids=ids)

        joint_ids = torch.arange(robot.num_joints, device=env.device)[asset_cfg.joint_ids]
        zero_pose = seen["joint_pos"] - seen["joint_pos_rel"][:, -1]
        robot.data.default_joint_pos[ids[:, None], joint_ids] = zero_pose
        robot.write_joint_state_to_sim(
            seen["joint_pos"], seen["joint_vel"], joint_ids=joint_ids, env_ids=ids
        )

    def reset(self, env_ids: torch.Tensor) -> None:
        """다른 manager들이 reset된 뒤에 직전 action과 걸음 위상을 넣는다."""
        ids = env_ids[self.picked[env_ids] >= 0]
        moment, manager = self.picked[ids], self._env.action_manager
        actions, frequency = self.moments["last_action"], self.moments["gait_frequency"][moment]
        joints, gait = manager.get_term("joint_pos"), manager.get_term("gait_frequency")
        joints.continue_from(ids, actions[moment, -1])
        gait.continue_from(ids, frequency)
        # 앞선 두 action도 넣어야 첫 step의 action_rate 벌점이 0에서 튄 것으로 세지 않는다.
        recent = (manager._action, manager._prev_action, manager._prev_prev_action)
        for back, kept in enumerate(recent, start=1):
            kept[ids] = torch.cat((actions[moment, -back], gait.raw_action[ids]), dim=-1)
        command = self._env.command_manager.get_term("keeper")
        command.gait_process[ids] = self.moments["gait_process"][moment]
        command.keeper.started_walking[ids] = True


class WalkHistory(RecorderTerm):
    """걷던 순간에서 시작한 로봇의 첫 정책 입력에 그때의 10프레임 기록을 넣는다."""

    @torch.inference_mode()  # rollout이 만든 관측에도 밖에서 쓸 수 있게 한다(``command.py``).
    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        """첫 관측이 계산된 직후, 기록 네 블록을 MJLab의 기록과 그 관측에 쓴다."""
        env = self._env
        start: WalkStart = env.event_manager.get_term_cfg("walk_start").func
        ids = env_ids[start.picked[env_ids] >= 0]
        manager, moment = env.observation_manager, start.picked[ids]
        buffers = manager._group_obs_term_history_buffer["actor"]
        offset = 0
        for name, size in zip(
            manager.active_terms["actor"], manager.group_obs_term_dim["actor"], strict=True
        ):
            length = math.prod(size)
            if name in _HISTORY:
                frames = start.moments[_HISTORY[name]][moment]
                _write_history(buffers[name], ids, frames)
                env.obs_buf["actor"][ids, offset : offset + length] = frames.flatten(1)
            offset += length


def _write_history(buffer: CircularBuffer, ids: torch.Tensor, frames: torch.Tensor) -> None:
    """``ids``의 기록을 ``frames`` ``(K, 10, 값)``(오래된 것이 앞)으로 채운다."""
    length = buffer.max_length
    slots = (buffer._pointer + 1 + torch.arange(length, device=ids.device)) % length
    buffer._buffer[slots[:, None], ids] = frames.transpose(0, 1)
    buffer._num_pushes[ids] = length
