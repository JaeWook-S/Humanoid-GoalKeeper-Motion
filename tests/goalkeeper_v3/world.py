"""시뮬레이터 없이 이벤트와 판정을 돌려 보는 가짜 환경. 여러 테스트 파일이 함께 쓴다.

| 이름 | 역할 |
|---|---|
| ``QUIET`` | 잡음, 지연, 놓침이 없는 공 좌표 설정 |
| ``World`` | 로봇과 공을 손으로 옮기며 진짜 ``Keeper``를 한 step씩 돌린다. |
"""

import math
from types import SimpleNamespace

import torch

from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.ball_sight import BallSightCfg
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.given_balls import given_ball, given_shot
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.keeper import Keeper, KeeperCfg, Phase
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.sampling import SamplingCfg

DT = 0.02

# 검출은 매 step 하나씩 오고 진짜 공과 같다.
QUIET = dict(
    scale_range=(0, 0), delay_s=(0, 0), period_s=(0.02, 0.02), period_jitter_s=0,
    random_phase=False, miss_share=0, gap_share=0, freeze_share=0,
)  # fmt: skip


class World:
    """원점에 서서 +x를 보는 로봇과 공. 골문은 로봇의 0.65 m 뒤에 있다."""

    def __init__(self, count: int = 1, **cfg) -> None:
        """로봇 ``count``대와 ``Keeper``를 만들고 첫 episode를 시작한다. ``cfg``는 ``KeeperCfg``의 값이다."""
        self.count = count
        zeros = torch.zeros((count, 3))
        self.robot = SimpleNamespace(
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.52]]).repeat(count, 1),
            body_link_pos_w=torch.tensor([[0.0, 0.1, 0.04], [0.0, -0.1, 0.04]]).repeat(count, 1, 1),
            body_link_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(count, 2, 1),
            body_link_lin_vel_w=torch.zeros((count, 2, 3)),
        )
        self.ball = SimpleNamespace(
            root_link_pos_w=zeros.clone(),
            root_link_lin_vel_w=zeros.clone(),
            root_link_ang_vel_w=zeros.clone(),
        )
        self.contact = torch.zeros((count, 1, 10, 3))
        self.feet_contact = torch.zeros((count, 2, 3, 3)) + 50.0  # 두 발이 땅에 닿아 있다(N).
        self.yaw = torch.zeros(count)

        def sensor(history: torch.Tensor, *names: str) -> SimpleNamespace:
            """닿은 힘의 기록만 있는 가짜 센서."""
            data = SimpleNamespace(force_history=history)
            return SimpleNamespace(data=data, primary_names=names)

        class Scene(dict):
            """이름으로 공을 꺼내고 센서를 따로 가진 가짜 scene."""

            env_origins = zeros.clone()
            sensors = {
                "ball_robot": sensor(self.contact),
                "feet_ground": sensor(self.feet_contact, "left_foot_link", "right_foot_link"),
            }

        entity = SimpleNamespace(
            data=self.ball,
            write_root_link_pose_to_sim=self._write_pose,
            write_root_link_velocity_to_sim=self._write_velocity,
        )
        self.env = SimpleNamespace(
            scene=Scene(ball=entity), num_envs=count, device="cpu", step_dt=DT
        )
        self.entity = robot = SimpleNamespace(
            data=self.robot, find_bodies=lambda names, preserve_order: ([0, 1], names)
        )
        settings = dict(
            sight=BallSightCfg(**QUIET),
            sampling=SamplingCfg(goal_yaw_spread=0.0, home_distance=(0.65, 0.65)),
            draws_balls=False,
        )
        self.keeper = Keeper(self.env, robot, KeeperCfg(**{**settings, **cfg}))
        self.everyone = torch.arange(count)
        self.after_step = lambda: None
        self.restart(self.everyone)

    def _write_pose(self, pose, env_ids) -> None:
        """공을 옮긴다."""
        self.ball.root_link_pos_w[env_ids] = pose[:, :3]

    def _write_velocity(self, velocity, env_ids=None) -> None:
        """공의 속도를 바꾼다."""
        rows = slice(None) if env_ids is None else env_ids
        self.ball.root_link_lin_vel_w[rows] = velocity[:, :3]
        self.ball.root_link_ang_vel_w[rows] = velocity[:, 3:]

    def pose(self) -> torch.Tensor:
        """로봇의 ``[x, y, yaw]``."""
        return torch.cat((self.robot.root_link_pos_w[:, :2], self.yaw.unsqueeze(-1)), dim=-1)

    def restart(self, env_ids: torch.Tensor) -> None:
        """환경이 하듯 ``env_ids``의 episode를 새로 시작하고 모든 로봇의 dt를 0으로 갱신한다."""
        self.keeper.reset(env_ids)
        self.keeper.update(self.pose(), torch.zeros(self.count))

    def ball_at(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0) -> None:
        """모든 로봇의 앞 ``x``, 왼쪽 ``y``에 바닥의 공을 준다."""
        ball = torch.tensor([[x, y, vx, vy]]).repeat(self.count, 1)
        self.keeper.give(self.pose(), given_ball(self.pose(), self.keeper.ball.radius, ball))

    def shoot(self, lateral=0.0, height=0.0, speed=3.0, time=0.8) -> None:
        """모든 로봇의 정면에서 슛을 쏜다. 0.55초 뒤에 떠난다."""
        given = [torch.full((self.count,), float(v)) for v in (lateral, height, speed, time)]
        keeper = self.keeper
        plan = given_shot(self.pose(), keeper.ball.radius, *given, keeper.cfg.sampling)
        keeper.give(self.pose(), plan)

    def run(self, seconds: float, until=None) -> float:
        """공을 속도대로 옮기며 돌린다. ``until()``이 참이 되면 멈춘다. 돌린 시간을 돌려준다.

        ``after_step``을 정해 두면 step마다 갱신 뒤에 부른다.
        """
        for step in range(round(seconds / DT)):
            self.ball.root_link_pos_w += self.ball.root_link_lin_vel_w * DT
            self.keeper.update(self.pose(), torch.full((self.count,), DT))
            self.after_step()
            if until is not None and until():
                return (step + 1) * DT
        assert until is None, "기다린 일이 일어나지 않았다"
        return seconds

    def strike(self, speed: float, angle: float = 0.0, swing: float = 1.0) -> None:
        """발이 공에 닿은 한 step. 공은 ``angle``(rad) 방향으로 ``speed``로 나간다.

        ``swing``은 그 step에 발이 공 쪽(+x)으로 움직이는 속도(m/s)이다.
        """
        heading = torch.tensor([math.cos(angle), math.sin(angle), 0.0])
        self.ball.root_link_lin_vel_w[:] = speed * heading
        self.robot.body_link_lin_vel_w[:] = torch.tensor([swing, 0.0, 0.0])
        self.contact[..., 0] = 10.0
        self.run(DT)
        self.contact[:] = 0.0
        self.robot.body_link_lin_vel_w[:] = 0.0

    def phases(self) -> list[Phase]:
        """로봇마다의 차례."""
        return [Phase(value) for value in self.keeper.phase.tolist()]
