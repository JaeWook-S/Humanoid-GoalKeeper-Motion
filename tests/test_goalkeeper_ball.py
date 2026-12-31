"""goalkeeper 3D 공 검사: 놓기, 구르는 저항, 떠 있는 공, 치우기."""

from types import SimpleNamespace

import pytest
import torch

from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball import Ball, BallMotionCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.shots import ROLLING_DECELERATION

DT = 0.02
RADIUS = 0.103
PLACED = RADIUS + 0.015  # 바닥의 공 중심을 놓는 높이


class _Field:
    """공만 있는 가짜 환경. 공은 준 속도대로 곧게 움직이고 중력은 없다."""

    def __init__(self, count: int = 1, *, bumpy: bool = False, floor: float = 0.0) -> None:
        """바닥 높이가 ``floor``인 지형 칸에 공을 하나씩 둔다."""
        self.data = SimpleNamespace(
            root_link_pos_w=torch.zeros((count, 3)),
            root_link_lin_vel_w=torch.zeros((count, 3)),
            root_link_ang_vel_w=torch.zeros((count, 3)),
        )
        entity = SimpleNamespace(
            data=self.data,
            write_root_link_pose_to_sim=self._write_pose,
            write_root_link_velocity_to_sim=self._write_velocity,
        )

        class Scene(dict):
            env_origins = torch.tensor([[0.0, 0.0, floor]]).repeat(count, 1)

        env = SimpleNamespace(scene=Scene(ball=entity), num_envs=count, device="cpu")
        self.count = count
        self.ball = Ball(env, BallMotionCfg(), bumpy=bumpy)

    def _write_pose(self, pose, env_ids) -> None:
        """공을 옮긴다."""
        self.data.root_link_pos_w[env_ids] = pose[:, :3]

    def _write_velocity(self, velocity, env_ids=None) -> None:
        """공의 속도와 회전 속도를 바꾼다."""
        rows = slice(None) if env_ids is None else env_ids
        self.data.root_link_lin_vel_w[rows] = velocity[:, :3]
        self.data.root_link_ang_vel_w[rows] = velocity[:, 3:]

    def place(self, position, velocity=(0.0, 0.0, 0.0), env_ids=None) -> None:
        """고른 공(없으면 모두)을 같은 위치와 속도로 놓는다."""
        ids = torch.arange(self.count) if env_ids is None else env_ids
        self.ball.place(
            ids,
            torch.tensor([position]).repeat(len(ids), 1),
            torch.tensor([velocity]).repeat(len(ids), 1),
        )

    def run(self, seconds: float, dt: float = DT) -> None:
        """공을 속도대로 옮기며 매 step 공을 읽고 굴린다."""
        for _ in range(round(seconds / DT)):
            self.data.root_link_pos_w += self.data.root_link_lin_vel_w * dt
            self.ball.refresh()
            self.ball.roll(torch.full((self.count,), dt))


def test_a_ball_is_placed_in_three_dimensions() -> None:
    """뜬 공은 준 높이와 수직 속도 그대로 놓이고, 저장한 위치와 속도도 3차원이다."""
    field = _Field()
    field.place((2.0, -1.0, 0.5), (-3.0, 1.0, 2.0))
    torch.testing.assert_close(field.data.root_link_pos_w, torch.tensor([[2.0, -1.0, 0.5]]))
    torch.testing.assert_close(field.data.root_link_lin_vel_w, torch.tensor([[-3.0, 1.0, 2.0]]))
    torch.testing.assert_close(field.ball.position, torch.tensor([[2.0, -1.0, 0.5]]))
    torch.testing.assert_close(field.ball.velocity, torch.tensor([[-3.0, 1.0, 2.0]]))
    assert field.ball.current_position().shape == (1, 3)
    # 뜬 공은 돌리지 않는다.
    assert torch.count_nonzero(field.data.root_link_ang_vel_w) == 0


def test_a_ball_stays_exactly_where_it_is_put_and_spins_only_on_the_floor() -> None:
    """공은 받은 위치에 그대로 놓인다. 바닥의 공(놓는 높이 이하)만 구르는 방향으로 돌린다."""
    field = _Field(floor=0.3)
    field.place((1.0, 0.0, 0.3 + RADIUS), (2.0, -1.0, 0.0))
    assert field.data.root_link_pos_w[0, 2].item() == pytest.approx(0.3 + RADIUS)
    assert field.ball.position[0, 2].item() == pytest.approx(0.3 + RADIUS)
    spin = field.data.root_link_ang_vel_w[0]
    torch.testing.assert_close(spin, torch.tensor([1.0 / RADIUS, 2.0 / RADIUS, 0.0]))
    # 놓는 높이(반지름 + 1.5 cm)까지가 바닥의 공이다. 그 위는 뜬 공이어서 돌리지 않는다.
    for above, spinning in ((-0.001, True), (0.001, False)):
        field.place((1.0, 0.0, 0.3 + PLACED + above), (2.0, 0.0, 0.0))
        assert field.data.root_link_pos_w[0, 2].item() == pytest.approx(0.3 + PLACED + above)
        assert bool(field.data.root_link_ang_vel_w[0, 1] > 0) is spinning


def test_bumpy_ground_lifts_only_the_parked_ball() -> None:
    """요철 지형에서도 놓는 공은 받은 높이 그대로이다. 치우는 공만 4 cm 더 위에서 떨어뜨린다 [v3]."""
    field = _Field(bumpy=True)
    field.place((1.0, 0.0, RADIUS))
    assert field.data.root_link_pos_w[0, 2].item() == pytest.approx(RADIUS)
    field.ball.park(torch.tensor([0]))
    assert field.data.root_link_pos_w[0, 2].item() == pytest.approx(PLACED + 0.04)


def test_a_rolling_ball_slows_by_the_rolling_resistance_and_stops() -> None:
    """구르는 공은 1초에 0.3 m/s씩 느려지고 v^2 / 0.6 m를 간 뒤 멈춘다. 회전도 함께 줄어든다."""
    field = _Field()
    field.place((0.0, 0.0, RADIUS), (1.5, 0.0, 0.0))
    field.run(1.0)
    assert field.ball.velocity[0, 0].item() == pytest.approx(1.5 - ROLLING_DECELERATION, abs=1e-4)
    assert field.data.root_link_lin_vel_w[0, 0].item() == pytest.approx(1.2, abs=1e-4)
    assert field.data.root_link_ang_vel_w[0, 1].item() == pytest.approx(1.2 / RADIUS, abs=1e-3)
    field.run(5.0)
    assert torch.count_nonzero(field.ball.velocity) == 0
    assert field.data.root_link_pos_w[0, 0].item() == pytest.approx(1.5**2 / 0.6, abs=0.03)


def test_a_flying_ball_keeps_its_speed() -> None:
    """떠 있는 공은 속도가 줄지 않는다. 중심이 반지름 + 2 cm보다 낮아야 구르는 공이다."""
    field = _Field(count=2)
    field.place((0.0, 0.0, 0.5), (3.0, 0.0, 0.0), torch.tensor([0]))
    field.place((0.0, 0.0, RADIUS), (3.0, 0.0, 0.0), torch.tensor([1]))
    field.data.root_link_pos_w[0, 2] = RADIUS + 0.021
    field.data.root_link_pos_w[1, 2] = RADIUS + 0.019
    field.run(1.0)
    assert field.ball.velocity[:, 0].tolist() == pytest.approx([3.0, 2.7], abs=1e-4)
    assert field.data.root_link_lin_vel_w[:, 0].tolist() == pytest.approx([3.0, 2.7], abs=1e-4)


def test_time_that_did_not_pass_does_not_slow_the_ball() -> None:
    """``dt``가 0인 환경의 공은 그대로이다."""
    field = _Field(count=2)
    field.place((0.0, 0.0, RADIUS), (1.0, 0.0, 0.0))
    field.ball.refresh()
    field.ball.roll(torch.tensor([0.0, DT]))
    assert field.ball.velocity[:, 0].tolist() == pytest.approx([1.0, 1.0 - 0.3 * DT])


def test_placing_one_ball_leaves_the_others() -> None:
    """고른 환경의 공만 옮긴다."""
    field = _Field(count=3)
    field.place((1.0, 1.0, 0.5), (1.0, 0.0, 0.0))
    field.place((4.0, 0.0, 0.8), (0.0, 2.0, 1.0), torch.tensor([1]))
    assert field.ball.position[:, 0].tolist() == [1.0, 4.0, 1.0]
    assert field.data.root_link_pos_w[:, 2].tolist() == pytest.approx([0.5, 0.8, 0.5])
    assert field.ball.velocity[:, 1].tolist() == [0.0, 2.0, 0.0]


def test_parked_and_fallen_balls_go_to_the_corner_of_the_patch() -> None:
    """치운 공은 지형 칸의 모서리에 멈춰 있고, 지형 밖으로 떨어진 공은 저절로 치워진다."""
    field = _Field(count=2, floor=0.2)
    field.place((1.0, 0.0, 0.7), (2.0, 0.0, 0.0))
    assert field.ball.parked.tolist() == [False, False]
    field.ball.park(torch.tensor([0]))
    corner = torch.tensor([9.4, 9.4, 0.2 + PLACED])
    torch.testing.assert_close(field.data.root_link_pos_w[0], corner)
    assert torch.count_nonzero(field.data.root_link_lin_vel_w[0]) == 0
    assert field.data.root_link_pos_w[1, 0].item() == 1.0
    assert field.ball.parked.tolist() == [True, False]
    # 지형 칸의 높이보다 1 m 넘게 떨어진 공
    field.data.root_link_pos_w[1, 2] = 0.2 - 1.1
    field.run(DT)
    torch.testing.assert_close(field.data.root_link_pos_w[1], corner)
    assert torch.count_nonzero(field.ball.velocity[1]) == 0
    assert field.ball.parked.tolist() == [True, True]
    # 다시 놓은 공은 치워 둔 공이 아니다.
    field.place((1.0, 0.0, 0.7), env_ids=torch.tensor([1]))
    assert field.ball.parked.tolist() == [True, False]
