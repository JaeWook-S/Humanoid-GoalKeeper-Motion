"""골문 놓기와 공 뽑기 검사(docs/PLAN_V3.md 5장, 6장).

공이 지나는 곳과 시간은 ``shots.py``의 예측 함수로 잰다. 로봇 면(로봇을 지나고 골대 바깥 방향에
수직인 면)까지의 시간은, 그 면에 놓은 골문까지의 시간(``time_to_goal_line``)과 같다.
"""

import math
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest
import torch

from goalkeeper_mjlab.robots.k1.goalkeeper import BALL_RADIUS, get_goalkeeper_ball_spec
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.ball import Ball, BallMotionCfg
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.sampling import (
    SamplingCfg,
    place_goal,
    reach,
    sample_balls,
)
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.shots import (
    GoalMouth,
    ground_distance,
    ground_launch_speed,
    ground_time,
    on_target,
    predict_crossing,
    time_to_goal_line,
)
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import (
    Aim,
    BallKind,
    StageProgress,
    StageProgressCfg,
)

GROUND, MID, HIGH, NEAR = BallKind.GROUND, BallKind.MID, BallKind.HIGH, BallKind.NEAR
COUNT = 40_000
STEP = 0.02  # 정책 한 step(초)


@pytest.fixture(autouse=True)
def _seed() -> None:
    """테스트마다 같은 난수로 시작한다."""
    torch.manual_seed(0)


def _unit(angle: torch.Tensor) -> torch.Tensor:
    """각도가 가리키는 단위 벡터 ``(N, 2)``."""
    return torch.stack((angle.cos(), angle.sin()), dim=-1)


def _sample(
    index=0, *, count=COUNT, lunge=None, arm=None, caps=None, walking=False, wander=0.0, cfg=None
) -> SimpleNamespace:
    """아무 곳에나 선 로봇에 골문을 놓고 공을 뽑는다.

    ``wander``(m)를 주면 골문을 놓은 뒤 로봇이 처음 자리에서 그 거리 안으로 움직이고 조금 돌아선다.
    """
    cfg = cfg or SamplingCfg()
    progress = StageProgress(StageProgressCfg())
    progress.pin(index, lunge=lunge, arm=arm, caps=caps)
    pose = torch.stack(
        (
            torch.empty(count).uniform_(-5, 5),
            torch.empty(count).uniform_(-5, 5),
            torch.empty(count).uniform_(-math.pi, math.pi),
        ),
        dim=-1,
    )
    goal, home = place_goal(pose, cfg)
    if wander > 0.0:
        away = wander * torch.rand(count).sqrt().unsqueeze(-1)
        pose[:, :2] += away * _unit(torch.empty(count).uniform_(-math.pi, math.pi))
        pose[:, 2] += torch.empty(count).uniform_(-0.5, 0.5)
    radius = torch.full((count,), BALL_RADIUS)
    walks = torch.full((count,), walking)
    plan = sample_balls(pose, goal, progress, radius, walks, cfg)
    return SimpleNamespace(
        plan=plan, pose=pose, goal=goal, home=home, radius=radius, progress=progress, cfg=cfg,
        left=_unit(goal.outward_yaw + math.pi / 2), outward=_unit(goal.outward_yaw),
        ground=plan.kind == GROUND, shot=plan.kind != NEAR, size=plan.lateral.abs(),
    )  # fmt: skip


def _share(mask: torch.Tensor, among: torch.Tensor | None = None) -> float:
    """``among`` 가운데 ``mask``인 비율."""
    return (mask if among is None else mask[among]).float().mean().item()


def _within(values: torch.Tensor, low, high, slack=1e-4) -> bool:
    """모든 값이 [low, high] 안인가."""
    return bool(((values >= low - slack) & (values <= high + slack)).all())


def _check_path(world: SimpleNamespace) -> None:
    """모든 슛이 로봇 면을 ``lateral``과 ``time_s``에 지나고 골문 안으로 향하는지 본다."""
    plan, shot = world.plan, world.shot
    assert on_target(plan.position, plan.velocity, world.goal)[shot].all()
    wide = torch.full_like(plan.speed, 1e3)
    plane = GoalMouth(world.pose[:, :2], world.goal.outward_yaw, wide, wide)
    time = time_to_goal_line(plan.position, plan.velocity, plane)
    assert ((time - plan.time_s).abs()[shot] < STEP).all()
    # 겨눈 점에 선 로봇에게는 공이 정면으로 온다.
    point = world.pose[:, :2] + plan.lateral.unsqueeze(-1) * world.left
    crossing = predict_crossing(plan.position, plan.velocity, point, world.radius)
    assert crossing.valid[shot].all()
    assert (crossing.lateral.abs()[shot] < 0.01).all()
    assert ((crossing.time - plan.time_s).abs()[shot] < STEP).all()
    world.height = crossing.height


# --- 식 -------------------------------------------------------------------------------------


def test_reach() -> None:
    """25600이 막는 경계: 0.6초에 0.24, 0.8초에 0.32, 1.1초에 0.44 m. 0.45초 전에는 0.18 m이다."""
    time = torch.tensor([0.3, 0.45, 0.6, 0.8, 1.1])
    assert reach(time).tolist() == pytest.approx([0.18, 0.18, 0.24, 0.32, 0.44])


def test_rolling_distance_and_time_match_the_launch_speed() -> None:
    """도착 속도와 시간으로 거리를, 도착 속도와 거리로 시간을 구한다. 출발 속도와 맞는다."""
    speed, time = torch.tensor([0.5, 2.0, 8.0]), torch.tensor([1.5, 0.8, 0.4])
    distance = ground_distance(speed, time)
    assert ground_time(speed, distance).tolist() == pytest.approx(time.tolist())
    launch = ground_launch_speed(speed, distance)
    assert launch.tolist() == pytest.approx((speed + 0.3 * time).tolist())


# --- 골문 -----------------------------------------------------------------------------------


def test_the_goal_is_placed_behind_the_robot() -> None:
    """골문은 로봇 뒤 0.3~1.0 m, 방향 차이 20도 안이고 중형 70%, 대형 30%이다."""
    world = _sample()
    pose, goal = world.pose, world.goal
    torch.testing.assert_close(world.home, pose[:, :2])
    behind = ((world.home - goal.center) * world.outward).sum(-1)
    aside = ((world.home - goal.center) * world.left).sum(-1)
    assert _within(behind, 0.3, 1.0) and _within(aside, 0.0, 0.0)
    assert behind.min() < 0.32 and behind.max() > 0.98
    turn = torch.remainder(goal.outward_yaw - pose[:, 2] + math.pi, 2 * math.pi) - math.pi
    assert _within(turn, -math.radians(20), math.radians(20)) and turn.abs().max() > 0.33
    large = goal.width == 3.0
    assert _share(large) == pytest.approx(0.3, abs=0.02)
    assert (goal.height[large] == 2.0).all()
    assert ((goal.width == 2.4) & (goal.height == 1.6))[~large].all()


# --- 모든 슛 --------------------------------------------------------------------------------


@pytest.mark.parametrize("wander", [0.0, 0.6])
@pytest.mark.parametrize(
    ("index", "values"),
    [
        (0, {}),
        (1, {"lunge": 0.35, "arm": 0.25, "caps": {GROUND: 8.0}}),
        (2, {"lunge": 0.35, "arm": 0.25}),
        (3, {"lunge": 0.35, "arm": 0.25, "caps": {GROUND: 8.0, HIGH: 8.0}}),
    ],
)
def test_every_shot_crosses_where_it_says_and_enters_the_goal(index, values, wander) -> None:
    """단계, 난이도, 로봇이 선 자리와 상관없이 모든 슛이 겨눈 곳을 지나 골문 안으로 간다."""
    world = _sample(index, wander=wander, **values)
    _check_path(world)
    plan, stage = world.plan, world.progress.stage
    mid, high = plan.kind == MID, plan.kind == HIGH
    assert _within(world.height[mid], 0.3, 0.9, 1e-3)
    assert world.height[mid].min() < 0.31 and world.height[mid].max() > 0.89
    if high.any():
        assert _within(world.height[high], *stage.high_height, 1e-3)
        assert _within(world.size[high], 0.0, stage.high_lateral)
    # 공은 골대 바깥 정면에서 35도 안에서 오고, 1.5~6 m 밖의 바닥에서 출발한다.
    flat = torch.nn.functional.normalize(plan.velocity[:, :2], dim=-1)
    assert ((-(flat * world.outward).sum(-1))[world.shot] > math.cos(math.radians(35.01))).all()
    point = world.pose[:, :2] + plan.lateral.unsqueeze(-1) * world.left
    distance = torch.linalg.vector_norm(plan.position[:, :2] - point, dim=-1)
    assert _within(distance[world.shot], 1.5, 6.0, 1e-3)
    torch.testing.assert_close(plan.position[:, 2], world.radius)


def test_laterals_are_cut_only_when_the_robot_stands_to_the_side() -> None:
    """골문 가운데 앞에서는 좌우를 자르지 않는다. 골문 옆에 선 로봇의 슛은 골대 쪽으로 자른다."""
    count, cfg = 20_000, SamplingCfg()
    pose = torch.zeros(count, 3)
    goal = GoalMouth(
        torch.tensor([[-0.5, 0.0]]).repeat(count, 1),
        torch.zeros(count), torch.full((count,), 2.4), torch.full((count,), 1.6),
    )  # fmt: skip
    progress = StageProgress(StageProgressCfg())
    progress.pin(0, lunge=0.35, caps={GROUND: 8.0})
    radius, walking = torch.full((count,), BALL_RADIUS), torch.zeros(count, dtype=torch.bool)
    middle = sample_balls(pose, goal, progress, radius, walking, cfg)
    lunge = middle.aim == Aim.LUNGE
    assert (middle.lateral.abs() >= reach(middle.time_s) - 0.05 - 1e-4)[lunge].all()
    pose[:, 1] = 1.3  # 왼쪽 기둥(1.2 m)보다 밖에 서 있다.
    plan = sample_balls(pose, goal, progress, radius, walking, cfg)
    shot = plan.kind != NEAR
    assert on_target(plan.position, plan.velocity, goal)[shot].all()
    assert plan.lateral[shot].max() < 0.1  # 왼쪽으로 겨눈 공도 골문 안으로 당겨진다.
    assert torch.equal(plan.side, torch.where(plan.lateral >= 0, 1.0, -1.0))
    # 안쪽으로 잘린 발 뻗기 공은 G를 올릴 때 세지 않는다(가장 안쪽 경계는 0.4초의 0.43 m이다).
    lunge = plan.aim == Aim.LUNGE
    assert not (plan.outer & lunge & (plan.lateral.abs() < 0.43 - 1e-4)).any()


def test_shares_sides_and_kick_direction() -> None:
    """종류의 비율은 단계의 표와, 땅볼의 목적은 45 / 30 / 25%와 ±2% 안에서 같고 좌우는 반반이다."""
    for index in range(4):
        world = _sample(index)
        plan, mix = world.plan, world.progress.stage.mix
        still = (plan.kind == NEAR) & (plan.speed == 0)
        rolling = (plan.kind == NEAR) & (plan.speed > 0)
        for got, share in zip(
            (world.ground, plan.kind == MID, plan.kind == HIGH, still, rolling), mix, strict=True
        ):
            assert _share(got) == pytest.approx(share, abs=0.02)
            if share > 0:
                assert _share(plan.side > 0, got) == pytest.approx(0.5, abs=0.03)
        for aim, share in ((Aim.LUNGE, 0.45), (Aim.WALK, 0.30), (Aim.FRONT, 0.25)):
            assert _share(plan.aim == aim, world.ground) == pytest.approx(share, abs=0.02)
            assert _share(plan.side > 0, plan.aim == aim) == pytest.approx(0.5, abs=0.03)
        assert (plan.aim[~world.ground] == Aim.NONE).all()
        assert torch.equal(plan.side, torch.where(plan.lateral >= 0, 1.0, -1.0))
        turn = torch.remainder(plan.direction - world.goal.outward_yaw + math.pi, 2 * math.pi)
        turn = turn - math.pi
        assert _within(turn, -math.pi / 4, math.pi / 4, 1e-3) and turn.abs().max() > 0.77
        assert _share(turn > 0) == pytest.approx(0.5, abs=0.02)
        assert _within(plan.direction, -math.pi, math.pi)


def test_waits() -> None:
    """공은 0.1~0.5초 기다렸다가 움직인다. 멈춘 공은 기다리지 않는다."""
    for walking, longest in ((False, 0.5), (True, 0.5)):
        plan = _sample(walking=walking).plan
        moving = plan.speed > 0
        assert _within(plan.wait_s[moving], 0.1, longest)
        assert plan.wait_s[moving].max() > longest - 0.01 and plan.wait_s[moving].min() < 0.11
        assert (plan.wait_s[~moving] == 0).all()


# --- 땅볼 -----------------------------------------------------------------------------------


@pytest.mark.parametrize("lunge", [0.05, 0.35])
@pytest.mark.parametrize("cap", [4.5, 6.0, 8.0])
def test_ground_times_and_laterals(cap, lunge) -> None:
    """목적마다 시간과 좌우가 6.2절의 범위 안이다. 느린 공만 1.5 m 밖에서 와서 1.5초를 넘긴다."""
    world = _sample(0, lunge=lunge, caps={GROUND: cap})
    plan, size, bound = world.plan, world.size, reach(world.plan.time_s)
    lunges, walks, fronts = (plan.aim == aim for aim in (Aim.LUNGE, Aim.WALK, Aim.FRONT))
    assert _within(plan.time_s[lunges], 0.4, 0.8)
    assert _within((size - bound)[lunges], -0.05, lunge)
    # 범위의 양쪽 끝까지 고르게 나온다.
    assert plan.time_s[lunges].min() < 0.41 and plan.time_s[lunges].max() > 0.79
    assert (size - bound)[lunges].min() < -0.045 and (size - bound)[lunges].max() > lunge - 0.005
    assert (plan.speed * plan.time_s)[lunges].min() > 1.5 - 1e-3
    for aimed in (walks, fronts):
        late = aimed & (plan.time_s > 1.5 + 1e-4)
        assert plan.time_s[aimed].min() > 0.6 - 1e-4
        distance = ground_distance(plan.speed, plan.time_s)
        assert _within(distance[late], 1.5, 1.5, 1e-3) and (plan.speed[late] < 0.8).all()
    assert ((size - bound)[walks] < 1e-4).all() and size[walks].min() < 0.01
    assert (size - bound)[walks].max() > -0.005
    assert size[fronts].max() < 0.2 + 1e-4 and size[fronts].max() > 0.19
    # 바깥쪽 0.10 m 안의 발 뻗기 공만 G를 올릴 때 센다.
    edge = (size >= bound + lunge - 0.10 - 1e-5) & lunges
    assert _share(plan.outer == edge, world.ground) > 0.999
    assert not plan.outer[world.ground & ~lunges].any()


@pytest.mark.parametrize("cap", [4.5, 8.0])
def test_ground_speed_mix(cap) -> None:
    """상한 근처 50%, 느린 공(2.5 m/s 아래) 20%, 그 사이 30%이다. 발 뻗기 공은 1.9 m/s부터이다."""
    plan, ground = (world := _sample(0, caps={GROUND: cap})).plan, world.ground
    speed = plan.speed
    for among in (ground, plan.aim == Aim.LUNGE, plan.aim == Aim.WALK):
        assert _share(speed >= cap - 1.5, among) == pytest.approx(0.5, abs=0.02)
        assert _share(speed < 2.5, among) == pytest.approx(0.2, abs=0.02)
    assert _within(speed[ground], 0.5, cap)
    assert speed[plan.aim == Aim.LUNGE].min() > 1.874
    assert torch.equal(plan.near_cap[ground], (speed >= cap - 1.5)[ground])


@pytest.mark.parametrize("cap", [0.5, 1.0, 2.0, 3.0, 4.0])
def test_a_low_cap_keeps_every_speed_inside(cap) -> None:
    """상한이 낮아 구간이 겹치거나 없어져도 속도는 [0.5, 상한] 안이다."""
    world = _sample(0, caps={GROUND: cap, MID: cap})
    assert _within(world.plan.speed[world.ground], 0.5, cap)
    assert _within(world.plan.speed[world.plan.kind == MID], 0.5, cap)
    if cap > 0.5:  # ``predict_crossing``은 0.5 m/s보다 느린 공을 오는 공으로 보지 않는다.
        _check_path(world)


def test_fast_ground_balls_at_the_front() -> None:
    """정면의 빠른 땅볼: 도착 속도 3 m/s 이상, 좌우 0.2 m 안. 목적은 묻지 않는다."""
    world = _sample(1, arm=0.25)
    plan = world.plan
    fast = world.ground & (plan.speed >= 3.0) & (world.size <= 0.2)
    assert torch.equal(plan.front_fast, fast)
    # 상한 4.5 m/s에서는 상한 근처의 공(3 m/s부터, 50%)이 곧 빠른 공이다.
    assert _share(fast, plan.aim == Aim.FRONT) == pytest.approx(0.5, abs=0.02)


# --- 뜬 공과 가까운 공 ----------------------------------------------------------------------


def test_flying_balls() -> None:
    """중간 공은 좌우 b(T) + A까지, 비행은 0.4~0.9초이다. 속도는 3 m/s부터 상한까지이다."""
    for index, arm, high_cap in ((1, 0.0, 3.5), (1, 0.25, 3.5), (3, 0.25, 3.5), (3, 0.25, 8.0)):
        world = _sample(index, arm=arm, caps={HIGH: high_cap})
        plan, size = world.plan, world.size
        mid, high = plan.kind == MID, plan.kind == HIGH
        edge = reach(plan.time_s) + arm
        assert _within(plan.time_s[mid | high], 0.4, 0.9)
        assert ((size - edge)[mid] < 1e-4).all() and (size - edge)[mid].max() > -0.01
        assert torch.equal(plan.outer[mid], (size >= edge - 0.10 - 1e-6)[mid])
        assert not plan.outer[high].any() and not plan.front_fast[mid | high].any()
        for kind, cap in ((mid, 8.0), (high, high_cap)):
            assert _within(plan.speed[kind], 3.0, cap)
            assert torch.equal(plan.near_cap[kind], (plan.speed >= cap - 1.5)[kind])
            if cap == 8.0 and kind.any():
                assert _share(plan.near_cap, kind) == pytest.approx(0.6, abs=0.02)
        if high.any():
            assert size[high].max() > 0.24
            if high_cap == 3.5:  # 느린 구간이 없으면 [3.0, 3.5]에서 고르게 뽑는다.
                assert plan.speed[high].mean().item() == pytest.approx(3.25, abs=0.01)


@pytest.mark.parametrize("wander", [0.0, 0.6])
def test_near_balls(wander) -> None:
    """멈춘 공은 0.3~0.65 m, 구르는 공은 0.6~1.5 m에 0.5~3 m/s이고, 모두 골라인 앞에 있다."""
    world = _sample(0, count=200_000, wander=wander)
    plan, pose = world.plan, world.pose
    near = plan.kind == NEAR
    still, rolling = near & (plan.speed == 0), near & (plan.speed > 0)
    offset = plan.position[:, :2] - pose[:, :2]
    gap = torch.linalg.vector_norm(offset, dim=-1)
    ahead = ((plan.position[:, :2] - world.goal.center) * world.outward).sum(-1)
    assert (ahead[near] >= world.radius[near] - 1e-5).all()
    assert gap[near].min() >= 0.3 - 1e-4
    in_front = ((pose[:, :2] - world.goal.center) * world.outward).sum(-1) > 0.11
    assert _within(gap[still & in_front], 0.3, 0.65) and _within(gap[rolling & in_front], 0.6, 1.5)
    facing = _unit(pose[:, 2])
    turn = torch.atan2(
        facing[:, 0] * offset[:, 1] - facing[:, 1] * offset[:, 0], (facing * offset).sum(-1)
    )
    assert _share(turn.abs() <= math.radians(60) + 1e-3, still) > 0.999
    assert turn[rolling].abs().max() > math.radians(120)
    assert torch.equal(plan.side[near], torch.where(turn >= 0, 1.0, -1.0)[near])
    speed = torch.linalg.vector_norm(plan.velocity[:, :2], dim=-1)
    torch.testing.assert_close(speed[near], plan.speed[near])
    assert _within(speed[rolling], 0.5, 3.0) and (plan.velocity[near, 2] == 0).all()
    # 구르는 공은 로봇 쪽으로 오고, 0.5 m 안을 지나며, 적어도 0.4초는 걸린다.
    way = plan.velocity[:, :2] / speed.clamp_min(1e-6).unsqueeze(-1)
    passing = (offset[:, 0] * way[:, 1] - offset[:, 1] * way[:, 0]).abs()
    assert passing[rolling].max() <= 0.5 + 1e-4 and passing[rolling].max() > 0.49
    assert ((offset * way).sum(-1)[rolling] < 0).all()
    assert (gap / speed.clamp_min(1e-6))[rolling].min() >= 0.4 - 1e-4
    assert (plan.time_s[near] == math.inf).all()
    assert not (plan.outer | plan.near_cap | plan.front_fast)[near].any()
    torch.testing.assert_close(plan.lateral[near], (gap * turn.sin())[near], atol=1e-4, rtol=0)


def test_near_balls_of_a_robot_that_faces_the_goal() -> None:
    """골대를 보고 선 로봇의 앞은 골라인 뒤이므로, 공을 로봇의 뒤(경기장 쪽)에 둔다."""
    count, cfg = 2000, SamplingCfg()
    for front in (0.3, 0.0, -0.3):
        pose = torch.tensor([[front, 0.0, math.pi]]).repeat(count, 1)
        goal = GoalMouth(
            torch.zeros(count, 2), torch.zeros(count),
            torch.full((count,), 2.4), torch.full((count,), 1.6),
        )  # fmt: skip
        radius, walking = torch.full((count,), BALL_RADIUS), torch.zeros(count, dtype=torch.bool)
        plan = sample_balls(pose, goal, StageProgress(StageProgressCfg()), radius, walking, cfg)
        near = plan.kind == NEAR
        assert (plan.position[near, 0] >= BALL_RADIUS).all()
        gap = torch.linalg.vector_norm(plan.position[:, :2] - pose[:, :2], dim=-1)
        assert gap[near].min() >= 0.3 - 1e-4


def test_no_robots() -> None:
    """뽑을 로봇이 없어도 된다."""
    world = _sample(count=0)
    assert all(len(value) == 0 for value in world.plan)


# --- 시뮬레이터 -----------------------------------------------------------------------------


class _Yard:
    """평평한 바닥과 진짜 공 여러 개뿐인 MuJoCo. 진짜 ``Ball``로 공을 놓고 굴린다."""

    def __init__(self, count: int) -> None:
        """물리 500 Hz와 바닥 마찰은 학습과 같다. 바닥 마찰이 0이어서 공의 값이 쓰인다."""
        spec = mujoco.MjSpec()
        spec.option.timestep = 0.002
        spec.worldbody.add_geom(
            type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0, 0, 1), friction=(0.0, 0.0, 0.0)
        )
        for index in range(count):
            frame = spec.worldbody.add_frame()
            spec.attach(get_goalkeeper_ball_spec(), prefix=f"b{index}_", frame=frame)
        self.model = spec.compile()
        self.model.geom_contype[1:] = 0  # 공끼리는 부딪히지 않고 바닥과만 닿는다.
        self.sim = mujoco.MjData(self.model)
        self.count = count
        self.data = SimpleNamespace()
        entity = SimpleNamespace(
            data=self.data,
            write_root_link_pose_to_sim=self._write_pose,
            write_root_link_velocity_to_sim=self._write_velocity,
        )
        scene = type("Scene", (dict,), {"env_origins": torch.zeros(count, 3)})(ball=entity)
        self._read()
        env = SimpleNamespace(scene=scene, num_envs=count, device="cpu")
        self.ball = Ball(env, BallMotionCfg())

    def _read(self) -> None:
        """시뮬레이터의 위치와 속도를 world 기준으로 읽는다."""
        pos = torch.tensor(self.sim.qpos.reshape(self.count, 7), dtype=torch.float32)
        vel = torch.tensor(self.sim.qvel.reshape(self.count, 6), dtype=torch.float32)
        turn = np.zeros((self.count, 3))
        for row, quat, spin in zip(turn, pos.double().numpy(), vel.double().numpy(), strict=True):
            mujoco.mju_rotVecQuat(row, spin[3:], quat[3:])
        self.data.root_link_pos_w = pos[:, :3]
        self.data.root_link_lin_vel_w = vel[:, :3]
        self.data.root_link_ang_vel_w = torch.tensor(turn, dtype=torch.float32)

    def _write_pose(self, pose, env_ids) -> None:
        """공을 옮긴다."""
        self.sim.qpos.reshape(self.count, 7)[env_ids.numpy()] = pose.numpy()
        self._read()

    def _write_velocity(self, velocity, env_ids=None) -> None:
        """공의 속도와 회전을 바꾼다. 자유 관절의 회전 속도는 공 기준이어서 돌려 넣는다."""
        rows = range(self.count) if env_ids is None else env_ids.tolist()
        for row, value in zip(rows, velocity.double().numpy(), strict=True):
            address, back = 7 * row + 3, np.zeros(4)
            mujoco.mju_negQuat(back, self.sim.qpos[address : address + 4])
            self.sim.qvel[6 * row : 6 * row + 3] = value[:3]
            mujoco.mju_rotVecQuat(self.sim.qvel[6 * row + 3 : 6 * row + 6], value[3:], back)
        self._read()

    def step(self) -> None:
        """정책 한 step(물리 10 step)을 지나고 바닥의 공을 늦춘다."""
        mujoco.mj_step(self.model, self.sim, 10)
        self._read()
        self.ball.refresh()
        self.ball.roll(torch.full((self.count,), STEP))


def test_shots_go_where_they_are_aimed_in_the_simulator() -> None:
    """바닥에 멈춰 있다가 떠난 공이 MuJoCo에서도 겨눈 좌우, 시간, 높이로 로봇 면을 지난다."""
    count = 200
    world = _sample(3, count=count, lunge=0.35, arm=0.25, caps={GROUND: 8.0, HIGH: 8.0})
    plan, shot = world.plan, world.shot
    yard = _Yard(count)
    everyone = torch.arange(count)
    yard.ball.place(everyone, plan.position, torch.zeros(count, 3))
    for _ in range(25):  # 0.5초 동안 멈춰 있다.
        yard.step()
    assert ((yard.ball.position - plan.position).norm(dim=-1) < 0.005).all()
    yard.ball.place(everyone, yard.ball.position.clone(), plan.velocity)

    def front() -> torch.Tensor:
        """공이 로봇 면 앞으로 떨어진 거리(m)."""
        return ((yard.ball.position[:, :2] - world.pose[:, :2]) * world.outward).sum(-1)

    aside, height, time = (torch.full((count,), math.nan) for _ in range(3))
    before, last = front(), yard.ball.position.clone()
    for step in range(120):
        yard.step()
        now = front()
        share = before / (before - now).clamp_min(1e-9)
        point = torch.lerp(last, yard.ball.position, share.unsqueeze(-1))
        passed = (before > 0) & (now <= 0) & time.isnan()
        lateral = ((point[:, :2] - world.pose[:, :2]) * world.left).sum(-1)
        aside = torch.where(passed, lateral, aside)
        height = torch.where(passed, point[:, 2], height)
        time = torch.where(passed, (step + share) * STEP, time)
        before, last = now, yard.ball.position.clone()
    _check_path(world)
    assert shot.sum() > 100 and {GROUND, MID, HIGH} <= set(plan.kind.tolist())
    assert ((aside - plan.lateral).abs()[shot] < 0.01).all()
    assert ((time - plan.time_s).abs()[shot] < STEP).all()
    assert ((height - world.height).abs()[shot] < 0.03).all()
