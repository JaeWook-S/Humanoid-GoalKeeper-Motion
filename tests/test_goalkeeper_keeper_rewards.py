"""goalkeeper 보상 검사: 한 번만 주는 점수, 예측 통과점 가리기, 먼 공, 발 높이, 정지 회전, 점프 착지."""

import math
from types import SimpleNamespace

import pytest
import torch
from goalkeeper_world import DT, World, fake_keeper, same_events
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.string import resolve_matching_names

from goalkeeper_mjlab.robots.k1.goalkeeper import get_goalkeeper_spec
from goalkeeper_mjlab.tasks.goalkeeper.mdp import rewards_body, rewards_feet, state
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import BallKind
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_signal import KeeperCfg, KeeperSignal
from goalkeeper_mjlab.tasks.goalkeeper.mdp.rewards_feet import LandingSpeedPenalty, feet_height
from goalkeeper_mjlab.tasks.goalkeeper.mdp.rewards_goal import StandingYawHold
from goalkeeper_mjlab.tasks.goalkeeper.mdp.rewards_keeper import (
    BLOCKERS,
    TRUNK_CENTER_HEIGHT,
    JumpLandingPenalty,
    ball_direction,
    ball_saved,
    ball_speed,
    ball_strong,
    ball_trap,
    blocking_moment,
    clear_time,
    far_ball_approach,
    goal_conceded,
    high_ball_soon,
    intercept_cover,
    keeper_share,
    upper_ball_coming,
    wrong_touch,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.shots import ShotCfg

GRAVITY = 9.81  # 자유 낙하하는 발이 빨라지는 정도(m/s^2)
# 가짜 로봇의 부위 순서. k1.xml의 순서를 따라서 BLOCKERS에 적힌 순서와 다르다.
BODY_NAMES = (
    "Trunk",
    "Head_2",
    "Left_Arm_3",
    "left_hand_link",
    "Right_Arm_3",
    "right_hand_link",
    "Left_Hip_Yaw",
    "Left_Shank",
    "left_foot_link",
    "Right_Hip_Yaw",
    "Right_Shank",
    "right_foot_link",
)
FAR_AWAY = 100.0  # 검사에서 쓰지 않는 부위를 두는 자리(m)
POINT = (1.0, 0.3)  # 예측 통과점의 world x, y


# --- 가짜 환경 ------------------------------------------------------------------------------


def _env(
    *,
    bodies: dict[str, tuple[float, float, float]] | None = None,
    ground: float = 0.0,
    **signal,
) -> SimpleNamespace:
    """보상 함수가 읽는 것만 흉내 낸 가짜 환경.

    ``signal``은 ``fake_keeper``에 넘기는 로봇별 신호 값이고, 로봇 수는 그 길이이다(없으면 한 대).
    ``bodies``는 부위 이름과 world 위치이다. 적지 않은 부위는 멀리 둔다. ``ground``는 발밑 땅의
    world 높이이다. 두 발은 땅에 닿아 있고 왼발을 들 차례이다.
    """
    count = len(next(iter(signal.values()))) if signal else 1
    keeper = fake_keeper(count, **signal)
    position = torch.full((count, len(BODY_NAMES), 3), FAR_AWAY)
    for name, place in (bodies or {}).items():
        position[:, BODY_NAMES.index(name)] = torch.tensor(place)
    upright = torch.zeros((count, len(BODY_NAMES), 4))
    upright[..., 0] = 1.0
    robot = SimpleNamespace(
        data=SimpleNamespace(
            body_link_pos_w=position,
            body_link_quat_w=upright,
            body_link_lin_vel_w=torch.zeros((count, len(BODY_NAMES), 3)),
            root_link_lin_vel_w=torch.zeros((count, 3)),
        ),
        find_bodies=lambda names, preserve_order=False: resolve_matching_names(
            names, BODY_NAMES, preserve_order
        ),
    )
    contact = torch.zeros((count, 2, 3, 3))
    contact[..., 2] = 50.0
    hits = torch.zeros((count, 16, 3))
    hits[..., 2] = ground

    class Scene(dict):
        """이름으로 로봇을 꺼내고 ``sensors``를 따로 가진 가짜 scene."""

    scene = Scene(robot=robot)
    scene.sensors = {
        # 센서의 발 순서는 [오른발, 왼발]이다. 보상은 이름으로 [왼발, 오른발]을 맞춰야 한다.
        "feet_ground": SimpleNamespace(
            data=SimpleNamespace(force_history=contact),
            primary_names=["robot/right_foot_link", "robot/left_foot_link"],
        ),
        "height_scanner": SimpleNamespace(
            data=SimpleNamespace(hit_pos_w=hits, distances=torch.ones((count, 16)))
        ),
    }
    term = SimpleNamespace(
        keeper=keeper,
        gait_process=torch.full((count,), 0.25),
        gait_frequency=torch.full((count,), 1.5),
    )
    return SimpleNamespace(
        scene=scene,
        num_envs=count,
        device="cpu",
        step_dt=DT,
        command_manager=SimpleNamespace(get_term=lambda _: term),
    )


def _robot() -> SceneEntityCfg:
    """로봇 전체를 가리키는 설정."""
    return SceneEntityCfg("robot")


def _feet() -> SceneEntityCfg:
    """``[왼발, 오른발]``을 가리키는 설정. 환경이 채워 주는 body 번호를 직접 넣는다."""
    names = ("left_foot_link", "right_foot_link")
    cfg = SceneEntityCfg("robot", body_names=names, preserve_order=True)
    cfg.body_ids = [BODY_NAMES.index(name) for name in names]
    return cfg


def _cover_env(
    *,
    height: float,
    at: str,
    offset: float = 0.0,
    valid: bool = True,
    active: bool = True,
    ground: float = 0.0,
) -> SimpleNamespace:
    """예측 통과점이 땅에서 ``height``(m) 높이에 있고, 부위 ``at``이 그 점에서 옆으로 ``offset``(m) 떨어진 환경.

    나머지 부위는 멀리 있다. 몸통은 body 원점이 아니라 충돌 박스의 중심(원점에서 위로 0.1 m)을 그
    자리에 둔다. ``valid``는 예측 통과점이 있는지, ``active``는 신호, ``ground``는 발밑 땅의 world
    높이이다.
    """
    x, y = POINT
    place = [x, y + offset, ground + height]
    if at == "Trunk":
        place[2] -= 0.1
    return _env(
        bodies={at: tuple(place)},
        ground=ground,
        active=[active],
        valid=[valid],
        height=[height],
        point=[[x, y, height]],
    )


def _feet_env(*, lift: float, signal: bool = False) -> SimpleNamespace:
    """왼발을 들 차례에 왼발이 오른발보다 ``lift``(m) 높은 환경. ``signal``은 골키퍼 신호이다."""
    return _env(
        bodies={
            "left_foot_link": (0.0, 0.096, 0.04 + lift),
            "right_foot_link": (0.0, -0.096, 0.04),
        },
        active=[signal],
    )


class _YawEnv:
    """로봇이 도착하고, 서서 돌고, 다시 걷는 것을 손으로 정하는 가짜 환경."""

    device = "cpu"
    step_dt = DT

    def __init__(self, count: int = 1) -> None:
        """걷는 중인 로봇 ``count``대를 만든다. 몸통 방향은 0이다."""
        self.num_envs = count
        self._pose = torch.zeros((count, 3))
        self._term = SimpleNamespace(
            arrived=torch.zeros(count, dtype=torch.bool), robot_pose=lambda: self._pose.clone()
        )
        self.command_manager = SimpleNamespace(get_term=lambda _: self._term)

    def arrive(self, yaw: float, robot: int | slice = slice(None)) -> None:
        """몸통 방향 ``yaw``(rad)로 도착해 선다."""
        self._pose[robot, 2] = yaw
        self._term.arrived[robot] = True

    def turn(self, to: float, robot: int | slice = slice(None)) -> None:
        """몸통 방향을 ``to``(rad)로 바꾼다. 도착 상태는 그대로이다."""
        self._pose[robot, 2] = to

    def leave(self, robot: int | slice = slice(None)) -> None:
        """다시 걷기 시작한다."""
        self._term.arrived[robot] = False


def _yaw_env(count: int = 1) -> _YawEnv:
    """걷는 중인 로봇 ``count``대의 가짜 환경."""
    return _YawEnv(count)


class _Lander:
    """왼발을 땅에서 떼었다가 내려 디디며 착지 벌점을 받는 로봇. 점프 착지 벌점을 받는 한 대가 기본이다."""

    def __init__(self, penalty_class: type = JumpLandingPenalty, count: int = 1) -> None:
        """두 발이 땅에 닿은 채로 시작한다. ``penalty_class``는 받을 착지 벌점, ``count``는 로봇 수이다."""
        self.env = _env(active=[False] * count)
        self.penalty = penalty_class(None, self.env)
        self._feet = _feet()
        # 센서의 발 순서는 [오른발, 왼발]이어서 1번이 왼발이다.
        self._contact = self.env.scene.sensors["feet_ground"].data.force_history[:, 1]
        velocity = self.env.scene["robot"].data.body_link_lin_vel_w
        self._velocity = velocity[:, self._feet.body_ids[0]]

    def fall(self, speed: float, steps: int = 20) -> None:
        """왼발을 떼고 ``speed``(m/s)로 ``steps``번 내려오게 한다. 그동안 벌점은 없어야 한다."""
        self._contact[:] = 0.0
        self._velocity[:, 2] = -speed
        for _ in range(steps):
            assert torch.count_nonzero(self.penalty(self.env, self._feet)) == 0

    def free_fall(self, last_speed: float) -> list[float]:
        """왼발을 떼고 중력으로 빨라지며 내려오게 한다. 닿기 직전 step의 하강 속도가 ``last_speed``이다.

        step마다의 하강 속도(``_free_fall_speeds``)를 돌려준다. 그동안 벌점은 없어야 한다.
        """
        speeds = _free_fall_speeds(last_speed)
        self._contact[:] = 0.0
        for speed in speeds:
            self._velocity[:, 2] = -speed
            assert torch.count_nonzero(self.penalty(self.env, self._feet)) == 0
        return speeds

    def touch_down(self, speed: float = 0.0) -> torch.Tensor:
        """왼발이 땅에 닿은 step의 벌점. 그 step에 발은 ``speed``(m/s)로 내려가는 중이다.

        기본은 v3의 착지 검사처럼, 닿은 것을 아는 step에 발이 이미 멈춰 있는 경우이다.
        """
        self._contact[:] = 50.0
        self._velocity[:, 2] = -speed
        return self.penalty(self.env, self._feet)

    def graze(self, force: float) -> torch.Tensor:
        """최근 세 physics step 중 가장 오래된 step에만 왼발이 ``force``(N)로 닿은 step의 벌점."""
        self._contact[:] = 0.0
        self._contact[:, 0, 2] = force
        return self.penalty(self.env, self._feet)


def _free_fall_speeds(last_speed: float) -> list[float]:
    """발이 중력으로 빨라지며 내려올 때 step마다의 하강 속도(m/s). 마지막 값이 ``last_speed``이다.

    한 step(0.02초)에 9.81 x 0.02 = 0.196 m/s씩 빨라진다. 0에 가장 가까운 속도에서 시작한다.
    """
    gain = GRAVITY * DT
    return [last_speed - gain * left for left in range(int(last_speed / gain), -1, -1)]


def _landing(*, speed: float) -> torch.Tensor:
    """왼발이 ``speed``(m/s)로 내려오다가 땅에 닿은 step의 점프 착지 벌점."""
    robot = _Lander()
    robot.fall(speed)
    return robot.touch_down()


def _real_signal(*, ball: tuple[float, float, float]) -> KeeperSignal:
    """원점에 서서 +x를 보는 로봇 앞 ``ball``(world x, y, z)에 멈춘 공을 놓고 신호 1을 켠 진짜 ``KeeperSignal``."""
    world = World()
    signal = KeeperSignal(world.env, world.robot_entity, KeeperCfg(), bumpy=False)
    near = math.hypot(ball[0], ball[1]) <= signal.cfg.sampling.near_radius
    event = same_events(kind=BallKind.NEAR if near else BallKind.FAR, position=ball)
    signal.start(torch.tensor([0]), event, world.pose())
    assert signal.active.all()
    return signal


# --- brief의 검사 ---------------------------------------------------------------------------


def test_one_shot_rewards_are_worth_their_weight() -> None:
    """한 번만 주는 보상은 그 step에 ``1 / step_dt``여서, 환경이 step 시간을 곱하면 가중치 그대로이다.

    신호(``active``)는 꺼 둔 채이다. 이 판정들은 이벤트가 끝나는 step에도 나오므로 신호로 가리면
    안 된다.
    """
    env = _env(
        conceded=[True, False], saved=[False, True], trapped=[False, True], wrong=[True, False]
    )
    assert (goal_conceded(env, "motion") * env.step_dt).tolist() == [1.0, 0.0]
    assert (ball_saved(env, "motion") * env.step_dt).tolist() == [0.0, 1.0]
    assert (ball_trap(env, "motion") * env.step_dt).tolist() == [0.0, 1.0]
    assert (wrong_touch(env, "motion") * env.step_dt).tolist() == [1.0, 0.0]


def test_cover_uses_only_allowed_body_parts() -> None:
    """예측 통과점을 가린 점수는 높이 구분에 맞는 부위로 가렸을 때만 받는다(DESIGN.md 8.2절)."""

    def cover(**setting) -> float:
        """``_cover_env``의 상황에서 받는 점수."""
        return intercept_cover(_cover_env(**setting), "motion", _robot()).item()

    # 통과점 P가 높이 0.1(땅볼): 발이 P에 있으면 1, 손만 P에 있으면 0
    assert cover(height=0.1, at="left_foot_link") == pytest.approx(1.0)
    assert cover(height=0.1, at="left_hand_link") < 0.05
    # 높이 0.6(중간): 몸통이면 1, 손이면 0.5
    assert cover(height=0.6, at="Trunk") == pytest.approx(1.0)
    assert cover(height=0.6, at="left_hand_link") == pytest.approx(0.5)
    # 높이 1.0(높은 공): 머리와 손 모두 1
    assert cover(height=1.0, at="Head_2") == pytest.approx(1.0)
    assert cover(height=1.0, at="left_hand_link") == pytest.approx(1.0)
    # 0.2 m 떨어지면 exp(-1), 통과점이 없으면 0
    assert cover(height=0.6, at="Trunk", offset=0.2) == pytest.approx(math.exp(-1), rel=1e-3)
    assert cover(height=0.6, at="Trunk", valid=False) == 0.0


def test_far_ball_penalty_only_when_moving_toward_a_far_ball() -> None:
    """먼 공 벌점은 공 쪽으로 다가간 속도만 센다. 공이 1.5 m보다 가까우면 없고 2 m부터 전부이다."""
    # 공이 로봇 +x 쪽 2.5 m. 공 쪽으로 1 m/s → 1, 옆으로 → 0, 골대 쪽으로 → 0.
    # 공이 1.2 m면 0, 1.75 m면 0.5
    for ball_x, velocity, expected in (
        (2.5, (1.0, 0.0), 1.0),
        (2.5, (0.0, 1.0), 0.0),
        (2.5, (-1.0, 0.0), 0.0),
        (1.2, (1.0, 0.0), 0.0),
        (1.75, (1.0, 0.0), 0.5),
    ):
        signal = _real_signal(ball=(ball_x, 0.0, 0.1))
        assert signal.far_ball_approach(torch.tensor([velocity])).item() == pytest.approx(
            expected, abs=1e-3
        )


def test_clear_time_only_when_ball_is_near() -> None:
    """시간 벌점은 아직 걷어내지 못했고 공이 가까이 있을 때만 흐른다."""
    env = _env(waiting=[True, True, False], ball_near=[True, False, True])
    assert clear_time(env, "motion").tolist() == [1.0, 0.0, 0.0]


def test_feet_height_is_two_sided_and_one_sided_under_signal() -> None:
    """드는 발은 3~7 cm이어야 한다. 신호 1에서는 높이 드는 쪽을 보지 않는다(v2의 규칙)."""
    # 들 차례인 발의 높이 0.05 → 0, 0.01 → 벌점, 0.10 → 벌점. 신호 1이면 0.10은 벌점 없음
    assert feet_height(_feet_env(lift=0.05), "motion", _feet()).item() == pytest.approx(
        0.0, abs=1e-6
    )
    assert feet_height(_feet_env(lift=0.01), "motion", _feet()).item() > 0.5
    assert feet_height(_feet_env(lift=0.10), "motion", _feet()).item() > 0.5
    assert feet_height(
        _feet_env(lift=0.10, signal=True), "motion", _feet()
    ).item() == pytest.approx(0.0, abs=1e-6)


def test_standing_yaw_hold_measures_drift_since_arrival() -> None:
    """도착한 순간의 방향에서 돌아간 각도의 제곱이다. 걷는 동안은 0이고, 다시 도착하면 새로 잰다."""
    env = _yaw_env()
    hold = StandingYawHold(None, env)
    env.arrive(yaw=0.3)
    assert hold(env, "motion").item() == 0.0
    env.turn(to=0.4)
    assert hold(env, "motion").item() == pytest.approx(0.01)
    env.leave()
    assert hold(env, "motion").item() == 0.0
    env.arrive(yaw=1.0)
    assert hold(env, "motion").item() == 0.0  # 새로 도착하면 기준을 다시 잡는다


def test_jump_landing_only_above_2_m_s() -> None:
    """착지 벌점은 발이 2.0 m/s보다 빨리 내려왔을 때만, 넘은 만큼을 한 번 준다. 17 cm 점프(1.8 m/s)는 없다."""
    assert _landing(speed=1.8).item() == 0.0
    assert (_landing(speed=2.6) * 0.02).item() == pytest.approx(0.6, abs=0.05)


# --- brief의 검사가 보지 않는 규칙 ----------------------------------------------------------


def test_clear_scores_are_passed_on_even_after_the_signal_went_off() -> None:
    """걷어낸 공의 점수는 판정기의 값 그대로이다. 신호가 꺼진 step에 나온 점수도 받는다."""
    env = _env(
        active=[True, False],
        direction_score=[0.8, -0.05],
        speed_score=[0.6, -0.1],
        strong_score=[4.0, -0.2],
    )
    assert ball_direction(env, "motion").tolist() == pytest.approx([0.8, -0.05])
    assert ball_speed(env, "motion").tolist() == pytest.approx([0.6, -0.1])
    assert ball_strong(env, "motion").tolist() == pytest.approx([4.0, -0.2])


def test_far_ball_reward_hands_over_the_robot_world_velocity() -> None:
    """``far_ball_approach`` 보상은 로봇의 world 수평 속도를 신호에 넘겨 그 답을 돌려준다."""
    env = _env()
    env.scene["robot"].data.root_link_lin_vel_w[:] = torch.tensor([0.7, -0.2, 0.3])
    received = []

    def approach(velocity: torch.Tensor) -> torch.Tensor:
        """받은 속도를 남기고 앞으로 가는 속도를 돌려준다."""
        received.append(velocity.clone())
        return velocity[:, 0]

    env.command_manager.get_term("motion").keeper.far_ball_approach = approach
    assert far_ball_approach(env, "motion").tolist() == pytest.approx([0.7])
    assert received[0].tolist() == [pytest.approx([0.7, -0.2])]


def test_cover_needs_the_signal_and_the_height_class_follows_the_crossing_height() -> None:
    """신호가 0이면 가려도 점수가 없다. 높이 구분은 0.3 m와 0.9 m에서 바뀐다(DESIGN.md 8.1절)."""

    def cover(**setting) -> float:
        """``_cover_env``의 상황에서 받는 점수."""
        return intercept_cover(_cover_env(**setting), "motion", _robot()).item()

    assert cover(height=0.6, at="Trunk", active=False) == 0.0
    # 0.3 m부터 중간: 정강이는 못 받고 허벅지는 받는다.
    assert cover(height=0.29, at="Left_Shank") == pytest.approx(1.0)
    assert cover(height=0.3, at="Left_Shank") == 0.0
    assert cover(height=0.3, at="Right_Hip_Yaw") == pytest.approx(1.0)
    # 0.9 m부터 높은 공: 몸통은 못 받고 팔뚝은 전부 받는다.
    assert cover(height=0.89, at="Right_Arm_3") == pytest.approx(0.5)
    assert cover(height=0.9, at="Right_Arm_3") == pytest.approx(1.0)
    assert cover(height=0.9, at="Trunk") == 0.0
    # 땅볼을 몸통이나 머리로 가려도 받지 못한다.
    assert cover(height=0.1, at="Trunk") < 0.05
    assert cover(height=0.1, at="Head_2") == 0.0


def test_cover_measures_body_height_from_the_ground_under_the_feet() -> None:
    """예측 통과점의 높이는 발밑 땅에서 잰 값이다. 땅이 world 0.4 m에 있어도 같은 점수이다."""
    env = _cover_env(height=0.1, at="right_foot_link", ground=0.4)
    assert intercept_cover(env, "motion", _robot()).item() == pytest.approx(1.0)
    env = _cover_env(height=0.6, at="Trunk", offset=0.2, ground=0.4)
    assert intercept_cover(env, "motion", _robot()).item() == pytest.approx(math.exp(-1), rel=1e-3)


def test_trunk_cover_point_is_the_collision_box_centre_and_tilts_with_the_trunk() -> None:
    """몸통은 원점에서 몸통의 위쪽으로 0.1 m인 점을 쓴다. 몸통이 앞으로 90도 누우면 그 점은 0.1 m 앞이다."""
    x, y = POINT
    env = _env(
        bodies={"Trunk": (x - 0.1, y, 0.6)},
        active=[True],
        valid=[True],
        height=[0.6],
        point=[[x, y, 0.6]],
    )
    upright = intercept_cover(env, "motion", _robot()).item()
    assert upright == pytest.approx(math.exp(-((math.hypot(0.1, 0.1) / 0.2) ** 2)), rel=1e-3)
    forward = torch.tensor([math.cos(math.pi / 4), 0.0, math.sin(math.pi / 4), 0.0])  # pitch 90도
    env.scene["robot"].data.body_link_quat_w[:, BODY_NAMES.index("Trunk")] = forward
    assert intercept_cover(env, "motion", _robot()).item() == pytest.approx(1.0, abs=1e-5)


def test_blockers_are_bodies_of_the_real_robot() -> None:
    """막아도 되는 부위가 정한 표와 같고, 모두 K1 모델에 있는 body이다. 몸통의 점은 충돌 박스의 중심이다."""
    assert BLOCKERS == {
        "low": ("left_foot_link", "right_foot_link", "Left_Shank", "Right_Shank"),
        "mid": ("Trunk", "Left_Hip_Yaw", "Right_Hip_Yaw"),
        "arm": ("Left_Arm_3", "Right_Arm_3", "left_hand_link", "right_hand_link"),
        "head": ("Head_2",),
    }
    spec = get_goalkeeper_spec()
    blockers = {name for names in BLOCKERS.values() for name in names}
    assert blockers <= {body.name for body in spec.bodies}
    assert blockers == set(BODY_NAMES)  # 가짜 로봇도 같은 부위를 가진다.
    box = spec.geom("trunk_collision")
    assert box.parent.name == "Trunk"
    assert box.pos.tolist() == [0.0, 0.0, TRUNK_CENTER_HEIGHT]


def test_walking_rewards_change_only_for_the_ball_they_name() -> None:
    """신호 1에서 걷기 보상을 바꾸는 조건(DESIGN.md 8.2절의 표)."""
    # 로봇: 땅볼 0.5초, 중간 공 0.8초, 높은 공 0.8초, 높은 공 1.2초, 신호 0의 높은 공, 통과점 없음
    env = _env(
        active=[True, True, True, True, False, True],
        valid=[True, True, True, True, True, False],
        height=[0.1, 0.6, 1.0, 1.0, 1.0, 1.0],
        time=[0.5, 0.8, 0.8, 1.2, 0.5, 0.5],
    )
    assert keeper_share(env, "motion", 0.25).tolist() == [0.25, 0.25, 0.25, 0.25, 1.0, 0.25]
    # 팔 자세: 중간이나 높은 공이 오는 동안
    assert upper_ball_coming(env, "motion").tolist() == [False, True, True, True, False, False]
    # 몸통 상하 속도: 높은 공이 1초 안에 올 때
    assert high_ball_soon(env, "motion").tolist() == [False, False, True, False, False, False]
    assert high_ball_soon(env, "motion", within_s=1.5).tolist() == [
        False, False, True, True, False, False,
    ]  # fmt: skip
    # 발 들기: 어떤 공이든 0.6초 안에 올 때
    assert blocking_moment(env, "motion").tolist() == [True, False, False, False, False, False]
    assert blocking_moment(env, "motion", within_s=1.0).tolist() == [
        True, True, True, False, False, False,
    ]  # fmt: skip


def test_blocking_moment_also_covers_a_fast_ball_within_one_metre() -> None:
    """통과점이 없어도, 공이 로봇 1 m 안에서 1 m/s 넘게 움직이면 막는 순간이다. 신호 0이면 아니다."""
    # 로봇: 0.5 m에서 1.5 m/s, 0.5 m에서 0.8 m/s, 1.2 m에서 1.5 m/s, 신호 0, 0.5 m에서 위로만 1.5 m/s
    near, beyond = [0.3, 0.4, 0.1], [1.2, 0.0, 0.1]
    env = _env(
        active=[True, True, True, False, True],
        ball_b=[near, near, beyond, near, near],
        ball_velocity=[
            [0.0, 1.5, 0.0], [0.0, 0.8, 0.0], [0.0, 1.5, 0.0], [0.0, 1.5, 0.0], [0.0, 0.0, 1.5],
        ],
    )  # fmt: skip
    assert blocking_moment(env, "motion").tolist() == [True, False, False, False, False]


def test_feet_height_keeps_the_floor_under_the_signal_and_skips_the_standing_foot() -> None:
    """신호 1에서도 3 cm보다 낮은 것은 벌점이다. 벗어난 양이 같으면 위아래의 벌점이 같다.

    들 차례인 발만 보고, 서 있을 때는 보지 않는다.
    """

    def penalty(**setting) -> float:
        """``_feet_env``의 상황에서 받는 벌점."""
        return feet_height(_feet_env(**setting), "motion", _feet()).item()

    low = penalty(lift=0.01)
    assert low == pytest.approx(1.0 - math.exp(-(0.02**2) / 0.0005), rel=1e-4)
    assert penalty(lift=0.01, signal=True) == pytest.approx(low)
    assert penalty(lift=0.09) == pytest.approx(low, rel=1e-4)
    # 오른발을 들 차례에는 오른발이 5 cm 낮으므로 낮은 쪽 벌점을 받는다. 서 있으면 보지 않는다.
    env = _feet_env(lift=0.05)
    term = env.command_manager.get_term("motion")
    term.gait_process[:] = 0.75
    assert feet_height(env, "motion", _feet()).item() == pytest.approx(
        1.0 - math.exp(-(0.08**2) / 0.0005), rel=1e-4
    )
    term.gait_frequency[:] = 0.0
    assert feet_height(env, "motion", _feet()).item() == 0.0


def test_standing_yaw_hold_resets_one_robot_and_takes_the_short_way_round() -> None:
    """reset한 로봇만 기준을 다시 잡는다. 각도는 ±pi를 넘어가도 짧은 쪽으로 잰다."""
    env = _yaw_env(count=2)
    hold = StandingYawHold(None, env)
    env.arrive(yaw=3.1)
    assert hold(env, "motion").tolist() == [0.0, 0.0]
    env.turn(to=-3.1)  # 3.1에서 -3.1까지는 2 pi - 6.2 rad이다.
    drift = (2.0 * math.pi - 6.2) ** 2
    assert hold(env, "motion").tolist() == pytest.approx([drift, drift], rel=1e-3)
    hold.reset(env_ids=torch.tensor([1]))
    assert hold(env, "motion").tolist() == pytest.approx([drift, 0.0], rel=1e-3)
    hold.reset()
    assert hold(env, "motion").tolist() == [0.0, 0.0]


def test_jump_landing_is_charged_once_per_landing_and_not_after_a_reset() -> None:
    """착지한 step에만 준다. reset 직후의 접촉은 착지가 아니고, 지난 episode의 속도도 잊는다."""
    robot = _Lander()
    robot.fall(speed=3.0)
    assert (robot.touch_down() * DT).item() == pytest.approx(1.0, abs=0.05)
    assert robot.touch_down().item() == 0.0
    robot.fall(speed=3.0)
    robot.penalty.reset(env_ids=torch.tensor([0]))
    assert robot.touch_down().item() == 0.0
    # 부드럽게 기억한 값(2 step이면 3.0 x (1 - 0.7^2) = 1.53 m/s)이 아니라 닿기 직전 step의 속도
    # 그대로 잰다. 잠깐(2 step) 떨어졌다가 닿아도 3.0 m/s 착지이다.
    robot.fall(speed=3.0, steps=2)
    assert (robot.touch_down() * DT).item() == pytest.approx(1.0)


def test_jump_landing_reads_the_last_airborne_step_of_a_free_fall() -> None:
    """자유 낙하하는 발의 착지는 닿기 직전 step의 하강 속도 그대로 잰다(DESIGN.md 8.2절).

    발은 한 step에 0.196 m/s씩 빨라진다. 닿기 직전 step이 2.4 m/s이면 넘은 0.4를, 1.9 m/s이면 0을
    준다. 부드럽게 기억한 값은 빨라지는 발을 약 0.5 m/s 늦게 따라가서 2.4 m/s 착지를 놓친다. 걷기의
    착지 벌점은 같은 낙하를 v3처럼 부드럽게 기억한 값으로 읽는다(닿은 step의 속도 0까지 섞는다).
    """
    robot = _Lander()
    speeds = robot.free_fall(last_speed=2.4)
    assert speeds[-1] == 2.4 and 0.0 <= speeds[0] < 0.196
    assert speeds[1] - speeds[0] == pytest.approx(9.81 * 0.02)
    assert (robot.touch_down() * DT).item() == pytest.approx(0.4, abs=1e-5)

    robot = _Lander()
    assert robot.free_fall(last_speed=1.9)[-1] == 1.9
    assert robot.touch_down().item() == 0.0

    walker = _Lander(LandingSpeedPenalty)
    smoothed = 0.0
    for speed in [*walker.free_fall(last_speed=2.4), 0.0]:
        smoothed = 0.3 * speed + 0.7 * smoothed
    assert smoothed < 2.0 - 0.5  # 닿기 직전 step은 2.4 m/s였다.
    assert walker.touch_down().item() == pytest.approx(smoothed, rel=1e-5)


def test_jump_landing_is_charged_for_each_foot_that_lands() -> None:
    """착지한 발마다 그 발의 속도로 잰다. 두 발이 같은 step에 닿으면 발별로 더한다(DESIGN.md 8.2절)."""
    env = _env(active=[False])
    feet = _feet()
    penalty = JumpLandingPenalty(None, env)
    contact = env.scene.sensors["feet_ground"].data.force_history  # 센서의 발 순서는 [오른발, 왼발]
    velocity = env.scene["robot"].data.body_link_lin_vel_w
    left, right = feet.body_ids

    def airborne() -> None:
        """두 발이 떠서 왼발은 2.3 m/s, 오른발은 2.5 m/s로 내려오는 한 step."""
        contact[:] = 0.0
        velocity[:, left, 2], velocity[:, right, 2] = -2.3, -2.5
        assert penalty(env, feet).item() == 0.0

    # 왼발이 먼저 닿고 다음 step에 오른발이 닿는다.
    airborne()
    contact[:, 1, :, 2] = 50.0
    velocity[:, left, 2] = 0.0
    assert (penalty(env, feet) * DT).item() == pytest.approx(0.3, abs=1e-5)
    contact[:, 0, :, 2] = 50.0
    velocity[:, right, 2] = 0.0
    assert (penalty(env, feet) * DT).item() == pytest.approx(0.5, abs=1e-5)
    # 두 발이 같은 step에 닿는다.
    airborne()
    contact[..., 2] = 50.0
    velocity[:] = 0.0
    assert (penalty(env, feet) * DT).item() == pytest.approx(0.3 + 0.5, abs=1e-5)


def test_height_classes_follow_the_shot_settings_of_the_signal() -> None:
    """높이 구분의 경계는 슛을 만드는 설정(``ShotCfg``)의 중간 슛과 높은 슛이 시작하는 높이이다.

    보상에 따로 적어 둔 값이 없으므로, 그 설정을 바꾸면 세 보상의 경계가 함께 옮겨 간다.
    """

    def classes(height: float, shot: ShotCfg | None = None) -> tuple[float, float, bool, bool]:
        """통과점 높이 ``height``에서 (정강이 점수, 팔뚝 점수, 중간 이상인가, 높은 공인가)."""
        scores = []
        for part in ("Left_Shank", "Right_Arm_3"):
            env = _cover_env(height=height, at=part)
            keeper = env.command_manager.get_term("motion").keeper
            if shot is not None:
                keeper.cfg.sampling.shot = shot
            scores.append(intercept_cover(env, "motion", _robot()).item())
        upper = upper_ball_coming(env, "motion").item()
        return scores[0], scores[1], upper, high_ball_soon(env, "motion").item()

    default = ShotCfg()
    assert (default.mid_height[0], default.high_height[0]) == (0.3, 0.9)  # DESIGN.md 8.1절
    assert classes(0.35) == (0.0, pytest.approx(0.5), True, False)
    assert classes(0.95) == (0.0, pytest.approx(1.0), True, True)
    moved = ShotCfg(mid_height=(0.4, 1.0), high_height=(1.0, 1.2))
    assert classes(0.35, moved) == (pytest.approx(1.0), 0.0, False, False)
    assert classes(0.4, moved) == (0.0, pytest.approx(0.5), True, False)
    assert classes(0.95, moved) == (0.0, pytest.approx(0.5), True, False)
    assert classes(1.0, moved) == (0.0, pytest.approx(1.0), True, True)


# --- 발 접촉과 착지 판단은 한 곳(state.py)에 있다 -------------------------------------------

LANDING_PENALTIES = (LandingSpeedPenalty, JumpLandingPenalty)


def test_foot_contact_is_defined_once_and_the_old_names_still_work() -> None:
    """발이 땅에 닿았는지는 ``state.py`` 한 곳에서 정한다. 걷기 보상 파일의 예전 이름도 같은 함수이다."""
    assert rewards_body.contact_mask is state.contact_mask
    assert rewards_feet._feet_contact_mask is state.feet_contact_mask


@pytest.mark.parametrize("penalty_class", LANDING_PENALTIES)
def test_both_landing_penalties_use_one_rule_for_a_foot_on_the_ground(penalty_class: type) -> None:
    """걷기와 점프의 착지 벌점은 같은 step을 착지로 본다.

    최근 세 physics step 중 한 번이라도 1 N보다 세게 닿았으면 닿은 것이다. 딱 1 N은 닿은 것이 아니다.
    """
    robot = _Lander(penalty_class)
    robot.fall(speed=3.0)
    assert robot.graze(force=1.0).item() == 0.0
    assert robot.graze(force=1.1).item() > 0.0
    assert robot.graze(force=1.1).item() == 0.0  # 이미 닿아 있는 발은 착지가 아니다.


@pytest.mark.parametrize("penalty_class", LANDING_PENALTIES)
def test_both_landing_penalties_forget_only_the_robot_that_was_reset(penalty_class: type) -> None:
    """reset한 로봇만 기억한 속도를 잊는다. reset하지 않은 로봇의 착지는 그대로 센다."""
    robots = _Lander(penalty_class, count=2)
    robots.fall(speed=3.0)
    robots.penalty.reset(env_ids=torch.tensor([1]))
    charged = robots.touch_down()
    assert charged[0].item() > 0.0
    assert charged[1].item() == 0.0


def test_a_robot_reset_onto_the_ground_is_not_charged_a_landing_on_the_next_step() -> None:
    """발이 뜬 채 끝난 episode 뒤에 reset되어 땅에 놓인 로봇은, 다음 step의 접촉을 착지로 세지 않는다.

    reset하지 않은 로봇의 같은 접촉은 착지이다. reset은 적어 둔 속도도 지우므로 벌점의 값으로는, 닿은
    step에도 발이 내려가는 중일 때(걷기의 착지 벌점은 그 step의 속도도 섞는다)에만 차이가 보인다.
    그래서 두 벌점이 함께 쓰는 기억(``FeetLanding``)도 직접 본다.
    """
    # 두 로봇의 왼발이 3 m/s로 내려오며 떠 있다가, 로봇 1만 reset된 뒤 둘 다 땅에 닿는다.
    env = _env(active=[False, False])
    left = env.scene.sensors["feet_ground"].data.force_history[:, 1]  # 센서의 1번이 왼발이다.
    feet = state.FeetLanding(env)
    left[:] = 0.0
    assert not feet.landed(env, "feet_ground", 1.0).any()
    feet.remember(torch.tensor([[-3.0, 0.0], [-3.0, 0.0]]))
    feet.reset(torch.tensor([1]))
    # 적어 둔 속도: 부드럽게 기억한 값(3.0 x 0.3)과 직전 step의 값 그대로. reset한 로봇은 둘 다 0이다.
    assert feet.falling_speed[:, 0].tolist() == pytest.approx([0.9, 0.0])
    assert feet.last_falling_speed[:, 0].tolist() == [3.0, 0.0]
    left[:] = 50.0
    assert feet.landed(env, "feet_ground", 1.0).tolist() == [[True, False], [False, False]]

    # 걷기의 착지 벌점: 닿은 step에도 발이 1 m/s로 내려가는 중이다.
    robots = _Lander(LandingSpeedPenalty, count=2)
    robots.fall(speed=3.0)
    robots.penalty.reset(env_ids=torch.tensor([1]))
    charged = robots.touch_down(speed=1.0)
    assert charged[0].item() > 0.0
    assert charged[1].item() == 0.0


@pytest.mark.parametrize("penalty_class", LANDING_PENALTIES)
def test_both_landing_penalties_refuse_a_foot_sensor_that_is_set_up_wrong(
    penalty_class: type,
) -> None:
    """두 발만 재는 센서가 아니거나 힘 기록이 없으면, 두 착지 벌점 모두 이유를 적은 오류를 낸다."""
    env = _env()
    sensor = env.scene.sensors["feet_ground"]
    penalty = penalty_class(None, env)
    sensor.primary_names = ["robot/right_foot_link", "robot/left_foot_link", "robot/Trunk"]
    with pytest.raises(ValueError, match="must measure exactly the two foot bodies"):
        penalty(env, _feet())
    sensor.primary_names = ["robot/right_foot_link", "robot/left_foot_link"]
    sensor.data.force_history = None
    with pytest.raises(ValueError, match="requires force history"):
        penalty(env, _feet())
