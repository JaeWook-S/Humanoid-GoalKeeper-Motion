"""시뮬레이터 없이 골키퍼 신호와 명령을 돌려 보는 가짜 환경. 여러 테스트 파일이 함께 쓴다.

| 이름 | 역할 |
|---|---|
| ``QUIET`` | 잡음, 지연, 놓침이 없는 공 좌표 설정 |
| ``World`` | 로봇과 공을 손으로 옮기며 ``KeeperSignal``이나 ``WalkGoalCommand``를 한 step씩 돌린다. |
| ``same_events`` | 모든 로봇에 같은 이벤트를 주는 ``SampledEvents`` |
| ``fake_keeper`` | 보상 함수가 읽는 값만 가진 가짜 신호 |
| ``Drawing`` | Play 화면에 그리라고 받은 점과 선을 적어 두기만 하는 가짜 visualizer |
"""

import math
from types import SimpleNamespace

import torch
from mjlab.utils.lab_api.math import euler_xyz_from_quat

from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSightCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.curriculum import TrainingScheduleCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_command import WalkGoalCommand, WalkGoalCommandCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_tracking import GoalNoiseCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import BallKind
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_sampling import SampledEvents
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_signal import KeeperCfg, KeeperSignal
from goalkeeper_mjlab.tasks.goalkeeper.mdp.shots import Crossing

DT = 0.02

# 잡음, 지연, 놓침이 없는 공 좌표. 검출은 매 step 하나씩 온다.
QUIET = dict(
    scale_range=(0, 0),
    delay_s=(0, 0),
    period_s=(0.02, 0.02),
    period_jitter_s=0,
    random_phase=False,
    miss_share=0,
    gap_share=0,
    lost_share=0,
    freeze_share=0,
    outlier_share=0,
)


def quat_from_yaw(yaw: torch.Tensor) -> torch.Tensor:
    """yaw만 있는 회전을 wxyz quaternion으로 만든다."""
    zero = torch.zeros_like(yaw)
    return torch.stack((torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)), dim=-1)


class World:
    """로봇과 공을 손으로 옮길 수 있는 가짜 환경. 로봇은 원점에 서서 +x를 본다."""

    def __init__(self, count: int = 1, *, tiles: tuple[str, ...] | None = None) -> None:
        """로봇과 공을 ``count``개 만든다. 바닥은 높이 0의 평지이다.

        ``tiles``는 로봇마다 시작한 지형 칸의 종류이다(예: ``("flat", "rough")``). 주지 않으면 지형
        칸이 없는 평지이다.
        """
        self.count = count
        self.robot = SimpleNamespace(
            root_link_pos_w=torch.tensor([[0.0, 0.0, 0.52]]).repeat(count, 1),
            root_link_quat_w=quat_from_yaw(torch.zeros(count)),
            root_com_lin_vel_w=torch.zeros((count, 3)),
            root_com_ang_vel_b=torch.zeros((count, 3)),
            # 부위는 [왼발, 오른발] 둘뿐이다.
            body_link_pos_w=torch.tensor([[0.0, 0.096, 0.04], [0.0, -0.096, 0.04]]).repeat(
                count, 1, 1
            ),
            body_link_quat_w=quat_from_yaw(torch.zeros((count, 2))),
            body_link_lin_vel_w=torch.zeros((count, 2, 3)),
        )
        self.ball = SimpleNamespace(
            root_link_pos_w=torch.zeros((count, 3)),
            root_link_lin_vel_w=torch.zeros((count, 3)),
            root_link_ang_vel_w=torch.zeros((count, 3)),
        )
        self.contact = torch.zeros((count, 1, 10, 3))
        self.feet_contact = torch.zeros((count, 2, 3, 3))
        """``[왼발, 오른발]``이 땅에서 받는 힘(N)의 최근 세 physics step. 처음에는 두 발 모두 땅에 닿아 있다."""
        self.feet_contact[..., 2] = 50.0
        ball_entity = SimpleNamespace(
            data=self.ball,
            write_root_link_pose_to_sim=self._write_ball_pose,
            write_root_link_velocity_to_sim=self._write_ball_velocity,
        )
        self.robot_entity = SimpleNamespace(
            data=self.robot, find_bodies=lambda names, preserve_order: ([0, 1], names)
        )

        def sensor(**data) -> SimpleNamespace:
            """값만 있는 가짜 센서를 만든다."""
            return SimpleNamespace(data=SimpleNamespace(**data))

        self.ground = torch.zeros((count, 16, 3))  # 발밑 높이 센서가 맞은 점

        class Scene(dict):
            """이름으로 로봇과 공을 꺼내고 지형 칸과 센서를 따로 가진 가짜 scene."""

            env_origins = torch.zeros((count, 3))
            sensors = {
                "ball_robot": sensor(force_history=self.contact),
                "feet_ground": SimpleNamespace(
                    data=SimpleNamespace(force_history=self.feet_contact),
                    primary_names=["robot/left_foot_link", "robot/right_foot_link"],
                ),
                "height_scanner": sensor(hit_pos_w=self.ground, distances=torch.ones((count, 16))),
            }

        scene = Scene(robot=self.robot_entity, ball=ball_entity)
        if tiles is not None:
            names = list(dict.fromkeys(tiles))
            scene.terrain = SimpleNamespace(
                terrain_types=torch.tensor([names.index(name) for name in tiles]),
                cfg=SimpleNamespace(
                    terrain_generator=SimpleNamespace(sub_terrains=dict.fromkeys(names))
                ),
            )
        self.gait = SimpleNamespace(frequency=torch.full((count,), 1.5))
        """정책이 고른 걸음 박자(Hz). 명령이 읽는다."""
        self.env = SimpleNamespace(
            scene=scene,
            num_envs=count,
            device="cpu",
            step_dt=DT,
            common_step_counter=0,
            action_manager=SimpleNamespace(get_term=lambda _: self.gait),
            termination_manager=SimpleNamespace(terminated=torch.zeros(count, dtype=torch.bool)),
        )
        self.elapsed = 0.0
        """지금까지 흐른 시간(초)."""
        self.last_ended = torch.zeros(count, dtype=torch.bool)
        """가장 최근 step에 이벤트가 끝난 로봇. ``run``이 적는다."""
        self.recorded: list[tuple[BallKind, bool]] = []
        """``progress.record``에 들어간 (종류, 성공). 들어간 순서이다."""
        self.calls: list[tuple[torch.Tensor, ...]] = []
        """``progress.record``가 받은 인자 (kind, side, speed, success)."""

    def _write_ball_pose(self, pose, env_ids) -> None:
        """공을 옮긴다."""
        self.ball.root_link_pos_w[env_ids] = pose[:, :3]

    def _write_ball_velocity(self, velocity, env_ids=None) -> None:
        """공의 속도를 바꾼다."""
        rows = slice(None) if env_ids is None else env_ids
        self.ball.root_link_lin_vel_w[rows] = velocity[:, :3]
        self.ball.root_link_ang_vel_w[rows] = velocity[:, 3:]

    def pose(self) -> torch.Tensor:
        """로봇의 ``[x, y, yaw]``."""
        yaw = euler_xyz_from_quat(self.robot.root_link_quat_w)[2]
        return torch.cat((self.robot.root_link_pos_w[:, :2], yaw.unsqueeze(-1)), dim=-1)

    def turn_robot(self, yaw: float) -> None:
        """모든 로봇의 몸통을 world 방향 ``yaw``(rad)로 돌린다."""
        self.robot.root_link_quat_w[:] = quat_from_yaw(torch.tensor(yaw))

    def move_ball(self, x: float, y: float, z: float, vx: float, vy: float, vz: float) -> None:
        """모든 공을 같은 위치에 옮기고 같은 속도를 준다."""
        self.ball.root_link_pos_w[:] = torch.tensor([x, y, z])
        self.ball.root_link_lin_vel_w[:] = torch.tensor([vx, vy, vz])

    def touch(self, touching: bool = True) -> None:
        """로봇이 공에 닿아 있는지를 정한다. 다시 부를 때까지 그대로이다."""
        self.contact[:] = 0.0
        self.contact[..., 0] = 10.0 if touching else 0.0

    def _advance(self, walk: tuple[float, float]) -> None:
        """공을 속도대로, 로봇을 ``walk``(m/s)로 한 step 옮긴다. 갱신은 부르는 쪽이 한다."""
        step = torch.tensor([*walk, 0.0]) * DT
        self.ball.root_link_pos_w += self.ball.root_link_lin_vel_w * DT
        self.robot.root_link_pos_w += step
        self.robot.body_link_pos_w += step
        self.robot.root_com_lin_vel_w[:] = torch.tensor([*walk, 0.0])
        self.elapsed += DT

    def run(
        self,
        signal: KeeperSignal,
        seconds: float | None = None,
        *,
        until=None,
        limit_s: float | None = None,
        walk: tuple[float, float] = (0.0, 0.0),
    ) -> bool:
        """공을 속도대로(땅볼은 구르는 저항 포함) 옮기며 ``signal.update``를 부른다.

        ``seconds``를 주면 그 시간만큼, ``until``을 주면 그 조건이 참이 될 때까지(``limit_s``까지)
        돌린다. 로봇은 ``walk``(m/s)로 곧게 옮긴다. ``until``이 참이 되었는지를 돌려준다.
        """
        duration = seconds if seconds is not None else limit_s
        for _ in range(round(duration / DT)):
            self._advance(walk)
            self.last_ended = signal.update(self.pose(), torch.full((self.count,), DT))
            if until is not None and until():
                return True
        return until is None

    def count_steps(self, signal: KeeperSignal, flag, seconds: float) -> int:
        """``seconds`` 동안 돌리며 ``flag()``가 True인 (step, 로봇)의 수를 센다."""
        total = 0
        for _ in range(round(seconds / DT)):
            self.run(signal, seconds=DT)
            total += int(flag().sum())
        return total

    def strike(
        self,
        target: KeeperSignal | WalkGoalCommand,
        speed: float,
        angle: float = 0.0,
        swing: float = 0.0,
    ) -> None:
        """발이 공에 닿은 한 step을 만든다. 공은 world 방향 ``angle``로 ``speed``(m/s)로 나간다.

        ``target``은 그 step에 갱신할 신호나 명령이다. ``swing``은 그 step에 두 발이 같은 방향으로
        움직이는 속도(m/s)이다. 구르는 공은 발이 공 쪽으로 움직였을 때만 로봇이 찬 것이다.
        """
        heading = torch.tensor([math.cos(angle), math.sin(angle), 0.0])
        self.ball.root_link_lin_vel_w[:] = speed * heading
        self.robot.body_link_lin_vel_w[:] = swing * heading
        self.touch()
        if isinstance(target, WalkGoalCommand):
            self.step(target)
        else:
            self.run(target, seconds=DT)
        self.touch(False)
        self.robot.body_link_lin_vel_w[:] = 0.0

    # --- 명령 -------------------------------------------------------------------------------

    def command(
        self,
        *,
        keeper_share: float = 0.0,
        sight: BallSightCfg | None = None,
        keeper: KeeperCfg | None = None,
        **options,
    ) -> WalkGoalCommand:
        """이 환경의 목표 명령을 만들어 첫 episode를 시작한다.

        ``keeper_share``는 키퍼 episode의 비율이다(처음부터 그 값이다). 목표의 흔들림은 없고,
        ``sight``를 주지 않으면 공 좌표에도 잡음이 없다. 지형 칸(``tiles``)이 있는 환경이면 목표와
        이벤트가 그 칸을 따른다. ``keeper``로 골키퍼 설정 전체를, ``options``로 ``WalkGoalCommandCfg``의
        나머지 값을 바꾼다. 보상 함수가 읽을 수 있게 ``env.command_manager``도 채운다.
        """
        settings = dict(
            noise=GoalNoiseCfg(scale_range=(0.0, 0.0)),
            schedule=TrainingScheduleCfg(keeper_window=(-1, 0), keeper_share=keeper_share),
            keeper=keeper or KeeperCfg(sight=sight or BallSightCfg(**QUIET)),
            stay_on_terrain_patch=hasattr(self.env.scene, "terrain"),
        )
        term = WalkGoalCommandCfg(**{**settings, **options}).build(self.env)
        self.env.command_manager = SimpleNamespace(
            get_term=lambda _: term, get_command=lambda _: term.command
        )
        everyone = torch.arange(self.count)
        term.reset(everyone)
        term.compute(0.0, everyone)
        return term

    def step(
        self,
        command: WalkGoalCommand,
        seconds: float | None = DT,
        *,
        until=None,
        limit_s: float | None = None,
        walk: tuple[float, float] = (0.0, 0.0),
        before=None,
    ) -> bool:
        """공과 로봇을 옮기며 명령을 갱신한다. ``run``의 명령판이다.

        ``seconds`` 동안, 또는 ``until``을 주면 그 조건이 참이 될 때까지(``limit_s``까지) 돌린다.
        ``before``를 주면 step마다 명령을 갱신하기 전에 부른다. 환경이 보상을 명령보다 먼저 계산하는
        것과 같은 자리이다. ``until``이 참이 되었는지를 돌려준다.
        """
        duration = limit_s if until is not None else seconds
        for _ in range(round(duration / DT)):
            self._advance(walk)
            if before is not None:
                before()
            command.compute(DT)
            if until is not None and until():
                return True
        return until is None

    def reset(self, command: WalkGoalCommand, env_ids: torch.Tensor) -> dict[str, float]:
        """환경이 하듯 ``env_ids``의 episode를 새로 시작한다. 그 로봇들에만 dt 0으로 갱신한다."""
        log = command.reset(env_ids)
        dt = torch.full((self.count,), DT)
        dt[env_ids] = 0.0
        command.compute(dt)
        return log


class Drawing:
    """그리라고 받은 점과 선을 적어 두기만 하는 가짜 visualizer. 이름표(label)로 찾는다.

    명령의 ``_debug_vis_impl``에 넘겨서 Play 화면에 무엇을 그리는지 본다. 좌표는 ``[x, y, z]`` 목록이다.
    """

    def __init__(self) -> None:
        """아무것도 그리지 않은 상태로 시작한다."""
        self.spheres: dict[str, list[float]] = {}
        self.arrows: dict[str, tuple[list[float], list[float]]] = {}

    def get_env_indices(self, num_envs: int) -> range:
        """모든 로봇을 그린다."""
        return range(num_envs)

    def add_sphere(self, center, radius, color, label=None) -> None:
        """점의 중심을 적는다."""
        self.spheres[label] = [float(value) for value in center]

    def add_arrow(self, start, end, color, width=0.015, label=None) -> None:
        """선의 시작과 끝을 적는다."""
        self.arrows[label] = ([float(value) for value in start], [float(value) for value in end])


def fake_keeper(count: int, **given) -> SimpleNamespace:
    """보상이 읽는 값만 가진 가짜 ``KeeperSignal``. 로봇마다 값 하나씩 주고, 주지 않은 값은 0(False)이다.

    이름은 ``active``, ``waiting``, ``ball_near``, ``following_through``, ``conceded``, ``wrong``,
    ``saved``, ``trapped``, ``direction_score``, ``speed_score``, ``strong_score``, 예측 통과점의
    ``valid``, ``height``, ``time``, ``point``(world x, y와 땅에서 잰 높이), ``ball_b``(로봇 기준 공),
    ``ball_velocity``, ``approach_speed``(공을 돌아가는 거리가 줄어드는 속도)이다.
    """

    def flag(name: str) -> torch.Tensor:
        """로봇별 참/거짓 ``(count,)``."""
        return torch.tensor(given.pop(name, [False] * count), dtype=torch.bool)

    def number(name: str, *shape: int) -> torch.Tensor:
        """로봇별 값 ``(count, *shape)``."""
        zeros = torch.zeros((count, *shape)).tolist()
        return torch.tensor(given.pop(name, zeros), dtype=torch.float32)

    approach = number("approach_speed")
    keeper = SimpleNamespace(
        active=flag("active"),
        waiting=flag("waiting"),
        ball_near=flag("ball_near"),
        following_through=flag("following_through"),
        conceded=flag("conceded"),
        wrong_touch=flag("wrong"),
        save=SimpleNamespace(saved=flag("saved"), trapped=flag("trapped")),
        clear=SimpleNamespace(
            direction_score=number("direction_score"),
            speed_score=number("speed_score"),
            strong_score=number("strong_score"),
        ),
        crossing=Crossing(
            flag("valid"), torch.zeros(count), number("height"), number("time"), number("point", 3)
        ),
        ball_b=number("ball_b", 3),
        ball=SimpleNamespace(velocity=number("ball_velocity", 3)),
        approach_speed=lambda _: approach,
        far_ball_approach=lambda velocity: torch.zeros(count),
        # 진짜 설정이다. 높이 센서의 이름과 슛의 높이 범위(높이 구분의 경계)를 여기서 읽는다.
        cfg=KeeperCfg(),
    )
    assert not given, f"모르는 이름: {sorted(given)}"
    return keeper


def same_events(
    count: int = 1,
    *,
    kind: BallKind,
    position: tuple[float, float, float],
    velocity: tuple[float, float, float] = (0.0, 0.0, 0.0),
    t_on: float = 1.5,
    cancel_after_s: float = math.inf,
    direction: float = 0.0,
    goal_offset: tuple[float, float] = (0.35, 0.0),
    side: float = 1.0,
) -> SampledEvents:
    """모든 로봇에 같은 이벤트를 주는 ``SampledEvents``. 도착 속도는 공의 속도 크기이다."""
    return SampledEvents(
        kind=torch.full((count,), int(kind)),
        ball_position=torch.tensor([position]).repeat(count, 1),
        ball_velocity=torch.tensor([velocity]).repeat(count, 1),
        direction=torch.full((count,), direction),
        goal_offset=torch.tensor([goal_offset]).repeat(count, 1),
        t_on=torch.full((count,), t_on),
        cancel_after_s=torch.full((count,), cancel_after_s),
        side=torch.full((count,), side),
        speed=torch.full((count,), math.hypot(*velocity)),
    )
