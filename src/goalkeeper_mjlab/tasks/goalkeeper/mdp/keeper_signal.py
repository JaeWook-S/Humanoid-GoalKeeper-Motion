"""골키퍼 신호 1을 켜고 끄며, 그동안 공과 로봇을 지켜본다.

실제로는 BT가 신호, 공 좌표, 목표를 보낸다. 이 파일은 학습에서 그 BT를 대신할 뿐이고, 배포 코드에
옮길 것은 없다. 규칙과 값은 DESIGN.md 5.3절(신호를 켜고 끄는 규칙), 8.2절(판정)에 있다. 끝난
이벤트가 성공인지는 ``keeper_success.py``가 정한다(11.6절).

이벤트는 ``start``가 공을 놓을 때 시작한다. 가까운 공과 먼 공은 놓자마자 신호가 1이다(``active``).
슛은 신호 0인 채로 기다리다가(``pending``) 켜는 규칙이 맞으면 1이 된다.

한 step(``update``)의 순서는 다음과 같다.

1. 공의 위치와 속도를 읽고 굴린다.
2. 로봇 기준 공, 예측 통과점, 골라인까지의 시간, 골문으로 가는 공인지를 계산한다.
3. 정책이 볼 공 좌표를 만든다(기다리는 중과 신호 1인 로봇 모두).
4. 걷어냄, 막음, 발 앞에 멈춤을 판정한다.
5. 기다리던 이벤트 가운데 켜는 규칙이 맞은 것의 신호를 켠다.
6. 끄는 규칙이 맞은 이벤트를 끝낸다.
7. 끝난 이벤트의 성공을 센다.

이벤트가 끝나도 공은 그 자리에 남는다. 걷어낸 공은 멈출 때까지 지켜보고, 홈 근처의 골라인 앞에
멈추면 새 가까운 공 이벤트로 신호를 다시 켠다(``rearmed``). 골라인 앞은 가까운 공을 놓을 때와 같이
공 중심이 골라인에서 반지름 이상 앞이라는 뜻이다. 골라인 뒤에 멈춘 공은 죽은 공이어서 다시 켜지 않고,
지켜보기만 끝낸다. Episode를 reset할 때는 ``reset``이 그 지켜보기까지 끝내고 공을 치운다.

판정(``clear``, ``save``)은 이벤트가 진행 중인 로봇에서만 한다. 이벤트가 끝나면 지켜보던 접촉은 멈춰
있다가 다음 ``start``에서 지워지므로, ``save.saved``, ``save.trapped``, ``clear``의 판정과 점수는
이벤트가 진행 중인 step에만 나온다. 공이 치워지면(``ball.parked``) 그 이벤트는 판정 없이 끝낸다.

걷어냄이나 막음을 지켜보는 0.2초 동안에는 아래의 끝으로 이벤트를 끝내지 않고, 판정이 나는 step까지
기다린다.

- 위협 없음, 빗나감(골라인을 넘어간 공 포함): 걷어냄을 지켜보는 동안과 막음을 지켜보는 동안
- 걷어냄: 막음을 지켜보는 동안(걷어냄 판정이 먼저 난 경우)

먼저 끝내면 판정기가 멈춰서 막음이 나오지 않기 때문이다. 빠르게 튕겨 나간 공과, 여러 번 닿은 끝에
걷어낸 공이 그렇다. 실점, 잃음, 취소, 시간 초과, 지형 칸 밖으로 나가거나 치워진 공은 기다리지 않고
끝낸다.

``dt``가 0인 로봇의 상태는 바뀌지 않으므로, 일부 로봇만 reset해도 나머지에 영향이 없다. 한 step짜리
판정(``conceded``, ``cancelled``, ``ball_left``, ``rearmed``, ``save.saved``, ``save.trapped``,
``clear``의 판정과 점수)도 그렇다. 판정은 다음 step의 보상이 읽는데, 환경의 ``reset(env_ids=...)``는
그 사이에 모든 로봇의 ``dt``를 0으로 두고 한 번 더 갱신한다. 그 갱신이 판정을 지우면 보상이 빠지므로
``dt``가 0인 로봇의 판정은 지난 갱신의 값 그대로 두고, 시간이 흐르는 다음 갱신에서 새로 정한다.
Reset한 로봇의 판정은 ``reset``이 지운다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from .ball import Ball, BallMotionCfg
from .ball_sight import BallSight, BallSightCfg
from .goal_tracking import wrap_to_pi
from .keeper_levels import BallKind, KeeperProgress, KeeperProgressCfg
from .keeper_sampling import KeeperSamplingCfg, SampledEvents, goal_near_ball, sample_goal_mouth
from .keeper_success import FAR_ADVANCE_LIMIT, judge_ending
from .keeper_tracking import (
    ApproachCfg,
    ClearJudgeCfg,
    ClearState,
    ClearTracker,
    SaveJudgeCfg,
    SaveState,
    SaveTracker,
    path_to_ball,
)
from .shots import (
    Crossing,
    GoalMouth,
    crossed_goal,
    on_target,
    predict_crossing,
    time_to_goal_line,
)
from .state import terrain_height

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

# 판정과 보상이 쓰는 거리(m). KeeperCfg에 자리가 없어 여기에 둔다. 값은 DESIGN.md의 것이다.
# 공이 로봇에서 이 안에 있으면 걷어내야 하는 가까운 공이다. 8.2절의 clear_time, goal_progress
BALL_NEAR_DISTANCE = 1.5
# [제안] 공이 로봇에서 이보다 멀면 far_ball_approach를 전부 준다. 1.5 m부터 서서히 커진다. 8.2절
FAR_BALL_DISTANCE = 2.0
# 더해 온 시간이 기준 시간에 닿았는지 볼 때의 여유(초). float32로 0.02초씩 더한 오차를 넘긴다.
_TIME_SLACK = 1e-4


@dataclass
class KeeperCfg:
    """골키퍼 설정 묶음. 난이도별 값은 ``keeper_levels.py``에 있다."""

    ball: BallMotionCfg = field(default_factory=BallMotionCfg)
    sight: BallSightCfg = field(default_factory=BallSightCfg)
    sampling: KeeperSamplingCfg = field(default_factory=KeeperSamplingCfg)
    clear: ClearJudgeCfg = field(default_factory=ClearJudgeCfg)
    save: SaveJudgeCfg = field(default_factory=SaveJudgeCfg)
    progress: KeeperProgressCfg = field(default_factory=KeeperProgressCfg)
    approach: ApproachCfg = field(default_factory=ApproachCfg)
    contact_sensor: str = "ball_robot"
    height_sensor: str = "height_scanner"


def should_turn_on(
    time_to_goal: torch.Tensor,
    on_target: torch.Tensor,
    from_home: torch.Tensor,
    t_on: torch.Tensor,
    near_radius: float,
) -> torch.Tensor:
    """신호를 켤 때인가 ``(N,)``. DESIGN.md 5.3절의 "켜짐"이다.

    공이 골문으로 오고 있고(``on_target``) 골라인까지 ``t_on``초 안에 닿거나, 공이 홈에서
    ``near_radius`` 안에 있으면 켠다. ``time_to_goal``은 골라인까지 남은 시간(초), ``from_home``은
    홈에서 공까지의 거리(m)이다.
    """
    return (on_target & (time_to_goal <= t_on)) | (from_home <= near_radius)


def no_threat(
    from_home: torch.Tensor, toward_goal_speed: torch.Tensor, near_radius: float
) -> torch.Tensor:
    """공이 위협이 아닌가 ``(N,)``. DESIGN.md 5.3절의 "꺼짐 1b"의 조건이다.

    공이 홈에서 ``near_radius`` 밖에 있고 골대로 오고 있지 않으면 True이다. ``toward_goal_speed``는
    공이 골라인으로 다가가는 속도(m/s)이고, 멈춘 공은 0, 멀어지는 공은 음수이다.
    """
    return (from_home > near_radius) & (toward_goal_speed <= 0.0)


class KeeperSignal:
    """로봇마다 골키퍼 신호, 공, 골문, 걷어낼 방향, 판정 결과를 관리한다."""

    def __init__(
        self, env: ManagerBasedRlEnv, robot: Entity, cfg: KeeperCfg, *, bumpy: bool
    ) -> None:
        """이벤트가 없는 상태로 준비한다. ``bumpy``는 지형 칸으로 나뉜 요철 지형인지를 뜻한다."""
        self._env, self._robot, self.cfg = env, robot, cfg
        self._on_patch = bumpy  # 평지(Play, 평지 평가)에는 지형 칸이 없다.
        n, device = env.num_envs, env.device
        self.ball = Ball(env, cfg.ball, bumpy=bumpy)
        self.sight = BallSight(n, device, cfg.sight, env.step_dt)
        self.clear = ClearTracker(n, device, cfg.clear)
        self.save = SaveTracker(n, device, cfg.save)
        self.progress = KeeperProgress(cfg.progress)
        feet = ("left_foot_link", "right_foot_link")
        self._feet = robot.find_bodies(feet, preserve_order=True)[0]
        self._everyone = torch.arange(n, device=device)

        def zeros(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
            """0(False)으로 채운 로봇별 상태 ``(n, *shape)``."""
            return torch.zeros((n, *shape), dtype=dtype, device=device)

        def flags() -> torch.Tensor:
            """False로 채운 로봇별 표시 ``(n,)``."""
            return zeros(dtype=torch.bool)

        width, height = cfg.sampling.goal_sizes[0]
        self.goal = GoalMouth(zeros(2), zeros(), zeros() + width, zeros() + height)
        """로봇마다의 골문. ``place_goal``이 정한다."""
        self.home = zeros(2)
        """홈 ``[x, y]``(world). 골문을 정할 때 로봇이 서 있던 자리이다."""
        self.kind = torch.full((n,), int(BallKind.NONE), device=device)
        """이벤트의 종류(``BallKind``). 이벤트가 없으면 ``NONE``이다."""
        self.pending = flags()
        """공은 놓였고 신호는 아직 0인 로봇. 슛이 켜는 규칙을 기다리는 중이다."""
        self.active = flags()
        """신호. True면 정책에 1이 들어간다."""
        self.direction = zeros()
        """걷어낼 방향(world, rad)."""
        self.crossing = Crossing(flags(), zeros(), zeros(), zeros(), zeros(3))
        """이번 step의 예측 통과점. 진짜 공으로 계산한다. 높이는 발밑 땅에서 잰 값이다."""
        self.ball_b = zeros(3)
        """로봇 기준 진짜 공 ``[x, y, z]``. z는 발밑 땅에서 공 중심까지의 높이이다. 보상과 critic만 쓴다."""
        self.conceded = flags()
        """이번 step에 실점했는가. 이벤트마다 한 번이다."""
        self.cancelled = flags()
        """이번 step에 무작위 취소로 신호가 꺼졌는가."""
        self.ball_left = flags()
        """이번 step에 공이 지형 칸 밖으로 나갔거나 치워져서 이벤트가 끝났는가."""
        self.rearmed = flags()
        """이번 step에, 약하게 걷어낸 공이 홈 근처의 골라인 앞에 멈춰서 새 가까운 공으로 신호가 다시 켜졌는가."""

        # 이벤트마다 정하는 값
        self._goal_offset = zeros(2)
        self._t_on = zeros()
        self._cancel_after = zeros() + math.inf  # 신호가 켜진 뒤 취소되는 때(초)
        self._off_after = zeros()  # 걷어냈거나 닿은 공이 위협이 아니게 된 뒤 꺼지기까지(초)
        self._idle_after = zeros()  # 닿지 않은 공이 위협이 아닌 채로 이만큼 지나면 꺼진다(초).
        self._side, self._speed = zeros(), zeros()  # 성공률에 넘기는 좌우와 도착 속도
        self._ground_shot = flags()  # 땅볼 슛인가. 발 앞에 멈춤 판정이 쓴다.
        # 이벤트 동안 쌓는 값
        self._stage_s = zeros()  # 공을 놓은 뒤 지난 시간(초). 신호가 켜지면 0부터 다시 잰다.
        self._kicked_s = zeros()  # 걷어냄 판정 뒤 지난 시간(초)
        self._quiet_s = zeros()  # 공이 위협이 아닌 채로 이어진 시간(초)
        self._counted = ~flags()  # 성공률에 이미 셌거나 세지 않기로 한 이벤트인가
        self._conceded = flags()  # 이 이벤트에서 실점했는가
        self._in_front = flags()  # 이 이벤트에서 공이 골라인 앞에 있던 적이 있는가
        self._cleared_well = flags()  # 걷어냈고 성공 기준(2 m/s, 45도)까지 통과했는가
        self._advance = zeros()  # 먼 공이 홈 근처 밖에 있는 동안 공 쪽으로 다가간 거리(m)
        self._went_out = flags()  # 그 거리가 FAR_ADVANCE_LIMIT를 넘은 적이 있는가
        self._entered = flags()  # 신호가 켜진 동안 공이 홈 근처 안에 있던 적이 있는가
        self._since_block = zeros(dtype=torch.long)  # 오던 공에 처음 닿은 step이 1. 그 전에는 0
        self._excused = flags()  # 가장 최근의 걷어냄 지켜보기가 막은 직후에 시작됐는가
        self._resting = flags()  # 걷어낸 공이 어디에 멈추는지 지켜보는 중인가. 멈추면 끝난다.
        # 직전 step의 값
        self._kicking_foot = zeros(dtype=torch.long)
        self._robot_before = zeros(2)
        self._ball_before = zeros(3)  # 발밑 땅에서 잰 높이
        self._last_speed = zeros()  # 공의 수평 속도(m/s)

    # --- 다른 곳에서 읽는 값 ----------------------------------------------------------------

    @property
    def waiting(self) -> torch.Tensor:
        """신호가 1이고 아직 걷어내지 못한 로봇. 시간 벌점과 접근 보상이 쓴다."""
        return self.active & ~self.clear.kicked

    @property
    def ball_near(self) -> torch.Tensor:
        """공이 로봇에서 ``BALL_NEAR_DISTANCE``(1.5 m) 안에 있는가."""
        return torch.linalg.vector_norm(self.ball_b[:, :2], dim=-1) < BALL_NEAR_DISTANCE

    @property
    def following_through(self) -> torch.Tensor:
        """걷어내는 중이거나 걷어낸 로봇. 몸 기울기 벌점이 두 배가 된다(B-Human) [v3].

        v3의 식 ``(clear.steps > 0) | (active & clear.kicked)``와 뜻이 같다: 걷어내려고 공에 닿은 뒤
        지켜보는 0.2초 동안, 그리고 걷어낸 뒤 신호가 꺼질 때까지이다. 오는 공을 막기만 한 접촉으로는
        걷어냄 지켜보기가 시작되지 않으므로 켜지지 않는다. 막은 뒤에도 공 뒤로 돌아가 걷어내야 하는데,
        그동안 벌점이 두 배이면 안 된다(DESIGN.md 8.2절).

        지켜보는 동안에도 ``active``를 곱한다. 걷어냄 지켜보기는 신호가 1일 때만 시작되므로 이벤트가
        진행 중이면 v3의 식과 값이 같다. 다른 것은 지켜보는 도중에 끝난 이벤트뿐이다. 판정기가 멈춰서
        ``clear.steps``가 다음 ``start``까지 0보다 큰 채로 남으므로, ``active``를 곱하지 않으면 이벤트가
        없는 동안 계속 True가 된다.
        """
        return self.active & ((self.clear.steps > 0) | self.clear.kicked)

    @property
    def wrong_touch(self) -> torch.Tensor:
        """이번 step에 벌점을 줄 잘못 건드림 ``(N,)``.

        ``clear.wrong``에서, 오던 공에 처음 닿은 뒤 ``save.cfg.trap_steps``(0.3초) 안에 시작된
        지켜보기에서 나온 것을 뺀다. 막은 공이 발에 닿아 멈춰 있는 것은 잘못 건드린 것이 아니다
        (DESIGN.md 8.2절). 닿은 뒤 지난 step 수는 ``_note_block``이 센다.
        """
        return self.clear.wrong & ~self._excused

    def ball_input(self) -> torch.Tensor:
        """정책이 보는 공 입력 ``(N, 46)``: 최근 10 step, 옛 시점 5개, 마지막으로 본 뒤 지난 시간.

        신호가 0이면 모두 0이다. 신호가 1이면 켜지기 전의 기록도 함께 들어 있다(DESIGN.md 4.1절).
        """
        sight = self.sight
        seen = torch.cat((sight.frames(), sight.old(), sight.age.unsqueeze(-1)), dim=-1)
        return seen * self.active.unsqueeze(-1)

    def true_goal(self) -> torch.Tensor:
        """진짜 공으로 계산한 목표 ``[x, y, theta]``(world). 공이 움직이면 함께 움직인다."""
        return goal_near_ball(self.ball.position, self.direction, self._goal_offset)

    def observed_goal(self, pose: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        """BT가 보내는 목표. BT도 보이는 공으로 계산하므로 정책이 보는 공과 오차가 같다 [v3].

        각도는 공과 상관없이 정해지므로 ``observed``에 담긴 값을 그대로 쓴다.
        """
        cos, sin = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
        x, y = self.sight.seen[:, 0], self.sight.seen[:, 1]
        ball = pose[:, :2] + torch.stack((cos * x - sin * y, sin * x + cos * y), dim=-1)
        return goal_near_ball(ball, observed[:, 2], self._goal_offset)

    def approach_speed(self, robot_xy: torch.Tensor) -> torch.Tensor:
        """공을 돌아가는 거리가 줄어드는 속도(m/s) [v3]. 공이 움직여서 줄어든 것은 세지 않는다.

        아직 걷어내지 못한 공이 로봇에서 1.5 m 안에 있을 때만 센다(``ball_near``).
        """
        ball = self.ball.current_position()[:, :2]
        before = path_to_ball(self._robot_before, ball, self.direction, self.cfg.approach)
        now = path_to_ball(robot_xy, ball, self.direction, self.cfg.approach)
        approaching = self.waiting & (self.clear.steps == 0) & self.ball_near
        return torch.where(approaching, (before - now) / self._env.step_dt, 0.0)

    def far_ball_approach(self, robot_velocity_xy: torch.Tensor) -> torch.Tensor:
        """먼 공 쪽으로 다가가는 속도(m/s, 0 이상) ``(N,)``. 신호가 0이면 0이다(DESIGN.md 8.2절).

        ``robot_velocity_xy``는 로봇의 수평 속도 ``(N, 2)``(world)이다. 공 쪽 성분만 세므로 옆이나
        골대 쪽으로 움직이는 것은 0이다. 공이 로봇에서 1.5 m보다 멀 때부터 서서히 커지고 2 m부터
        전부 센다.
        """
        to_ball = self.ball.position[:, :2] - self._robot_before
        distance = torch.linalg.vector_norm(to_ball, dim=-1)
        toward = to_ball / distance.clamp_min(1e-6).unsqueeze(-1)
        speed = (robot_velocity_xy * toward).sum(dim=-1).clamp_min(0.0)
        span = FAR_BALL_DISTANCE - BALL_NEAR_DISTANCE
        far = ((distance - BALL_NEAR_DISTANCE) / span).clamp(0.0, 1.0)
        return torch.where(self.active, speed * far, 0.0)

    # --- 골문과 이벤트 ----------------------------------------------------------------------

    def place_goal(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """``env_ids``의 로봇 뒤에 골문을 새로 두고, 로봇이 선 자리를 홈으로 정한다.

        ``pose``는 모든 로봇의 ``[x, y, yaw]``이다. 키퍼 episode를 시작할 때 부른다.
        """
        goal, home = sample_goal_mouth(pose[env_ids], self.cfg.sampling)
        for kept, new in zip(self.goal, goal, strict=True):
            kept[env_ids] = new
        self.home[env_ids] = home

    def start(self, env_ids: torch.Tensor, events: SampledEvents, pose: torch.Tensor) -> None:
        """새 이벤트를 시작한다. 공을 놓고, 가까운 공과 먼 공은 신호를 바로 1로 켠다.

        슛은 신호 0인 채로 켜는 규칙을 기다린다. ``events``의 값은 ``env_ids``의 순서이고 ``pose``는
        모든 로봇의 ``[x, y, yaw]``이다. 공의 높이는 바닥에서 잰 값으로 받아, 로봇 발밑 땅의 높이를
        더해서 놓는다.
        """
        if len(env_ids) == 0:
            return
        lift = torch.zeros_like(events.ball_position)
        lift[:, 2] = self._ground()[env_ids]
        self.ball.place(env_ids, events.ball_position + lift, events.ball_velocity)
        self.direction[env_ids] = wrap_to_pi(events.direction)
        self._goal_offset[env_ids] = events.goal_offset
        self._t_on[env_ids] = events.t_on
        at_once = (events.kind == BallKind.NEAR) | (events.kind == BallKind.FAR)
        self._open(
            env_ids, pose, events.kind, at_once, events.side, events.speed, events.cancel_after_s
        )

    def stop(self, env_ids: torch.Tensor) -> None:
        """이벤트를 끝내고 신호를 0으로 끈다. 공은 그 자리에 남고, 성공률에는 넣지 않는다.

        켜는 규칙을 기다리던 슛도 끝난다. 지켜보던 접촉의 판정(막음, 걷어냄)은 더 나오지 않는다.
        이미 끝난 이벤트에는 아무 일도 하지 않는다. 그래서 걷어낸 공이 홈 근처의 골라인 앞에 멈추는지
        지켜보는 것은 이어지고(``rearmed``), 이벤트가 끝난 로봇에 걷기 목표를 주면서 불러도 된다.
        """
        self.active[env_ids] = False
        self.pending[env_ids] = False
        self.kind[env_ids] = int(BallKind.NONE)
        self._counted[env_ids] = True

    def reset(self, env_ids: torch.Tensor) -> None:
        """Episode를 reset하는 로봇의 이벤트를 끝내고 공을 치운다. 성공률에는 넣지 않는다.

        ``stop``이 하는 일에 더해, 걷어낸 공이 어디에 멈추는지 지켜보던 것을 끝내고 공을 치워 둔다
        (``ball.park``). 그래서 지난 episode의 공이 홈 근처의 골라인 앞에 멈춰도 신호를 다시 켜지
        못한다(``rearmed``). ``stop``은 episode 안에서 쓰고 그 지켜보기를 남겨 둔다.

        아직 읽지 않은 한 step짜리 판정도 지운다. 지난 episode의 판정이 새 episode의 첫 보상에
        들어가면 안 된다. Reset한 로봇의 첫 갱신은 ``dt``가 0이어서 ``update``는 판정을 그대로 둔다.
        ``stop``은 판정을 남긴다(이벤트가 끝나는 갱신에서 명령이 부르고, 판정은 그다음 보상이 읽는다).
        """
        self.stop(env_ids)
        self._resting[env_ids] = False
        for verdict in (self.conceded, self.cancelled, self.ball_left, self.rearmed):
            verdict[env_ids] = False
        self.clear.forget_verdicts(env_ids)
        self.save.forget_verdicts(env_ids)
        self.ball.park(env_ids)

    def pass_by(
        self, env_ids: torch.Tensor, position: torch.Tensor, velocity: torch.Tensor
    ) -> None:
        """이벤트 없이 공만 놓는다. 신호 0인 채로 로봇 옆을 지나가는 공이다(DESIGN.md 7.3절).

        ``position``과 ``velocity``는 ``(len(env_ids), 3)``이고, 높이는 ``start``처럼 바닥에서 잰
        값이어서 로봇 발밑 땅의 높이를 더해서 놓는다. 진행 중이던 이벤트와, 걷어낸 공이 어디에
        멈추는지 지켜보던 것은 끝낸다. 그래서 이 공이 홈 근처에 멈춰도 신호를 다시 켜지 않는다
        (``rearmed``). 성공률에는 넣지 않는다.
        """
        if len(env_ids) == 0:
            return
        self.stop(env_ids)
        self._resting[env_ids] = False
        lift = torch.zeros_like(position)
        lift[:, 2] = self._ground()[env_ids]
        self.ball.place(env_ids, position + lift, velocity)

    def give_up(self, env_ids: torch.Tensor) -> None:
        """신호가 켜진 채 넘어졌거나 명령 시간이 끝난 이벤트를 실패로 센다. 이벤트마다 한 번만 센다.

        신호가 아직 켜지지 않은 슛은 세지 않는다. 신호를 끄는 것은 ``stop``이 한다.
        """
        failed = env_ids[self.active[env_ids] & ~self._counted[env_ids]]
        self._counted[failed] = True
        if len(failed) > 0:
            success = torch.zeros(len(failed), dtype=torch.bool, device=failed.device)
            self.progress.record(
                self.kind[failed], self._side[failed], self._speed[failed], success
            )

    def _open(
        self,
        env_ids: torch.Tensor,
        pose: torch.Tensor,
        kind: torch.Tensor,
        signal: torch.Tensor,
        side: torch.Tensor,
        speed: torch.Tensor,
        cancel_after: torch.Tensor,
    ) -> None:
        """``env_ids``의 지난 이벤트 기록을 지우고, 지금 놓여 있는 공으로 새 이벤트를 연다.

        ``signal``이 True인 로봇은 신호가 바로 1이다. 나머지는 켜는 규칙을 기다린다. 시간 제한은
        여기서 시작하고, 기다리던 신호가 켜지면 그때부터 다시 잰다. ``side``와 ``speed``는 성공률에
        넘길 좌우와 도착 속도, ``cancel_after``는 신호가 켜진 뒤 취소되는 때(초)이다.
        """
        sampling, count = self.cfg.sampling, len(env_ids)
        self.kind[env_ids] = kind
        self.active[env_ids] = signal
        self.pending[env_ids] = ~signal
        self._side[env_ids] = side
        self._speed[env_ids] = speed
        self._ground_shot[env_ids] = kind == BallKind.GROUND
        self._cancel_after[env_ids] = cancel_after
        self._off_after[env_ids] = self._uniform(count, *sampling.signal_off_s)
        self._idle_after[env_ids] = self._uniform(count, *sampling.idle_off_s)
        for value in (
            self._stage_s, self._kicked_s, self._quiet_s, self._counted, self._conceded,
            self._cleared_well, self._advance, self._went_out, self._entered,
            self._since_block, self._excused, self._resting,
        ):  # fmt: skip
            value[env_ids] = 0

        position = self._above_ground(self.ball.position, self._ground())
        self.ball_b = self._to_body(position, pose)
        self._ball_before[env_ids] = position[env_ids]
        self._in_front[env_ids] = self._goal_line(position, self.ball.velocity)[0][env_ids] > 0.0
        self._robot_before[env_ids] = pose[env_ids, :2]
        rolling = torch.linalg.vector_norm(self.ball.velocity[env_ids, :2], dim=-1)
        self._last_speed[env_ids] = rolling
        real_match = self.progress.level.real_match
        self.sight.start(env_ids, self.ball_b[env_ids], real_match=real_match)
        self.clear.start(env_ids, rolling)
        self.save.start(env_ids, speed)

    # --- 매 step ----------------------------------------------------------------------------

    def update(self, pose: torch.Tensor, dt: torch.Tensor) -> torch.Tensor:
        """한 step 진행하고, 이번에 이벤트가 끝난 로봇을 돌려준다. ``dt``가 0이면 그대로 둔다.

        ``pose``는 모든 로봇의 ``[x, y, yaw]``, ``dt``는 로봇별 경과 시간(초)이다. ``dt``가 0인
        로봇은 한 step짜리 판정도 지난 갱신의 값 그대로이고, 돌려주는 값에는 들어가지 않는다(끝난
        이벤트는 한 번만 끝난다).
        """
        cfg, sampling, live = self.cfg, self.cfg.sampling, dt > 0
        near_radius = sampling.near_radius

        # 1. 공을 읽고 굴린다.
        self.ball.refresh()
        self.ball.roll(dt)

        # 2. 로봇 기준 공, 예측 통과점, 골라인까지의 시간, 골문으로 가는 공인가.
        #    shots.py의 높이는 바닥에서 잰 값이므로 로봇 발밑 땅의 높이를 뺀다.
        ground = self._ground()
        position, velocity = self._above_ground(self.ball.position, ground), self.ball.velocity
        self.ball_b = self._to_body(position, pose)
        self.crossing = predict_crossing(position, velocity, pose[:, :2], self.ball.radius)
        speed = torch.linalg.vector_norm(velocity[:, :2], dim=-1)
        time_to_goal = time_to_goal_line(position, velocity, self.goal)
        # "골대로 가는 공"은 가는 길이 골문 안이고 골라인까지 닿는 공이다.
        goal_bound = on_target(position, velocity, self.goal) & time_to_goal.isfinite()
        from_home = torch.linalg.vector_norm(position[:, :2] - self.home, dim=-1)
        front, closing = self._goal_line(position, velocity)
        # 멈춘 공(still_speed보다 느린 공)과 골라인 뒤의 공은 골대 쪽으로 오는 공이 아니다.
        coming = (front > 0.0) & (closing > 0.0) & (speed >= cfg.clear.still_speed)
        # 이벤트가 진행 중인 로봇(running). 치워진 공(지형 밖으로 떨어진 공도 치워진다)의 이벤트는
        # 판정하지 않고 끝낸다. 치우는 자리로 옮겨진 것이 실점이나 막음이 되면 안 된다.
        event = live & (self.pending | self.active)
        off_field = self.ball.parked | self._ball_outside_patch()
        running = event & ~self.ball.parked
        event_dt = torch.where(running, dt, 0.0)

        # 3. 판정. 이벤트가 진행 중인 로봇에서만 시간이 흐른다(event_dt). 끝난 이벤트의 지켜보기는
        #    멈춰 있다가 다음 start에서 지워지므로, 끝난 뒤에 막음이나 걷어냄이 나오지 않는다.
        #    실점한 뒤에는 "골대로 가는 공"을 True로 넘겨야 맞고 들어간 공이 막음이 되지 않는다.
        #    시간이 흐르지 않은 로봇(frozen)의 한 step짜리 판정은 판정기도 지난 값 그대로 둔다.
        frozen = ~live
        touched = self._touching() & running
        conceded = running & crossed_goal(self._ball_before, position, self.goal)
        self._conceded |= conceded
        self._note_block(touched, running)
        self.clear.update(self._clear_state(touched, ground), event_dt, frozen)
        self.save.update(
            SaveState(
                touched=touched,
                on_target=goal_bound | self._conceded,
                ball_speed=speed,
                ball_b=self.ball_b[:, :2],
                ground=self._ground_shot,
            ),
            event_dt,
            frozen,
        )
        self._note_clear(running)
        kicked = self.clear.kicked

        # 4. 정책이 볼 공 좌표. 신호가 켜지기 전의 기록도 입력에 들어가므로 기다리는 중에도 본다.
        #    공이 발밑에 가려지는 것은 걷어내려고 닿은 뒤 지켜보는 동안과 걷어낸 뒤이다. 막기만 한
        #    공은 가려지지 않는다. 가리면 0.5초 뒤 신호가 꺼져서 멈춘 공을 걷어낼 수 없다.
        self.sight.update(self.ball_b, (self.clear.steps > 0) | kicked, running)

        # 5. 켜기. 시간 제한(8초)은 공을 놓은 때부터 재다가, 신호가 켜지는 순간 0부터 다시 잰다.
        turn_on = self.pending & running
        turn_on &= should_turn_on(time_to_goal, goal_bound, from_home, self._t_on, near_radius)
        self._stage_s = torch.where(turn_on, 0.0, self._stage_s + event_dt)
        self.pending &= ~turn_on
        self.active |= turn_on
        active, waiting = running & self.active, running & self.pending
        self._note_far_ball(active, pose, position, from_home > near_radius)

        # 6. 끄기 (DESIGN.md 5.3절). 걷어냄 → 위협 없음 → 실점 → 빗나감 → 잃음 → 취소 → 시간 초과
        #    막았는지 지켜보는 0.2초 동안에는 걷어냄, 위협 없음, 빗나감으로 끄지 않는다. 이벤트가 끝나면
        #    판정기가 멈추므로, 먼저 끄면 막음(save.saved)이 나오지 않는다. 걷어냄 판정보다 늦게 시작된
        #    막음 지켜보기(정강이, 발에 닿은 뒤 다시 닿아 걷어낸 공)도 마찬가지이다. 판정한 step에는
        #    지켜보기가 끝나 있어서 그 step에 끌 수 있다. 위협 없음과 빗나감은 걷어냈는지 지켜보는
        #    동안에도 기다린다(판정이 나면 이벤트는 "걷어냄"으로 끝난다). 실점, 잃음, 취소, 시간 초과,
        #    칸 밖으로 나가거나 치워진 공은 기다리지 않고 끝낸다.
        saving = self.save.watching
        judging = (self.clear.steps > 0) | saving
        self._kicked_s = torch.where(running & self.clear.good, 0.0, self._kicked_s + event_dt)
        cleared = active & kicked & (self._kicked_s >= self._off_after - _TIME_SLACK) & ~saving
        quiet = active & no_threat(from_home, torch.where(coming, closing, 0.0), near_radius)
        self._quiet_s = torch.where(
            quiet, self._quiet_s + dt, torch.where(live, 0.0, self._quiet_s)
        )
        waited = torch.where(self.save.touched_ever, self._off_after, self._idle_after)
        quiet_off = quiet & (self._quiet_s >= waited - _TIME_SLACK) & ~judging & ~kicked
        # 홈 근처의 공은 켜는 규칙이 맞으므로, 길이 골문을 벗어나도 빗나간 것으로 끝내지 않는다.
        off_path = ~on_target(position, velocity, self.goal, margin=sampling.wide_margin)
        wide = coming & off_path & (from_home > near_radius)
        # 골문 밖으로 골라인을 넘어간 공은 홈 근처여도 빗나간 공과 똑같이 끝낸다(5.3절 꺼짐 2).
        # 이벤트가 시작할 때부터 골라인 뒤에 있던 공은 넘어간 공이 아니다. 뽑은 가까운 공
        # (keeper_sampling.py)과 멈춘 자리에서 다시 켠 공(rearmed)은 늘 골라인 앞에 놓이므로, 골라인
        # 뒤에서 시작하는 것은 start에 그런 자리를 직접 넘긴 이벤트뿐이다.
        self._in_front |= running & (front > 0.0)
        wide |= self._in_front & (front <= 0.0) & ~self._conceded
        wide &= running & ~judging
        lost = active & self.sight.lost
        cancelled = active & ~kicked & (self._stage_s >= self._cancel_after - _TIME_SLACK)
        # 신호가 켜지지 못한 채 시간 제한이 지난 슛도 끝낸다(세지 않는다).
        over = self._stage_s >= sampling.time_limit_s - _TIME_SLACK
        timed_out, never_on = active & over, waiting & over
        ball_left = event & off_field
        ended = conceded | wide | ball_left | never_on
        ended |= cleared | quiet_off | lost | cancelled | timed_out

        # 7. 끝난 이벤트의 성공을 센다. 로봇에 맞고 빗나간 공은 위협이 없어진 공과 같다.
        self._count(ended, kicked, quiet_off | (wide & self.save.touched_ever), timed_out)
        stopped = live & self._resting & (speed < cfg.clear.still_speed)
        self._resting &= ~stopped & ~off_field
        self._resting |= ended & kicked & ~self._conceded & ~ball_left
        self._counted |= ended
        self.active &= ~ended
        self.pending &= ~ended
        self.kind[ended] = int(BallKind.NONE)

        # 약하게 걷어낸 공이 홈 근처의 골라인 앞에 멈추면, 공을 옮기지 않고 새 가까운 공으로 신호를
        # 다시 켠다. 골라인 앞은 가까운 공을 놓는 규칙(keeper_sampling.sample_near_spots)과 같다: 공 중심이
        # 골라인에서 골대 바깥 방향으로 반지름 이상 앞이다. 골라인 뒤에 멈춘 공은 죽은 공이어서 다시
        # 켜지 않는다. 멈춘 공의 지켜보기는 위에서 이미 끝났다(_resting).
        in_play = front >= self.ball.radius
        rearmed = stopped & (from_home <= near_radius) & in_play & ~off_field
        self._rearm(rearmed.nonzero(as_tuple=False).flatten(), pose)

        # 한 step짜리 판정을 적는다. 위의 네 값은 시간이 흐른 로봇에서만 True가 될 수 있다. 시간이
        # 흐르지 않은 로봇의 판정은 지난 갱신의 값 그대로 둔다(아직 보상이 읽지 않았을 수 있다).
        self.conceded = torch.where(live, conceded, self.conceded)
        self.cancelled = torch.where(live, cancelled, self.cancelled)
        self.ball_left = torch.where(live, ball_left, self.ball_left)
        self.rearmed = torch.where(live, rearmed, self.rearmed)

        self._robot_before = pose[:, :2].clone()
        self._ball_before = position
        self._last_speed = torch.where(live, speed, self._last_speed)
        return ended

    def _count(
        self,
        ended: torch.Tensor,
        kicked: torch.Tensor,
        safe: torch.Tensor,
        timed_out: torch.Tensor,
    ) -> None:
        """이번 step에 끝난 이벤트의 성공을 ``progress.record``에 넣는다. 이벤트마다 한 번만 센다.

        ``kicked``는 걷어냄 판정이 난 이벤트, ``safe``는 위협이 없어져서 끝난 이벤트, ``timed_out``은
        신호가 켜진 뒤 8초가 지나서 끝난 이벤트이다. 무엇을 세고 무엇이 성공인지는
        ``keeper_success.judge_ending``의 표에 있다(DESIGN.md 11.6절).
        """
        counted, success = judge_ending(
            self.kind,
            kicked=kicked,
            safe=safe,
            timed_out=timed_out,
            conceded=self._conceded,
            cleared_well=self._cleared_well,
            went_out=self._went_out,
            entered=self._entered,
        )
        counted &= ended & ~self._counted
        if counted.any():
            self.progress.record(
                self.kind[counted], self._side[counted], self._speed[counted], success[counted]
            )

    def _rearm(self, env_ids: torch.Tensor, pose: torch.Tensor) -> None:
        """멈춘 자리의 공으로 새 가까운 공 이벤트를 연다. 걷어낼 방향과 목표는 지난 이벤트 그대로이다.

        부르는 쪽(``update``)이 홈 ``near_radius`` 안이고 골라인 앞(공 중심이 반지름 이상 앞)에 멈춘
        공만 넘긴다. 좌우는 로봇이 볼 때 공이 놓인 쪽이다. 무작위 취소는 없다.
        """
        if len(env_ids) == 0:
            return
        kind = torch.full_like(env_ids, int(BallKind.NEAR))
        side = torch.where(self.ball_b[env_ids, 1] >= 0.0, 1.0, -1.0)
        still = torch.zeros_like(side)
        signal = torch.ones_like(env_ids, dtype=torch.bool)
        self._open(env_ids, pose, kind, signal, side, still, still + math.inf)

    def _note_block(self, touched: torch.Tensor, running: torch.Tensor) -> None:
        """오던 공에 처음 닿은 뒤 지난 step 수를 센다. 닿은 step이 1이다. ``wrong_touch``가 쓴다.

        "오던 공"은 닿기 직전에 ``slow_ball_speed``(0.5 m/s) 이상으로 움직이던 공이다. 그보다 느린
        공은 건드리고 못 걷어내면 잘못 건드린 것이다. 이벤트의 첫 접촉만 본다. ``running``은 이벤트가
        진행 중인 로봇이다. ``save.update``보다 먼저 불러야 한다.
        """
        fast = self._last_speed >= self.cfg.clear.slow_ball_speed
        blocked = touched & ~self.save.touched_ever & fast
        counting = running & (self._since_block > 0)
        self._since_block = torch.where(
            counting, self._since_block + 1, torch.where(blocked, 1, self._since_block)
        )

    def _note_clear(self, running: torch.Tensor) -> None:
        """걷어냄 판정이 방금 낸 결과를 적는다. ``clear.update`` 다음에 부른다.

        이번 step에 시작된 지켜보기가 막은 뒤 ``trap_steps`` 안에 시작됐는지와, 성공 기준까지
        통과한 걷어냄이 있었는지를 적는다. ``running``(이벤트가 진행 중인 로봇)에서만 읽는다.
        """
        began = running & (self.clear.steps == 1)
        just_blocked = (self._since_block > 0) & (self._since_block <= self.cfg.save.trap_steps)
        self._excused = torch.where(began, just_blocked, self._excused)
        self._cleared_well |= running & self.clear.succeeded

    def _note_far_ball(
        self,
        active: torch.Tensor,
        pose: torch.Tensor,
        position: torch.Tensor,
        outside: torch.Tensor,
    ) -> None:
        """신호가 켜진 동안 로봇이 홈 근처 밖(``outside``)의 공 쪽으로 다가간 거리를 쌓는다.

        먼 공의 성공을 정할 때 쓴다(DESIGN.md 11.6절). 로봇이 움직인 것만 세므로 공이 굴러와서
        가까워진 것은 들어가지 않는다. 공이 홈 근처 안에 들어온 적이 있는지도 적는다.
        """
        to_ball = position[:, :2] - self._robot_before
        toward = to_ball / torch.linalg.vector_norm(to_ball, dim=-1, keepdim=True).clamp_min(1e-6)
        stepped = ((pose[:, :2] - self._robot_before) * toward).sum(dim=-1)
        self._advance += torch.where(active & outside, stepped, 0.0)
        self._went_out |= self._advance > FAR_ADVANCE_LIMIT
        self._entered |= active & ~outside

    def _clear_state(self, touched: torch.Tensor, ground: torch.Tensor) -> ClearState:
        """걷어냄 판정에 필요한 값을 시뮬레이터에서 모은다. 차는 발은 닿기 직전에 공과 가까운 발이다."""
        data = self._robot.data
        to_ball = self.ball.position[:, None, :2] - data.body_link_pos_w[:, self._feet, :2]
        distance = torch.linalg.vector_norm(to_ball, dim=-1)
        self._kicking_foot = torch.where(
            self.clear.steps == 0, distance.argmin(dim=-1), self._kicking_foot
        )
        rows, foot = self._everyone, self._kicking_foot
        velocity = data.body_link_lin_vel_w[:, self._feet, :2][rows, foot]
        toward = to_ball[rows, foot] / distance[rows, foot].clamp_min(1e-6).unsqueeze(-1)
        return ClearState(
            signal=self.active,
            touched=touched,
            closing_speed=(velocity * toward).sum(dim=-1),
            ball_velocity=self.ball.velocity[:, :2],
            direction=self.direction,
            base_height=data.root_link_pos_w[:, 2] - ground,
        )

    def _goal_line(
        self, position: torch.Tensor, velocity: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """공이 골라인 앞으로 떨어진 거리(m)와 골라인으로 다가가는 속도(m/s). 각각 ``(N,)``이다."""
        yaw = self.goal.outward_yaw
        outward = torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        front = ((position[:, :2] - self.goal.center) * outward).sum(dim=-1)
        closing = -(velocity[:, :2] * outward).sum(dim=-1)
        return front, closing

    def _ball_outside_patch(self) -> torch.Tensor:
        """공이 로봇이 시작한 지형 칸을 벗어났는지 본다. 지형 칸이 없으면 항상 False이다.

        그대로 두면 로봇이 공을 쫓아 지형 끝 밖으로 나간다 [v3]. 칸의 절반 크기는
        ``patch_half_size``(10 m)이다.
        """
        if not self._on_patch:
            return torch.zeros_like(self.active)
        offset = self.ball.position[:, :2] - self._env.scene.env_origins[:, :2]
        return (offset.abs() > self.cfg.sampling.patch_half_size).any(dim=-1)

    def _uniform(self, count: int, low: float, high: float) -> torch.Tensor:
        """``[low, high)``에서 ``count``개를 뽑는다."""
        return torch.empty(count, device=self.direction.device).uniform_(low, high)

    def _touching(self) -> torch.Tensor:
        """지난 step 동안 로봇의 어느 부위라도 공에 닿았는지 본다."""
        history = self._env.scene.sensors[self.cfg.contact_sensor].data.force_history
        return torch.linalg.vector_norm(history, dim=-1).flatten(1).amax(dim=-1) > 0.0

    def _ground(self) -> torch.Tensor:
        """로봇 발밑 땅의 높이 ``(N,)``(world z)."""
        return terrain_height(self._env, SceneEntityCfg(self.cfg.height_sensor)).squeeze(-1)

    @staticmethod
    def _above_ground(position: torch.Tensor, ground: torch.Tensor) -> torch.Tensor:
        """World 위치 ``(N, 3)``의 z를 땅 높이 ``ground``에서 잰 높이로 바꾼다."""
        return torch.cat((position[:, :2], (position[:, 2] - ground).unsqueeze(-1)), dim=-1)

    @staticmethod
    def _to_body(point: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        """World ``[x, y, z]``를 로봇 기준(x 앞, y 왼쪽)으로 바꾼다. z는 그대로 둔다."""
        dx, dy = (point[:, :2] - pose[:, :2]).unbind(-1)
        cos, sin = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
        return torch.stack((cos * dx + sin * dy, -sin * dx + cos * dy, point[:, 2]), dim=-1)
