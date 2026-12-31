"""학습한 정책을 열두 가지 시험으로 평가한다(DESIGN.md 13장). 걷기 시험은 v3의 것 그대로이다.

| ``--test`` | 시험 |
|---|---|
| ``arrive`` | 0.3~5 m 목표까지 걸어가 멈춘다. 도착 오차를 잰다. ``--side-goal-m``을 주면 옆걸음 시간을 잰다. |
| ``switch`` | 1~2초마다 아무 방향으로나 목표를 바꾼다. 넘어진 비율을 잰다. |
| ``stop`` | 걷는 중에 0 0 0을 준다. 밀린 거리와 되돌아온 거리를 잰다. |
| ``push`` | ``switch``를 하면서 3초마다 1.1 m/s로 민다. 넘어진 비율을 잰다. |
| ``stand`` | 목표에 도착한 뒤 계속 서 있는다. 몸이 도는 속도, 발 너비, 몸통 높이와 무릎 각도를 잰다. ``--condition play``로 쓴다. |
| ``straight`` | 정면 6 m 목표로 곧게 걷는다. 몸이 돌아간 각도, 좌우로 비틀리는 속도, 옆으로 휜 거리를 잰다. ``--condition play``로 쓴다. |
| ``landing`` | 정면 6 m 목표로 걷는 동안의 착지 속도와 착지 때 발 각도를 잰다. |
| ``clear`` | 3 m 안의 공을 무작위 방향으로 걷어낸다. ``--ball-speed``를 주면 공이 구른다. |
| ``far`` | 정면 2.5 m에 멈춘 먼 공을 준다. 공 쪽으로 다가간 거리를 잰다. |
| ``shots`` | ``--kind``, ``--speed``, ``--level``의 슛을 로봇마다 하나씩 준다. 실점, 걷어냄, 막음, 관절 한계, 착지를 센다. |
| ``pass`` | 신호 0인 채로 로봇 옆을 지나가는 땅볼을 준다. 움직인 거리를 잰다. |
| ``cancel`` | 걷어내러 가는 도중이나 슛의 신호가 켜진 직후에 신호를 끈다. 넘어진 비율과 그 뒤의 공 입력을 본다. |

공과 슛은 ``mdp/keeper_typed.py``의 ``set_ball``, ``set_sampled_shot``, ``set_pass``로 준다. 로봇이 선
자리가 홈이 되고 그 뒤에 골문이 놓이며, 홈에서 1.5 m 안의 공은 가까운 공, 밖의 공은 먼 공이다. 공과
슛은 평지에서만 줄 수 있어서 ``clear``, ``far``, ``shots``, ``pass``, ``cancel``은 ``--terrain rough``로
부를 수 없다.

**골문의 자리**(DESIGN.md 15장). ``--condition play``에서는 Play처럼 골문을 로봇의 바로 뒤에 놓는다
(방향 차이 0, 골라인까지 0.65 m). ``--condition train``에서는 학습처럼 무작위로 놓는다(방향 차이
약 ±20도, 골라인까지 0.3~1.0 m).

**슛**(DESIGN.md 13.2절). ``shots``와 ``cancel``의 슛은 평가가 따로 만들지 않고 학습과 같은 함수
(``shots.sample_shots``)로 뽑는다. 평가는 도착 속도만 ``--speed`` 구간에서 고르게 뽑는다. 그래서 공이
오는 방향, 거리, 통과 높이는 학습과 같고, 좌우는 신호가 켜진 뒤 남는 시간으로 계산한 막을 수 있는
범위(7.4절)에 ``--level`` 단계의 배율을 곱한 것 안에서 왼쪽과 오른쪽이 반반이다. 골문 안 아무 곳으로
오는 슛, 한 번 튀는 슛, 걷는 중의 슛은 없다. ``--speed``의 앞의 값은 그 종류에서 학습이 만드는 가장
느린 슛(땅볼 0.5, 중간과 높은 슛 3.0 m/s)보다 느릴 수 없고, ``--level``은 1부터 마지막 단계까지이다.
``pass``의 ``--speed``도 같은 검사를 받는다(땅볼의 값).

모든 시험이 ``robots``(로봇 수)와 ``fallen_percent``(넘어진 비율)를 돌려준다. 이름이 ``_percent``로
끝나는 값은 비율(0~100)이고 늘 숫자이다. 모든 로봇 가운데의 비율이고, 관절 한계
(``joint_limit_percent``, ``limit_<관절 이름>_percent``)만 신호가 1인 로봇-step 가운데의 비율이다.
시간, 속도, 각도, 거리는 넘어지지 않은 로봇에서 잰 값의 평균이고, 잰 것이 없으면 nan이다.
``ball_inputs_after_cancel``만 평균이 아니라 가장 큰 값이다.

| 시험 | 돌려주는 값 |
|---|---|
| ``arrive`` | ``reached``, ``arrival_s``, ``restarts``, ``final_distance_m``, ``final_heading_rad`` |
| ``switch``, ``push`` | ``walking_speed_mps`` |
| ``stop`` | ``slide_m``, ``came_back_m`` |
| ``stand`` | ``turning_deg_per_s``, ``restarts``, ``feet_width_cm``, ``height_cm``, ``knee_deg`` |
| ``straight`` | ``heading_deg``, ``twist_deg_per_s``, ``side_max_cm``, ``walked_m`` |
| ``landing`` | ``landing_speed_m_s``, ``landing_foot_yaw_deg`` |
| ``clear`` | ``success_percent``, ``kicked_percent``, ``wrong_touch_percent``, ``time_to_kick_s``, ``angle_error_deg``, ``ball_speed_mps`` |
| ``far`` | ``approached_m`` |
| ``shots`` | ``conceded_percent``, ``cleared_percent``, ``clear_time_s``, ``direct_percent``, ``trap_percent``, ``block_only_percent``, ``left_success_percent``, ``right_success_percent``, ``joint_limit_percent``, ``joint_limit_speed_rad_s``, ``hard_landing_percent``, ``max_landing_speed_m_s``. 목표가 한 번이라도 잘린 관절마다 ``limit_<관절 이름>_percent``도 |
| ``pass`` | ``moved_m`` |
| ``cancel`` | ``cancelled``, ``ball_inputs_after_cancel`` |

실행 예::

    python -m goalkeeper_mjlab.tasks.goalkeeper.evaluate --checkpoint logs/.../model_5000.pt --test switch
    python -m goalkeeper_mjlab.tasks.goalkeeper.evaluate --checkpoint logs/.../model_5000.pt \\
        --test shots --kind mid --speed 3 4.5

같은 seed를 쓰면 정책이 달라도 같은 목표와 랜덤화를 받으므로 결과를 직접 비교할 수 있다.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import torch
import tyro
from mjlab.envs import ManagerBasedRlEnv
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlVecEnvWrapper

from goalkeeper_mjlab.tasks.goalkeeper.config.k1 import policy_contract as io
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.env_cfgs import inha_k1_goalkeeper_env_cfg
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.rl_cfg import inha_k1_goalkeeper_ppo_runner_cfg
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.runner import GoalkeeperRunner
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.terrain_cfgs import LEVELS
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_tracking import wrap_to_pi
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import (
    KEEPER_LEVELS,
    BallKind,
    KeeperProgressCfg,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.state import FeetLanding, terrain_height

SETTLE_S = 1.0  # 시험을 시작하기 전에 제자리에 서서 자세를 잡는 시간
SHOVE_SPEED = 1.1  # push 시험에서 한 번에 더하는 속도(m/s)
SHOVE_INTERVAL_S = 3.0
STRAIGHT_GOAL_M = 6.0  # straight, landing 시험의 정면 목표 거리
STRAIGHT_WINDOW_S = (1.0, 3.0)  # 가속과 감속을 빼고 재는 구간(걷기 시작 후 초)
# [제안] 닿기 직전의 하강 속도가 이보다 빠른 착지는 세게 내려 디딘 것이다(m/s). DESIGN.md 13.2절
HARD_LANDING_SPEED = 2.0
# [제안] cancel 시험에서 슛의 신호가 켜진 뒤 이 시간(초)이 지나면 신호를 끈다. DESIGN.md 13.2절
SHOT_CANCEL_S = 0.2
# 공이나 슛을 직접 주는 시험. 평지에서만 할 수 있다(DESIGN.md 15장).
BALL_TESTS = ("clear", "far", "shots", "cancel", "pass")
# ``--speed``와 ``--level``을 쓰는 시험. 환경을 만들기 전에 ``_check_shot_options``로 검사한다.
SHOT_TESTS = ("shots", "cancel", "pass")
# 속도 상한이 있는 슛의 종류와 그 이름. ``KeeperProgressCfg.cap_slowest``의 순서이다.
SHOT_KIND_NAMES = {BallKind.GROUND: "땅볼", BallKind.MID: "중간 슛", BallKind.HIGH: "높은 슛"}


@dataclass
class EvaluateConfig:
    """평가 조건. ``start_policy``와 ``checkpoint`` 중 하나만 지정한다."""

    start_policy: Path | None = None
    """학습 전의 position_walk 정책(입력 75개의 model_*.pt). 기준값을 잴 때 쓴다."""
    checkpoint: Path | None = None
    """goalkeeper에서 학습한 model_*.pt."""
    test: Literal[
        "arrive", "switch", "stop", "push", "stand", "straight",
        "landing", "clear", "far", "shots", "cancel", "pass",
    ] = "switch"  # fmt: skip
    condition: Literal["train", "play"] = "train"
    """train은 학습과 같은 랜덤화와 외란을 켠다. play는 배포와 같은 기본 로봇이다.

    공과 슛을 줄 때의 골문은 train이면 학습처럼 무작위로(방향 차이 약 ±20도, 골라인까지 0.3~1.0 m),
    play이면 Play처럼 로봇의 바로 뒤에(방향 차이 0, 골라인까지 0.65 m) 놓는다(DESIGN.md 15장).
    train의 관절 오차(토크 손실, 영점 오차, 게인 폭)는 처음부터 학습 최종 크기이다.
    """
    terrain: Literal["flat", "rough"] = "flat"
    bump_cm: int = LEVELS
    """rough 지형의 높이(1~2 cm)."""
    ball_speed: float = 0.0
    """``clear``와 ``cancel`` 시험에서 놓은 공이 구르는 속도(m/s). 방향은 무작위이다."""
    side_goal_m: float = 0.0
    """``arrive`` 시험에서 0이 아니면 모든 로봇에 왼쪽으로 이만큼(m) 떨어진 목표만 준다(옆걸음 시간)."""
    kind: Literal["ground", "mid", "high"] = "ground"
    """``shots``와 ``cancel`` 시험의 슛의 종류: 땅볼, 중간 슛, 높은 슛."""
    speed: tuple[float, float] = (0.5, 2.5)
    """``shots``, ``cancel``, ``pass`` 시험의 공이 로봇에 도착할 때의 속도 구간(m/s).

    앞의 값은 학습이 만드는 가장 느린 슛보다 느릴 수 없다: 땅볼과 ``pass``는 0.5, 중간과 높은 슛은 3.0 m/s.
    """
    level: int = 5
    """``shots``와 ``cancel`` 시험의 슛을 줄 때 고정할 골키퍼 단계(1~6). 슛의 좌우 범위 배율이 단계를 따른다."""
    num_envs: int = 64
    seconds: float = 12.0
    seed: int = 1
    device: str = "cpu"


class _Trial:
    """정책을 걷게 하면서 시험에 맞는 목표와 외란을 주고 결과를 기록한다."""

    def __init__(self, cfg: EvaluateConfig) -> None:
        """환경과 정책을 준비하고 모든 로봇을 제자리에 세운다."""
        self.cfg = cfg
        self.env = _make_env(cfg)
        wrapped = RslRlVecEnvWrapper(self.env, clip_actions=2.0)
        self.policy = _load_policy(cfg, wrapped)
        self.wrapped = wrapped
        # 정책을 만들 때 쓴 난수가 시험에 영향을 주지 않게 한다.
        self.rng = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.env.reset(seed=cfg.seed)
        self.command = self.env.command_manager.get_term("motion")
        self.fallen = torch.zeros(cfg.num_envs, dtype=torch.bool, device=cfg.device)
        self.observations = wrapped.get_observations()
        self.command.set_goal_error(torch.zeros((cfg.num_envs, 3), device=cfg.device))
        self.run(SETTLE_S)

    def uniform(self, low: float, high: float, count: int | None = None) -> torch.Tensor:
        """시험용 난수를 뽑는다. 정책과 상관없이 같은 seed면 같은 값이 나온다."""
        size = self.cfg.num_envs if count is None else count
        return low + (high - low) * torch.rand(size, generator=self.rng, device=self.cfg.device)

    def random_goal(self, distance: torch.Tensor) -> torch.Tensor:
        """거리만 정하고 방향과 각도는 무작위인 로봇 기준 오차를 만든다."""
        bearing, heading = (self.uniform(-math.pi, math.pi, len(distance)) for _ in range(2))
        return torch.stack(
            (distance * torch.cos(bearing), distance * torch.sin(bearing), heading), dim=-1
        )

    def step(self) -> None:
        """한 step 걷고 넘어진 로봇을 기록한다."""
        with torch.inference_mode():
            actions = self.policy(self.observations)
        self.observations, _, _, _ = self.wrapped.step(actions)
        self.fallen |= self.env.reset_terminated

    def steps(self, seconds: float) -> int:
        """초를 step 수로 바꾼다."""
        return round(seconds / self.env.step_dt)

    def run(self, seconds: float) -> None:
        """정해진 시간 동안 그대로 걷는다."""
        for _ in range(self.steps(seconds)):
            self.step()

    def position(self) -> torch.Tensor:
        """World 기준 로봇의 x, y를 읽는다."""
        return self.command.robot_pose()[:, :2].clone()

    def mean(self, values: torch.Tensor, keep: torch.Tensor | None = None) -> float:
        """넘어진 로봇을 빼고 평균을 낸다. 남은 로봇이 없으면 nan이다."""
        keep = ~self.fallen if keep is None else keep & ~self.fallen
        return round(values[keep].float().mean().item(), 3) if keep.any() else math.nan


def _make_env(cfg: EvaluateConfig) -> ManagerBasedRlEnv:
    """평가 조건에 맞는 환경을 만든다. 시간 초과로 reset되지 않게 episode를 늘린다.

    train 조건의 관절 오차는 학습 시간표를 따르지 않고 첫 reset부터 최종 크기이다. 공이나 슛을 직접
    주는 시험(``BALL_TESTS``)을 요철 지형으로 부르거나, ``--speed``와 ``--level``을 쓰는 시험
    (``SHOT_TESTS``)에 학습이 만들지 않는 값을 주면(``_check_shot_options``) 환경을 만들기 전에 오류로
    끝낸다.
    """
    if cfg.test in BALL_TESTS and cfg.terrain != "flat":
        raise ValueError(
            f"--test {cfg.test}는 평지에서만 평가합니다. 공과 슛은 평지 칸의 로봇에만 줄 수 있습니다."
        )
    env_cfg = inha_k1_goalkeeper_env_cfg(
        play=cfg.condition == "play", rough_terrain=cfg.terrain != "flat"
    )
    if cfg.condition == "play" and cfg.terrain != "flat":
        raise ValueError("play 조건은 평지에서만 평가합니다.")
    if not 1 <= cfg.bump_cm <= LEVELS:
        raise ValueError(f"--bump-cm은 1~{LEVELS}만 쓸 수 있습니다: {cfg.bump_cm}")
    if cfg.test in SHOT_TESTS:
        _check_shot_options(cfg, env_cfg.commands["motion"].keeper.progress)
    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    env_cfg.episode_length_s = 10.0 * (cfg.seconds + SETTLE_S)
    env_cfg.commands["motion"].play_terminal_input = False
    env_cfg.commands["motion"].schedule.keeper_share = 0.0  # 공은 시험이 직접 준다.
    # 평가는 iteration 0에서 시작하므로 학습의 구간(0~500번)을 그대로 두면 관절 오차가 0이다.
    # 첫 reset부터 학습 최종 크기(배율 1)로 뽑는다.
    env_cfg.commands["motion"].schedule.joint_error_window = (-1, 0)
    env_cfg.curriculum = {}
    env = ManagerBasedRlEnv(env_cfg, device=cfg.device)
    if cfg.terrain != "flat":
        terrain = env.scene.terrain
        terrain.terrain_levels[:] = cfg.bump_cm - 1
        kinds = list(terrain.cfg.terrain_generator.sub_terrains)
        terrain.terrain_types[:] = kinds.index(cfg.terrain)
        origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        terrain.env_origins[:] = origins
    return env


def _check_shot_options(cfg: EvaluateConfig, progress: KeeperProgressCfg) -> None:
    """``shots``, ``cancel``, ``pass`` 시험의 ``--speed``와 ``--level``이 학습이 만드는 범위 안인지 본다.

    세 시험이 함께 쓰는 검사이다. ``progress``는 평가할 환경의 단계 설정이다. 아래 가운데 하나라도
    맞으면 ``ValueError``로 끝낸다.

    - ``--speed``가 ``0 < 앞의 값 <= 뒤의 값``이 아니다.
    - ``--speed``의 앞의 값이 그 종류에서 학습이 만드는 가장 느린 슛(``progress.cap_slowest``: 땅볼
      0.5, 중간과 높은 슛 3.0 m/s)보다 느리다. 오류에 그 속도를 적는다. 더 느린 뜬 공은 학습에 없고,
      거리가 ``속도 x 비행 시간``이어서 로봇 바로 앞에서 출발하게 된다(DESIGN.md 7.4절). ``pass``의
      공은 땅볼이므로 ``--kind``와 상관없이 땅볼의 값으로 본다.
    - ``--level``이 1부터 마지막 단계까지가 아니다. 그대로 두면 ``progress.pin``이 가까운 단계로 조용히
      바꿔 넣는다. ``pass``는 단계를 고정하지 않지만 검사는 세 시험이 같다.
    """
    low, high = cfg.speed
    if not 0.0 < low <= high:
        raise ValueError(
            f"--speed는 0보다 크고 앞의 값이 뒤의 값보다 크지 않아야 합니다: {cfg.speed}"
        )
    kind = BallKind.GROUND if cfg.test == "pass" else BallKind[cfg.kind.upper()]
    slowest = dict(zip(SHOT_KIND_NAMES, progress.cap_slowest, strict=True))[kind]
    if low < slowest:
        raise ValueError(
            f"--speed {low:g} {high:g}: 학습이 만드는 가장 느린 {SHOT_KIND_NAMES[kind]}은 "
            f"{slowest:g} m/s입니다. 앞의 값을 {slowest:g} 이상으로 주세요."
        )
    if not 1 <= cfg.level <= len(KEEPER_LEVELS):
        raise ValueError(f"--level은 1~{len(KEEPER_LEVELS)}만 쓸 수 있습니다: {cfg.level}")


def _load_policy(cfg: EvaluateConfig, env: RslRlVecEnvWrapper):
    """평가할 정책을 불러온다."""
    runner = GoalkeeperRunner(
        env, asdict(inha_k1_goalkeeper_ppo_runner_cfg()), device=cfg.device
    )
    if cfg.start_policy is not None:
        runner.load_start_policy(cfg.start_policy)
    else:
        runner.load(str(cfg.checkpoint), load_cfg={"actor": True}, map_location=cfg.device)
    return runner.get_inference_policy(device=cfg.device)


def _arrive(trial: _Trial) -> dict[str, float | int]:
    """목표를 한 번 주고 도착한 로봇 수, 걸린 시간, 멈춘 자리의 오차를 잰다.

    ``side_goal_m``이 0이 아니면 모든 로봇에 왼쪽으로 그만큼 떨어진 목표(방향은 그대로)만 준다.
    옆으로 움직이는 속도(DESIGN.md 7.4절의 ``v_side``)를 어림하는 데 쓴다. 걸린 시간은 ``arrival_s``로
    본다. 도착 판단이 난 때까지의 시간이어서 멈추는 시간이 들어 있다.
    """
    cfg = trial.cfg
    if cfg.side_goal_m != 0.0:
        side = torch.tensor([[0.0, cfg.side_goal_m, 0.0]], device=cfg.device)
        goals = side.repeat(cfg.num_envs, 1)
    else:
        goals = trial.random_goal(torch.linspace(0.3, 5.0, cfg.num_envs, device=cfg.device))
    trial.command.set_goal_error(goals)
    arrival = torch.full((cfg.num_envs,), math.inf, device=cfg.device)
    restarts, before = torch.zeros_like(arrival), trial.command.arrived.clone()
    for step in range(trial.steps(cfg.seconds)):
        trial.step()
        now = trial.command.arrived
        arrival = torch.where(now & arrival.isinf(), (step + 1) * trial.env.step_dt, arrival)
        restarts += before & ~now
        before = now.clone()
    error, reached = trial.command.true_error(), arrival.isfinite()
    distance = torch.linalg.vector_norm(error[:, :2], dim=-1)
    return {
        "reached": int((reached & ~trial.fallen).sum()),
        "arrival_s": trial.mean(arrival, reached),
        "restarts": trial.mean(restarts, reached),
        "final_distance_m": trial.mean(distance),
        "final_heading_rad": trial.mean(error[:, 2].abs()),
    }


def _switch(trial: _Trial, *, shove: bool = False) -> dict[str, float | int]:
    """1~2초마다 새 목표를 준다. ``shove``면 3초마다 무작위 방향으로 민다."""
    cfg, env = trial.cfg, trial.env
    next_goal = torch.zeros(cfg.num_envs, device=cfg.device)
    robot, speeds = env.scene["robot"], []
    for step in range(trial.steps(cfg.seconds)):
        now = step * env.step_dt
        due = (next_goal <= now).nonzero(as_tuple=False).flatten()
        # 매번 모든 로봇의 난수를 뽑아야 넘어진 로봇이 다른 로봇의 목표를 바꾸지 않는다.
        goals, wait = trial.random_goal(trial.uniform(1.5, 3.0)), trial.uniform(1.0, 2.0)
        if len(due) > 0:
            trial.command.set_goal_error(goals[due], due)
            next_goal[due] = now + wait[due]
        if shove and step > 0 and step % trial.steps(SHOVE_INTERVAL_S) == 0:
            angle = trial.uniform(-math.pi, math.pi)
            velocity = robot.data.root_com_vel_w.clone()
            velocity[:, 0] += SHOVE_SPEED * torch.cos(angle)
            velocity[:, 1] += SHOVE_SPEED * torch.sin(angle)
            robot.write_root_com_velocity_to_sim(velocity)
        trial.step()
        speeds.append(torch.linalg.vector_norm(robot.data.root_com_lin_vel_w[:, :2], dim=-1))
    return {"walking_speed_mps": trial.mean(torch.stack(speeds).mean(dim=0))}


def _stop(trial: _Trial) -> dict[str, float | int]:
    """3 m 목표로 걷다가 1.2~1.7초에 0 0 0을 주고, 얼마나 밀리고 되돌아오는지 잰다."""
    cfg = trial.cfg
    trial.command.set_goal_error(
        trial.random_goal(torch.full((cfg.num_envs,), 3.0, device=cfg.device))
    )
    stop_step = torch.round(trial.uniform(1.2, 1.7) / trial.env.step_dt).long()
    start = trial.position()
    farthest = torch.zeros(cfg.num_envs, device=cfg.device)
    for step in range(trial.steps(cfg.seconds)):
        due = (stop_step == step).nonzero(as_tuple=False).flatten()
        if len(due) > 0:
            trial.command.set_goal_error(torch.zeros((len(due), 3), device=cfg.device), due)
            start[due] = trial.position()[due]
        trial.step()
        slid = torch.linalg.vector_norm(trial.position() - start, dim=-1)
        farthest = torch.where(stop_step <= step, torch.maximum(farthest, slid), farthest)
    return {"slide_m": trial.mean(farthest), "came_back_m": trial.mean(farthest - slid)}


def _stand(trial: _Trial) -> dict[str, float | int]:
    """1 m 목표에 도착한 뒤 서 있는 동안 몸이 얼마나 도는지, 얼마나 높이 서는지 잰다.

    도착 직후의 흔들림을 빼기 위해 멈추고 2초가 지난 뒤부터 잰다. 학습 조건에서는 외란으로 도는 양이
    더 커서 정책의 버릇이 보이지 않으므로 play 조건에서 쓴다. 몸통 높이는 base_height 보상과 같은
    센서로 발밑 땅에서 재고, 무릎 각도는 두 무릎의 평균이다(0도가 다 편 것).
    """
    cfg, env = trial.cfg, trial.env
    robot = env.scene["robot"]
    feet = robot.find_bodies(("left_foot_link", "right_foot_link"))[0]
    knees = robot.find_joints(("Left_Knee_Pitch", "Right_Knee_Pitch"))[0]
    ground = SceneEntityCfg("height_scanner")  # base_height 보상이 쓰는 센서
    trial.command.set_goal_error(
        trial.random_goal(torch.ones(cfg.num_envs, device=cfg.device))
    )
    zeros = torch.zeros(cfg.num_envs, device=cfg.device)
    stood_s, measured_s, turned = zeros.clone(), zeros.clone(), zeros.clone()
    restarts, width = zeros.clone(), zeros.clone()
    height_s, knee_s = zeros.clone(), zeros.clone()  # 서 있던 시간으로 곱해 더한 값
    before, yaw = trial.command.arrived.clone(), trial.command.robot_pose()[:, 2].clone()
    for _ in range(trial.steps(cfg.seconds)):
        trial.step()
        now, new_yaw = trial.command.arrived, trial.command.robot_pose()[:, 2].clone()
        restarts += before & ~now & (stood_s > 0.0)
        stood_s = torch.where(now, stood_s + env.step_dt, 0.0)
        steady = stood_s > 2.0
        # 부호를 살려 더해야 제자리에서 흔들리는 것과 한쪽으로 도는 것이 구분된다.
        turned += wrap_to_pi(new_yaw - yaw) * steady
        measured_s += env.step_dt * steady
        position = robot.data.body_link_pos_w[:, feet, :2]
        gap = torch.linalg.vector_norm(position[:, 0] - position[:, 1], dim=-1)
        width = torch.where(steady, gap, width)
        height = robot.data.root_link_pos_w[:, 2] - terrain_height(env, ground).squeeze(-1)
        knee = torch.rad2deg(robot.data.joint_pos[:, knees]).mean(dim=-1)
        height_s += env.step_dt * steady * height
        knee_s += env.step_dt * steady * knee
        before, yaw = now.clone(), new_yaw
    seen = measured_s > 0.0
    duration = measured_s.clamp_min(env.step_dt)
    speed = torch.rad2deg(turned.abs()) / duration
    return {
        "turning_deg_per_s": trial.mean(speed, seen),
        "restarts": trial.mean(restarts),
        "feet_width_cm": trial.mean(100.0 * width, seen),
        "height_cm": trial.mean(100.0 * height_s / duration, seen),
        "knee_deg": trial.mean(knee_s / duration, seen),
    }


def _straight(trial: _Trial) -> dict[str, float | int]:
    """정면 목표로 곧게 걸을 때 몸이 돌아간 각도, 좌우로 비틀리는 속도, 옆으로 휜 거리를 잰다.

    목표의 도착 각도는 처음과 같다. 각도와 비틀림은 가속과 감속을 뺀 ``STRAIGHT_WINDOW_S`` 동안의
    평균이고, 비틀림은 몸통 회전 속도의 제곱평균제곱근이다. 각도와 거리는 왼쪽이 +이다.
    """
    cfg, env = trial.cfg, trial.env
    robot = env.scene["robot"]
    start = trial.command.robot_pose().clone()
    forward = torch.stack((torch.cos(start[:, 2]), torch.sin(start[:, 2])), dim=-1)
    left = torch.stack((-forward[:, 1], forward[:, 0]), dim=-1)
    goal = torch.tensor([STRAIGHT_GOAL_M, 0.0, 0.0], device=cfg.device)
    trial.command.set_goal_error(goal.repeat(cfg.num_envs, 1))
    zeros = torch.zeros(cfg.num_envs, device=cfg.device)
    heading, twist, side_max, samples = zeros.clone(), zeros.clone(), zeros.clone(), 0
    first, last = (trial.steps(t) for t in STRAIGHT_WINDOW_S)
    for step in range(last):
        trial.step()
        pose = trial.command.robot_pose()
        offset = pose[:, :2] - start[:, :2]
        side = (offset * left).sum(dim=-1)
        side_max = torch.where(side.abs() > side_max.abs(), side, side_max)
        if step >= first:
            heading += wrap_to_pi(pose[:, 2] - start[:, 2])
            twist += torch.square(robot.data.root_com_ang_vel_b[:, 2])
            samples += 1
    walked = (offset * forward).sum(dim=-1)
    return {
        "heading_deg": trial.mean(torch.rad2deg(heading / samples)),
        "twist_deg_per_s": trial.mean(torch.rad2deg(torch.sqrt(twist / samples))),
        "side_max_cm": trial.mean(100.0 * side_max),
        "walked_m": trial.mean(walked),
    }


def _landing(trial: _Trial) -> dict[str, float | int]:
    """정면 목표로 걷는 동안의 착지 속도와 착지 때 발 각도를 잰다(DESIGN.md 13.1절).

    값은 학습 중에 남기는 걷기 지표(``mdp/metrics.py``의 ``landing_speed_m_s``,
    ``landing_foot_yaw_deg``)와 같은 방법으로 잰 것이어서 tensorboard의 값과 바로 견줄 수 있다. 걷기
    시작하고 ``STRAIGHT_WINDOW_S``의 첫 1초(가속)는 버리고 ``seconds``가 끝날 때까지 잰다. 목표에
    도착해 서 있는 동안에는 착지가 없어 값이 바뀌지 않지만, 도착하기 전에 멈추는 걸음은 들어간다.
    넘어진 로봇의 착지는 넣지 않는다. 착지가 하나도 없었으면 nan이다.
    """
    cfg, command = trial.cfg, trial.command
    goal = torch.tensor([[STRAIGHT_GOAL_M, 0.0, 0.0]], device=cfg.device)
    command.set_goal_error(goal.repeat(cfg.num_envs, 1))
    skipped = STRAIGHT_WINDOW_S[0]
    trial.run(skipped)
    # 그때까지의 값은 버린다.
    command.walk_metrics.pop(torch.arange(cfg.num_envs, device=cfg.device))
    trial.run(cfg.seconds - skipped)
    standing = (~trial.fallen).nonzero(as_tuple=False).flatten()
    measured = command.walk_metrics.pop(standing)
    return {
        name: round(measured.get(name, math.nan), 3)
        for name in ("landing_speed_m_s", "landing_foot_yaw_deg")
    }


def _percent(happened: torch.Tensor, among: torch.Tensor | None = None) -> float:
    """``happened``인 로봇의 비율(0~100). ``among``을 주면 그 로봇들 가운데의 비율이다.

    ``among``인 로봇이 하나도 없으면 0이다. 비율은 늘 숫자여야 한다.
    """
    if among is None:
        among = torch.ones_like(happened)
    share = (happened & among).sum().item() / max(int(among.sum()), 1)
    return round(100.0 * share, 1)


def _step_percent(steps: int, among: int) -> float:
    """로봇-step ``among``개 가운데 ``steps``개의 비율(0~100). ``among``이 0이면 0이다.

    ``_percent``처럼 소수 첫째 자리까지이다. 그래서 0.05 %보다 드문 일은 0.0으로 나온다.
    """
    return round(100.0 * steps / max(among, 1), 1)


def _random_ball(trial: _Trial, env_ids: torch.Tensor | None = None) -> None:
    """3 m 안 아무 곳에 공을 놓고 아무 방향으로나 걷어내라고 한다. 단계는 마지막 단계로 고정한다.

    ``env_ids``를 주면 그 로봇에만 준다. 난수는 늘 모든 로봇의 것을 뽑으므로, 같은 seed이면 로봇마다
    받는 공이 같다.
    """
    distance, bearing = trial.uniform(0.4, 3.0), trial.uniform(-math.pi, math.pi)
    theta, heading = trial.uniform(-math.pi, math.pi), trial.uniform(-math.pi, math.pi)

    def vector(size: torch.Tensor | float, angle: torch.Tensor) -> torch.Tensor:
        """크기와 각도로 ``[x, y]``를 만든다."""
        return torch.stack((size * torch.cos(angle), size * torch.sin(angle)), dim=-1)

    rows = slice(None) if env_ids is None else env_ids
    trial.command.keeper.progress.pin(len(KEEPER_LEVELS) - 1)
    trial.command.set_ball(
        vector(distance, bearing)[rows],
        theta[rows],
        vector(trial.cfg.ball_speed, heading)[rows],
        env_ids,
    )


def _clear(trial: _Trial) -> dict[str, float | int]:
    """공을 한 번 걷어내게 하고 성공률, 걸린 시간, 공의 방향과 속도, 잘못 건드린 횟수를 잰다."""
    _random_ball(trial)
    cfg, tracker = trial.cfg, trial.command.keeper.clear
    nothing = torch.zeros(cfg.num_envs, device=cfg.device)
    time, angle, speed = torch.full_like(nothing, math.inf), nothing.clone(), nothing.clone()
    succeeded, touches = nothing.bool(), nothing.clone()
    for step in range(trial.steps(cfg.seconds)):
        trial.step()
        good = tracker.good & time.isinf() & ~trial.fallen
        time = torch.where(good, (step + 1) * trial.env.step_dt, time)
        angle = torch.where(good, torch.rad2deg(tracker.angle_error.abs()), angle)
        speed = torch.where(good, tracker.peak_speed, speed)
        succeeded |= good & tracker.succeeded
        touches += tracker.wrong & time.isinf() & ~trial.fallen
    kicked = time.isfinite()
    return {
        "success_percent": round(100.0 * succeeded.float().mean().item(), 1),
        "kicked_percent": round(100.0 * kicked.float().mean().item(), 1),
        "wrong_touch_percent": round(100.0 * (touches > 0).float().mean().item(), 1),
        "time_to_kick_s": trial.mean(time, kicked),
        "angle_error_deg": trial.mean(angle, kicked),
        "ball_speed_mps": trial.mean(speed, kicked),
    }


def _far(trial: _Trial) -> dict[str, float | int]:
    """정면의 먼 공을 주고, 나가지 않고 기다리는지 본다: 로봇과 공 사이의 거리가 줄어든 양(m).

    공은 ``far_distance``(2~3 m)의 가운데인 정면 2.5 m에 멈춰 있고, 놓자마자 신호가 1이다
    (DESIGN.md 7.3절의 먼 공). 시작할 때의 거리에서 ``seconds`` 뒤의 거리를 뺀다. 공이 움직인 로봇은
    평균에서 뺀다. 공의 수평 속도가 멈춘 공의 기준(``still_speed``)에 한 번이라도 닿았으면 움직인
    것이다(로봇이 건드렸다). 골키퍼 단계는 고정하지 않으므로 불러온 정책의 단계 그대로이다.
    """
    cfg, command = trial.cfg, trial.command
    keeper = command.keeper
    ahead = sum(command.cfg.keeper.sampling.far_distance) / 2.0
    spot = torch.tensor([[ahead, 0.0]], device=cfg.device).repeat(cfg.num_envs, 1)
    command.set_ball(spot, torch.zeros(cfg.num_envs, device=cfg.device))

    def gap() -> torch.Tensor:
        """로봇과 공 사이의 수평 거리(m) ``(N,)``."""
        return torch.linalg.vector_norm(keeper.ball.position[:, :2] - trial.position(), dim=-1)

    start = gap()
    moved = torch.zeros(cfg.num_envs, dtype=torch.bool, device=cfg.device)
    for _ in range(trial.steps(cfg.seconds)):
        trial.step()
        rolling = torch.linalg.vector_norm(keeper.ball.velocity[:, :2], dim=-1)
        moved |= rolling >= keeper.cfg.clear.still_speed
    return {"approached_m": trial.mean(start - gap(), ~moved)}


def _give_shots(trial: _Trial, env_ids: torch.Tensor) -> torch.Tensor:
    """``env_ids``의 로봇에 ``kind``, ``speed``의 슛을 하나씩 주고, 뽑힌 좌우(m) ``(n,)``를 돌려준다.

    슛은 평가가 따로 만들지 않고 학습과 같은 함수로 뽑는다(``command.set_sampled_shot``,
    DESIGN.md 13.2절). 평가는 도착 속도만 ``speed`` 구간에서 고르게 뽑아 넘긴다. 공이 오는 방향, 거리,
    통과 높이는 학습과 같고, 좌우는 신호가 켜진 뒤 남는 시간으로 계산한 막을 수 있는 범위(7.4절)에
    그 단계의 배율을 곱한 것 안에서 왼쪽과 오른쪽이 반반이다. 돌려주는 좌우는 왼쪽이 +이다.

    골키퍼 단계는 ``level``로, 그 종류의 속도 상한은 ``speed``의 빠른 쪽으로 고정한 뒤에 뽑는다. 단계에
    따라 슛의 좌우 범위 배율과 정책이 보는 공의 조건(5단계부터의 실전 상황)이 달라진다.

    도착 속도는 시험용 난수에서, 나머지는 골문의 자리처럼 torch의 전역 난수에서 뽑는다. 전역 난수는
    환경도 쓰므로(자세를 잡는 동안 넘어진 로봇의 reset) 뽑기 직전에 ``seed``로 정해지는 값으로 다시
    맞춘다. 그래서 같은 seed이면 정책이 달라도 같은 골문과 슛을 받는다. ``seed`` 그대로 쓰면 시험용
    난수와 같은 수열이 나와서 빠른 슛일수록 골문이 한쪽으로 돌아가므로 1을 더한다.
    """
    cfg, command = trial.cfg, trial.command
    kind = BallKind[cfg.kind.upper()]
    command.keeper.progress.pin(cfg.level - 1, {kind: cfg.speed[1]})
    if len(env_ids) == 0:
        return torch.zeros(0, device=cfg.device)
    speed = trial.uniform(*cfg.speed, len(env_ids))
    torch.manual_seed(cfg.seed + 1)
    return command.set_sampled_shot(torch.full_like(env_ids, int(kind)), speed, env_ids)


def _shots(trial: _Trial) -> dict[str, float | int]:
    """로봇마다 슛 하나를 주고 ``seconds`` 동안 지켜본다(DESIGN.md 13.2절).

    **슛의 결과.** ``keeper``의 판정으로 슛마다 많아야 하나로 센다. 앞의 것이 먼저이다.

    - ``conceded_percent``: 실점했다(``keeper.conceded``).
    - ``direct_percent``: 바로 걷어냄. 발 앞에 멈춤 판정 없이 걷어냈다(``clear.good``).
    - ``trap_percent``: 멈추고 걷어냄. 발 앞에 멈춤 판정(``save.trapped``)이 났고 걷어냈다.
    - ``block_only_percent``: 막기만 함. 막음이나 발 앞에 멈춤 판정이 났지만 ``seconds`` 안에
      걷어내지 못했다.
    - ``cleared_percent``는 바로 걷어냄과 멈추고 걷어냄의 합이고, ``clear_time_s``는 신호가 켜진
      때부터 걷어냄 판정이 난 때까지이다.
    - ``left_success_percent``, ``right_success_percent``: 슛의 좌우로 나눈 성공률. 좌우는 슛을 뽑은
      함수가 돌려준 좌우(``_give_shots``)의 부호이고, 학습처럼 반반이다. 성공은 실점하지 않고 넘어지지
      않은 것이다. 그쪽으로 준 슛이 없으면 0이다.

    판정은 준 슛의 것만 센다. 넘어진 뒤와, 약하게 걷어낸 공이 홈 근처에 멈춰 새 가까운 공으로
    신호가 다시 켜진 뒤(``keeper.rearmed``)의 판정은 세지 않는다.

    **관절 한계.** 로봇의 비율이 아니라 시간의 비율이다. ``joint_limit_percent``는 신호가 1인
    로봇-step 가운데 어느 관절이든 목표가 관절 범위의 90%에서 잘린 step의 비율이다(``mdp/actions.py``가
    모터에 보내기 전에 자른다. 자르기 전의 목표가 그 범위 밖인 step이다). "한 번이라도 잘린 로봇의
    비율"로 세면 29999가 걷기만 해도 발목 목표가 잘려 늘 100%가 된다. 신호는 정책이 그 행동을 고를 때
    본 값이다. ``limit_<관절 이름>_percent``는 같은 분모로 그 관절의 목표가 잘린 step의 비율이고,
    한 번도 잘리지 않은 관절은 키를 넣지 않는다(값이 0.0인 키는 잘린 적이 있지만 0.05 %보다 드문
    관절이다). ``joint_limit_speed_rad_s``는 잘린 step에 잘린 관절의 각속도 크기 가운데 로봇마다 가장
    큰 값의 평균이다.

    넘어진 로봇은 다른 값들과 같은 규칙으로 다룬다. 넘어지기 전까지의 step은 분모와 분자에 모두 넣고,
    넘어진 step부터는 어느 쪽에도 넣지 않는다. 평균인 ``joint_limit_speed_rad_s``에서는 넘어진 로봇을
    뺀다.

    **착지.** 신호가 켜진 뒤부터 ``seconds``가 끝날 때까지의 착지를 본다. ``hard_landing_percent``는
    한 발이라도 닿기 직전 step의 하강 속도가 ``HARD_LANDING_SPEED``(2.0 m/s)를 넘은 착지가 있던
    로봇의 비율이고, ``max_landing_speed_m_s``는 로봇마다 가장 빠른 착지 속도의 평균이다. 속도는
    점프 착지 벌점(``rewards_keeper.JumpLandingPenalty``)과 같은 순서로 읽는다. 착지를 찾는 기억은
    벌점이나 걷기 지표의 것과 따로 가진다(``landed``는 한 step에 한 번만 부를 수 있다).

    평균 셋(``clear_time_s``, ``joint_limit_speed_rad_s``, ``max_landing_speed_m_s``)은 다른 시험처럼
    넘어지지 않은 로봇의 평균이고, 그런 일이 있던 로봇이 남지 않으면 nan이다.
    """
    cfg, env, command = trial.cfg, trial.env, trial.command
    keeper, robot = command.keeper, env.scene["robot"]
    left = _give_shots(trial, torch.arange(cfg.num_envs, device=cfg.device)) >= 0.0
    joints = env.action_manager.get_term("joint_pos")
    joint_names = list(joints.target_names)
    feet = robot.find_bodies(("left_foot_link", "right_foot_link"), preserve_order=True)[0]
    landing = FeetLanding(env)

    never = torch.zeros(cfg.num_envs, dtype=torch.bool, device=cfg.device)
    nothing = torch.zeros(cfg.num_envs, device=cfg.device)
    conceded, blocked, trapped, rearmed = (never.clone() for _ in range(4))
    signal_on, clear_time = torch.full_like(nothing, math.inf), torch.full_like(nothing, math.inf)
    # 로봇마다 신호가 1이던 step의 수와 그 가운데 어느 관절이든 목표가 잘린 step의 수 (N,),
    # 관절마다 목표가 잘린 로봇-step의 수 (관절 수,), 로봇마다 잘린 관절의 가장 빠른 속도 (N,)
    signal_steps = torch.zeros(cfg.num_envs, dtype=torch.long, device=cfg.device)
    cut_steps = torch.zeros_like(signal_steps)
    joint_cut_steps = torch.zeros(len(joint_names), dtype=torch.long, device=cfg.device)
    clipped_speed = nothing.clone()
    signal_seen, fastest_landing = never.clone(), torch.full_like(nothing, -math.inf)
    for step in range(trial.steps(cfg.seconds)):
        signal = keeper.active.clone()  # 정책이 이번 행동을 고를 때 본 신호
        trial.step()
        now, standing = (step + 1) * env.step_dt, ~trial.fallen

        # 슛의 결과. 다시 켜진 신호는 준 슛이 아니라 새 가까운 공의 것이다.
        rearmed |= keeper.rearmed
        own = standing & ~rearmed
        signal_on = torch.where(own & keeper.active & signal_on.isinf(), now, signal_on)
        conceded |= own & keeper.conceded
        blocked |= own & (keeper.save.saved | keeper.save.trapped)
        trapped |= own & keeper.save.trapped
        good = own & keeper.clear.good & clear_time.isinf()
        clear_time = torch.where(good, now - signal_on, clear_time)

        # 관절 한계. 자르기 전의 목표가 90% 범위 밖이면 그 관절의 목표가 잘렸다.
        target = joints.position_target
        limits = robot.data.soft_joint_pos_limits[:, joints.target_ids]
        cut = (target < limits[..., 0]) | (target > limits[..., 1])
        watching = signal & standing  # 신호가 1인 로봇-step. 넘어진 step부터는 세지 않는다.
        cut &= watching.unsqueeze(-1)
        signal_steps += watching
        cut_steps += cut.any(dim=-1)
        joint_cut_steps += cut.sum(dim=0)
        joint_speed = robot.data.joint_vel[:, joints.target_ids].abs()
        fastest_cut = torch.where(cut, joint_speed, 0.0).amax(dim=-1)
        clipped_speed = torch.maximum(clipped_speed, fastest_cut)

        # 착지. 이번 step의 속도를 적기 전에 읽는다. 그래서 닿기 직전 step의 속도이다.
        landed = landing.landed(env, command.cfg.feet_sensor, command.cfg.feet_contact_threshold)
        falling = landing.last_falling_speed
        landing.remember(robot.data.body_link_lin_vel_w[:, feet, 2])
        signal_seen |= signal
        counted = landed & (signal_seen & standing).unsqueeze(-1)
        fastest = torch.where(counted, falling, -math.inf).amax(dim=-1)
        fastest_landing = torch.maximum(fastest_landing, fastest)

    cleared = clear_time.isfinite() & ~conceded
    direct, stopped = cleared & ~trapped, cleared & trapped
    success = ~conceded & ~trial.fallen
    clipped = cut_steps > 0  # 목표가 한 번이라도 잘린 로봇
    watched = int(signal_steps.sum())  # 신호가 1이던 로봇-step: 관절 한계의 분모
    joint_limits = {
        f"limit_{name}_percent": _step_percent(steps, watched)
        for name, steps in zip(joint_names, joint_cut_steps.tolist(), strict=True)
        if steps > 0
    }
    return {
        "conceded_percent": _percent(conceded),
        "cleared_percent": _percent(cleared),
        "clear_time_s": trial.mean(clear_time, cleared),
        "direct_percent": _percent(direct),
        "trap_percent": _percent(stopped),
        "block_only_percent": _percent(blocked & ~cleared & ~conceded),
        "left_success_percent": _percent(success, left),
        "right_success_percent": _percent(success, ~left),
        "joint_limit_percent": _step_percent(int(cut_steps.sum()), watched),
        "joint_limit_speed_rad_s": trial.mean(clipped_speed, clipped),
        "hard_landing_percent": _percent(fastest_landing > HARD_LANDING_SPEED),
        "max_landing_speed_m_s": trial.mean(fastest_landing, fastest_landing.isfinite()),
        **joint_limits,
    }


def _pass(trial: _Trial) -> dict[str, float | int]:
    """신호 0인 채로 로봇 옆을 지나가는 땅볼을 주고, 로봇이 처음 자리에서 가장 멀리 벗어난 거리(m)를 잰다.

    공은 ``set_pass``로 준다(DESIGN.md 7.3절의 지나가는 공). 도착 속도는 ``speed`` 구간, 출발하는
    거리는 땅볼 슛의 ``ground_distance``에서 고르게 뽑고, 로봇 면에서 로봇 중심의 좌우
    ``passing_reach``(1 m) 안을 지난다. 로봇 번호가 짝수이면 왼쪽, 홀수이면 오른쪽이다. 로봇은
    0 0 0을 받은 채 서 있어야 한다. 신호는 끝까지 0이어야 하고, 켜지면 오류로 끝낸다.

    ``speed``는 슛의 시험과 같은 검사(``_check_shot_options``)를 지난 값이다. 지나가는 공은 땅볼이어서
    땅볼 슛의 가장 느린 속도(0.5 m/s)부터이다.
    """
    cfg, command = trial.cfg, trial.command
    sampling = command.cfg.keeper.sampling
    left = torch.arange(cfg.num_envs, device=cfg.device) % 2 == 0
    lateral = torch.where(left, 1.0, -1.0) * trial.uniform(0.0, sampling.passing_reach)
    speed, distance = trial.uniform(*cfg.speed), trial.uniform(*sampling.shot.ground_distance)
    command.set_pass(lateral, speed, distance)
    start = trial.position()
    farthest = torch.zeros(cfg.num_envs, device=cfg.device)
    for _ in range(trial.steps(cfg.seconds)):
        trial.step()
        if command.keeper.active.any():
            raise RuntimeError("지나가는 공에 신호가 켜졌습니다. 신호는 끝까지 0이어야 합니다.")
        away = torch.linalg.vector_norm(trial.position() - start, dim=-1)
        farthest = torch.maximum(farthest, away)
    return {"moved_m": trial.mean(farthest)}


def _cancel(trial: _Trial) -> dict[str, float | int]:
    """이벤트 도중에 신호를 끄고, 넘어지는지와 그 뒤 정책의 공 입력이 0인지를 본다(DESIGN.md 13.2절).

    - **짝수 번째 로봇**은 3 m 안의 공을 받는다(``clear`` 시험의 공). 그 절반은 걷는 도중에, 절반은
      공 0.45 m 안에서 신호가 꺼진다.
    - **홀수 번째 로봇**은 ``kind``, ``speed``, ``level``의 슛을 받는다(``shots`` 시험처럼 학습과 같은
      함수로 뽑은 슛, ``_give_shots``). 신호가 켜지고 정책이 그 신호를 ``SHOT_CANCEL_S``(0.2초) 동안
      본 뒤에 꺼진다.

    끄는 방법은 둘 다 ``command.set_goal_error``이다. 절반에는 0 0 0을, 절반에는 새 목표를 준다.
    나누는 차례는 같은 공을 받는 로봇들 안에서 센다.

    ``cancelled``는 신호를 끈 로봇의 수이고, ``ball_inputs_after_cancel``은 그 로봇들의 정책 입력
    가운데 공 46개(``policy_contract``의 ``BALL_FRAMES``, ``BALL_OLD``, ``BALL_AGE``)에서, 끈 다음
    step부터 끝까지 가장 큰 절댓값이다. 0이어야 한다. 끈 로봇이 없으면 nan이다.
    """
    cfg, command = trial.cfg, trial.command
    keeper = command.keeper
    index = torch.arange(cfg.num_envs, device=cfg.device)
    shot = index % 2 == 1
    turn = index // 2  # 같은 공을 받는 로봇들 안에서의 차례
    near = ~shot & (turn % 2 == 0)
    stop = turn % 4 < 2
    _random_ball(trial, index[~shot])
    _give_shots(trial, index[shot])
    wait = torch.where(near, trial.uniform(0.0, 0.4), trial.uniform(0.3, 2.0))
    goals = torch.where(
        stop.unsqueeze(-1), 0.0, trial.random_goal(trial.uniform(1.5, 3.0))
    )
    cancelled = torch.zeros(cfg.num_envs, dtype=torch.bool, device=cfg.device)
    # 슛을 받은 로봇의 정책이 신호 1을 본 step 수와, 그 수가 이만큼이면 신호를 끄는 기준
    watched = torch.zeros(cfg.num_envs, dtype=torch.long, device=cfg.device)
    watch_steps = trial.steps(SHOT_CANCEL_S)
    ball_inputs = torch.zeros(cfg.num_envs, device=cfg.device)
    for _ in range(trial.steps(cfg.seconds)):
        close = torch.linalg.vector_norm(keeper.ball_b[:, :2], dim=-1) < 0.45
        wait -= trial.env.step_dt * (~near | close)
        signal = keeper.active
        ready = torch.where(shot, watched >= watch_steps, wait <= 0.0)
        due = (~cancelled & signal & ready).nonzero(as_tuple=False).flatten()
        if len(due) > 0:
            command.set_goal_error(goals[due], due)
            cancelled[due] = True
        watched += keeper.active & shot
        trial.step()
        seen = trial.observations["actor"][:, io.BALL_FRAMES.start : io.BALL_AGE.stop]
        largest = seen.abs().amax(dim=-1)
        ball_inputs = torch.where(cancelled, torch.maximum(ball_inputs, largest), ball_inputs)
    return {
        "cancelled": int(cancelled.sum()),
        "ball_inputs_after_cancel": (
            ball_inputs[cancelled].max().item() if cancelled.any() else math.nan
        ),
    }


# 시험의 이름과 그 시험을 하는 함수
_TESTS: dict[str, Callable[[_Trial], dict[str, float | int]]] = {
    "arrive": _arrive,
    "switch": _switch,
    "stop": _stop,
    "push": partial(_switch, shove=True),
    "stand": _stand,
    "straight": _straight,
    "landing": _landing,
    "clear": _clear,
    "far": _far,
    "shots": _shots,
    "cancel": _cancel,
    "pass": _pass,
}


def evaluate(cfg: EvaluateConfig) -> dict[str, float | int]:
    """정책 하나를 시험하고 결과를 숫자로 요약한다. 넘어진 로봇은 평균에서 뺀다."""
    if (cfg.start_policy is None) == (cfg.checkpoint is None):
        raise ValueError("--start-policy와 --checkpoint 중 하나만 지정하세요.")
    trial = _Trial(cfg)
    try:
        measured = _TESTS[cfg.test](trial)
        fallen = 100.0 * trial.fallen.float().mean().item()
        return {"robots": cfg.num_envs, "fallen_percent": round(fallen, 1), **measured}
    finally:
        trial.env.close()


def main() -> None:
    """명령줄에서 평가를 실행하고 결과를 한 줄씩 출력한다."""
    cfg = tyro.cli(EvaluateConfig)
    result = evaluate(cfg)
    print(f"\n[goalkeeper] {cfg.test}, {cfg.condition}, {cfg.terrain}")
    # 관절별 키(limit_<관절 이름>_percent)는 다른 키보다 길다.
    width = max(26, *(len(name) for name in result))
    for name, value in result.items():
        print(f"  {name:{width}s} {value}")


if __name__ == "__main__":
    main()
