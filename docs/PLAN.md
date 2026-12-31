# K1 골키퍼 정책 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `Goalkeeper_mjlab`에 K1 골키퍼 학습 환경을 만들어, `position_walk`의 `model_29999.pt`에서 시작해 한 번의 run으로 학습할 수 있게 한다.

**Architecture:** `inha_mjlab`의 `walk_kick_v3` 태스크를 통째로 복사해 기준선으로 삼고, 킥 부분(`kick_*`)을 골키퍼 부분(`keeper_*`, `ball_sight`, `shots`)으로 바꾼다. 시뮬레이터가 필요 없는 계산(공 좌표 만들기, 슛, 단계와 속도 상한, 판정)을 먼저 독립 파일로 만들어 테스트하고, 그다음 명령(`goal_command.py`)에 연결한다.

**Tech Stack:** Python 3.13, MJLab(`mujocolab/mjlab` rev `b517e0c489139e7fcee95702cfb2b01931264985`), MuJoCo Warp, RSL-RL PPO, PyTorch, pytest.

**Spec:** [`docs/DESIGN.md`](DESIGN.md). 값과 이유는 모두 거기에 있다. 이 계획의 "N.M절"은 DESIGN.md의 절이다.

**범위:** DESIGN.md의 M0, M1(구현 전체)과 M2, M3의 실행 명령까지. M4(`booster_deploy`의 배포 task)는 다른 저장소의 일이고 학습된 정책이 있어야 하므로 따로 계획한다.

## Global Constraints

- 작업 폴더는 `/Users/jaewook/Desktop/Robocup-RL/Goalkeeper_mjlab`이다. `../inha_mjlab`은 **읽기 전용 복사 출처**이다. `inha_mjlab`을 import하지 않고, 그 폴더의 파일을 고치지 않는다.
- 패키지 이름 `goalkeeper_mjlab`, task `Mjlab-Goalkeeper-INHA-K1`, 로그 폴더 `inha_k1_goalkeeper`.
- 정책 입력 542개, 출력 21개. 관절 순서, 게인(다리 kp 80 / kd 4, 발목 50 / 2, 팔 10 / 1), 토크 상한, 관절 목표 90% 자르기는 v3와 같다. 명령 지연만 `WALK_MAX_DELAY = 18`(0~36 ms)이다.
- 공 좌표는 몸통 중심을 바닥에 내린 점 기준(x 앞, y 왼쪽, z 바닥에서의 높이), 미터 값 그대로, 자동 크기 맞춤(obs normalizer)에서 제외한다.
- DESIGN.md에 있는 값만 쓴다. 코드 주석에 `[v3]`, `[B]`, `[사용자]`, `[제안]`을 DESIGN.md와 같게 적는다. **DESIGN.md에 없는 새 값이 필요하면 넣지 말고 멈춰서 사용자에게 묻는다.**
- 새 함수와 클래스마다 무엇을 하는지 적은 docstring을 `def` 바로 아래에 쓴다. 주석과 docstring은 한국어이다. 파일은 역할별로 나눈다.
- 로봇별 상태를 가진 클래스는 v3의 규칙을 지킨다: `dt == 0`이고 새 이벤트를 받지 않은 환경의 상태는 바뀌지 않는다(일부 환경만 reset해도 나머지에 영향이 없다).
- **커밋하지 않는다.** 사용자가 직접 커밋한다. 각 task의 마지막 단계는 `git status --short`로 바뀐 파일을 확인하는 것이다.
- 테스트는 Mac CPU에서 `.venv/bin/python -m pytest -q <파일>`로 돌린다. 시뮬레이터를 만드는 테스트 파일은 하나에 1~3분, 전체는 5~8분 걸린다. 느린 파일들은 한 번의 명령에서 `&`로 나눠 동시에 돌린다.

## Review Focus

테스트가 없으면 놓치기 쉬운 다섯 가지. 각 줄의 테스트는 괄호 안 task에 들어 있다.

1. **이어서 학습할 때 단계와 속도 상한이 처음으로 돌아간다.** checkpoint에서 불러오면 저장할 때의 단계와 상한 세 개가 그대로여야 한다(Task 12).
2. **일부 환경만 reset될 때 다른 환경의 공, 기록, 판정이 바뀐다.** reset되지 않은 환경의 공 기록과 신호는 그대로여야 한다(Task 3, Task 7).
3. **막는 도중 신호가 꺼진다(취소, 공을 잃음).** 공 입력 46개가 곧바로 0이 되고 목표가 `0 0 0`이나 홈 근처로 바뀌어야 한다(Task 7, Task 9).
4. **공이 로봇과 같은 자리이거나 치워 둔 자리(9.4 m)에 있을 때 입력이 NaN이나 6 m 초과가 된다.** 항상 유한하고 수평 거리 6 m 이하여야 한다(Task 3).
5. **슛이 골문 밖으로 가거나 로봇이 닿을 수 없는 곳으로 간다.** 만든 슛은 모두 골문 안으로 향하고 좌우가 막을 수 있는 범위 안이어야 한다. 5단계의 "골문 안 아무 곳" 10%만 예외이다(Task 4, Task 7).

## 파일 구조

```text
Goalkeeper_mjlab/
├── pyproject.toml
├── export_torchscript.py                 # inha_mjlab에서 복사 (Task 14)
├── docs/DESIGN.md, docs/PLAN.md
├── tests/test_goalkeeper_*.py
└── src/goalkeeper_mjlab/
    ├── __init__.py                       # GOALKEEPER_MJLAB_SRC_PATH
    ├── utils/terminal_velocity.py        # 복사
    ├── robots/k1/
    │   ├── constants.py, motor_parameters.py, actuators.py, controller_profiles.py, torque_speed.py  # 복사
    │   ├── goalkeeper.py                 # walk_kick_v3.py 복사, 지연 18
    │   └── xmls/                         # k1.xml과 meshes 복사
    └── tasks/
        ├── __init__.py                   # goalkeeper만 등록
        └── goalkeeper/
            ├── README.md, evaluate.py
            ├── checkpoints/model_29999.pt
            ├── config/k1/  __init__.py, env_cfgs.py, event_cfgs.py, observation_cfgs.py, policy_contract.py,
            │               reward_cfgs.py, rl_cfg.py, runner.py, start_policy.py, terrain_cfgs.py
            └── mdp/
                ├── (v3 그대로) actions.py, events_push.py, events_reset.py, goal_tracking.py, sensor_noise.py, terrain.py; state.py(v3의 지형 높이 + 발 접촉과 착지 찾기 `feet_contact_mask`, `FeetLanding`)
                ├── (v3에서 고침) ball.py, curriculum.py, events_robot.py, goal_command.py, goal_input.py, goal_sampling.py,
                │                 observations.py, rewards_body.py, rewards_feet.py, rewards_goal.py, terminations.py
                └── (새로 만듦) ball_sight.py, shots.py, keeper_levels.py, keeper_tracking.py, keeper_sampling.py,
                                keeper_success.py, keeper_signal.py, keeper_ball.py, rewards_keeper.py, metrics.py,
                                keeper_episode.py(키퍼 episode의 순서: 골문, 이벤트 시작과 끝, 이벤트 사이의 걷기),
                                keeper_typed.py(직접 주는 공과 슛: `set_ball`, `set_shot`)
```

v3의 `kick_levels.py`, `kick_sampling.py`, `kick_signal.py`, `kick_tracking.py`, `rewards_kick.py`는 Task 2에서 복사했다가 Task 9에서 지운다.

---

### Task 1: 저장소 뼈대와 로봇

**Files:**
- Create: `pyproject.toml`, `src/goalkeeper_mjlab/__init__.py`, `src/goalkeeper_mjlab/utils/`, `src/goalkeeper_mjlab/robots/` 전체, `src/goalkeeper_mjlab/tasks/__init__.py`(빈 등록), `src/goalkeeper_mjlab/tasks/goalkeeper/checkpoints/model_29999.pt`
- Test: `tests/test_goalkeeper_robot.py`

**Interfaces:**
- Produces: `goalkeeper_mjlab.GOALKEEPER_MJLAB_SRC_PATH: Path`. `goalkeeper_mjlab.robots.k1.goalkeeper`의 `WALK_JOINT_ORDER`, `WALK_ARM_JOINTS`, `WALK_LEG_JOINTS`, `WALK_MIN_DELAY = 0`, `WALK_MAX_DELAY = 18`, `BALL_RADIUS`, `BALL_MASS`, `get_goalkeeper_robot_cfg(*, play: bool)`, `get_goalkeeper_ball_cfg()`, `get_goalkeeper_terrain_collisions(*, play: bool)`, `reset_walking_actuator_delays`, `randomize_walking_torque_loss`.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

`../inha_mjlab/tests/test_walk_kick_v3_robot.py`를 `tests/test_goalkeeper_robot.py`로 복사하고 import와 함수 이름을 위 Interfaces에 맞게 바꾼다. 지연 범위를 보는 검사는 0~18로 고치고 아래 두 개를 더한다.

```python
def test_delay_is_0_to_36_ms():
    from goalkeeper_mjlab.robots.k1 import goalkeeper as robot
    assert (robot.WALK_MIN_DELAY, robot.WALK_MAX_DELAY) == (0, 18)  # 2 ms 단위

def test_start_checkpoint_is_packaged():
    import torch
    from goalkeeper_mjlab import GOALKEEPER_MJLAB_SRC_PATH
    path = GOALKEEPER_MJLAB_SRC_PATH / "tasks/goalkeeper/checkpoints/model_29999.pt"
    actor = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    assert actor["obs_normalizer._mean"].shape == (1, 75)
    assert actor["mlp.6.weight"].shape[0] == 20
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_robot.py`
Expected: `No module named pytest`이면 Step 3의 설치부터 한다. 그 뒤에는 `No module named 'goalkeeper_mjlab'`로 실패.

- [ ] **Step 3: 뼈대를 만든다**

- `pyproject.toml`: `../inha_mjlab/pyproject.toml`을 바탕으로 `name = "goalkeeper-mjlab"`, description, `[project.scripts]`는 `list_envs`, `train`, `play`만, entry point `goalkeeper_mjlab = "goalkeeper_mjlab.tasks"`, mjlab rev는 그대로, dev 그룹 `pytest`, `ruff`.
- 설치: `uv pip install --python .venv/bin/python -e . pytest ruff`. 네트워크가 없으면 `uv pip install --offline --python .venv/bin/python -e . pytest`.
- 복사: `../inha_mjlab/src/inha_mjlab/`에서 `__init__.py`(상수 이름을 `GOALKEEPER_MJLAB_SRC_PATH`로), `utils/`, `robots/__init__.py`, `robots/k1/`의 `__init__.py`, `constants.py`, `motor_parameters.py`, `actuators.py`, `controller_profiles.py`, `torque_speed.py`, `xmls/`(meshes 포함, 21 MB). `robots/k1/walk_kick_v3.py`는 `goalkeeper.py`로 복사하고 함수 이름을 Interfaces대로 바꾸고 `WALK_MAX_DELAY = 18`로 한다(주석: `[사용자] 0~36 ms`).
- `tasks/__init__.py`는 docstring만 둔다(등록은 Task 2).
- `../inha_mjlab/src/inha_mjlab/tasks/position_walk/checkpoints/model_29999.pt`를 `tasks/goalkeeper/checkpoints/`로 복사한다.
- `.gitignore`는 이미 있다. 확인만 한다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_robot.py`
Expected: 모두 PASS. `grep -rn "inha_mjlab" src tests`가 import 줄을 하나도 내지 않는다.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 2: v3 태스크를 `goalkeeper`로 복사 (기준선)

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/`의 `__init__.py`, `evaluate.py`, `config/`, `mdp/` (v3 전체 복사)
- Modify: `src/goalkeeper_mjlab/tasks/__init__.py`
- Test: `tests/test_goalkeeper_{ball,evaluate,goal,kick,policy_io,randomization,rewards,signal,training}.py`

**Interfaces:**
- Produces: `goalkeeper_mjlab.tasks.goalkeeper.config.k1`의 `TASK_ID = "Mjlab-Goalkeeper-INHA-K1"`, `inha_k1_goalkeeper_env_cfg(play=False, *, num_envs=4096, rough_terrain=True)`, `inha_k1_goalkeeper_ppo_runner_cfg()`. `runner.py`의 `GoalkeeperRunner`, `WarmupPPO`. 나머지 모듈과 함수 이름은 v3와 같다.

- [ ] **Step 1: v3의 테스트를 복사해 이름만 바꾼다**

`../inha_mjlab/tests/test_walk_kick_v3_*.py`(robot 제외)를 `tests/test_goalkeeper_*.py`로 복사한다. `inha_mjlab` → `goalkeeper_mjlab`, `tasks.walk_kick_v3` → `tasks.goalkeeper`, `robots.k1.walk_kick_v3` → `robots.k1.goalkeeper`, 환경과 runner 함수 이름을 Interfaces대로 바꾼다. 검사 내용은 고치지 않는다(지연 범위를 보는 검사만 0~18).

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_goal.py`
Expected: `No module named 'goalkeeper_mjlab.tasks.goalkeeper'`로 실패.

- [ ] **Step 3: 태스크를 복사한다**

`../inha_mjlab/src/inha_mjlab/tasks/walk_kick_v3/`에서 `checkpoints/`, `DESIGN.md`, `README.md`, `__pycache__`를 뺀 전부를 복사한다. 같은 이름 바꾸기를 하고 다음을 고친다.

- `config/k1/__init__.py`: `TASK_ID`, 등록 함수.
- `config/k1/rl_cfg.py`: `experiment_name="inha_k1_goalkeeper"`, `class_name`의 모듈 경로.
- `config/k1/runner.py`: 클래스 이름 `GoalkeeperRunner`.
- `tasks/__init__.py`: `from goalkeeper_mjlab.tasks.goalkeeper.config import k1 as _goalkeeper_k1  # noqa: F401`.

- [ ] **Step 4: 통과를 확인한다**

Run(약 5~8분, 네 묶음을 동시에):

```bash
P=.venv/bin/python; ($P -m pytest -q tests/test_goalkeeper_training.py & $P -m pytest -q tests/test_goalkeeper_randomization.py tests/test_goalkeeper_evaluate.py & $P -m pytest -q tests/test_goalkeeper_rewards.py tests/test_goalkeeper_policy_io.py & $P -m pytest -q tests/test_goalkeeper_goal.py tests/test_goalkeeper_signal.py tests/test_goalkeeper_kick.py tests/test_goalkeeper_ball.py tests/test_goalkeeper_robot.py & wait)
```

Expected: 네 묶음 모두 `passed`, 실패 0. `.venv/bin/list_envs`에 `Mjlab-Goalkeeper-INHA-K1`이 보인다.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 3: 정책이 보는 공 (`ball_sight.py`)

DESIGN.md 4.1절, 10.1절, 10.2절. 시뮬레이터 없이 도는 클래스이다. v3의 `ball.py`에 있는 `BallSight`는 Task 9까지 그대로 둔다.

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/ball_sight.py`
- Test: `tests/test_goalkeeper_ball_sight.py`

**Interfaces:**
- Consumes: `goal_tracking.limit_distance`.
- Produces:

```python
@dataclass
class BallSightCfg:
    scale_range: tuple[float, float] = (0.0, 1.5)     # [제안] 이벤트마다 뽑는 잡음 배율. Play는 (0, 0)
    period_s: tuple[float, float] = (0.033, 0.067)    # [제안] episode마다 카메라 주기
    period_jitter_s: float = 0.005
    random_phase: bool = True                         # 카메라와 정책 step이 어긋난 정도를 episode마다 뽑는다. False면 step 시각에 맞춘다
    delay_s: tuple[float, float] = (0.040, 0.100)     # [제안] episode마다 좌표 지연
    range_std: tuple[float, float] = (0.02, 0.005)    # 거리 방향 σ = a + b * d^2
    cross_std: tuple[float, float] = (0.01, 0.01)     # 좌우, 높이 σ = a + b * d
    range_bias: float = 0.03                          # 이벤트 동안 고정, ±3%
    angle_bias: float = math.radians(1.0)             # 좌우와 높이 각각 ±1도
    miss_share: float = 0.05                          # 검출 하나를 놓칠 확률
    gap_share: float = 0.15                           # 잠깐 놓침이 있는 이벤트의 비율
    gap_s: tuple[float, float] = (0.1, 0.4)
    gap_start_s: tuple[float, float] = (0.0, 2.0)     # [제안] 공을 놓은 뒤 놓침이 시작되는 때
    lost_start_s: tuple[float, float] = (0.0, 2.0)    # [제안] 공을 놓은 뒤 잃기 시작하는 때
    lost_share: float = 0.03                          # 완전히 잃는 이벤트의 비율. 5단계부터
    lost_after_s: float = 0.5                         # 이만큼 안 보이면 잃은 것이다
    freeze_share: float = 0.2                         # [B] 발이 닿는 순간부터 좌표가 멈추는 비율
    outlier_share: float = 0.005                      # 튀는 값. 5단계부터
    outlier_size: float = 0.5
    distance_limit: float = 6.0
    max_age_s: float = 1.0
    frames: int = 10
    old_steps: tuple[int, ...] = (50, 40, 30, 22, 15)  # 오래된 것이 앞

class BallSight:
    def __init__(self, num_envs: int, device: str, cfg: BallSightCfg, step_dt: float = 0.02) -> None
    def reset(self, env_ids: torch.Tensor) -> None            # episode마다: 주기와 지연을 뽑는다
    def start(self, env_ids: torch.Tensor, position_b: torch.Tensor, *, real_match: bool = False) -> None
        # 새 공: 배율, 치우침, 놓침 계획을 뽑고 기록을 첫 값으로 채운다. 잃음과 튀는 값은 real_match일 때만 뽑는다
    def update(self, position_b: torch.Tensor, touched: torch.Tensor, live: torch.Tensor) -> None
    seen: torch.Tensor      # (N, 3) 지금 들고 있는 가장 최근 검출값. 자르기 전
    age: torch.Tensor       # (N,) 마지막 검출이 도착한 뒤 지난 시간(초), max_age_s에서 자른다
    lost: torch.Tensor      # (N,) bool. age가 lost_after_s를 넘었다
    def frames(self) -> torch.Tensor   # (N, 30) 최근 10 step의 값. 오래된 것이 앞. 수평 거리 6 m로 자른다
    def old(self) -> torch.Tensor      # (N, 15) old_steps 전의 값. 같은 방식으로 자른다
```

`position_b`는 로봇 기준 진짜 공 `[x, y, z]`이다(z는 바닥에서 공 중심까지).

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
import math
import torch
from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSight, BallSightCfg

def _clean(**changes) -> BallSightCfg:
    """잡음, 지연, 놓침이 없고 매 step 검출되는 설정."""
    base = dict(scale_range=(0.0, 0.0), period_s=(0.02, 0.02), period_jitter_s=0.0, random_phase=False, delay_s=(0.0, 0.0),
                miss_share=0.0, gap_share=0.0, lost_share=0.0, freeze_share=0.0, outlier_share=0.0)
    return BallSightCfg(**{**base, **changes})

def _run(sight, steps, speed=-1.0, start=(3.0, 0.2, 0.1), real_match=False):
    """공이 x로 speed m/s로 움직이는 동안 steps번 갱신하고 진짜 위치들을 돌려준다."""
    n = len(sight.seen); everyone = torch.arange(n)
    path = [torch.tensor([start]).repeat(n, 1) + torch.tensor([speed * 0.02 * k, 0.0, 0.0]) for k in range(steps + 1)]
    sight.reset(everyone); sight.start(everyone, path[0], real_match=real_match)
    for position in path[1:]:
        sight.update(position, torch.zeros(n, dtype=torch.bool), torch.ones(n, dtype=torch.bool))
    return path

def test_clean_sight_returns_true_positions():
    sight = BallSight(2, "cpu", _clean()); path = _run(sight, 60)
    assert torch.allclose(sight.frames()[:, -3:], path[-1])
    assert torch.allclose(sight.frames()[:, :3], path[-10])           # 9 step 전
    assert torch.allclose(sight.old()[:, :3], path[-51])              # 50 step 전
    assert torch.allclose(sight.old()[:, -3:], path[-16])             # 15 step 전
    assert torch.all(sight.age == 0.0) and not sight.lost.any()

def test_delay_and_camera_period():
    sight = BallSight(1, "cpu", _clean(delay_s=(0.06, 0.06))); path = _run(sight, 30)
    assert torch.allclose(sight.seen, path[-4])                       # 3 step 늦다
    sight = BallSight(1, "cpu", _clean(period_s=(0.06, 0.06))); _run(sight, 30)
    values = sight.frames().view(1, 10, 3)[0, :, 0]
    assert len(values.unique()) in (3, 4)                             # 0.2초 동안 새 값은 3~4개뿐

def test_history_is_filled_with_first_value_at_start():
    sight = BallSight(1, "cpu", _clean()); sight.reset(torch.tensor([0]))
    sight.start(torch.tensor([0]), torch.tensor([[2.0, -0.5, 0.3]]))
    assert torch.allclose(sight.frames().view(10, 3), torch.tensor([2.0, -0.5, 0.3]).expand(10, 3))
    assert torch.allclose(sight.old().view(5, 3), torch.tensor([2.0, -0.5, 0.3]).expand(5, 3))

def test_noise_grows_with_distance():
    cfg = _clean(scale_range=(1.0, 1.0), range_bias=0.0, angle_bias=0.0)
    sight = BallSight(4000, "cpu", cfg); _run(sight, 5, speed=0.0, start=(3.0, 0.0, 0.1))
    error = sight.seen - torch.tensor([3.0, 0.0, 0.1])
    assert error[:, 0].std().item() == pytest.approx(0.02 + 0.005 * 9, rel=0.15)   # 거리 방향 6.5 cm
    assert error[:, 1].std().item() == pytest.approx(0.01 + 0.01 * 3, rel=0.15)    # 좌우 4 cm
    assert error[:, 2].std().item() == pytest.approx(0.01 + 0.01 * 3, rel=0.15)    # 높이 4 cm

def test_gap_holds_value_and_lost_after_half_second():
    sight = BallSight(1, "cpu", _clean(gap_share=1.0, gap_s=(0.2, 0.2), gap_start_s=(0.5, 0.5))); path = _run(sight, 32)   # 0.64초
    index = 32 - round(sight.age.item() / 0.02)
    assert index in (24, 25) and torch.allclose(sight.seen, path[index])    # 놓치기 직전의 값을 들고 있다
    _run(sight, 80); assert not sight.lost.any()                      # 0.2초 놓침은 잃은 것이 아니다
    sight = BallSight(1, "cpu", _clean(lost_share=1.0, lost_start_s=(0.0, 0.0))); _run(sight, 80)
    assert not sight.lost.any()                                       # 잃음은 real_match에서만 뽑는다
    _run(sight, 80, real_match=True)
    assert sight.lost.all() and sight.age.item() == pytest.approx(1.0)  # max_age_s에서 자른다

def test_inputs_stay_finite_and_within_6_m():                       # Review Focus 4
    sight = BallSight(2, "cpu", _clean())
    for start in ((0.0, 0.0, 0.1), (9.4, 9.4, 0.1)):
        _run(sight, 12, speed=0.0, start=start)
        frames = sight.frames().view(2, 10, 3)
        assert torch.isfinite(frames).all()
        assert (torch.linalg.vector_norm(frames[..., :2], dim=-1) <= 6.0 + 1e-5).all()

def test_other_envs_do_not_change_on_partial_start():              # Review Focus 2
    sight = BallSight(2, "cpu", _clean()); _run(sight, 20)
    before = sight.frames()[1].clone()
    sight.start(torch.tensor([0]), torch.tensor([[1.0, 0.0, 0.1]]))
    sight.update(torch.zeros(2, 3), torch.zeros(2, dtype=torch.bool), torch.tensor([True, False]))
    assert torch.equal(sight.frames()[1], before)
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_ball_sight.py`
Expected: `No module named ...ball_sight`로 실패.

- [ ] **Step 3: `BallSight`를 구현한다**

방법(테스트가 정하지 못하는 부분):

- 로봇마다 진짜 위치를 최근 12 step만큼 보관한다. 카메라가 찍는 시각은 `위상 + k x 주기`이고(`random_phase`가 False면 위상 0. 내림할 때 부동소수 오차로 한 칸 밀리지 않게 1e-6을 더한다), 지금 도착해 있는 가장 최근 검출은 `k = floor((지금 - 지연 - 위상) / 주기)`이다. `k`가 커진 step에만 새 검출을 만든다: 찍은 시각(±`period_jitter_s`)의 진짜 위치를 두 step 사이에서 선형으로 구하고 잡음을 한 번 더한다. 같은 검출을 들고 있는 동안은 값이 바뀌지 않는다.
- 잡음은 로봇에서 공을 보는 방향 기준이다. 수평 거리 `d`, 거리 방향 단위 벡터, 그에 수직인 좌우 방향, 높이 방향으로 나눠 σ를 적용하고, 치우침은 거리에 `(1 + range_bias x u)`를 곱하고 좌우와 높이에 `d x angle_bias x u`를 더한다(`u`는 이벤트마다 -1~1). 모두 이벤트의 배율을 곱한다. `d = 0`에서도 NaN이 나오지 않게 방향 벡터를 만든다.
- 새 검출을 버리는 경우: `miss_share`로 뽑힌 검출, 잠깐 놓침 구간(`gap_start_s`에서 시작해 `gap_s` 동안), 잃음 구간(`lost_start_s`부터 끝까지), 발이 닿은 뒤(`touched`이고 이번 이벤트가 `freeze_share`에 뽑힘). 버리면 `seen`은 그대로이고 `age`만 늘어난다.
- `real_match`로 시작한 공에서만: `lost_share`로 뽑힌 이벤트는 어느 시점부터 끝까지 검출이 없고, `outlier_share`로 뽑힌 검출은 수평으로 최대 `outlier_size`만큼 엉뚱한 곳에 둔다.
- 매 step 끝에 `seen`을 51 step 길이의 기록에 넣는다. `frames()`와 `old()`는 이 기록에서 뽑아 `limit_distance`와 같은 방식(수평 거리만 줄이고 높이는 유지)으로 자른다.
- `live`가 False인 환경은 아무것도 바꾸지 않는다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_ball_sight.py`
Expected: 7 passed.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 4: 슛과 예측 통과점 (`shots.py`)

DESIGN.md 7.2절, 7.4절, 8.1절.

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/shots.py`
- Test: `tests/test_goalkeeper_shots.py`

**Interfaces:**
- Produces:

```python
GRAVITY = 9.81
ROLLING_DECELERATION = 0.3          # [B]

class GoalMouth(NamedTuple):
    center: torch.Tensor            # (N, 2) 골라인 중앙(world)
    outward_yaw: torch.Tensor       # (N,) 골대에서 경기장 쪽을 보는 방향(world)
    width: torch.Tensor             # (N,) 2.4 또는 3.0
    height: torch.Tensor            # (N,) 1.6 또는 2.0

class Crossing(NamedTuple):
    valid: torch.Tensor             # (N,) bool. 공이 0.5 m/s 이상으로 로봇 쪽으로 오고 있다
    lateral: torch.Tensor           # (N,) 로봇 면에서 로봇 중심으로부터 왼쪽으로 벗어난 거리(m)
    height: torch.Tensor            # (N,) 그때 공 중심 높이(m)
    time: torch.Tensor              # (N,) 남은 시간(초)
    point_w: torch.Tensor           # (N, 3) 그 점의 world 좌표

@dataclass
class ShotCfg:
    ground_distance: tuple[float, float] = (3.0, 7.0)
    flight_time_s: tuple[float, float] = (0.4, 0.9)
    bearing: float = math.radians(35)
    launch_height: tuple[float, float] = (0.1, 0.4)
    static_reach: tuple[float, float, float] = (0.15, 0.25, 0.15)   # 땅볼, 중간, 높은 공
    side_speed: float = 0.5          # [제안, 재지 않은 값]
    reaction_s: float = 0.25
    mid_height: tuple[float, float] = (0.3, 0.9)
    high_height: tuple[float, float] = (0.9, 1.2)
    high_lateral: float = 0.3
    tries: int = 16

class Shots(NamedTuple):
    position: torch.Tensor          # (N, 3) world
    velocity: torch.Tensor          # (N, 3) world
    lateral: torch.Tensor           # (N,) 겨눈 좌우. 부호가 좌우 성공률을 나눈다
    time_left: torch.Tensor         # (N,) 신호가 켜진 뒤 로봇 면까지 남는 시간

def ground_launch_speed(arrival_speed: Tensor, distance: Tensor) -> Tensor
def flight_velocity(arrival_speed: Tensor, flight_time: Tensor, z_start: Tensor, z_cross: Tensor) -> tuple[Tensor, Tensor]
def reach(kind: Tensor, time_left: Tensor, cfg: ShotCfg) -> Tensor
def predict_crossing(ball_pos: Tensor, ball_vel: Tensor, robot_xy: Tensor, radius: Tensor) -> Crossing
def time_to_goal_line(ball_pos: Tensor, ball_vel: Tensor, goal: GoalMouth) -> Tensor        # 못 닿으면 inf
def on_target(ball_pos: Tensor, ball_vel: Tensor, goal: GoalMouth, margin: float = 0.0) -> Tensor
def crossed_goal(previous_pos: Tensor, ball_pos: Tensor, goal: GoalMouth) -> Tensor
def sample_shots(robot_xy: Tensor, goal: GoalMouth, kind: Tensor, arrival_speed: Tensor,
                 t_on: Tensor, reach_scale: float, anywhere: Tensor, radius: Tensor, cfg: ShotCfg) -> Shots
```

`kind`는 Task 5의 `BallKind` 값(`GROUND = 2`, `MID = 3`, `HIGH = 4`)이다. 이 파일은 정수로만 다룬다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def _goal(n=1, width=2.4, height=1.6):
    """골라인이 x = -0.5에 있고 경기장이 +x 쪽인 골문."""
    return GoalMouth(torch.tensor([[-0.5, 0.0]]).repeat(n, 1), torch.zeros(n), torch.full((n,), width), torch.full((n,), height))

def test_launch_speeds():
    assert ground_launch_speed(torch.tensor([3.0]), torch.tensor([5.0])).item() == pytest.approx(math.sqrt(12.0))
    vxy, vz = flight_velocity(torch.tensor([4.0]), torch.tensor([0.5]), torch.tensor([0.1]), torch.tensor([0.6]))
    assert vxy.item() == pytest.approx(4.0) and vz.item() == pytest.approx(1.0 + 9.81 * 0.25)

def test_crossing_of_rolling_and_flying_balls():
    radius = torch.tensor([0.103]); robot = torch.zeros(1, 2)
    roll = predict_crossing(torch.tensor([[3.0, 0.2, 0.103]]), torch.tensor([[-3.0, 0.0, 0.0]]), robot, radius)
    assert roll.valid.all() and roll.lateral.item() == pytest.approx(0.2) and roll.height.item() == pytest.approx(0.103)
    assert roll.time.item() == pytest.approx((3.0 - math.sqrt(9.0 - 1.8)) / 0.3, abs=1e-3)   # 구르는 저항 포함
    fly = predict_crossing(torch.tensor([[2.0, 0.0, 0.5]]), torch.tensor([[-4.0, 0.0, 2.0]]), robot, radius)
    assert fly.time.item() == pytest.approx(0.5) and fly.height.item() == pytest.approx(0.5 + 1.0 - 4.905 * 0.25, abs=1e-3)
    drop = predict_crossing(torch.tensor([[2.0, 0.0, 0.5]]), torch.tensor([[-4.0, 0.0, 1.0]]), robot, radius)
    assert drop.height.item() == pytest.approx(0.103)                 # 먼저 땅에 떨어지면 땅볼로 본다
    away = predict_crossing(torch.tensor([[2.0, 0.0, 0.1]]), torch.tensor([[3.0, 0.0, 0.0]]), robot, radius)
    slow = predict_crossing(torch.tensor([[2.0, 0.0, 0.1]]), torch.tensor([[-0.4, 0.0, 0.0]]), robot, radius)
    assert not away.valid.any() and not slow.valid.any()

def test_goal_crossing():
    goal = _goal()
    inside = crossed_goal(torch.tensor([[-0.4, 0.5, 0.3]]), torch.tensor([[-0.6, 0.5, 0.3]]), goal)
    wide = crossed_goal(torch.tensor([[-0.4, 1.3, 0.3]]), torch.tensor([[-0.6, 1.3, 0.3]]), goal)
    over = crossed_goal(torch.tensor([[-0.4, 0.0, 1.7]]), torch.tensor([[-0.6, 0.0, 1.7]]), goal)
    outward = crossed_goal(torch.tensor([[-0.6, 0.0, 0.3]]), torch.tensor([[-0.4, 0.0, 0.3]]), goal)
    assert inside.all() and not wide.any() and not over.any() and not outward.any()
    assert on_target(torch.tensor([[3.0, 0.0, 0.1]]), torch.tensor([[-3.0, 0.5, 0.0]]), goal).all()
    assert not on_target(torch.tensor([[3.0, 0.0, 0.1]]), torch.tensor([[-3.0, 2.0, 0.0]]), goal).any()

def test_reach():
    cfg = ShotCfg()
    assert reach(torch.tensor([2]), torch.tensor([0.25]), cfg).item() == pytest.approx(0.15)
    assert reach(torch.tensor([2]), torch.tensor([1.25]), cfg).item() == pytest.approx(0.15 + 0.5)
    assert reach(torch.tensor([3]), torch.tensor([0.1]), cfg).item() == pytest.approx(0.25)

def test_sampled_shots_are_on_target_and_reachable():              # Review Focus 5
    torch.manual_seed(0); n = 2000; cfg = ShotCfg(); goal = _goal(n); radius = torch.full((n,), 0.103)
    for kind, speed in ((2, 1.5), (2, 8.0), (3, 3.0), (3, 8.0), (4, 6.0)):
        shots = sample_shots(torch.zeros(n, 2), goal, torch.full((n,), kind), torch.full((n,), speed),
                             torch.full((n,), 1.5), 1.0, torch.zeros(n, dtype=torch.bool), radius, cfg)
        assert on_target(shots.position, shots.velocity, goal).all()
        crossing = predict_crossing(shots.position, shots.velocity, torch.zeros(n, 2), radius)
        assert crossing.valid.all()
        assert (crossing.lateral.abs() <= reach(torch.full((n,), kind), shots.time_left, cfg) + 1e-3).all()
        assert (shots.lateral > 0).float().mean().item() == pytest.approx(0.5, abs=0.05)    # 좌우 반반
        if kind == 3: assert ((crossing.height >= 0.3 - 1e-3) & (crossing.height <= 0.9 + 1e-3)).all()
        if kind == 4: assert ((crossing.height >= 0.9 - 1e-3) & (crossing.height <= 1.2 + 1e-3)).all()

def test_anywhere_shots_ignore_reach():
    torch.manual_seed(0); n = 2000; goal = _goal(n); radius = torch.full((n,), 0.103)
    shots = sample_shots(torch.zeros(n, 2), goal, torch.full((n,), 2), torch.full((n,), 8.0), torch.full((n,), 1.5),
                         1.0, torch.ones(n, dtype=torch.bool), radius, ShotCfg())
    assert on_target(shots.position, shots.velocity, goal).all()
    assert predict_crossing(shots.position, shots.velocity, torch.zeros(n, 2), radius).lateral.abs().max() > 0.6
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_shots.py`
Expected: import 오류로 실패.

- [ ] **Step 3: `shots.py`를 구현한다**

- 로봇 면은 공의 수평 진행 방향에 수직이고 로봇 중심을 지나는 수직면이다. `lateral`의 부호는 **공이 오는 쪽을 마주 본 로봇의 왼쪽이 +**이다. 공의 진행 방향을 왼쪽으로 90도 돌린 단위 벡터와의 내적에 `-1`을 곱하면 된다(위 테스트의 `lateral == 0.2`가 기준이다).
- 땅볼의 남은 시간은 `distance = v t - 0.15 t^2`의 작은 해이다. 닿기 전에 멈추는 공은 `valid = False`이다.
- 뜬 공은 중력만 넣는다. 로봇 면에 닿기 전에 `z = radius`가 되면 그 뒤는 땅볼로 보고 `height = radius`로 둔다(튀는 높이는 무시한다. DESIGN.md 8.1절의 근사).
- `sample_shots`: 출발 방향은 골대 바깥 방향에서 `±bearing`. 땅볼의 거리는 `ground_distance`, 뜬 공은 `flight_time_s`에서 `T`를 뽑아 `거리 = arrival_speed x T`. `time_left = min(T_on에서 로봇 면과 골라인 사이를 가는 시간을 뺀 값, 로봇 면까지의 전체 시간)`. 좌우는 `±reach_scale x reach(kind, time_left)` 안에서 고르게 뽑고(`HIGH`는 `±high_lateral`과 비교해 작은 쪽), `anywhere`인 슛은 골문 폭 안에서 뽑는다. 로봇 면의 통과점을 지나 골라인까지 이은 길이 골문 안이 아니면 다시 뽑는다(`tries`번 후보를 한 번에 만들어 첫 성공을 쓴다. v3 `kick_sampling.py`의 방식).

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_shots.py`
Expected: 6 passed.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 5: 단계와 속도 상한 (`keeper_levels.py`)

DESIGN.md 11.4절, 11.5절, 11.6절.

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/keeper_levels.py`
- Test: `tests/test_goalkeeper_levels.py`

**Interfaces:**
- Produces:

```python
class BallKind(IntEnum):
    NEAR = 0; FAR = 1; GROUND = 2; MID = 3; HIGH = 4; NONE = 5

@dataclass(frozen=True)
class KeeperLevel:
    mix: tuple[float, float, float, float, float]   # NEAR, FAR, GROUND, MID, HIGH의 비율
    near_distance: tuple[float, float]              # 가까운 공까지의 거리(m)
    near_bearing: float                             # 로봇 정면에서 벗어나는 최대 각도(rad)
    reach_scale: float                              # 좌우 범위 배율
    real_match: bool                                # 5단계의 실전 상황을 켠다

KEEPER_LEVELS: tuple[KeeperLevel, ...]   # 6개. 아래 표

@dataclass
class KeeperProgressCfg:
    success_rate: float = 0.7        # [v3 문서 값]
    side_rate: float = 0.6           # [제안]
    window: int = 5000               # [v3]
    cap_window: int = 2000
    cap_start: tuple[float, float, float] = (1.5, 3.5, 3.5)    # GROUND, MID, HIGH
    cap_slowest: tuple[float, float, float] = (0.5, 3.0, 3.0)
    cap_step: float = 0.5
    cap_max: float = 8.0             # [사용자]
    cap_band: float = 1.5
    cap_band_share: float = 0.6
    to_mid_speed: float = 4.5        # 3 → 4단계
    to_mix_speed: float = 6.0        # 4 → 5단계

class KeeperProgress:
    level_index: int
    caps: dict[BallKind, float]
    @property
    def level(self) -> KeeperLevel
    def record(self, kind: Tensor, side: Tensor, speed: Tensor, success: Tensor) -> None   # 끝난 이벤트들. side는 +1(왼쪽) / -1
    def sample_kind(self, count: int, device: str) -> Tensor
    def sample_speed(self, kind: Tensor) -> Tensor      # GROUND, MID, HIGH만 뜻이 있다
    def success_rates(self) -> dict[str, float]         # 로그용: 가장 최근에 계산한 종류별, 좌우별 비율
    def state_dict(self) -> dict
    def load_state_dict(self, state: dict) -> None
```

| 단계(index) | `mix` (NEAR, FAR, GROUND, MID, HIGH) | `near_distance` | `near_bearing` | `reach_scale` | `real_match` |
|---|---|---|---|---:|---|
| 1 (0) | 1, 0, 0, 0, 0 | (0.4, 0.8) | 30도 | - | False |
| 2 (1) | 0.8, 0.2, 0, 0, 0 | (0.4, 1.5) | 180도 | - | False |
| 3 (2) | 0.24, 0.06, 0.7, 0, 0 | (0.4, 1.5) | 180도 | 0.75 | False |
| 4 (3) | 0.16, 0.04, 0.3, 0.5, 0 | (0.4, 1.5) | 180도 | 0.75 | False |
| 5 (4) | 0.16, 0.04, 0.4, 0.4, 0 | (0.4, 1.5) | 180도 | 1.0 | True |
| 6 (5) | 0.064, 0.016, 0.16, 0.16, 0.6 | (0.4, 1.5) | 180도 | 1.0 | True |

3, 4단계의 "1~2단계의 공" 30%와 20%는 2단계의 비율(8:2)로 나눈 것이다. 5단계의 비율은 DESIGN.md가 "위 전부"라고만 적어 4단계의 가까운 공 비율을 유지하고 슛을 반반으로 둔 것이다 [제안]. 6단계는 높은 슛 60%에 5단계 비율의 40%이다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def _feed(progress, kind, count, rate_left, rate_right, speed=0.0):
    """count개의 이벤트를 좌우 반반으로, 주어진 성공률로 넣는다."""
    half = count // 2
    side = torch.cat((torch.ones(half), -torch.ones(half)))
    success = torch.cat((torch.arange(half) < rate_left * half, torch.arange(half) < rate_right * half))
    progress.record(torch.full((count,), int(kind)), side, torch.full((count,), speed), success)

def test_starts_at_level_one_with_slow_caps():
    progress = KeeperProgress(KeeperProgressCfg())
    assert progress.level_index == 0 and len(KEEPER_LEVELS) == 6
    assert progress.caps == {BallKind.GROUND: 1.5, BallKind.MID: 3.5, BallKind.HIGH: 3.5}

def test_level_needs_both_sides():
    progress = KeeperProgress(KeeperProgressCfg())
    _feed(progress, BallKind.NEAR, 5000, 0.9, 0.5); assert progress.level_index == 0   # 오른쪽 50%
    _feed(progress, BallKind.NEAR, 5000, 0.8, 0.7); assert progress.level_index == 1
    _feed(progress, BallKind.NEAR, 5000, 0.8, 0.8); assert progress.level_index == 2

def test_speed_cap_rises_only_on_shots_near_the_cap():
    progress = KeeperProgress(KeeperProgressCfg()); progress.level_index = 2; progress.caps[BallKind.GROUND] = 5.0
    _feed(progress, BallKind.GROUND, 4000, 0.9, 0.9, speed=2.0)     # 상한보다 1.5 넘게 느린 슛은 세지 않는다
    assert progress.caps[BallKind.GROUND] == 5.0
    _feed(progress, BallKind.GROUND, 2000, 0.9, 0.9, speed=4.0)
    assert progress.caps[BallKind.GROUND] == 5.5 and progress.caps[BallKind.MID] == 3.5

def test_levels_follow_the_caps_and_stop_at_8():
    progress = KeeperProgress(KeeperProgressCfg()); progress.level_index = 2
    for _ in range(40):
        _feed(progress, BallKind.GROUND, 2000, 0.9, 0.9, speed=progress.caps[BallKind.GROUND] - 0.1)
    assert progress.caps[BallKind.GROUND] == 8.0
    assert progress.level_index == 3                                  # 4.5 m/s에서 4단계. MID가 6.0이 안 돼 5단계는 아니다
    for _ in range(5):
        _feed(progress, BallKind.MID, 2000, 0.9, 0.9, speed=progress.caps[BallKind.MID] - 0.1)
    assert progress.level_index == 4 and progress.caps[BallKind.MID] == 6.0   # 둘 다 6.0 이상이면 5단계
    _feed(progress, BallKind.GROUND, 5000, 0.9, 0.9, speed=7.9); assert progress.level_index == 5   # 5단계 이벤트 5000개
    for _ in range(40):
        _feed(progress, BallKind.MID, 2000, 0.9, 0.9, speed=progress.caps[BallKind.MID] - 0.1)
    assert progress.level_index == 5 and progress.caps[BallKind.MID] == 8.0   # 마지막 단계에 머물고 상한은 8.0에서 멈춘다

def test_all_speeds_near_the_cap_when_the_cap_is_low():
    torch.manual_seed(0); progress = KeeperProgress(KeeperProgressCfg())      # 땅볼 상한 1.5: 상한 - 1.5가 가장 느린 슛(0.5)보다 작다
    speed = progress.sample_speed(torch.full((4000,), int(BallKind.GROUND)))
    assert speed.min() >= 0.5 and speed.max() <= 1.5
    assert (speed == 0.5).float().mean().item() < 0.01 and speed.mean().item() == pytest.approx(1.0, abs=0.05)

def test_sampled_speeds_and_kinds():
    torch.manual_seed(0); progress = KeeperProgress(KeeperProgressCfg()); progress.level_index = 2
    progress.caps[BallKind.GROUND] = 5.0
    speed = progress.sample_speed(torch.full((4000,), int(BallKind.GROUND)))
    assert speed.min() >= 0.5 and speed.max() <= 5.0
    assert (speed >= 3.5).float().mean().item() == pytest.approx(0.6, abs=0.04)
    kind = progress.sample_kind(4000, "cpu")
    assert (kind == BallKind.GROUND).float().mean().item() == pytest.approx(0.7, abs=0.04)
    assert not (kind == BallKind.MID).any()

def test_state_round_trip():                                         # Review Focus 1
    progress = KeeperProgress(KeeperProgressCfg()); progress.level_index = 3
    progress.caps[BallKind.GROUND] = 6.5; progress.caps[BallKind.MID] = 4.0
    other = KeeperProgress(KeeperProgressCfg()); other.load_state_dict(progress.state_dict())
    assert other.level_index == 3 and other.caps == progress.caps
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_levels.py`
Expected: import 오류로 실패.

- [ ] **Step 3: `keeper_levels.py`를 구현한다**

- 단계를 넘기는 판단(DESIGN.md 11.6절): 1 → 2, 2 → 3은 그 단계의 `NEAR`와 `FAR` 이벤트 `window`개, 5 → 6은 종류와 상관없이 `window`개의 성공률로 본다. 3 → 4는 `caps[GROUND] >= to_mid_speed`, 4 → 5는 `caps[GROUND]`와 `caps[MID]`가 모두 `to_mix_speed` 이상일 때이다.
- 속도 상한은 종류마다 따로 센다. 속도가 `[cap - cap_band, cap]`인 슛만 세고, `cap_window`개가 모이면 판단한 뒤 다시 센다. 기준은 단계와 같다(전체 `success_rate`, 좌우 각각 `side_rate`).
- 상한과 단계는 내려가지 않는다. 상한으로 정하는 단계 조건(3 → 4, 4 → 5)은 `record`를 부를 때마다 본다. 상한이 오른 호출에서만 보면, 상한을 직접 넣었거나 이미 8.0인 경우 단계가 멈춘다.
- `sample_speed`: `cap_band_share`의 확률로 `[max(slowest, cap - band), cap]`, 나머지는 `[slowest, max(slowest, cap - band)]`에서 고르게 뽑는다. `cap - band`가 가장 느린 슛보다 작거나 같으면 느린 구간이 없으므로 전부 `[slowest, cap]`에서 고르게 뽑는다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_levels.py`
Expected: 7 passed.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 6: 판정 (`keeper_tracking.py`)

DESIGN.md 5.3절의 "걷어냄", 8.2절의 `ball_saved`, `ball_trap`, `wrong_touch`와 "v3의 킥 점수에서 바꾸는 것" 표.

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/keeper_tracking.py`
- Test: `tests/test_goalkeeper_tracking.py`

**Interfaces:**
- Consumes: v3의 `kick_tracking.py`(복사해서 고친다), `goal_tracking.wrap_to_pi`.
- Produces:

```python
@dataclass
class ClearJudgeCfg:
    window_steps: int = 10            # [B] 닿은 뒤 0.2초
    target_speed: float = 5.0         # [사용자]
    still_speed: float = 0.1
    closing_speed: float = 0.1        # [B]
    wrong_angle: float = math.radians(45)
    wrong_speed: float = 1.0
    success_angle: float = math.radians(45)   # [제안] v3는 15도
    success_speed: float = 2.0        # [v3]
    release_steps: int = 5
    base_height: tuple[float, float] = (0.45, 0.49)   # [B]
    direction_sigma: float = 1.0      # v3 1단계 값
    wrong_way_share: float = 0.1
    speed_sigma: float = 1.0
    slow_ball_speed: float = 0.5      # 이보다 느린 공을 건드리고 못 걷어냈을 때만 wrong이다

@dataclass
class ClearState:
    signal: Tensor; touched: Tensor; closing_speed: Tensor
    ball_velocity: Tensor             # (N, 2) world
    direction: Tensor                 # 걷어낼 방향(world)
    base_height: Tensor

class ClearTracker:                   # v3 KickTracker에서 준비 자세와 발 각도를 뺀 것
    steps, kicked, good, wrong, succeeded: Tensor
    direction_score, speed_score, strong_score, peak_speed, angle_error: Tensor
    def start(self, env_ids: Tensor, ball_speed: Tensor) -> None
    def update(self, state: ClearState, dt: Tensor) -> None

@dataclass
class SaveJudgeCfg:
    watch_steps: int = 10             # 닿은 뒤 0.2초 동안 골대로 가지 않으면 막은 것이다
    trap_speed_in: float = 4.0        # [제안] 이보다 빨리 오던 땅볼만
    trap_speed_out: float = 1.0
    trap_steps: int = 15              # 0.3초
    trap_distance: float = 0.6

@dataclass
class SaveState:
    touched: Tensor                   # 로봇이 공에 닿았는가
    on_target: Tensor                 # 공이 골문으로 가고 있는가
    ball_speed: Tensor                # 수평 속도(m/s)
    ball_b: Tensor                    # (N, 2) 로봇 기준 공 위치
    ground: Tensor                    # 땅볼 슛인가

class SaveTracker:
    saved: Tensor                     # 이번 step에 "막음"으로 판정됨(이벤트마다 한 번)
    trapped: Tensor                   # 이번 step에 "발 앞에 멈춤"으로 판정됨(이벤트마다 한 번)
    touched_ever: Tensor
    def start(self, env_ids: Tensor, incoming_speed: Tensor) -> None
    def update(self, state: SaveState, dt: Tensor) -> None
```

- [ ] **Step 1: 실패하는 테스트를 쓴다**

`../inha_mjlab/tests/test_walk_kick_v3_kick.py`에서 `KickTracker`를 보는 검사들을 `tests/test_goalkeeper_tracking.py`로 옮겨 `ClearTracker`, `ClearState`에 맞게 고친다(준비 자세, 발 각도, `passed`를 보는 검사는 뺀다). 다음을 더한다.

```python
def _clear(tracker, *, speed_before, angle_deg, speed_after, closing=1.0, height=0.52):
    """공에 한 번 닿고 0.2초 동안 공이 angle_deg 방향으로 speed_after로 나가는 상황을 돌린다."""
    one = torch.ones(1); tracker.start(torch.tensor([0]), torch.tensor([speed_before]))
    angle = math.radians(angle_deg)
    velocity = speed_after * torch.tensor([[math.cos(angle), math.sin(angle)]])
    for step in range(10):
        tracker.update(ClearState(signal=one.bool(), touched=torch.tensor([step == 0]), closing_speed=torch.tensor([closing]),
                                  ball_velocity=velocity, direction=torch.zeros(1), base_height=torch.tensor([height])), 0.02 * one)

def test_rough_direction_counts_as_cleared():
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg()); _clear(tracker, speed_before=0.0, angle_deg=40, speed_after=3.0)
    assert tracker.good.all() and tracker.succeeded.all() and not tracker.wrong.any()

def test_no_ready_pose_needed_for_a_moving_ball():
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg()); _clear(tracker, speed_before=3.0, angle_deg=0, speed_after=5.0)
    assert tracker.succeeded.all() and tracker.direction_score.item() > 0.0

def test_wrong_touch_only_for_slow_balls():
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg())
    _clear(tracker, speed_before=0.0, angle_deg=0, speed_after=0.5); assert tracker.wrong.all()      # 멈춘 공을 밀기만 함
    _clear(tracker, speed_before=3.0, angle_deg=120, speed_after=1.5); assert not tracker.wrong.any()  # 오는 공을 막은 것

def test_passive_rebound_is_not_a_clear():
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg()); _clear(tracker, speed_before=3.0, angle_deg=0, speed_after=2.5, closing=0.0)
    assert not tracker.good.any() and not tracker.kicked.any()

def test_crouched_kick_scores_zero():
    tracker = ClearTracker(1, "cpu", ClearJudgeCfg()); _clear(tracker, speed_before=0.0, angle_deg=0, speed_after=4.0, height=0.40)
    assert tracker.direction_score.item() == 0.0

def _save(tracker, *, incoming, speeds, on_target_after, ground=True, ball_x=0.3):
    """오던 공에 닿은 뒤 step마다 speeds의 속도가 되는 상황을 돌린다."""
    tracker.start(torch.tensor([0]), torch.tensor([incoming])); seen = {"saved": False, "trapped": False}
    for step, speed in enumerate(speeds):
        tracker.update(SaveState(touched=torch.tensor([step == 0]), on_target=torch.tensor([step == 0 or on_target_after]),
                                 ball_speed=torch.tensor([speed]), ball_b=torch.tensor([[ball_x, 0.0]]),
                                 ground=torch.tensor([ground])), torch.tensor([0.02]))
        seen["saved"] |= bool(tracker.saved.item()); seen["trapped"] |= bool(tracker.trapped.item())
    return seen

def test_saved_once_when_ball_no_longer_goes_in():
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg())
    assert _save(tracker, incoming=3.0, speeds=[2.0] * 20, on_target_after=False) == {"saved": True, "trapped": False}
    assert _save(tracker, incoming=3.0, speeds=[2.0] * 20, on_target_after=True)["saved"] is False   # 맞고 들어가는 중

def test_trap_only_for_fast_ground_balls_stopped_in_front():
    tracker = SaveTracker(1, "cpu", SaveJudgeCfg()); stopped = [3.0, 2.0, 1.5] + [0.5] * 17
    assert _save(tracker, incoming=5.0, speeds=stopped, on_target_after=False)["trapped"] is True
    assert _save(tracker, incoming=3.0, speeds=stopped, on_target_after=False)["trapped"] is False   # 4 m/s 아래
    assert _save(tracker, incoming=5.0, speeds=[3.0] * 20, on_target_after=False)["trapped"] is False  # 튕겨 나감
    assert _save(tracker, incoming=5.0, speeds=stopped, on_target_after=False, ball_x=0.9)["trapped"] is False
    assert _save(tracker, incoming=5.0, speeds=stopped, on_target_after=False, ground=False)["trapped"] is False
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_tracking.py`
Expected: import 오류로 실패.

- [ ] **Step 3: `keeper_tracking.py`를 구현한다**

- `ClearTracker`는 `mdp/kick_tracking.py`의 `KickTracker`를 복사해 `ready_time`, `foot_score`, `_foot_error`, `passed`와 `KickLevel` 인자를 없앤 것이다. `_score`의 방향 점수는 `upright`만 곱한다. `direction_sigma`, `wrong_way_share`, `speed_sigma`는 cfg에서 읽는다. `wrong`은 `_speed_before < slow_ball_speed`일 때만 True가 된다. `path_to_ball`과 `ApproachCfg`도 이 파일로 옮긴다(`goal_progress`가 쓴다).
- `SaveTracker`: 첫 접촉에서 지켜보기 시작한다. `watch_steps` 뒤에 `on_target`이 아니면 `saved`를 한 step 동안 True로 한다. `incoming_speed > trap_speed_in`이고 `ground`인 이벤트에서, 접촉 뒤 `trap_steps` 안에 `ball_speed < trap_speed_out`이고 공이 로봇 앞(`ball_b`의 x > 0)에서 `trap_distance` 안이면 `trapped`를 한 step 동안 True로 한다. 둘 다 이벤트마다 한 번만 낸다. `dt == 0`인 환경은 바꾸지 않는다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_tracking.py`
Expected: 모두 PASS.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 7: 이벤트 뽑기와 신호 (`keeper_sampling.py`, `keeper_signal.py`)

DESIGN.md 5.2절, 5.3절, 7.2절, 7.3절, 11.3절, 11.6절의 성공 정의.

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/keeper_sampling.py`, `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/keeper_signal.py`
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/keeper_ball.py` (3D 공. Task 9에서 `ball.py`로 옮긴다)
- Test: `tests/test_goalkeeper_keeper_signal.py`, `tests/test_goalkeeper_keeper_ball.py`

**Interfaces:**
- Consumes: Task 3의 `BallSight`, `BallSightCfg`. Task 4의 `GoalMouth`, `Crossing`, `ShotCfg`, `predict_crossing`, `time_to_goal_line`, `on_target`, `crossed_goal`, `sample_shots`. Task 5의 `BallKind`, `KeeperProgress`, `KeeperProgressCfg`. Task 6의 `ClearTracker`, `SaveTracker`와 설정들.
- Produces:

```python
# keeper_ball.py   v3 ball.py의 BallMotionCfg, Ball을 복사해 3D로 고친 것. v3의 ball.py는 환경이 아직 쓰므로 건드리지 않는다
class Ball:
    position: Tensor      # (N, 3) world. z 포함으로 바뀐다
    velocity: Tensor      # (N, 3) world
    def place(self, env_ids, position: Tensor, velocity: Tensor) -> None   # (n, 3)씩. 구르는 공은 회전도 맞춘다
    def roll(self, dt: Tensor) -> None     # 공이 바닥에 닿아 있을 때만(중심 높이 < 반지름 + 0.02) 속도를 줄인다
    # refresh, current_position, park는 v3와 같다

# keeper_sampling.py
@dataclass
class KeeperSamplingCfg:
    time_limit_s: float = 8.0                       # [v3]
    signal_off_s: tuple[float, float] = (0.0, 0.3)  # [v3]
    cancel_share: float = 0.1                       # [v3]
    cancel_time_s: tuple[float, float] = (0.2, 4.0)
    cancel_stop_share: float = 0.5
    goal_behind: tuple[float, float] = (0.25, 0.45) # [v3]
    goal_side: float = 0.05
    clear_spread: float = math.radians(60)          # [제안]
    t_on_s: tuple[float, float] = (1.0, 2.0)        # [제안]
    late_share: float = 0.1
    late_t_on_s: tuple[float, float] = (0.4, 1.0)
    near_radius: float = 1.5                        # 홈에서 이 안의 공은 신호를 켠다
    near_speed: float = 0.5
    far_distance: tuple[float, float] = (2.0, 3.0)
    far_speed: tuple[float, float] = (0.5, 1.5)
    idle_off_s: tuple[float, float] = (2.0, 4.0)
    wide_margin: float = 0.3
    home_distance: tuple[float, float] = (0.3, 1.0)
    home_radius: float = 0.6
    home_heading: float = 0.3
    goal_yaw_spread: float = 0.35                   # [제안] 시작할 때 골대 바깥 방향과 로봇 방향의 차이(약 20도)
    goal_sizes: tuple[tuple[float, float], ...] = ((2.4, 1.6), (3.0, 2.0))
    large_goal_share: float = 0.3
    anywhere_share: float = 0.1                     # 5단계부터
    bounce_share: float = 0.15                      # 5단계부터. 중간 슛 가운데 한 번 튀는 슛의 비율
    bounce_distance: tuple[float, float] = (0.5, 2.0)   # 튀는 곳: 로봇 앞 이 거리
    patch_half_size: float = 10.0                   # [v3] 공이 지형 칸 중심에서 이보다 멀어지면 이벤트를 끝낸다
    walking_share: float = 0.2                      # 5단계부터
    passing_share: float = 0.1                      # 5단계부터, 이벤트 사이
    second_shot_s: tuple[float, float] = (1.0, 3.0)
    min_ball_gap: float = 0.3                       # 공을 로봇 중심에서 이보다 가깝게 놓지 않는다
    shot: ShotCfg = field(default_factory=ShotCfg)

class SampledEvents(NamedTuple):
    kind: Tensor; ball_position: Tensor; ball_velocity: Tensor   # (N,), (N, 3), (N, 3) world
    direction: Tensor; goal_offset: Tensor                        # 걷어낼 방향(world), 공 뒤 목표의 [뒤, 옆]
    t_on: Tensor; cancel_after_s: Tensor                          # 취소하지 않으면 inf
    side: Tensor; speed: Tensor                                   # 좌우(+1/-1), 도착 속도

def sample_goal_mouth(pose: Tensor, cfg: KeeperSamplingCfg) -> tuple[GoalMouth, Tensor]   # 골문과 홈 (N, 2)
def sample_events(pose: Tensor, home: Tensor, goal: GoalMouth, progress: KeeperProgress,
                  radius: Tensor, cfg: KeeperSamplingCfg) -> SampledEvents
def sample_home_goals(pose: Tensor, home: Tensor, goal: GoalMouth, cfg: KeeperSamplingCfg) -> Tensor   # world [x, y, theta]

# keeper_signal.py
@dataclass
class KeeperCfg:
    ball: BallMotionCfg; sight: BallSightCfg; sampling: KeeperSamplingCfg
    clear: ClearJudgeCfg; save: SaveJudgeCfg; progress: KeeperProgressCfg; approach: ApproachCfg
    contact_sensor: str = "ball_robot"; height_sensor: str = "height_scanner"

def should_turn_on(time_to_goal: Tensor, on_target: Tensor, from_home: Tensor, t_on: Tensor, near_radius: float) -> Tensor
def no_threat(from_home: Tensor, toward_goal_speed: Tensor, near_radius: float) -> Tensor

class KeeperSignal:
    ball: Ball; sight: BallSight; clear: ClearTracker; save: SaveTracker; progress: KeeperProgress
    goal: GoalMouth; home: Tensor
    kind: Tensor                 # (N,) BallKind. 이벤트가 없으면 NONE
    pending: Tensor              # 공은 놓였고 신호는 아직 0
    active: Tensor               # 신호 1
    direction: Tensor            # 걷어낼 방향(world)
    crossing: Crossing           # 이번 step의 예측 통과점
    ball_b: Tensor               # (N, 3) 로봇 기준 진짜 공
    conceded: Tensor             # 이번 step에 실점
    wrong_touch: Tensor          # property: 이번 step에 벌점을 줄 잘못 건드림(아래 약속 참고)
    cancelled: Tensor; ball_left: Tensor
    waiting: Tensor              # property: active & ~clear.kicked
    ball_near: Tensor            # property: 공이 로봇에서 1.5 m 안
    following_through: Tensor    # property: active & ((clear.steps > 0) | clear.kicked). 이벤트가 진행 중이면 v3의 식과 같다
    def reset(self, env_ids: Tensor) -> None                  # episode reset용: stop + 멈춘 공 지켜보기 끝냄 + 공 치움
    def place_goal(self, env_ids: Tensor, pose: Tensor) -> None
    def start(self, env_ids: Tensor, events: SampledEvents, pose: Tensor) -> None
    def stop(self, env_ids: Tensor) -> None
    def give_up(self, env_ids: Tensor) -> None
    def update(self, pose: Tensor, dt: Tensor) -> Tensor      # 이번에 이벤트가 끝난 로봇
    def ball_input(self) -> Tensor                            # (N, 46). 신호가 0이면 모두 0
    def true_goal(self) -> Tensor; def observed_goal(self, pose: Tensor, observed: Tensor) -> Tensor   # v3와 같다
    def approach_speed(self, robot_xy: Tensor) -> Tensor      # ball_near일 때만. v3와 같다
    def far_ball_approach(self, robot_velocity_xy: Tensor) -> Tensor   # 먼 공 쪽으로 다가가는 속도(m/s, 0 이상)에 1.5~2 m 경사를 곱한 값
```

- [ ] **Step 1: 실패하는 테스트를 쓴다**

`tests/test_goalkeeper_signal.py`의 가짜 환경 `_World`를 `tests/test_goalkeeper_keeper_signal.py`로 복사한다. 공의 위치와 속도를 3D로 쓰도록 `move_ball(x, y, z, vx, vy, vz)`를 두고, `KeeperSignal`을 직접 만드는 `_signal(world, sight=None, **sampling_changes)`를 둔다. `sight`를 주지 않으면 잡음이 없다: `BallSightCfg(scale_range=(0, 0), delay_s=(0, 0), period_s=(0.02, 0.02), period_jitter_s=0, miss_share=0, gap_share=0, lost_share=0, freeze_share=0, outlier_share=0)`. `_LOST`는 여기에 `lost_share=1`만 바꾼 것이다. 골문은 `center = (-0.5, 0)`, `outward_yaw = 0`으로 직접 넣는다.

```python
def test_rule_functions():
    on = should_turn_on(torch.tensor([1.2, 1.2, 3.0, 9.0]), torch.tensor([True, False, True, False]),
                        torch.tensor([4.0, 4.0, 4.0, 1.0]), torch.full((4,), 1.5), 1.5)
    assert on.tolist() == [True, False, False, True]      # 곧 닿는 슛, 빗나가는 공, 아직 먼 슛, 홈 근처의 공
    assert no_threat(torch.tensor([2.5, 2.5, 1.0]), torch.tensor([-1.0, 1.0, -1.0]), 1.5).tolist() == [True, False, False]

def test_shot_turns_signal_on_late_and_inputs_show_earlier_history():
    world = _World(); signal = _signal(world)
    signal.start(torch.tensor([0]), _events(kind=BallKind.GROUND, position=(6.0, 0.0, 0.1), velocity=(-3.0, 0.0, 0.0), t_on=1.5), world.pose())
    world.run(signal, seconds=0.3)
    assert signal.pending.all() and not signal.active.any() and torch.all(signal.ball_input() == 0)
    world.run(signal, until=lambda: signal.active.any(), limit_s=3.0)
    assert time_to_goal_line(signal.ball.position, signal.ball.velocity, signal.goal).item() == pytest.approx(1.5, abs=0.05)
    frames = signal.ball_input()[:, :30].view(10, 3)
    speed_now = torch.linalg.vector_norm(signal.ball.velocity[0, :2]).item()            # 구르는 저항으로 3.0보다 느리다
    assert (frames[0, 0] - frames[-1, 0]).item() == pytest.approx(speed_now * 0.18, abs=0.04)   # 켜지기 전 0.18초의 움직임이 보인다

def test_near_ball_turns_on_at_once_and_goal_is_behind_ball():
    world = _World(); signal = _signal(world)
    signal.start(torch.tensor([0]), _events(kind=BallKind.NEAR, position=(0.8, 0.2, 0.1), direction=0.0, goal_offset=(0.35, 0.0)), world.pose())
    world.run(signal, seconds=0.04)
    assert signal.active.all()
    assert torch.allclose(signal.true_goal(), torch.tensor([[0.45, 0.2, 0.0]]), atol=1e-3)

def test_signal_off_cases():                                        # Review Focus 3
    for name, sight, setup in (("conceded", None, dict(position=(0.5, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0))),
                               ("wide", None, dict(position=(3.0, 0.0, 0.1), velocity=(-3.0, 2.5, 0.0))),
                               ("lost", _LOST, dict(position=(4.0, 0.0, 0.1), velocity=(-2.0, 0.0, 0.0))),
                               ("cancel", None, dict(position=(4.0, 0.0, 0.1), velocity=(-2.0, 0.0, 0.0), cancel_after_s=0.3))):
        world = _World(); signal = _signal(world, sight=sight); signal.progress.level_index = 4   # 5단계: 잃음을 뽑는다
        signal.start(torch.tensor([0]), _events(kind=BallKind.GROUND, t_on=2.0, **setup), world.pose())
        ended = world.run(signal, until=lambda: world.last_ended.any(), limit_s=4.0)
        assert ended, name
        assert not signal.active.any() and torch.all(signal.ball_input() == 0), name
    # 실점은 conceded로 한 번 표시된다
    world = _World(); signal = _signal(world)
    signal.start(torch.tensor([0]), _events(kind=BallKind.GROUND, position=(0.5, 0.9, 0.1), velocity=(-4.0, 0.0, 0.0), t_on=2.0), world.pose())
    assert world.count(signal, lambda: signal.conceded, seconds=1.0) == 1

def test_far_still_ball_turns_off_after_idle_time_and_counts_success_if_robot_stayed():
    world = _World(); signal = _signal(world, idle_off_s=(2.0, 2.0)); signal.progress.level_index = 1
    signal.start(torch.tensor([0]), _events(kind=BallKind.FAR, position=(2.5, 0.0, 0.1)), world.pose())
    world.run(signal, until=lambda: world.last_ended.any(), limit_s=3.0)
    assert world.elapsed == pytest.approx(2.0, abs=0.05) and world.recorded == [(BallKind.FAR, True)]

def test_partial_reset_keeps_other_envs():                          # Review Focus 2
    world = _World(count=2); signal = _signal(world)
    signal.start(torch.arange(2), _events(count=2, kind=BallKind.NEAR, position=(0.8, 0.0, 0.1)), world.pose())
    world.run(signal, seconds=0.1); before = signal.ball_input()[1].clone()
    signal.stop(torch.tensor([0])); signal.update(world.pose(), torch.tensor([0.0, 0.0]))
    assert torch.equal(signal.ball_input()[1], before) and signal.active.tolist() == [False, True]

def test_sampled_events_respect_level_and_keep_distance():
    torch.manual_seed(0); n = 3000; pose = torch.zeros(n, 3); cfg = KeeperSamplingCfg()
    goal, home = sample_goal_mouth(pose, cfg); progress = KeeperProgress(KeeperProgressCfg())
    events = sample_events(pose, home, goal, progress, torch.full((n,), 0.103), cfg)
    assert (events.kind == BallKind.NEAR).all()                      # 1단계
    distance = torch.linalg.vector_norm(events.ball_position[:, :2], dim=-1)
    assert distance.min() >= 0.4 - 1e-4 and distance.max() <= 0.8 + 1e-4
    assert (goal.width == 3.0).float().mean().item() == pytest.approx(0.3, abs=0.04)
    progress.level_index = 4
    events = sample_events(pose, home, goal, progress, torch.full((n,), 0.103), cfg)
    assert torch.linalg.vector_norm(events.ball_position[:, :2], dim=-1).min() >= cfg.min_ball_gap
    shots = (events.kind == BallKind.GROUND) | (events.kind == BallKind.MID)
    reachable = shots & ~_anywhere(events, goal, cfg)                # 10%는 골문 안 아무 곳이다
    assert on_target(events.ball_position[shots], events.ball_velocity[shots], GoalMouth(*(v[shots] for v in goal))).all()
    assert reachable.float().sum() / shots.float().sum() == pytest.approx(0.9, abs=0.04)
```

`_events(...)`는 `SampledEvents`를 기본값으로 채워 만드는 테스트 도우미이다(`t_on = 1.5`, `cancel_after_s = inf`, `direction = 0`, `goal_offset = (0.35, 0)`, `side = 1`, `speed = 속도의 크기`). `_anywhere(events, goal, cfg)`는 슛의 예측 통과점이 `reach`를 넘는지를 돌려준다. `_World.run`은 로봇을 세워 둔 채 공을 등속(땅볼은 구르는 저항 포함)으로 옮기며 `signal.update`를 부르고, 끝난 이벤트와 `progress.record`에 들어간 `(종류, 성공)`을 `last_ended`, `recorded`에 모은다.

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_keeper_signal.py`
Expected: import 오류로 실패.

- [ ] **Step 3: 3D 공(`keeper_ball.py`)과 두 파일을 구현한다**

- `Ball`: `position`, `velocity`를 `(N, 3)`으로 한다. `place`의 회전 속도는 공이 바닥에 있을 때만(z가 놓는 높이 이하) 구르는 방향에 맞춘다. `roll`은 공 중심이 `반지름 + 0.02 m`보다 낮을 때만 줄인다(DESIGN.md 7.1절). v3의 `ball.py`는 고치지 않는다(Task 9에서 지운다).
- `sample_goal_mouth`: 골대 바깥 방향 = 로봇 yaw + `±goal_yaw_spread`, 홈 = 로봇 위치, 골라인 중앙 = 홈에서 바깥 반대쪽으로 `home_distance`, 크기는 `large_goal_share`로 고른다.
- `sample_events`: 종류는 `progress.sample_kind`. `NEAR`는 로봇에서 `level.near_distance`, 정면 `±level.near_bearing`, 절반은 `near_speed` 아래로 구른다. `FAR`는 홈에서 골대 바깥 방향 `±35도`로 `far_distance`, 절반은 멈춰 있고 절반은 `far_speed`로 골대 쪽으로 구른다. 슛은 `progress.sample_speed`와 `sample_shots`. 걷어낼 방향은 골대 바깥 방향 `±clear_spread`. `level.real_match`일 때만 `anywhere_share`, `bounce_share`를 뽑는다. 한 번 튀는 슛은 통과 높이를 정하지 않고 로봇 앞 0.5~2 m의 바닥을 겨눈 뜬 공이다. 모든 공은 로봇 중심에서 `min_ball_gap` 이상 떨어뜨린다.
- `KeeperSignal.start`는 `sight.start(env_ids, ball_b, real_match=level.real_match)`를 부른다.
- `ball_b`의 z는 로봇 발밑 땅(`height_sensor`)에서 공 중심까지의 높이이다.
- `KeeperSignal.update`의 순서: (1) 공을 읽고 굴린다. (2) `ball_b`, `crossing`, 골라인까지의 시간, `on_target`을 계산한다. (3) `sight.update`(대기 중과 신호 1인 로봇 모두). (4) `clear.update`, `save.update`. (5) 켜기: `pending & should_turn_on(...)`. 켜는 순간 이벤트의 시간 제한(8초)을 시작한다. (6) 끄기: 걷어냄(`clear.good` 뒤 `signal_off_s`), 위협 없음(`no_threat`가 이어짐. 공에 닿은 적이 있으면 `signal_off_s`, 없으면 `idle_off_s`), 실점(`crossed_goal`), 빗나감(`on_target`이 `wide_margin`을 넣어도 False이고 공이 골대 쪽으로 가는 중), 잃음(`sight.lost`), 취소. 아직 신호가 켜지지 않은 이벤트도 실점, 빗나감, 지형 칸 밖이면 끝낸다(신호는 켜지지 않는다). (7) 끝난 이벤트의 성공을 `progress.record`에 넣는다(DESIGN.md 11.6절의 표. 취소, 잃음, 지형 칸 밖은 세지 않는다).
- `ball_input()`은 `torch.cat((sight.frames(), sight.old(), sight.age[:, None]), -1) * active[:, None]`이다.
- 앞 task들과의 약속(검토에서 정해진 것):
  - "골대로 가는 공"은 `goal_bound = shots.on_target(...) & isfinite(shots.time_to_goal_line(...))`이다. 켜는 규칙과 `SaveState.on_target`에 쓴다. 이벤트에서 실점한 뒤에는 `SaveState.on_target`을 True로 유지한다(`goal_bound | 이 이벤트에서 실점함`). 그렇지 않으면 맞고 들어간 공이 0.2초 뒤 "막음"이 된다. 빗나감 규칙은 길만 본다(`on_target(..., margin=wide_margin)`).
  - `shots.py`의 z는 바닥에서의 높이이다. 로봇 발밑 땅 높이를 빼서 넘기고, 공을 놓을 때 다시 더한다.
  - `SaveTracker.start`의 `incoming_speed`는 출발 속도가 아니라 도착 속도(`events.speed`)이다. `SaveState.ball_b`는 `(N, 2)`이다.
  - `progress.record`에는 `kind`를 long, `success`를 bool, `side`를 +1/-1, `speed`를 뽑은 도착 속도로 넘긴다.
  - `sight.lost`와 `sight.age`는 이벤트가 진행 중인 로봇에서만 읽는다. reset만 하고 `start`하지 않은 로봇에는 `sight.update(live=True)`를 부르지 않는다.
  - 좌표가 멈춘 이벤트(20%)는 닿고 0.5초 뒤 `sight.lost`로 끝난다. 걷어냄 판정(0.2초)이 먼저 끝나므로 걷어낸 것은 그대로 세고, 잃음으로 끝난 이벤트는 성공률에 넣지 않는다.
  - 골문을 벗어난 슛(후보가 모두 실패한 드문 경우)은 빗나감으로 끝나고 성공률에 넣지 않는다.
  - 공의 구르는 저항은 `shots.ROLLING_DECELERATION` 하나를 쓴다(`BallMotionCfg.rolling_deceleration`의 기본값으로).
  - `wrong_touch`는 `clear.wrong`이되, 오던 공에 처음 닿은 뒤 `save.cfg.trap_steps`(0.3초) 안에 시작된 지켜보기에서 나온 것은 뺀다. 막은 공이 발에 닿아 멈춰 있는 것은 잘못 건드린 것이 아니다.
- 공이 약하게 걷어내져 홈 `near_radius` 안에 멈추면 새 `NEAR` 이벤트로 다시 켠다(공은 옮기지 않는다).
- 구현 중에 정해진 것(controller 판단):
  - `NEAR` 공은 로봇 기준으로 뽑되 **홈에서 `near_radius` 안**이어야 한다(후보 16개 가운데 첫 성공, 모두 실패하면 홈 쪽으로 당겨 넣는다). 홈에서 1.5 m 밖의 공은 "위협 없음"으로 꺼지기 때문이다. 이벤트는 로봇이 홈 근처에 있을 때 시작한다(Task 9가 보장).
  - 공 중심이 골라인 뒤로 넘어갔는데 실점이 아니면(골문 밖으로 나감) 빗나감과 똑같이 끝낸다(DESIGN.md 5.3절 꺼짐 2).
  - 신호가 켜지지 않은 채 `time_limit_s`가 지난 이벤트는 세지 않고 끝낸다.
  - 3D `Ball.place`는 받은 위치에 그대로 놓는다(v3처럼 요철 때문에 들어 올리지 않는다). 키퍼 이벤트는 평지에서만 한다. 땅 높이는 `KeeperSignal`이 더한다.
  - 늦게 켜지는 신호와 한 번 튀는 슛은 `level.real_match`에서만 뽑는다. 1단계의 가까운 공은 모두 멈춰 있다(DESIGN.md 11.4절).
  - 빗나감 규칙은 공이 홈에서 `near_radius` 밖에 있을 때만 본다. 빗나감과 위협 없음은 걷어냄 판정(0.2초)이 끝난 뒤에 적용한다.
  - 성공률: 로봇이 닿은 뒤 빗나간 슛은 성공, 닿지 않고 빗나간 슛은 세지 않는다. 높은 슛은 시간 제한까지 실점이 없으면 성공이다. 신호가 켜지기 전에 실점한 슛은 실패이다.
  - 판정은 이벤트가 진행 중인 로봇에만 내린다(끝난 이벤트의 tracker는 멈춘다). 치워진 공(`Ball.parked`)의 이벤트는 세지 않고 끝낸다.
  - 막음 판정(0.2초)이 진행 중이면 빗나감, 위협 없음, 걷어냄으로 끝내는 것을 판정이 날 때까지 미룬다(`SaveTracker.watching`). 실점, 놓침, 취소, 시간 제한, 공이 칸을 나감은 바로 끝낸다.
  - `following_through`는 `active & ((clear.steps > 0) | clear.kicked)`이다(이벤트가 진행 중이면 v3의 식과 같다. 끝난 이벤트의 tracker는 멈춰서 `clear.steps`가 남으므로 `active`를 곱한다). 오는 공을 막은 것만으로는 켜지지 않는다(막은 뒤 정렬하고 걷어내는 동안 기울기 벌점이 두 배가 되지 않게).
  - `NEAR` 공은 골라인 앞에만 놓는다(공 중심이 골라인에서 반지름 이상 앞). 후보 조건에 더하고, 모두 실패해 홈 쪽으로 당길 때도 지킨다.
  - 다시 켜짐(`rearmed`)은 멈춘 공이 홈에서 `near_radius` 안이고 골라인 앞(공 중심이 골라인에서 반지름 이상 앞)일 때만이다. 골라인 뒤에 멈춘 공은 죽은 공이다(가까운 공을 놓는 규칙과 같다).
  - `KeeperSignal.reset(env_ids)`: episode reset에서 부른다. `stop`에 더해 멈춘 공 지켜보기(`_resting`)를 끝내고 공을 치운다(`ball.park`). 지난 episode의 공이 신호를 다시 켜지 못한다.
  - 성공 집계는 `mdp/keeper_success.py`(`judge_ending`)에 둔다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_keeper_signal.py tests/test_goalkeeper_keeper_ball.py tests/test_goalkeeper_ball.py`
Expected: 실패 0. `test_goalkeeper_keeper_ball.py`에는 v3의 `Ball` 검사를 3D로 옮긴 것과 "떠 있는 공은 속도가 줄지 않는다" 검사를 둔다. v3의 `test_goalkeeper_ball.py`는 고치지 않아도 그대로 통과한다.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 8: 보상 함수

DESIGN.md 8.2절, 8.3절, 9.2절. 함수만 만들고 테스트한다. 설정에 연결하는 것은 Task 9이다.

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/rewards_keeper.py`
- Modify: `mdp/rewards_feet.py`, `mdp/rewards_goal.py`, `mdp/rewards_body.py`
- Test: `tests/test_goalkeeper_keeper_rewards.py`

**Interfaces:**
- Consumes: `env.command_manager.get_term(command_name).keeper`(Task 7의 `KeeperSignal`), `.arrived`, `.robot_pose()`.
- Produces:

```python
# rewards_keeper.py   모두 (env, command_name, ...) -> Tensor (N,)
def goal_conceded(env, command_name)        # 실점한 step에 1 / step_dt
def ball_saved(env, command_name)           # save.saved인 step에 1 / step_dt
def ball_trap(env, command_name)            # save.trapped인 step에 1 / step_dt
def intercept_cover(env, command_name, asset_cfg, sigma: float = 0.2, arm_share: float = 0.5)
def ball_direction(env, command_name); def ball_speed(env, command_name); def ball_strong(env, command_name)
def clear_time(env, command_name)           # keeper.waiting & keeper.ball_near
def far_ball_approach(env, command_name)    # keeper.far_ball_approach(로봇 수평 속도)
def wrong_touch(env, command_name)          # keeper.wrong_touch인 step에 1 / step_dt
class JumpLandingPenalty:                   # __call__(env, asset_cfg, sensor_name="feet_ground", threshold=1.0, limit=2.0)
    ...                                     # 착지한 step에 (하강 속도 - limit)의 양수 부분 / step_dt
BLOCKERS: dict[str, tuple[str, ...]]        # "low", "mid", "arm", "head" → body 이름
def keeper_share(env, command_name, share: float) -> Tensor   # 신호 1이면 share, 아니면 1
def upper_ball_coming(env, command_name) -> Tensor            # 중간이나 높은 공이 오는 중
def high_ball_soon(env, command_name, within_s: float = 1.0) -> Tensor
def blocking_moment(env, command_name, within_s: float = 0.6) -> Tensor   # 8.2절 feet_swing 조건

# rewards_feet.py
def feet_height(env, command_name, asset_cfg, swing_period=0.2, min_height=0.03, max_height=0.07, sensitivity=0.0005)
# rewards_goal.py
class StandingYawHold:                      # __call__(env, command_name) -> (도착한 뒤 돌아간 각도 rad)^2, 서 있지 않으면 0
```

`BLOCKERS = {"low": ("left_foot_link", "right_foot_link", "Left_Shank", "Right_Shank"), "mid": ("Trunk", "Left_Hip_Yaw", "Right_Hip_Yaw"), "arm": ("Left_Arm_3", "Right_Arm_3", "left_hand_link", "right_hand_link"), "head": ("Head_2",)}`. 몸통은 `Trunk` 원점에서 위로 0.1 m(충돌 박스의 중심)를 쓴다. 나머지는 body 원점이다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

`tests/test_goalkeeper_rewards.py`의 가짜 환경 만들기(`SimpleNamespace`로 `command_manager`, `scene`, `step_dt`를 흉내 냄)를 본떠 `_env(keeper=..., bodies=..., arrived=...)`를 만든다.

```python
def test_one_shot_rewards_are_worth_their_weight():
    env = _env(conceded=[True, False], saved=[False, True], trapped=[False, True], wrong=[True, False])
    assert (goal_conceded(env, "motion") * env.step_dt).tolist() == [1.0, 0.0]
    assert (ball_saved(env, "motion") * env.step_dt).tolist() == [0.0, 1.0]
    assert (ball_trap(env, "motion") * env.step_dt).tolist() == [0.0, 1.0]
    assert (wrong_touch(env, "motion") * env.step_dt).tolist() == [1.0, 0.0]

def test_cover_uses_only_allowed_body_parts():
    # 통과점 P가 높이 0.1(땅볼): 발이 P에 있으면 1, 손만 P에 있으면 0
    assert intercept_cover(_cover_env(height=0.1, at="left_foot_link"), "motion", _robot()).item() == pytest.approx(1.0)
    assert intercept_cover(_cover_env(height=0.1, at="left_hand_link"), "motion", _robot()).item() < 0.05
    # 높이 0.6(중간): 몸통이면 1, 손이면 0.5
    assert intercept_cover(_cover_env(height=0.6, at="Trunk"), "motion", _robot()).item() == pytest.approx(1.0)
    assert intercept_cover(_cover_env(height=0.6, at="left_hand_link"), "motion", _robot()).item() == pytest.approx(0.5)
    # 높이 1.0(높은 공): 머리와 손 모두 1
    assert intercept_cover(_cover_env(height=1.0, at="Head_2"), "motion", _robot()).item() == pytest.approx(1.0)
    assert intercept_cover(_cover_env(height=1.0, at="left_hand_link"), "motion", _robot()).item() == pytest.approx(1.0)
    # 0.2 m 떨어지면 exp(-1), 통과점이 없으면 0
    assert intercept_cover(_cover_env(height=0.6, at="Trunk", offset=0.2), "motion", _robot()).item() == pytest.approx(math.exp(-1), rel=1e-3)
    assert intercept_cover(_cover_env(height=0.6, at="Trunk", valid=False), "motion", _robot()).item() == 0.0

def test_far_ball_penalty_only_when_moving_toward_a_far_ball():
    # 공이 로봇 +x 쪽 2.5 m. 공 쪽으로 1 m/s → 1, 옆으로 → 0, 골대 쪽으로 → 0. 공이 1.2 m면 0, 1.75 m면 0.5
    for ball_x, velocity, expected in ((2.5, (1.0, 0.0), 1.0), (2.5, (0.0, 1.0), 0.0), (2.5, (-1.0, 0.0), 0.0),
                                       (1.2, (1.0, 0.0), 0.0), (1.75, (1.0, 0.0), 0.5)):
        signal = _real_signal(ball=(ball_x, 0.0, 0.1))
        assert signal.far_ball_approach(torch.tensor([velocity])).item() == pytest.approx(expected, abs=1e-3)

def test_clear_time_only_when_ball_is_near():
    assert clear_time(_env(waiting=[True, True, False], ball_near=[True, False, True]), "motion").tolist() == [1.0, 0.0, 0.0]

def test_feet_height_is_two_sided_and_one_sided_under_signal():
    # 들 차례인 발의 높이 0.05 → 0, 0.01 → 벌점, 0.10 → 벌점. 신호 1이면 0.10은 벌점 없음
    assert feet_height(_feet_env(lift=0.05), "motion", _feet()).item() == pytest.approx(0.0, abs=1e-6)
    assert feet_height(_feet_env(lift=0.01), "motion", _feet()).item() > 0.5
    assert feet_height(_feet_env(lift=0.10), "motion", _feet()).item() > 0.5
    assert feet_height(_feet_env(lift=0.10, signal=True), "motion", _feet()).item() == pytest.approx(0.0, abs=1e-6)

def test_standing_yaw_hold_measures_drift_since_arrival():
    env = _yaw_env(); hold = StandingYawHold(None, env)
    env.arrive(yaw=0.3); assert hold(env, "motion").item() == 0.0
    env.turn(to=0.4); assert hold(env, "motion").item() == pytest.approx(0.01)
    env.leave(); assert hold(env, "motion").item() == 0.0
    env.arrive(yaw=1.0); assert hold(env, "motion").item() == 0.0      # 새로 도착하면 기준을 다시 잡는다

def test_jump_landing_only_above_2_m_s():
    assert _landing(speed=1.8).item() == 0.0
    assert (_landing(speed=2.6) * 0.02).item() == pytest.approx(0.6, abs=0.05)
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_keeper_rewards.py`
Expected: import 오류로 실패.

- [ ] **Step 3: 구현한다**

- `intercept_cover`: `keeper.crossing`의 높이로 구분한다(0.3 m 아래 → `low`, 0.9 m 아래 → `mid`와 `arm`, 그 위 → `head`와 `arm`). 구분에 맞는 부위마다 `exp(-(거리 / sigma)^2)`를 구해 가장 큰 값을 쓴다. 중간 구분에서 `arm`의 값에만 `arm_share`를 곱한다. `crossing.valid`가 아니거나 신호가 0이면 0이다.
- 한 번만 주는 보상은 v3의 `rewards_kick.wrong_touch`처럼 `env.step_dt`로 나눈다.
- `ball_direction`, `ball_speed`, `ball_strong`은 `keeper.clear`의 점수를 그대로 돌려준다.
- `feet_height`는 `[min_height, max_height]`를 벗어난 양에 v3와 같은 `1 - exp(-x^2 / sensitivity)`를 쓴다. 신호 1에서는 아래쪽만 본다(v2의 규칙).
- `StandingYawHold`: `arrived`가 False에서 True로 바뀐 step의 yaw를 기억한다. `reset(env_ids)`에서 지운다.
- `JumpLandingPenalty`: `LandingSpeedPenalty`와 같은 방법으로 착지를 찾는다(`state.FeetLanding`). 속도는 부드럽게 기억한 값이 아니라 **닿기 직전 step의 하강 속도 그대로**를 쓰고, `limit`을 넘은 만큼을 착지한 발마다 준다. 부드럽게 기억한 값은 자유 낙하에서 약 0.5 m/s 늦게 따라와 2.6 m/s 착지부터 벌점이 시작됐다(DESIGN.md 8.2절은 2.0 m/s).
- `blocking_moment`의 "로봇 1 m 안에서 1 m/s 넘게"는 수평 거리와 수평 속도이다(`ball_near`와 같다).
- 발 접촉과 착지 찾기는 `mdp/state.py`의 `feet_contact_mask`, `FeetLanding`에 두고 `LandingSpeedPenalty`와 `JumpLandingPenalty`가 함께 쓴다(`rewards_keeper`가 `rewards_feet`를 import하면 Task 9에서 순환 import가 된다).
- 공 높이 구분(0.3, 0.9 m)은 `ShotCfg.mid_height`, `ShotCfg.high_height` 한 곳에서 읽는다.
- `undesired_contacts`는 여기서 건드리지 않는다. 신호 조건을 없애는 것은 Task 9에서 한다.
- 한 번만 주는 보상(`goal_conceded`, `ball_saved`, `ball_trap`, `wrong_touch`)과 `ball_direction`, `ball_speed`, `ball_strong`은 `keeper.active`로 가리지 않는다. 빠르게 튕겨 낸 공은 막음 판정이 이벤트가 끝나는 step에 나오고, 그때 신호는 이미 0이다(Task 7의 약속).
- 환경은 Task 9까지 v3 명령(`.kick`)을 쓴다. 이 task에서 고치는 기존 함수가 신호를 읽어야 하면 지금처럼 `.kick`을 읽는다(Task 9가 한꺼번에 `.keeper`로 바꾼다). 새 `rewards_keeper.py`만 `.keeper`를 읽는다. 기존 전체 테스트가 계속 통과해야 한다.
- `rewards_body.py`는 이 task에서 바꿀 것이 없으면 그대로 둔다. 신호 1에서 몸 보상이 바뀌는 연결은 Task 9이다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_keeper_rewards.py`
Expected: 7 passed. (`tests/test_goalkeeper_rewards.py`는 `feet_height`가 바뀐 검사만 고친다.)

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 9: 명령에 연결하고 입력을 542개로 바꾼다

가장 큰 task이다. 끝나면 환경이 골키퍼 환경이 되고 v3의 킥 파일은 사라진다. DESIGN.md 4장, 5장, 8.2절, 8.3절, 11.2절, 11.3절, 14.1절.

**Files:**
- Modify: `mdp/goal_command.py`, `mdp/curriculum.py`, `mdp/goal_sampling.py`, `mdp/observations.py`, `mdp/rewards_goal.py`, `mdp/rewards_body.py`, `mdp/rewards_feet.py`, `mdp/events_reset.py`, `mdp/events_robot.py`, `mdp/__init__.py`, `config/k1/policy_contract.py`, `config/k1/observation_cfgs.py`, `config/k1/reward_cfgs.py`, `config/k1/env_cfgs.py`, `config/k1/event_cfgs.py`, `config/k1/start_policy.py`, `config/k1/runner.py`, `evaluate.py`(이름만 맞춤)
- Delete: `mdp/kick_levels.py`, `mdp/kick_sampling.py`, `mdp/kick_signal.py`, `mdp/kick_tracking.py`, `mdp/rewards_kick.py`, `tests/test_goalkeeper_kick.py`, `tests/test_goalkeeper_signal.py`, `tests/test_goalkeeper_ball.py`(v3), v3의 `mdp/ball.py`. 그 뒤 `mdp/keeper_ball.py`를 `mdp/ball.py`로, `tests/test_goalkeeper_keeper_ball.py`를 `tests/test_goalkeeper_ball.py`로 옮긴다
- Test: `tests/test_goalkeeper_policy_io.py`, `tests/test_goalkeeper_goal.py`, `tests/test_goalkeeper_rewards.py`, `tests/test_goalkeeper_training.py`

**Interfaces:**
- Consumes: Task 3~8의 모든 것.
- Produces:

```python
# policy_contract.py
KEEPER_SIGNAL = _block(GOAL_ERROR.stop, 1, HISTORY_LENGTH)     # 486:496
BALL_FRAMES = _block(KEEPER_SIGNAL.stop, 3 * HISTORY_LENGTH)   # 496:526  BallSight.frames()
BALL_OLD = _block(BALL_FRAMES.stop, 15)                        # 526:541  BallSight.old()
BALL_AGE = _block(BALL_OLD.stop, 1)                            # 541:542
POLICY_OBS_DIM = 542
HISTORY_BLOCKS = (PROJECTED_GRAVITY, BASE_ANG_VEL, JOINT_POS, LAST_ACTION, KEEPER_SIGNAL)
ACTOR_UNSCALED = slice(KEEPER_SIGNAL.start, POLICY_OBS_DIM)
WALK_CRITIC_OBS_DIM = 88
CRITIC_OBS_DIM = 88 + 25       # 공 위치 3, 속도 3, 신호 1, 단계 1, 속도 상한 3, 종류 6, 통과점 3, 걷어낼 방향 2, 골대 중심 2, 반폭 1
CRITIC_UNSCALED = slice(WALK_CRITIC_OBS_DIM, CRITIC_OBS_DIM)

# start_policy.py
POSITION_WALK_OBS_DIM = 75
def load_start_actor(path: str | Path, current: dict[str, Tensor]) -> dict[str, Tensor]

# goal_command.py   (v3의 kick → keeper)
class WalkGoalCommandCfg:  keeper: KeeperCfg; between_events: GoalSamplingCfg; ...
class WalkGoalCommand:
    keeper: KeeperSignal
    def set_ball(self, ball_b: Tensor, theta: Tensor, ball_velocity_b: Tensor | None = None, env_ids: Tensor | None = None) -> None
    def set_shot(self, lateral: Tensor, height: Tensor, speed: Tensor, distance: Tensor, env_ids: Tensor | None = None) -> None

# observations.py
def keeper_signal(env, command_name="motion") -> Tensor    # (N, 1)
def ball_frames(env, command_name="motion") -> Tensor      # (N, 30)
def ball_old(env, command_name="motion") -> Tensor         # (N, 15)
def ball_age(env, command_name="motion") -> Tensor         # (N, 1)
def true_ball(env, command_name="motion") -> Tensor        # (N, 6) critic
def keeper_state(env, command_name="motion") -> Tensor     # (N, 19) critic: 신호 1, 단계 1, 상한 3, 종류 6, 통과점 3, 방향 2, 골대 중심 2, 반폭 1
```

- [ ] **Step 1: 실패하는 테스트를 쓴다**

`tests/test_goalkeeper_policy_io.py`에 더한다.

```python
def test_layout_is_542_and_keeper_inputs_are_unscaled():
    assert (io.KEEPER_SIGNAL, io.BALL_FRAMES, io.BALL_OLD, io.BALL_AGE) == (slice(486, 496), slice(496, 526), slice(526, 541), slice(541, 542))
    assert io.POLICY_OBS_DIM == 542 and io.ACTION_DIM == 21 and io.CRITIC_OBS_DIM == 113
    assert io.ACTOR_UNSCALED == slice(486, 542) and io.CRITIC_UNSCALED == slice(88, 113)
```

`tests/test_goalkeeper_training.py`의 시작 정책 검사를 29999용으로 바꾼다. 파일 위에 `START_POLICY = GOALKEEPER_MJLAB_SRC_PATH / "tasks/goalkeeper/checkpoints/model_29999.pt"`를 둔다. `../inha_mjlab/tests/test_walk_kick_v0_training.py`의 변환 검사(가짜 75차원 정책을 만들어 변환 전후 출력을 비교하는 것)를 가져와 차원을 542로 고치고 아래를 더한다.

```python
def test_real_29999_gives_same_joint_outputs_after_conversion(training_env):
    """실제 model_29999.pt를 옮긴 actor는, 같은 몸 상태에서 29999와 같은 관절 출력을 낸다."""
    path = GOALKEEPER_MJLAB_SRC_PATH / "tasks/goalkeeper/checkpoints/model_29999.pt"
    old = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    runner = _runner(training_env); runner.load_start_policy(path); actor = runner.alg.get_policy()
    torch.manual_seed(0); old_obs = torch.randn(64, 75); old_obs[:, :3] = 0.0     # 길잡이 속도는 0
    new_obs = _to_new_layout(old_obs)                                             # 현재 값은 새 자리로, 나머지는 0
    expected = _forward(old, old_obs)                                             # (x - mean) / (std + 0.01) → MLP(ELU)
    result = actor(new_obs, stochastic_output=False) if callable(actor) else actor.act_inference(new_obs)
    assert torch.allclose(result[:, :20], expected, atol=1e-4) and torch.all(result[:, 20] == 0.0)

def test_real_env_gives_542_inputs_and_zero_ball_without_signal(training_env):
    obs = training_env.get_observations()
    assert obs["actor"].shape[1] == 542 and obs["critic"].shape[1] == 113
    assert torch.all(obs["actor"][:, io.KEEPER_SIGNAL.start:] == 0.0)             # 처음에는 신호가 없다
```

`tests/test_goalkeeper_goal.py`에 더한다(가짜 환경은 Task 7의 `_World`를 쓴다).

```python
def test_signal_off_gives_zero_ball_and_new_goal():                 # Review Focus 3
    world = _World(); command = world.command(keeper_share=1.0)
    command.set_ball(torch.tensor([[0.8, 0.0]]), torch.zeros(1)); world.step(command, seconds=0.1)
    assert command.keeper.active.all() and command.keeper.ball_input().abs().sum() > 0
    command.keeper.stop(torch.tensor([0])); world.step(command, seconds=0.02)
    assert torch.all(command.keeper.ball_input() == 0)

def test_shot_makes_robot_hold_until_signal():
    world = _World(); command = world.command(keeper_share=1.0)
    command.set_shot(torch.tensor([0.1]), torch.tensor([0.1]), torch.tensor([3.0]), torch.tensor([6.0]))
    world.step(command, seconds=0.1)
    assert command.keeper.pending.all() and command.arrived.all() and torch.all(command.policy_error == 0)
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_policy_io.py`
Expected: `AttributeError: ... KEEPER_SIGNAL`로 실패.

- [ ] **Step 3: 연결한다**

`goal_command.py`:
- `self.kick`(`KickSignal`)을 `self.keeper`(`KeeperSignal`)로 바꾼다. `KickCfg` → `KeeperCfg`, `_kick_episode` → `_keeper_episode`, `_between_kicks` → `_between_events`, `set_kick` → `set_ball`, 새 `set_shot`.
- reset에서 키퍼 episode로 뽑힌 로봇에 `keeper.place_goal`을 부르고 `keeper.sight.reset`을 한다. 키퍼 episode는 평지 칸의 로봇에서만 뽑는다. 뽑을 확률은 `stage.keeper_share / 평지 로봇의 비율`이다(전체로 보면 `keeper_share`가 된다).
- 이벤트를 시작할 때 `sample_events`를 쓰고, 슛(`GROUND`, `MID`, `HIGH`)이면 로봇에 `0 0 0`을 준다(`_command_stop`). `level.real_match`이면 `walking_share`만큼은 걷는 목표를 그대로 둔다.
- 이벤트가 끝나면 v3처럼 절반은 `0 0 0`, 절반은 `sample_home_goals`의 목표를 준다(SETTLE). `real_match`이면 `second_shot_s` 뒤에 다음 슛을, `passing_share`만큼은 신호 0인 채로 지나가는 공을 놓는다.
- `_refresh_inputs`의 `kicking`은 `keeper.active`이다. 신호 1에서는 도착 처리를 하지 않는다(`keep_walking`) [v3].
- 지표 이름: `kicks` → `events`, `kicks_good` → `clears`, 새 `saves`, `traps`, `conceded`.

`curriculum.py`: `TrainingScheduleCfg`의 `kick_window`, `kick_share`를 `keeper_window = (1500, 3000)`, `keeper_share = 0.5`로, `TrainingStage.kick_share`를 `keeper_share`로 바꾼다(관절 오차 구간은 Task 10에서 더한다).

`goal_sampling.py`(DESIGN.md 11.2절): `settle = 0.35`, `switch = 0.25`, `stop = 0.15`, `hold = 0.25`, `hold_time_s: tuple[float, float] = (5.0, 15.0)`, `settle_weights: tuple[float, ...] = (0.5, 0.35, 0.15)`. `GoalKind.KICK`은 `GoalKind.KEEPER`로 이름을 바꾼다.

`observations.py`, `observation_cfgs.py`: actor의 끝을 `keeper_signal`(history 10), `ball_frames`, `ball_old`, `ball_age`(셋은 history 없음)로 바꾼다. critic의 `true_ball`, `kick_state`를 `true_ball`(6), `keeper_state`(19)로 바꾼다.

`start_policy.py`: `../inha_mjlab/src/inha_mjlab/tasks/walk_kick_v0/config/k1/start_policy.py`를 복사한다(29999의 75차원을 옮기는 코드). `io`가 이 태스크의 `policy_contract`를 가리키게 하면 된다. 오류 문구의 태스크 이름만 고친다.

`runner.py`: `_keep_kick_inputs_unscaled` → `_keep_keeper_inputs_unscaled`. `load_start_policy`의 안내문. `init_walk_policy`가 없으면 `tasks/goalkeeper/checkpoints/model_29999.pt`를 쓴다. 단계 저장은 Task 12에서 한다(여기서는 `keeper.progress.level_index`만 v3처럼 저장).

`reward_cfgs.py`: `_kick_rewards()`를 `_keeper_rewards()`로 바꾸고 DESIGN.md 8.2절, 8.3절의 값을 넣는다.

| 항목 | 함수 | 가중치 |
|---|---|---:|
| `goal_conceded` | `rewards_keeper.goal_conceded` | -10 |
| `ball_saved` | `rewards_keeper.ball_saved` | 2 |
| `intercept_cover` | `rewards_keeper.intercept_cover` (σ 0.2, arm 0.5) | 2 |
| `ball_trap` | `rewards_keeper.ball_trap` | 1 |
| `ball_direction` / `ball_speed` / `ball_strong` | `rewards_keeper.*` | 10 / 4 / 5 |
| `clear_time` | `rewards_keeper.clear_time` | -1 |
| `far_ball_approach` | `rewards_keeper.far_ball_approach` | -3 |
| `wrong_touch` | `rewards_keeper.wrong_touch` | -1 |
| `jump_landing` | `rewards_keeper.JumpLandingPenalty` (limit 2.0) | -5 |
| `goal_progress` | `max_speed=1.5` | 2.0 |
| `goal_yaw_rate` | `tracking_sigma=1.0` | -0.5 |
| `standing_yaw_hold` | `rewards_goal.StandingYawHold` | -50 |
| `feet_height` | `min_height=0.03, max_height=0.07` | -2 |
| `feet_yaw_diff`, `feet_yaw_mean`, `feet_distance` | `kick_share=0.25` [v3] | -1 |
| 나머지 | v3 그대로 (`base_height` -40 목표 0.52, `feet_landing_speed` -0.1 등) | |

신호 1에서 바뀌는 것(8.2절의 표)은 각 함수 안에서 Task 8의 `keeper_share`, `upper_ball_coming`, `high_ball_soon`, `blocking_moment`로 처리한다: `base_height_l2`에 `keeper_share(…, 0.25)`, `lin_vel_z_l2`는 `high_ball_soon`이면 0, `feet_swing`과 `feet_height`는 `blocking_moment`면 0, `ArmPosturePenalty`는 `upper_ball_coming`이면 0, `projected_gravity_l2`는 `keeper.following_through`면 두 배 [v3], `goal_progress`의 신호 1 부분은 `keeper.ball_near`일 때만. `undesired_contacts`는 공이 로봇에 닿은 step을 신호와 상관없이 세지 않는다(`~ball`만 남기고 신호 조건 `walking &`를 없앤다). `nonfoot_ground` 센서는 상대를 가리지 않아 공과 닿은 것도 세므로 `ball_sensor_name`은 그대로 둔다(DESIGN.md 8.2절 `collision`: 공과 닿는 것은 벌점 없음).

`event_cfgs.py`, `events_robot.py`, `events_reset.py`: `park_ball`과 `randomize_ball`을 3D `Ball`에 맞춘다. `env_cfgs.py`: `KickCfg` → `KeeperCfg`, Play에서는 `BallSightCfg`를 잡음 없는 값으로.

앞 task들과의 약속(구현하면서 정해진 것, controller 판단):

- **신호 이름 바꾸기**: `.kick`을 읽는 모든 곳을 `.keeper`로 바꾼다(`observations.py`, `rewards_feet.py`, `rewards_goal.py`, `rewards_body.py`, `events_reset.py`, `runner.py`, `evaluate.py`, `goal_command.py`). 끝난 뒤 `grep -rn "\.kick\b" src tests`가 아무것도 내지 않는다.
- **공을 굴리는 것은 한 곳**: v3의 `KickSignal`을 없애고 `KeeperSignal`만 남겨서 `Ball.roll`이 step마다 한 번만 돈다.
- **episode reset**: 명령의 reset은 `keeper.reset(env_ids)`를 부른다(`stop` + 멈춘 공 지켜보기 끝냄 + 공 치움). `events_reset.park_ball`도 `keeper.ball.park`로 치운다(`Ball.parked`가 켜져야 진행 중이던 이벤트가 세지 않고 끝난다).
- **판정을 읽는 순서**: `keeper.update`가 낸 한 step짜리 판정(`conceded`, `save.saved`, `save.trapped`, `wrong_touch`, clear 점수)은 다음 step의 보상이 읽는다. 그 로봇에 `keeper.start`나 `keeper.place_goal`을 같은 명령 update 안에서 부르지 않는다(`save.start`가 `saved`를 지운다). 이벤트가 끝난 update에서는 걷기 목표만 주고, 다음 이벤트는 그 뒤의 update에서 시작한다. 이 순서를 지키는 테스트를 둔다: 막음 판정이 난 step 다음의 보상 계산에서 `ball_saved`가 1번 나온다.
- **지표**: `saves`, `traps`, `conceded`, `clears`는 `keeper.active`로 가리지 않고 센다(판정이 이벤트가 끝나는 step에 나올 수 있다).
- **다시 켜짐**: `keeper.rearmed`인 로봇은 새 가까운 공 이벤트가 시작된 것이다. 명령은 그 로봇의 목표를 신호 1의 목표로 다시 잡는다(걷기 목표로 덮어쓰지 않는다).
- **이벤트는 홈 근처에서만 시작한다**: 로봇이 홈에서 `home_radius`(0.6 m)보다 멀면 이벤트 사이의 목표는 항상 홈으로 돌아가는 목표이고(`0 0 0`을 주지 않는다), 시작할 때가 된 이벤트는 로봇이 홈 근처에 올 때까지 기다린다(DESIGN.md 5.3절).
- **평지에서만**: 키퍼 episode와 이벤트는 평지 칸의 로봇에만 준다. 3D `Ball.place`는 받은 위치에 그대로 놓는다(요철 보정이 없다). 땅 높이는 `KeeperSignal`이 더한다.
- **공 크기**: `randomize_ball`은 뽑은 반지름을 `keeper.ball.radius`에도 적는다(슛과 실점 판정이 쓴다).
- **기울기 벌점**: `projected_gravity_l2`는 `keeper.following_through`를 읽는다(신호가 1인 동안의 v3 식이고, 오는 공을 막은 것만으로는 켜지지 않는다).
- **이름을 그대로 두는 것**: 보상 이름 `ball_direction`, `ball_speed`, `ball_strong`, 함수 `walk_reward_cfgs`(옮겨 온 테스트가 읽는다).
- **이름을 고치는 것**: `rl_cfg.py`의 `WalkKickPpoCfg`, `WalkKickRunnerCfg` → `GoalkeeperPpoCfg`, `GoalkeeperRunnerCfg`. `event_cfgs.py`의 지연 주석 "[B] 0~18 ms" → "[사용자] 0~36 ms"(값 18은 그대로).
- **`start_policy.py`**: 체크포인트를 `torch.load(path, map_location="cpu", weights_only=True)`로 바로 읽는다. 복사해 온 코드의 `torch.jit.load`를 먼저 시도하는 부분은 넣지 않는다(FutureWarning 14개의 출처). `tests/test_goalkeeper_evaluate.py`에 있던 v0 모양 임시 helper는 지운다.
- **`evaluate.py`**: 이름만 맞춘다. `KICK_LEVELS` → `KEEPER_LEVELS`, `set_kick` → `set_ball`, `kick.tracker` → `keeper.clear`. 난이도를 고정하는 곳은 `progress.level_index`를 직접 쓰지 않고 `progress.pin(level_index, caps)`를 쓴다. 평가 내용을 새로 만드는 것은 Task 13이다.
- **`mdp/__init__.py`의 파일 표**에 `keeper_success.py`와 Task 8의 `rewards_keeper.py`를 넣는다.
- **테스트 수가 줄지 않게**: 지우는 v3 테스트가 보던 것 가운데 골키퍼에도 뜻이 있는 검사(공 치우기, 신호 0에서 공 입력 0, 취소 뒤 처리, 지표)는 같은 뜻의 검사로 옮긴다. 지운 검사와 옮긴 검사의 목록을 보고서에 적는다.
- **`keeper.reset`의 인자**: id tensor를 받는다(`Ball.park`가 `len(env_ids)`를 쓴다). `None`이나 slice가 오면 먼저 tensor로 바꾼다(v3 `events_reset.py`의 `all_env_ids`처럼).
- **보상 파일의 import 방향**: `rewards_body`, `rewards_feet`, `rewards_goal`이 `rewards_keeper`의 조건 함수(`keeper_share`, `upper_ball_coming`, `high_ball_soon`, `blocking_moment`)를 import한다. `rewards_keeper`는 그 파일들을 import하지 않는다(발 접촉과 착지 찾기는 `mdp/state.py`의 `feet_contact_mask`, `FeetLanding`에 있다).
- **`feet_height`**: 설정을 `min_height=0.03, max_height=0.07`로 바꾼다(Task 8까지는 설정이 0.04를 넘기고 있었다). 신호 1에서 위쪽을 보지 않는 부분도 `.keeper.active`를 읽게 바꾼다.
- **상태를 가진 보상 클래스**(`StandingYawHold`, `JumpLandingPenalty`, `LandingSpeedPenalty`)는 가중치를 0으로 두지 않는다. manager는 가중치 0인 항목을 부르지 않아서, 나중에 켜면 기억한 값이 어긋난다.
- **`test_reward_files_are_split_by_role`**: 이름 접두어로 파일을 맞추는 표를 새 구성에 맞게 고친다. `rewards_keeper.py`에 있는 항목은 `goal_conceded`, `ball_saved`, `ball_trap`, `ball_direction`, `ball_speed`, `ball_strong`, `wrong_touch`, `intercept_cover`, `clear_time`, `far_ball_approach`, `jump_landing`이고, `standing_yaw_hold`는 `rewards_goal.py`에 있다.
- **모든 보상을 켠 실제 환경 검사**: 실제 환경을 키퍼 이벤트가 있는 상태로 몇 step 돌려서 보상 항목이 모두 유한한 값을 내는지, `intercept_cover`가 쓰는 몸 부위 이름(`rewards_keeper.BLOCKERS`)이 실제 로봇에서 찾아지는지 확인하는 테스트를 둔다(Task 8에서는 가짜 환경으로만 확인했다).
- **실제 `KeeperSignal`의 이름을 읽는 검사**: Task 8의 보상 테스트는 가짜 신호 객체를 쓴다. 위의 실제 환경 검사가 보상 함수가 읽는 `KeeperSignal`의 속성 이름까지 함께 확인하게 한다.

그 뒤 v3의 킥 파일과 그 테스트를 지운다(위 Delete 목록). `tests/test_goalkeeper_rewards.py`와 `tests/test_goalkeeper_goal.py`에서 킥을 보던 검사는 같은 뜻의 골키퍼 검사로 고치거나, Task 6~8의 테스트가 이미 보는 것이면 지운다.

- [ ] **Step 4: 통과를 확인한다**

Run(약 5~8분):

```bash
P=.venv/bin/python; ($P -m pytest -q tests/test_goalkeeper_training.py & $P -m pytest -q tests/test_goalkeeper_randomization.py tests/test_goalkeeper_evaluate.py & $P -m pytest -q tests/test_goalkeeper_rewards.py tests/test_goalkeeper_policy_io.py tests/test_goalkeeper_keeper_rewards.py & $P -m pytest -q tests/test_goalkeeper_goal.py tests/test_goalkeeper_keeper_signal.py tests/test_goalkeeper_ball.py tests/test_goalkeeper_ball_sight.py tests/test_goalkeeper_shots.py tests/test_goalkeeper_levels.py tests/test_goalkeeper_tracking.py tests/test_goalkeeper_robot.py & wait)
```

Expected: 네 묶음 모두 실패 0. `grep -rn "kick_signal\|KickSignal\|kick_levels\|rewards_kick" src tests`가 아무것도 내지 않는다.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 10: 시간표, 외란, 지형, 종료

DESIGN.md 11.1절, 12.1절, 12.2절, 12.3절.

**Files:**
- Modify: `mdp/curriculum.py`, `mdp/events_robot.py`, `mdp/terminations.py`, `config/k1/event_cfgs.py`, `config/k1/terrain_cfgs.py`, `config/k1/env_cfgs.py`, `robots/k1/goalkeeper.py`
- Test: `tests/test_goalkeeper_schedule.py`, `tests/test_goalkeeper_randomization.py`

**Interfaces:**
- Produces:

```python
# curriculum.py
@dataclass
class TrainingScheduleCfg:
    max_turn: float = math.pi; swing_reduction: float = 1.0
    keeper_window: tuple[int, int] = (1500, 3000)     # [제안]
    keeper_share: float = 0.5                         # [v3]
    joint_error_window: tuple[int, int] = (0, 500)    # [제안]
class TrainingStage(NamedTuple):
    max_turn: float; swing_reduction: float; keeper_share: float; joint_error_scale: float
def training_stage(iteration: int, cfg: TrainingScheduleCfg) -> TrainingStage

# events_robot.py   scale = 지금 단계의 joint_error_scale (0~1)
def randomize_joint_calibration(env, env_ids, asset_cfg, std: float, command_name: str = "motion") -> None
def randomize_actuator_gains(env, env_ids, ranges, command_name: str = "motion") -> None
def scale_torque_loss(env, env_ids, command_name: str = "motion") -> None     # reset마다: 손실 = 시작할 때 뽑은 값 x scale

# terminations.py
def tilted(env, max_tilt: float = math.radians(60), asset_cfg=_ROBOT) -> Tensor
```

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_schedule():
    cfg = TrainingScheduleCfg()
    assert training_stage(0, cfg).keeper_share == 0.0 and training_stage(0, cfg).joint_error_scale == 0.0
    assert training_stage(250, cfg).joint_error_scale == pytest.approx(0.5)
    assert training_stage(1500, cfg).keeper_share == 0.0 and training_stage(1500, cfg).joint_error_scale == 1.0
    assert training_stage(2250, cfg).keeper_share == pytest.approx(0.25)
    assert training_stage(9000, cfg).keeper_share == 0.5

def test_joint_errors_follow_the_scale(training_env_at):
    """iteration 0에서는 영점 오차, 토크 손실, 게인 변화가 0이고 iteration 500부터 v3 크기이다."""
    early = training_env_at(iteration=0); late = training_env_at(iteration=500)
    assert _calibration_std(early) == pytest.approx(0.0, abs=1e-6) and _calibration_std(late) > 0.015
    assert _torque_loss_max(early) == 0.0 and 1.0 < _torque_loss_max(late) <= 2.0
    assert _gain_spread(early) == pytest.approx(0.0, abs=1e-6) and _gain_spread(late) > 0.02

def test_terrain_and_terminations():
    cfg = inha_k1_goalkeeper_env_cfg()
    subs = cfg.scene.terrain.terrain_generator.sub_terrains
    assert set(subs) == {"flat", "rough"} and subs["flat"].proportion == 0.8 and subs["rough"].max_height == 0.02
    assert cfg.terminations["base_height"].params["minimum_height"] == 0.30
    assert cfg.terminations["tilted"].params["max_tilt"] == pytest.approx(math.radians(60))

def test_tilt_termination():
    upright = _tilt_env(gravity=(0.0, 0.0, -1.0)); fallen = _tilt_env(gravity=(0.9, 0.0, -0.436))   # 64도
    assert not tilted(upright).any() and tilted(fallen).all()
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_schedule.py`
Expected: `joint_error_scale`이 없어서 실패.

- [ ] **Step 3: 구현한다**

- `training_stage`: `keeper_share`는 `keeper_window`에서, `joint_error_scale`은 `joint_error_window`에서 0에서 1로 선형으로 오른다.
- 세 외란 함수는 `env.command_manager.get_term(command_name).stage.joint_error_scale`을 읽는다. 영점 오차는 `std x scale`, 게인은 범위를 1 쪽으로 `scale`만큼 줄인다(`1 + (값 - 1) x scale`), 토크 손실은 `WalkingPdActuator`에 시작할 때 뽑은 값을 따로 보관하고 reset마다 `scale`을 곱해 넣는다.
- `event_cfgs.py`: `scale_torque_loss`를 reset 순서의 `actuator_gains` 뒤에 더한다.
- `terrain_cfgs.py`: `LEVELS = 2`(±1, 2 cm), `flat` 0.8, `rough` 0.2(`max_height=0.02`), `blocks` 없음.
- `env_cfgs.py`의 `_terminations()`: `minimum_height` 0.30, `tilted` 추가.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_schedule.py tests/test_goalkeeper_randomization.py`
Expected: 실패 0(랜덤화 파일은 지형과 외란 값이 바뀐 검사를 새 값으로 고친다).

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 11: 학습 중 기록

DESIGN.md 9.3절.

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/mdp/metrics.py`
- Modify: `mdp/goal_command.py`
- Test: `tests/test_goalkeeper_metrics.py`

**Interfaces:**
- Produces:

```python
class WalkMetrics:
    """서 있는 높이와 회전, 착지 속도와 발 각도를 재서 episode마다 평균을 낸다."""
    def __init__(self, num_envs: int, device: str) -> None
    def update(self, *, standing: Tensor, base_height: Tensor, yaw_rate: Tensor, landed: Tensor,
               landing_speed: Tensor, foot_yaw: Tensor, dt: Tensor) -> None   # landed, landing_speed, foot_yaw는 (N, 2)
    def pop(self, env_ids: Tensor) -> dict[str, float]    # 그 로봇들의 평균을 돌려주고 지운다. 잰 것이 없는 값은 키를 넣지 않는다
```

`pop`의 키: `stand_height_m`, `stand_yaw_rate_deg_s`, `stand_yaw_drift_deg_s`(아래 Step 3), `landing_speed_m_s`, `landing_foot_yaw_deg`. 그 로봇들이 서 있은 적이 없으면 `stand_*` 셋을, 착지가 없었으면 `landing_*` 둘을 dict에 넣지 않는다(0을 넣으면 안 된다: RSL-RL의 logger는 iteration 안의 값을 평균하고 없는 키는 건너뛰므로, 0이 섞이면 서 있는 높이가 실제보다 낮게 기록된다). `WalkGoalCommand.reset`이 돌려주는 dict에 이 넷(잰 것만)과 `keeper_level`(1부터, 이미 있음), `cap_ground`, `cap_mid`, `cap_high`, `success/<종류>_<left|right>`(`keeper.progress.success_rates()`의 키 그대로)를 더한다. MJLab이 `Metrics/motion/...`으로 tensorboard에 남긴다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_walk_metrics_average_only_what_happened():
    metrics = WalkMetrics(2, "cpu"); dt = torch.full((2,), 0.02); no = torch.zeros(2, 2, dtype=torch.bool)
    for _ in range(50):   # 로봇 0은 0.5 m에 서서 초당 2도로 돌고, 로봇 1은 걷는다
        metrics.update(standing=torch.tensor([True, False]), base_height=torch.tensor([0.5, 0.54]),
                       yaw_rate=torch.tensor([math.radians(2.0), 1.0]), landed=no, landing_speed=torch.zeros(2, 2),
                       foot_yaw=torch.zeros(2, 2), dt=dt)
    metrics.update(standing=torch.tensor([False, False]), base_height=torch.zeros(2), yaw_rate=torch.zeros(2),
                   landed=torch.tensor([[False, False], [True, False]]), landing_speed=torch.tensor([[0.0, 0.0], [0.8, 0.0]]),
                   foot_yaw=torch.tensor([[0.0, 0.0], [math.radians(10), 0.0]]), dt=dt)
    first = metrics.pop(torch.tensor([0])); second = metrics.pop(torch.tensor([1]))
    assert first["stand_height_m"] == pytest.approx(0.5) and first["stand_yaw_rate_deg_s"] == pytest.approx(2.0, rel=1e-3)
    assert "landing_speed_m_s" not in first and "landing_foot_yaw_deg" not in first       # 로봇 0은 착지가 없었다
    assert second["landing_speed_m_s"] == pytest.approx(0.8) and second["landing_foot_yaw_deg"] == pytest.approx(10.0, rel=1e-3)
    assert "stand_height_m" not in second and "stand_yaw_rate_deg_s" not in second      # 로봇 1은 선 적이 없다
    assert metrics.pop(torch.tensor([0])) == {}                                          # 지운 뒤에는 값이 없다

def test_command_reports_level_and_caps(training_env):
    command = training_env.unwrapped.command_manager.get_term("motion")
    command.reset(torch.arange(4)); extras = command.reset(torch.arange(4))     # 두 번째 reset: 그 사이에 잰 것이 없다
    for key in ("keeper_level", "cap_ground", "cap_mid", "cap_high", "success/near_left", "success/ground_right", "success/high_left"):
        assert key in extras
    assert extras["keeper_level"] == 1.0 and extras["cap_ground"] == 1.5 and extras["cap_mid"] == 3.5 and extras["cap_high"] == 3.5
    assert "stand_height_m" not in extras and "landing_speed_m_s" not in extras
```

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_metrics.py`
Expected: import 오류로 실패.

- [ ] **Step 3: 구현한다**

값의 정의는 다음과 같다.

- **서 있음**은 `command.arrived`이다(신호 1에서는 늘 False). 높이는 `base_height` 보상이 읽는 것과 같은 높이(로봇 아래 땅에서 잰 몸통 높이), 회전 속도는 몸통 yaw 각속도의 절댓값(도/초)이고, 둘 다 서 있은 시간(`dt`)으로 평균한다.
- **착지**는 `feet_ground` 센서의 접촉이 없다가 생긴 step이다(`state.feet_contact_mask`와 같은 기준 1 N, 착지 찾기는 명령이 따로 가진 `state.FeetLanding` 하나). **착지 속도**는 DESIGN.md 9.3절대로 닿기 직전 step의 하강 속도 그대로이다(`FeetLanding.last_falling_speed`를 `landed` 다음, `remember` 전에 읽는다. `JumpLandingPenalty`와 같은 순서). 걷기 벌점이 쓰는 부드럽게 기억한 값이 아니다. 발 각도는 착지한 step의 `rewards_feet._feet_raw_rel` 절댓값(도)이다. 둘 다 착지 횟수로 평균한다.
- **신호가 1인 로봇의 착지는 세지 않는다.** 점프와 킥의 착지가 걷기 지표에 섞이면 걷기가 나빠지는 것을 볼 수 없다.
- **신호가 1인 동안 떠 있던 발의 첫 착지도 세지 않는다.** 신호가 1인 로봇의 발이 땅에서 떨어져 있는 step에는 그 발의 "이번 episode에 땅을 디딘 적이 있다" 표시(`_has_stepped`)를 지운다(dt가 0인 로봇은 건드리지 않는다). 그러면 이벤트가 공중에서 끝난 점프나 킥의 착지는 걷기 지표에 들어가지 않고, 그 발이 한 번 닿은 뒤의 착지부터 다시 센다. 신호가 1인 동안 땅에 있던 발은 표시가 남으므로 신호가 0이 된 뒤 첫 착지부터 센다. 새 값은 없다.
- **`stand_yaw_drift_deg_s`(서 있는 동안 한쪽으로 돈 속도, 도/초)를 `stand_*` 키에 더한다.** `stand_yaw_rate_deg_s`는 yaw 각속도의 크기를 평균하므로 좌우로 흔들리는 것까지 들어가고(29999의 학습 조건 실측 10~27도/초), 천천히 한쪽으로 도는 것(DESIGN.md 9.2절, 초당 0.1~1도)은 보이지 않는다. `WalkMetrics`가 서 있는 동안의 yaw 각속도 x dt를 부호 그대로 로봇마다 더해 두고, `pop`이 `sum(|로봇별 합|) / 서 있은 시간의 합`을 도/초로 돌려준다(로봇끼리는 상쇄하지 않는다). `update`의 인자는 그대로이고, 넣고 빼는 조건은 다른 `stand_*` 키와 같다.
  - 검사: 한 로봇이 +2도/초와 -2도/초로 같은 시간씩 서 있으면 `stand_yaw_rate_deg_s`는 2.0, `stand_yaw_drift_deg_s`는 0.0(abs=1e-6). 한쪽으로 2도/초로만 서 있으면 둘 다 2.0. 두 로봇이 같은 시간 동안 +1도/초, -1도/초로 서 있다가 함께 `pop`하면 drift는 1.0. 선 적이 없으면 키가 없다.
  - 검사(명령의 갱신 경로): 신호 1에서 발이 뜨고, 신호가 0이 된 뒤 닿으면 세지 않는다. 같은 발의 그다음 착지는 센다. 신호 1 동안 땅에 있던 발은 신호 0 뒤의 첫 착지를 센다.
- 명령의 갱신에서 step마다 한 번만 `update`를 부른다. `dt`가 0인 로봇(직접 준 공의 경로, 일부 로봇만 reset하는 경로)의 기억은 바꾸지 않는다(Global Constraint). reset한 로봇의 착지 기억은 지운다(새 episode의 첫 접촉은 착지가 아니다).

Step 1의 두 검사에 더해, 명령의 갱신 경로를 실제로 거치는 검사 둘을 쓴다(가짜 세계와 실제 환경 중 고른다): (1) 로봇이 `command.arrived`로 서 있는 step들 뒤의 `reset`이 `stand_height_m`을 돌려주고 그 값이 그 로봇의 몸통 높이와 같다. (2) 신호가 1인 로봇의 착지는 `landing_speed_m_s`에 들어가지 않고, 신호가 0인 로봇의 착지는 닿기 직전 step의 하강 속도로 들어간다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_metrics.py`
Expected: 실패 0.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 12: runner와 학습 연결

DESIGN.md 11.4절(6단계 전 checkpoint), 14장.

**Files:**
- Modify: `config/k1/runner.py`, `config/k1/rl_cfg.py`
- Test: `tests/test_goalkeeper_training.py`

**Interfaces:**
- Produces: checkpoint의 `infos["keeper_progress"]`(= `KeeperProgress.state_dict()`). 6단계(index 5)에 처음 들어간 iteration에 로그 폴더에 `model_before_jump.pt`를 저장한다. `--agent.init-walk-policy`를 주지 않으면 패키지 안의 `model_29999.pt`에서 시작한다.
- Produces: `command.stage`는 읽는 순간의 iteration(고정했으면 고정한 iteration)의 값이다. `pin_schedule` 직후, `runner.load`가 `common_step_counter`를 되살린 직후, reset event 안에서 읽어도 그 시점의 값이다. Task 10의 "고정한 뒤에는 reset을 두 번" 규칙은 없어진다(`tests/test_goalkeeper_schedule.py`의 `training_env_at`에서 그 우회와 주석을 지운다).
- Produces: `learn`은 시작할 때 모든 로봇을 한 번 reset한다. 이어하기에서는 wrapper의 첫 reset이 `load`보다 먼저라 첫 episode가 iteration 0의 값(관절 오차 0, 키퍼 episode 없음)으로 뽑히기 때문이다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_checkpoint_restores_level_and_caps(training_env, tmp_path):       # Review Focus 1
    runner = _runner(training_env); runner.load_start_policy(START_POLICY)
    progress = training_env.unwrapped.command_manager.get_term("motion").keeper.progress
    progress.level_index = 3; progress.caps[BallKind.GROUND] = 6.5; progress.caps[BallKind.MID] = 4.0
    runner.save(str(tmp_path / "model_10.pt"))
    progress.level_index = 0; progress.caps[BallKind.GROUND] = 1.5; progress.caps[BallKind.MID] = 3.5
    runner.load(str(tmp_path / "model_10.pt"))
    assert progress.level_index == 3 and progress.caps[BallKind.GROUND] == 6.5 and progress.caps[BallKind.MID] == 4.0

def test_training_starts_from_packaged_29999_without_arguments(training_env, tmp_path):
    runner = _runner(training_env, log_dir=str(tmp_path)); runner.learn(2)
    assert runner._has_policy and torch.isfinite(_weights(runner.alg.get_policy())).all()

def test_checkpoint_is_kept_before_the_jump_level(training_env, tmp_path):
    runner = _runner(training_env, log_dir=str(tmp_path)); runner.load_start_policy(START_POLICY)
    training_env.unwrapped.command_manager.get_term("motion").keeper.progress.level_index = 5
    runner.learn(1)
    assert (tmp_path / "model_before_jump.pt").is_file()
```

```python
def test_pin_schedule_takes_effect_at_once(training_env):
    command = training_env.unwrapped.command_manager.get_term("motion")
    assert command.stage.joint_error_scale == 0.0
    command.pin_schedule(500); assert command.stage.joint_error_scale == 1.0 and command.stage.keeper_share == 0.0
    command.pin_schedule(3000); assert command.stage.keeper_share == 0.5

def test_resumed_training_starts_its_first_episode_at_the_restored_schedule(training_env, tmp_path):
    env = training_env.unwrapped; command = env.command_manager.get_term("motion")
    runner = _runner(training_env, log_dir=str(tmp_path)); runner.load_start_policy(START_POLICY)
    assert _torque_loss_max(env) == 0.0                       # 새로 켠 환경: 첫 reset은 배율 0
    env.common_step_counter = 600 * command.cfg.num_steps_per_iteration
    runner.save(str(tmp_path / "model_600.pt")); env.common_step_counter = 0
    runner.load(str(tmp_path / "model_600.pt"))
    assert command.stage.joint_error_scale == 1.0             # load 직후, 갱신 없이
    runner.learn(1)
    assert 1.0 < _torque_loss_max(env) <= 2.0                 # 첫 episode가 되살린 시간표로 뽑혔다
```

`_torque_loss_max`는 `tests/test_goalkeeper_schedule.py`에 있는 것을 쓴다(두 파일이 같이 쓰게 `tests/` 아래 한 곳으로 옮겨도 된다). `_runner`에 `log_dir` 인자를 더해 runner 생성자(`GoalkeeperRunner(env, cfg, log_dir=..., device="cpu")`)에 넘긴다. v3에서 복사한 "critic만 먼저 학습", "킥 입력을 정규화하지 않음" 검사는 이름을 골키퍼에 맞게 바꿔 그대로 둔다.

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_training.py -k "level_and_caps or packaged or jump or pin_schedule or resumed"`
Expected: `packaged`를 뺀 네 검사 실패(패키지의 정책에서 시작하는 것은 Task 9에서 이미 된다).

- [ ] **Step 3: 구현한다**

`save`는 `infos`에 `keeper_progress`를 넣고, `load`는 그것을 `load_state_dict`로 되살린다(없으면 처음 상태). 지금 저장하는 `keeper_level` 키는 `keeper_progress`로 바꾼다(옛 checkpoint는 없다). `command.stage`는 저장해 둔 값이 아니라 읽을 때 계산한다. `learn`의 첫 reset은 rollout과 같이 `torch.inference_mode()` 안에서 한다(아래 주의). `learn`은 iteration마다 단계가 5가 되었는지 보고 한 번만 `model_before_jump.pt`를 저장한다(`on_iteration_end`가 없으면 `save`가 불릴 때 확인해도 된다. 저장 주기 100번 안의 차이는 괜찮다).

주의(inference mode): `keeper.update` 등이 step마다 새로 만드는 tensor는 rollout의 `torch.inference_mode()` 안에서 만들어지면 inference tensor가 되고, 그 뒤 inference mode 밖에서 `reset`이나 `start`가 그 tensor에 제자리 쓰기를 하면 오류가 난다. 그래서 `learn`의 첫 reset은 inference mode 안에서 하고, 한 환경에서 `learn`을 두 번 부르는 경우(테스트)에도 오류가 없어야 한다. 이 규칙을 `learn`의 docstring에 한 문장으로 적는다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_training.py`
Expected: 실패 0(약 3분).

실제 명령으로도 확인한다(약 2분).

```bash
.venv/bin/train Mjlab-Goalkeeper-INHA-K1 --gpu-ids None --env.scene.num-envs 32 --agent.max-iterations 2
```

Expected: 오류 없이 2 iteration이 끝나고 `logs/rsl_rl/inha_k1_goalkeeper/<날짜>/`에 `model_1.pt`가 생긴다.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 13: Play 입력과 평가

DESIGN.md 13장, 15장의 Play 입력.

**Files:**
- Modify: `mdp/goal_input.py`, `mdp/goal_command.py`(`_apply_typed`, `_debug_vis_impl`), `mdp/keeper_typed.py`, `config/k1/env_cfgs.py`(Play의 골문 자리), `evaluate.py`
- Test: `tests/test_goalkeeper_evaluate.py`, `tests/test_goalkeeper_goal.py`

**Interfaces:**
- Consumes(이미 있다): `KeeperTyped.set_ball`, `KeeperTyped.set_shot`(`mdp/keeper_typed.py`), `KeeperSignal.pass_by`와 `sample_passing_balls`(신호 0인 채로 지나가는 공), `KeeperProgress.pin(level_index, caps)`, `command.walk_metrics.pop(env_ids)`(Task 11), `command.pin_schedule`(Task 12부터 부르는 즉시 적용된다), `evaluate.py`의 `_Trial`과 지금의 시험들.
- Produces:

```python
# goal_input.py   (지금의 TypedKick을 TypedBall로 바꾸고 TypedShot을 더한다)
class TypedBall(NamedTuple): ball: tuple[float, float]; theta: float; ball_velocity: tuple[float, float] = (0.0, 0.0)
class TypedShot(NamedTuple): lateral: float; height: float; speed: float; distance: float = 4.0
# 입력: "x y theta" | "c bx by theta [vx vy]" | "s dy z v [D]". 글자는 지금처럼 대소문자를 가리지 않는다. 지금의 "k"는 없앤다.

# keeper_typed.py
def set_pass(self, lateral: torch.Tensor, speed: torch.Tensor, distance: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
    """신호 0인 채로 지나가는 땅볼 하나를 놓는다. 골문과 홈은 set_shot처럼 로봇 뒤에 새로 둔다."""
def set_sampled_shot(self, kind: torch.Tensor, speed: torch.Tensor, env_ids: torch.Tensor | None = None) -> torch.Tensor:
    """학습과 같은 함수(shots.sample_shots)로 슛 하나를 뽑아 쏜다. 평가에서 쓴다. 뽑힌 좌우(m) (n,)를 돌려준다."""

# evaluate.py
@dataclass
class EvaluateConfig:   # start_policy, checkpoint, condition, terrain, bump_cm, ball_speed, num_envs, seconds, seed, device는 그대로
    test: Literal["arrive", "switch", "stop", "push", "stand", "straight", "landing", "clear", "far", "shots", "cancel", "pass"] = "switch"
    side_goal_m: float = 0.0          # arrive 시험에서 0이 아니면 왼쪽으로 이만큼 떨어진 목표만 준다(옆걸음 시간)
    kind: Literal["ground", "mid", "high"] = "ground"   # shots, cancel
    speed: tuple[float, float] = (0.5, 2.5)             # shots, cancel, pass: 도착 속도 구간(m/s)
    level: int = 5                                      # shots, cancel: 고정할 단계(1부터)
```

돌려주는 키. 모든 시험은 지금처럼 `robots`, `fallen_percent`를 함께 돌려준다(넘어진 비율은 이 키 하나로 본다). 비율은 지금의 키들처럼 0~100의 퍼센트이고 이름이 `_percent`로 끝난다.

| 시험 | 키 |
|---|---|
| `shots` | `conceded_percent`, `cleared_percent`, `clear_time_s`, `direct_percent`, `trap_percent`, `block_only_percent`, `left_success_percent`, `right_success_percent`, `joint_limit_percent`, `joint_limit_speed_rad_s`, `hard_landing_percent`, `max_landing_speed_m_s`. 목표가 한 번이라도 잘린 관절마다 `limit_<관절 이름>_percent`를 더 돌려준다(`EXPECTED_KEYS`에는 넣지 않는다) |
| `landing` | `landing_speed_m_s`, `landing_foot_yaw_deg` |
| `stand` | 지금 그대로(`turning_deg_per_s`, `restarts`, `feet_width_cm`, `height_cm`, `knee_deg`) |
| `clear` | 지금의 `kick`이 돌려주는 키 그대로(`success_percent`, `kicked_percent`, `wrong_touch_percent`, `time_to_kick_s`, `angle_error_deg`, `ball_speed_mps`) |
| `far` | `approached_m` |
| `pass` | `moved_m` |
| `cancel` | 지금의 `cancelled`에 `ball_inputs_after_cancel` |
| `arrive` | 지금 그대로. `side_goal_m`을 주면 왼쪽으로 그만큼 떨어진 목표만 준다. 걸린 시간은 지금의 `arrival_s`로 본다(같은 값인 `arrive_time_s`는 만들지 않는다) |

테스트의 `EXPECTED_KEYS`는 이 표를 그대로 dict로 적은 것이다.

각 키의 뜻(DESIGN.md 13.2절).

- `shots`의 분류는 `keeper`의 판정(`conceded`, `save.saved`, `save.trapped`, `clear.good`)으로 이벤트마다 하나씩 센다: 실점 / 바로 걷어냄(멈춤 판정 없이 걷어냄) / 멈추고 걷어냄 / 막기만 함(막았지만 `seconds` 안에 걷어내지 못함). `cleared_percent`는 바로 걷어냄과 멈추고 걷어냄의 합이고, `clear_time_s`는 신호가 켜진 때부터 걷어낼 때까지이다. 좌우 성공률은 슛의 `lateral` 부호로 나눈다(성공 = 실점하지 않고 넘어지지 않음).
- `joint_limit_percent`: 신호가 1인 로봇-step 가운데 어느 관절이든 목표가 90% 범위에서 잘린 step의 비율(`mdp/actions.py`의 자르기 전 목표와 자른 목표가 다른 step). "한 번이라도 잘린 로봇의 비율"로 세면 29999가 걷기만 해도 발목 목표가 잘려 늘 100%가 되므로 시간의 비율로 센다. `limit_<관절 이름>_percent`: 같은 분모로, 그 관절의 목표가 잘린 step의 비율. 한 번도 잘리지 않은 관절은 키를 넣지 않는다. `joint_limit_speed_rad_s`: 잘린 step에 잘린 관절의 각속도 크기 가운데 로봇마다 가장 큰 값의 평균. 그런 로봇이 없으면 nan.
- `hard_landing_percent`: 신호가 켜진 뒤 `seconds`가 끝날 때까지, 한 발이라도 닿기 직전 step의 하강 속도가 2.0 m/s(DESIGN.md 13.2절 [제안])를 넘은 착지가 있던 로봇의 비율. `max_landing_speed_m_s`: 그 구간에서 로봇마다 가장 빠른 착지 속도의 평균. 속도는 `JumpLandingPenalty`처럼 `FeetLanding.last_falling_speed`를 `remember` 전에 읽는다. 시험이 자기 `FeetLanding`을 따로 가진다.
- `far`: `set_ball`로 정면 `far_distance`의 가운데(2.5 m)에 멈춘 공을 놓고(먼 공, 신호 1), `seconds` 동안 로봇과 공 사이의 거리가 줄어든 양(m). 공이 움직이지 않은 로봇만 평균한다.
- `pass`: `set_pass`로 `speed` 구간의 땅볼을 좌우 반반, 로봇 중심에서 `passing_reach`(1 m) 안으로 지나가게 하고, `seconds` 동안 로봇이 처음 자리에서 가장 멀리 벗어난 거리(m). 신호는 끝까지 0이어야 한다(시험이 확인하고, 켜지면 오류로 끝낸다).
- `cancel`: 짝수 번째 로봇은 지금의 절차 그대로(멈춘 공, 걷는 도중이나 공 0.45 m 안에서 끔). 홀수 번째 로봇은 `kind`, `speed`, `level`의 슛을 받고, 신호가 켜진 지 0.2초 뒤에 꺼진다 [제안]. 끄는 방법은 지금처럼 `command.set_goal_error`이다. `ball_inputs_after_cancel`은 꺼진 다음 step부터 끝까지 정책 입력의 공 칸(`policy_contract`의 `BALL_FRAMES`, `BALL_OLD`, `BALL_AGE`)에서 가장 큰 절댓값이고, 0이어야 한다.
- `landing`: 정면 6 m 목표를 주고, 처음 1초 뒤에 `command.walk_metrics.pop(모든 로봇)`으로 그때까지의 값을 버린 다음 `seconds`가 끝날 때 다시 `pop`해서 `landing_speed_m_s`, `landing_foot_yaw_deg`를 돌려준다. 키가 없으면(착지가 없었으면) nan.

Play 화면에는 골문을 그린다. `_debug_vis_impl`에서 지금의 목표 표시와 같은 `add_arrow`로 두 기둥(바닥에서 골문 높이까지)과 가로대를 그린다. 그리기만 하고 부딪히지 않는다(DESIGN.md 7.2절).

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
def test_terminal_lines():
    parse = TerminalGoalInput._parse
    assert parse(b"1 0 0") == (1.0, 0.0, 0.0)
    assert parse(b"c 0.8 0.2 0") == TypedBall((0.8, 0.2), 0.0)
    assert parse(b"C 2 0 0 -0.5 0") == TypedBall((2.0, 0.0), 0.0, (-0.5, 0.0))
    assert parse(b"s 0.2 0.6 5") == TypedShot(0.2, 0.6, 5.0, 4.0)
    assert parse(b"s 0.2 0.6 5 6") == TypedShot(0.2, 0.6, 5.0, 6.0)
    assert parse(b"s 1 2") is None and parse(b"k 1 0 0") is None

@pytest.mark.parametrize("test", ["stand", "landing", "clear", "far", "shots", "cancel", "pass"])
def test_each_test_runs_with_the_start_policy(test):
    """학습 전 정책으로도 각 시험이 오류 없이 돌고 약속한 키를 돌려준다."""
    result = evaluate(EvaluateConfig(start_policy=START_POLICY, test=test, num_envs=4, seconds=3.0, device="cpu"))
    assert EXPECTED_KEYS[test] <= set(result)
    # 비율과 개수는 늘 숫자이다. 시간, 속도, 각도는 그런 일이 한 번도 없었으면 nan이다.
    assert all(math.isfinite(float(result[key])) for key in result if key.endswith("_percent") or key in ("robots", "cancelled"))

def test_cancel_turns_ball_inputs_off():                            # Review Focus 3
    result = evaluate(EvaluateConfig(start_policy=START_POLICY, test="cancel", num_envs=4, seconds=3.0, device="cpu"))
    assert result["cancelled"] > 0 and result["ball_inputs_after_cancel"] == 0.0

def test_passing_ball_keeps_the_signal_off():
    """set_pass로 준 공은 로봇 옆을 지나가고 신호는 켜지지 않는다(가짜 세계나 실제 환경 중 고른다)."""

def test_typed_balls_are_refused_on_rough_terrain():
    with pytest.raises(ValueError, match="평지"):
        evaluate(EvaluateConfig(start_policy=START_POLICY, test="shots", terrain="rough", num_envs=4, seconds=1.0, device="cpu"))

def test_play_puts_the_goal_straight_behind_the_robot():
    cfg = inha_k1_goalkeeper_env_cfg(play=True).commands["motion"].keeper.sampling
    assert cfg.goal_yaw_spread == 0.0 and cfg.home_distance == (0.65, 0.65)
```

지금 있는 테스트 가운데 `kick`을 부르는 것은 `clear`로, `b"k ..."`를 넣는 것은 `b"c ..."`로 바꾼다(단언은 그대로).

- [ ] **Step 2: 실패를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_evaluate.py tests/test_goalkeeper_goal.py`
Expected: `TypedBall`이 없어서 실패.

- [ ] **Step 3: 구현한다**

- `start_policy`는 지금처럼 75차원 `model_29999.pt`를 옮겨서 쓰는 길이다(학습 전 기준값을 재는 데 쓴다).
- `shots`: 슛은 평가가 따로 만들지 않고 **학습과 같은 함수로 뽑는다.** `command.set_sampled_shot(kind, speed)`가 `set_shot`처럼 골문을 로봇 뒤에 두고, `shots.sample_shots`를 학습이 부르는 것과 같은 인자로 부른다: 그 로봇의 자리와 골문, `kind`, 도착 속도 `speed`, `t_on`은 `_typed_t_on`, 좌우 범위 배율은 고정한 단계의 `reach_scale`, `anywhere`는 False, 공 반지름, `sampling.shot`. 한 번 튀는 슛은 넣지 않는다. 걷어낼 방향, 목표가 공 뒤로 떨어진 거리, 취소 없음은 `set_shot`과 같다. 평가는 도착 속도만 `speed` 구간에서 고르게 뽑는다. 그러면 좌우는 신호가 켜진 뒤 남는 시간으로 계산한 막을 수 있는 범위(DESIGN.md 7.4절) 안이고, 방향(정면에서 35도 안), 거리, 통과 높이, 골문 안인지도 학습과 같다. 좌우 성공률은 `set_sampled_shot`이 돌려준 좌우의 부호로 나눈다(학습의 슛은 좌우가 반반이다).
  - 단계는 `progress.pin(level - 1, {그 종류: speed[1]})`으로 고정한다(`level_index`를 직접 쓰지 않는다). `--level`이 1부터 마지막 단계까지가 아니면 `ValueError`로 끝낸다.
  - `--speed`는 0보다 크고 앞의 값이 뒤의 값보다 크지 않아야 하고, 앞의 값이 그 종류에서 학습이 만드는 가장 느린 슛(`KeeperProgressCfg.cap_slowest`: 땅볼 0.5, 중간과 높은 공 3.0 m/s)보다 느리면 그 값을 알려 주는 `ValueError`로 끝낸다. 이 검사는 `shots`, `cancel`, `pass`가 함께 쓰는 한 곳에 둔다(`pass`는 땅볼의 값).
  - 지금의 `_draw_shots`가 좌우, 거리, 높이를 직접 만드는 부분과 그 검사(`test_evaluation_shots_go_into_the_goal_within_reach`)는 없앤다.
- 직접 주는 공과 슛(`mdp/keeper_typed.py`)은 평지에서만 받는다. `clear`, `far`, `shots`, `cancel`, `pass`를 `--terrain rough`로 부르면 "평지에서만"이라는 말이 들어간 `ValueError`로 끝낸다.
- Play 설정(`play=True`)에서는 골문을 로봇의 바로 뒤에 놓는다: `KeeperSamplingCfg(goal_yaw_spread=0.0, home_distance=(0.65, 0.65))`(범위의 가운데, DESIGN.md 15장). 평가(`--condition train`)는 학습과 같은 무작위이다.
- `set_pass`는 `set_shot`의 땅볼과 같은 자리와 속도를 만들되 `keeper.pass_by`로 놓는다(이벤트가 아니다). 로봇은 0 0 0을 받은 채 서 있다.
- 나머지(`arrive`, `switch`, `stop`, `push`, `stand`, `straight`)는 지금 그대로 둔다. `_kick`은 `_clear`로 이름만 바꾼다. `ball_speed`도 그대로 둔다(`clear`와 `cancel`의 구르는 공).
- 주의: `_Trial.step`은 정책만 `torch.inference_mode()`에서 부르고 환경은 그 밖에서 돈다. 새 시험도 그렇게 한다. 환경의 step을 `inference_mode` 안에서 돌린 뒤 그 밖에서 `set_ball`이나 `reset`을 부르면 제자리 쓰기에서 오류가 난다.

- [ ] **Step 4: 통과를 확인한다**

Run: `.venv/bin/python -m pytest -q tests/test_goalkeeper_evaluate.py tests/test_goalkeeper_goal.py`, 그다음 전체 `.venv/bin/python -m pytest -q tests`
Expected: 실패 0(전체는 약 5~6분).

Play 화면은 이 작업에서 볼 수 없다(사람이 확인한다). 대신 화면 없이 확인한다: `play=True` 환경을 만들어 `TerminalGoalInput._parse`가 돌려준 `TypedBall`과 `TypedShot`을 `_apply_typed`에 넣고 몇 step 돌려 공이 놓이고 굴러오는지 보고, `_debug_vis_impl`을 기록만 하는 가짜 visualizer로 불러 기둥 둘과 가로대가 그려지는지 테스트로 남긴다.

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인한다**

---

### Task 14: README, 내보내기, 전체 검사

**Files:**
- Create: `src/goalkeeper_mjlab/tasks/goalkeeper/README.md`, `export_torchscript.py`
- Test: 전체 suite

- [ ] **Step 1: `export_torchscript.py`를 복사한다**

`../inha_mjlab/export_torchscript.py`를 복사하고 import를 `goalkeeper_mjlab`으로 바꾼다. 확인에 쓸 checkpoint는 학습을 1번만 돌려 만든다. 만든 run 폴더와 내보낸 파일은 확인한 뒤 지운다(그 폴더만).

Run:

```bash
PYTHONPATH=src .venv/bin/train Mjlab-Goalkeeper-INHA-K1 --gpu-ids None --env.scene.num-envs 16 --agent.max-iterations 1
OUT=$(mktemp -d); PYTHONPATH=src .venv/bin/python export_torchscript.py logs/rsl_rl/inha_k1_goalkeeper/<방금 만든 폴더>/model_0.pt --output $OUT/goalkeeper_policy.pt && .venv/bin/python -c "import sys, torch; m=torch.jit.load(sys.argv[1]); print(m(torch.zeros(1,542)).shape)" $OUT/goalkeeper_policy.pt
```

Expected: `torch.Size([1, 21])`. 같은 입력을 runner의 정책과 내보낸 정책에 넣어 출력이 같은지도 확인해서 보고에 적는다(최대 차이).

- [ ] **Step 2: README를 쓴다**

`../inha_mjlab/src/inha_mjlab/tasks/walk_kick_v3/README.md`의 구성을 따른다. 들어갈 것: 무엇을 하는 태스크인지 세 줄, 아래 명령들, 입력 542개와 출력 21개의 표(`policy_contract.py`와 같은 순서), 배포가 지켜야 할 규칙(DESIGN.md 5.4절), tensorboard에서 볼 값과 그 뜻(DESIGN.md 9.3절), Play 입력(`x y theta`, `c ...`, `s ...`), 평가의 `--test` 목록과 돌려주는 키(Task 13의 표), "알고 싶은 것 → 파일" 표, "학습 전 기준" 표(Step 4).

```bash
# 학습 (서버). 시작 정책은 패키지 안의 model_29999.pt이다
train Mjlab-Goalkeeper-INHA-K1
# 키퍼를 켜는 구간 바꾸기
train Mjlab-Goalkeeper-INHA-K1 --env.commands.motion.schedule.keeper-window '(1000, 2500)'
# 높이 벌점 올리기 (낮아질 때. 숫자는 예이다. 기본은 -40)
train Mjlab-Goalkeeper-INHA-K1 --env.rewards.base-height.weight -80
# 이어서 학습 (가장 최근 run의 가장 큰 번호 checkpoint에서)
train Mjlab-Goalkeeper-INHA-K1 --agent.resume True
# 고른 run과 checkpoint에서 이어서 학습
train Mjlab-Goalkeeper-INHA-K1 --agent.resume True --agent.load-run '<run 폴더>' --agent.load-checkpoint 'model_5000.pt'
# 보기
play Mjlab-Goalkeeper-INHA-K1 --agent trained --checkpoint-file /absolute/path/to/model.pt --device cuda:0
# 평가
python -m goalkeeper_mjlab.tasks.goalkeeper.evaluate --checkpoint /path/to/model.pt --test shots --kind ground --speed 2.5 4.5 --device cuda:0
python -m goalkeeper_mjlab.tasks.goalkeeper.evaluate --checkpoint /path/to/model.pt --test stand --condition play --device cuda:0
# 내보내기
python export_torchscript.py /path/to/model.pt --output /path/to/goalkeeper_policy.pt
```

CLI 옵션의 정확한 철자는 `PYTHONPATH=src .venv/bin/train Mjlab-Goalkeeper-INHA-K1 --help`로 확인해서 적는다(위 옵션 하나하나). README에 함께 적을 것:

- 이 Mac에서는 `.venv`의 `.pth`가 숨김 처리되어 pytest가 아닌 명령 앞에 `PYTHONPATH=src`를 붙여야 한다. 서버에서는 필요 없다.
- `model_before_jump.pt`: 6단계(점프)에 처음 들어간 뒤의 첫 저장 때 한 번 남는다(최대 100번의 6단계 학습이 들어 있을 수 있다). `--agent.resume True`는 번호가 붙은 checkpoint만 고르므로, 이 파일에서 이어 하려면 `--agent.load-checkpoint model_before_jump.pt`로 직접 준다.
- tensorboard의 값: `Metrics/motion/`의 `stand_height_m`, `stand_yaw_rate_deg_s`(좌우 흔들림 포함), `stand_yaw_drift_deg_s`(한쪽으로 돈 속도. 멈추는 동안 돈 것과 외란이 들어가므로 추세만 본다. 정확한 값은 `--test stand --condition play`), `landing_speed_m_s`, `landing_foot_yaw_deg`, `restarts`, `keeper_share`, `keeper_level`, `cap_ground`, `cap_mid`, `cap_high`, `success/<종류>_<left|right>`. 잰 것이 없는 iteration에는 점이 없다.
- 29999는 학습 조건에서 Play보다 낮게 선다(Step 4의 표). `stand_height_m`은 0.54가 아니라 그 값에서 시작한다.

- [ ] **Step 3: 전체 검사를 돌린다**

Run: `.venv/bin/python -m pytest -q tests` (한 프로세스, 약 5~6분), 그다음 `.venv/bin/ruff check src tests`
Expected: 실패 0, ruff 통과.

- [ ] **Step 4: 학습 전 기준값을 잰다 (DESIGN.md의 M0)**

옮긴 29999를 새 환경에서 잰다. 숫자는 README의 "학습 전 기준" 표에 조건(play, train)별로 적는다(약 10~15분, 시험마다 따로 프로세스를 띄워 동시에).

```bash
P=.venv/bin/python; E="env PYTHONPATH=src $P -m goalkeeper_mjlab.tasks.goalkeeper.evaluate --start-policy src/goalkeeper_mjlab/tasks/goalkeeper/checkpoints/model_29999.pt --device cpu --num-envs 32"
($E --test stand --condition play & $E --test stand --condition train & $E --test landing --condition play & $E --test landing --condition train & wait)
($E --test straight --condition play & $E --test arrive --condition play --side-goal-m 0.5 & $E --test arrive --condition play --side-goal-m 1.0 & $E --test stop --condition play & wait)
```

Expected: `--condition play`에서 서 있는 높이가 53~54 cm(DESIGN.md 13.1절의 29999 값)이고, 착지 속도와 발 각도가 13.1절의 29999 값과 비슷하다. play 조건의 높이가 50 cm 아래이면 변환이나 게인이 잘못된 것이므로 멈추고 원인을 찾는다. `--condition train`에서는 더 낮게 나온다: controller가 학습 환경에서 직접 잰 값은 48.3~48.7 cm였다(관측 잡음, 지연, 시작 상태의 영향). 이 차이는 멈출 이유가 아니고, 두 값을 모두 표에 적는다.

옆으로 0.5 m, 1.0 m 가는 시간(`arrival_s`)도 위 명령에서 나온다. 이 시간에는 멈추는 시간이 들어 있으므로, 거리 / 시간은 옆걸음 속도보다 작게 나온다는 것을 함께 적는다. 이 값과 `ShotCfg.side_speed`(지금 0.5 m/s, 재지 않은 값)를 나란히 보고에 적는다. 값은 바꾸지 않는다(사용자가 정한다).

- [ ] **Step 5: `git status --short`로 바뀐 파일을 확인하고, 사용자에게 넘길 것을 보고에 적는다**

M2(서버에서 학습)와 M3(6단계)는 사용자가 돌린다. 넘길 것: README의 학습 명령, tensorboard에서 볼 값, Step 4의 기준값.
