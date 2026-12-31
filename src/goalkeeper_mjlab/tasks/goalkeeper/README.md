# K1 Goalkeeper

걷기와 골키퍼 동작을 정책 하나로 하는 20관절 K1 정책입니다. `position_walk`의 `model_29999.pt`에서 시작해
한 번의 run으로 학습하고, BT가 주는 신호 0/1로 두 동작을 나눕니다.

- **신호 0:** 지시한 위치로 걷고 `0 0 0`이면 멈춥니다. 공은 보지 않습니다.
- **신호 1:** 공을 막고, 골대 근처에 남은 공을 걷어냅니다.

값과 이유는 [`docs/DESIGN.md`](../../../../docs/DESIGN.md)에 있습니다.

## 실행

### 서버 설치

**새 환경을 만들지 말고 `inha_mjlab`을 돌리던 conda 환경에 얹습니다.** 두 저장소의 mjlab 고정 버전이 같습니다. 이 저장소만
따로 설치하면 서버 드라이버(CUDA 12.8)가 읽지 못하는 torch가 깔릴 수 있습니다(`inha_mjlab/mjlab_setup.sh`의 설명).

```bash
conda activate inha_mjlab
python -m pip install --no-deps -e .
```

본 학습 전에 20번만 돌려 봅니다. 기본 설정은 1500번까지 걷기만 하므로, 키퍼 코드의 문제는 몇 시간 뒤에야 드러납니다.
이 명령은 처음부터 키퍼 episode를 켭니다.

```bash
train Mjlab-Goalkeeper-INHA-K1 --agent.max-iterations 20 --env.commands.motion.schedule.keeper-window '(-2, -1)'
```

### 학습

```bash
# 학습 (서버). 시작 정책은 패키지 안의 model_29999.pt이다
train Mjlab-Goalkeeper-INHA-K1
# 키퍼를 켜는 구간 바꾸기 (기본은 '(1500, 3000)'. 따옴표로 묶어 값 하나로 준다)
train Mjlab-Goalkeeper-INHA-K1 --env.commands.motion.schedule.keeper-window '(1000, 2500)'
# 높이 벌점 올리기 (낮아질 때. 숫자는 예이다. 기본은 -40)
train Mjlab-Goalkeeper-INHA-K1 --env.rewards.base-height.weight -80
```

- 처음 1500번은 걷기만 하고, 3000번까지 키퍼 episode를 50%로 늘립니다. 공의 종류(1~6단계)와 슛의 속도 상한
  (8 m/s까지)은 끝난 이벤트의 성공률에 따라 저절로 오릅니다.
- 로그와 checkpoint는 `logs/rsl_rl/inha_k1_goalkeeper/<run 폴더>/`에 남습니다. checkpoint는 100번마다 저장됩니다.
- 다른 `position_walk` 정책에서 시작하려면 `--agent.init-walk-policy <model_*.pt>`를 줍니다.
- GPU는 하나만 씁니다(기본값 0번). 단계와 속도 상한은 학습 프로세스마다 따로 세고 서로 맞추는 코드가 없습니다.
  여러 GPU로는 돌려 보지 않았습니다.

### 이어서 학습

```bash
# 이어서 학습 (가장 최근 run의 가장 큰 번호 checkpoint에서)
train Mjlab-Goalkeeper-INHA-K1 --agent.resume True
# 고른 run과 checkpoint에서 이어서 학습
train Mjlab-Goalkeeper-INHA-K1 --agent.resume True --agent.load-run '<run 폴더>' --agent.load-checkpoint 'model_5000.pt'
```

- checkpoint에 단계와 속도 상한 세 개가 들어 있어 그대로 이어집니다. 성공률을 세던 이벤트는 처음부터 다시 셉니다.
- **`model_before_jump.pt`:** 6단계(점프)에 처음 들어간 뒤의 첫 저장 때 run 폴더에 한 번 남습니다. 저장이 100번마다여서
  6단계 학습이 최대 100번 들어 있을 수 있습니다. 6단계 정책의 착지가 기준을 넘으면 이 정책을 씁니다. 이미 6단계인
  checkpoint에서 이어 한 run에는 남지 않습니다.
- `--agent.resume True`는 번호가 붙은 checkpoint(`model_<번호>.pt`)만 고릅니다. `model_before_jump.pt`에서 이어 하려면
  직접 줍니다.

```bash
train Mjlab-Goalkeeper-INHA-K1 --agent.resume True --agent.load-run '<run 폴더>' --agent.load-checkpoint model_before_jump.pt
```

### 보기 (Play)

```bash
play Mjlab-Goalkeeper-INHA-K1 --agent trained --checkpoint-file /absolute/path/to/model.pt --device cuda:0
```

평지에서 랜덤화 없이 로봇 한 대가 입력을 기다립니다. 터미널에 로봇 기준으로 입력하고 Enter를 누릅니다.

```text
4 0 0              앞으로 4 m 걷기 (x y theta)
0 0 0              멈추기
c 1 0 0            앞 1 m에 공을 놓고 앞으로 걷어내기 (c bx by theta)
c 1 0.3 0.8        (1, 0.3) m의 공을 왼쪽 앞으로 걷어내기
c 1.4 0 0 -0.4 0   로봇 쪽으로 0.4 m/s로 굴러오는 공 (c bx by theta vx vy)
c 2.5 0 0          먼 공. 나가지 않고 기다리는 것이 맞다
s 0.2 0 2          왼쪽 0.2 m를 2 m/s로 지나는 땅볼 슛 (s dy z v)
s -0.3 0.6 5       오른쪽 0.3 m, 높이 0.6 m를 5 m/s로 지나는 중간 슛
s 0.2 1.0 5 3      3 m 앞에서 출발하는 높은 슛 (s dy z v D)
```

- `c`는 신호가 바로 1이 되고, `s`는 학습과 같은 규칙으로 신호가 켜집니다. 그때까지 로봇은 서 있습니다.
- **`c`의 공이 1.5 m보다 멀면 먼 공입니다.** 정책은 먼 공에 나가지 않도록 배우고, 신호는 2~4초 뒤 꺼집니다.
- 슛의 `z`가 0.3 m보다 낮으면 땅볼, 0.9 m 이상이면 높은 슛입니다. `D`를 생략하면 4 m 앞에서 출발합니다.
- 공이나 슛을 줄 때마다 로봇 바로 뒤(골라인까지 0.65 m)에 골문을 다시 놓습니다.
- 빨간 점은 목표, 화살표는 목표 방향(신호 1이면 걷어낼 방향), 흰 선은 골문입니다.

### 평가와 내보내기

```bash
python -m goalkeeper_mjlab.tasks.goalkeeper.evaluate --checkpoint /path/to/model.pt --test shots --kind ground --speed 2.5 4.5 --device cuda:0
python -m goalkeeper_mjlab.tasks.goalkeeper.evaluate --checkpoint /path/to/model.pt --test stand --condition play --device cuda:0
python export_torchscript.py /path/to/model.pt --output /path/to/goalkeeper_policy.pt
```

내보낸 정책은 입력 `(batch, 542)`, 출력 `(batch, 21)`입니다. `--output`을 생략하면 checkpoint 옆의 `exported/`에 씁니다.

### 이 Mac에서

이 Mac에서는 `.venv`의 `.pth`가 숨김 처리되어, pytest가 아닌 명령 앞에 `PYTHONPATH=src`를 붙여야 합니다.
서버에서는 필요 없습니다. 짧게 동작만 확인할 때:

```bash
PYTHONPATH=src .venv/bin/train Mjlab-Goalkeeper-INHA-K1 --gpu-ids None --env.scene.num-envs 16 --agent.max-iterations 1
```

## 정책 입출력

배포 코드도 이 순서로 입력을 만들어야 합니다. 순서는 `config/k1/policy_contract.py`와 같습니다.

### 입력 542개

자리는 0부터 셉니다. "x 10프레임"은 최근 10 step(0.2초)이고, 블록 안에서 오래된 프레임이 앞, 지금 프레임이 맨 뒤입니다.

| 자리 | 입력 | 개수 | 비고 |
|---:|---|---:|---|
| 0 | 걸음 박자(Hz) | 1 | 정책이 고른 값. 도착하면 0(신호 0에서만) |
| 1~2 | 걸음 위상(cos, sin) | 2 | |
| 3~32 | 중력 방향 x 10프레임 | 30 | |
| 33~62 | 몸통 각속도 x 10프레임 | 30 | rad/s |
| 63~262 | 관절 각도 x 10프레임 | 200 | 기본 자세에서 벗어난 각도(rad) |
| 263~282 | 관절 속도(지금) | 20 | rad/s |
| 283~482 | 직전 관절 출력 x 10프레임 | 200 | 박자 출력은 넣지 않음 |
| 483~485 | 목표 오차 x, y, θ | 3 | 도착하면 `0 0 0`(신호 0에서만). 거리는 3 m에서 자름 |
| 486~495 | 신호 x 10프레임 | 10 | 0 또는 1 |
| 496~525 | 공 x, y, z x 10프레임 | 30 | 최근 10 step |
| 526~540 | 공 x, y, z x 옛 시점 5개 | 15 | 50, 40, 30, 22, 15 step 전. 오래된 것이 앞 |
| 541 | 공을 마지막으로 본 뒤 지난 시간(초) | 1 | 1.0에서 자름 |

- 앞 486개는 v3와 배치가 같습니다. 그 뒤 56개(신호 10, 공 46)는 크기를 자동으로 맞추지 않고 값을 그대로 씁니다.
- 공 좌표는 로봇 기준 미터 값입니다. 원점은 몸통 중심을 바닥에 내린 점, x는 앞, y는 왼쪽, z는 바닥에서 공 중심까지의
  높이입니다. 수평 거리는 6 m에서 자릅니다(방향과 높이는 유지).
- 각 시점의 값은 그때 들고 있던 가장 최근 검출값입니다. 검출이 없는 동안은 직전 값을 유지하고, 공을 처음 본 시각보다
  앞선 시점은 가장 오래된 검출값으로 채웁니다.

### 출력 21개

| 자리 | 출력 | 개수 | 쓰는 방법 |
|---:|---|---:|---|
| 0~19 | 관절(팔 8, 다리 12) | 20 | `관절 목표 = 로봇별 기본 자세 + 출력`. 출력은 ±2.0 rad로 자름 |
| 20 | 걸음 박자 | 1 | `1.5 + 출력`을 1.0~2.0 Hz로 자름 |

관절 순서(`WALK_JOINT_ORDER`)는 왼팔, 오른팔, 왼다리, 오른다리입니다. 팔은 `Shoulder_Pitch, Shoulder_Roll, Elbow_Pitch,
Elbow_Yaw`, 다리는 `Hip_Pitch, Hip_Roll, Hip_Yaw, Knee_Pitch, Ankle_Pitch, Ankle_Roll`입니다. 머리 2관절은 없습니다.

### 배포가 지켜야 할 규칙

1. 신호 0이면 공 입력 46개(좌표 45 + 지난 시간 1)는 0입니다.
2. 신호 0일 때도 공 좌표를 1초치 기록합니다. 그래야 신호가 켜지는 순간 공의 속도를 압니다.
3. 신호 1이면 목표 x, y는 공 뒤(걷어낼 방향의 반대쪽) 0.35 m, θ는 걷어낼 방향입니다.
4. 모터에 보내는 관절 목표는 관절 범위의 90% 안으로 자릅니다.
5. **신호 1이면 도착 처리를 하지 않습니다.** 목표에 닿아도 목표 오차, 걸음 박자, 걸음 위상을 0으로 덮어쓰지 않습니다.
   정책은 신호 1에서 0으로 덮인 입력을 본 적이 없습니다.

목표 필터와 도착 기준(`mdp/goal_tracking.py`), 관절 목표와 걸음 박자(`mdp/actions.py`)의 계산은 v3와 같습니다.
배포 task(`booster_deploy`)는 아직 없습니다(DESIGN.md의 M4).

## 평가

`--start-policy <model_29999.pt>`를 `--checkpoint` 대신 주면 학습 전 정책을 잽니다. `--condition play`는 배포와 같은
기본 로봇이고, `--condition train`(기본)은 학습과 같은 랜덤화와 외란을 켭니다(관절 오차는 처음부터 최종 크기).
기본값은 로봇 64대, 12초, seed 1, CPU입니다.

| `--test` | 시험 |
|---|---|
| `arrive` | 0.3~5 m 목표까지 걸어가 멈춥니다. `--side-goal-m 0.5`를 주면 모든 로봇이 왼쪽 0.5 m 목표만 받습니다(옆걸음 시간). |
| `switch` | 1~2초마다 아무 방향으로나 목표를 바꿉니다. |
| `stop` | 걷는 중에 `0 0 0`을 줍니다. |
| `push` | `switch`를 하면서 3초마다 1.1 m/s로 밉니다. |
| `stand` | 목표에 도착한 뒤 계속 서 있습니다. `--condition play`로 씁니다. |
| `straight` | 정면 6 m 목표로 3초 동안 곧게 걷습니다(1~3초 구간을 잼). `--condition play`로 씁니다. |
| `landing` | 정면 6 m 목표로 걷는 동안의 착지를 잽니다. tensorboard의 `landing_*`과 같은 방법입니다. |
| `clear` | 학습과 같은 가까운 공(로봇에서 0.4~1.5 m, 골라인 앞)을 골대 바깥쪽으로 걷어냅니다. `--ball-speed 0.4`를 주면 공이 구릅니다(학습은 0.5 m/s까지). |
| `far` | 정면 2.5 m에 멈춘 먼 공을 줍니다. 나가지 않고 기다리는지 봅니다. |
| `shots` | `--kind ground\|mid\|high`, `--speed <느린 쪽> <빠른 쪽>`, `--level 1~6`의 슛을 로봇마다 하나씩 줍니다. |
| `pass` | 신호 0인 채로 로봇 옆을 지나가는 땅볼을 줍니다. |
| `cancel` | 걷어내러 가는 도중이나 슛의 신호가 켜진 0.2초 뒤에 신호를 끕니다. |

- 슛은 학습과 같은 함수로 뽑고, 평가는 도착 속도만 `--speed` 구간에서 고르게 뽑습니다. 골문 안 아무 곳으로 오는 슛,
  한 번 튀는 슛, 걷는 중의 슛은 없습니다. 중간 슛과 높은 슛은 3 m/s부터, 땅볼은 0.5 m/s부터입니다(더 느리면 오류).
- 공과 슛을 주는 시험(`clear`, `far`, `shots`, `pass`, `cancel`)은 평지에서만 됩니다.
- 골문은 `--condition play`에서 로봇 바로 뒤에, `--condition train`에서 학습처럼 무작위로 놓습니다.

모든 시험이 `robots`와 `fallen_percent`를 돌려줍니다. `_percent`는 비율(0~100)이고, 아래에 따로 적지 않은 것은 모든
로봇 가운데의 비율입니다. `robots`, `reached`, `cancelled`는 로봇 수이고, 나머지는 넘어지지 않은 로봇의 평균입니다(잰 것이 없으면 nan).

| 시험 | 돌려주는 값 |
|---|---|
| `arrive` | `reached`, `arrival_s`, `restarts`, `final_distance_m`, `final_heading_rad` |
| `switch`, `push` | `walking_speed_mps` |
| `stop` | `slide_m`, `came_back_m` |
| `stand` | `turning_deg_per_s`, `restarts`, `feet_width_cm`, `height_cm`, `knee_deg` |
| `straight` | `heading_deg`, `twist_deg_per_s`, `side_max_cm`, `walked_m` |
| `landing` | `landing_speed_m_s`, `landing_foot_yaw_deg` |
| `clear` | `success_percent`, `kicked_percent`, `wrong_touch_percent`, `time_to_kick_s`, `angle_error_deg`, `ball_speed_mps` |
| `far` | `approached_m` |
| `shots` | `conceded_percent`, `cleared_percent`, `clear_time_s`, `direct_percent`, `trap_percent`, `block_only_percent`, `left_success_percent`, `right_success_percent`, `joint_limit_percent`, `joint_limit_speed_rad_s`, `hard_landing_percent`, `max_landing_speed_m_s`, 목표가 잘린 관절마다 `limit_<관절 이름>_percent` |
| `pass` | `moved_m` |
| `cancel` | `cancelled`, `ball_inputs_after_cancel` |

- `arrival_s`는 도착 판단이 난 때까지의 시간이라 멈추는 시간이 들어 있습니다.
- `joint_limit_percent`와 `limit_<관절 이름>_percent`는 로봇의 비율이 아니라 신호가 1인 로봇-step 가운데 관절 목표가
  90% 범위에서 잘린 step의 비율입니다.
- `left_success_percent`, `right_success_percent`는 그쪽으로 슛을 받은 로봇 가운데 실점하지 않고 넘어지지 않은 비율입니다.
- `hard_landing_percent`는 닿기 직전 하강 속도가 2.0 m/s를 넘는 착지가 있던 로봇의 비율입니다.
- `ball_inputs_after_cancel`은 신호를 끈 뒤 공 입력 46개의 가장 큰 절댓값입니다. 0이어야 합니다.

### 학습 전 기준

옮긴 `model_29999.pt`를 이 환경에서 잰 값입니다(2026-12-31, CPU, 평지, seed 1). 통과 기준이 아니라 학습한 정책과 비교할
출발점입니다. 아래 명령에서 `--test`, `--condition`, `--side-goal-m`만 바꿔 쟀습니다.

```bash
python -m goalkeeper_mjlab.tasks.goalkeeper.evaluate --start-policy src/goalkeeper_mjlab/tasks/goalkeeper/checkpoints/model_29999.pt --device cpu --num-envs 32 --test stand --condition play
```

| 시험 | 조건 | 로봇 | 초 | 결과 |
|---|---|---:|---:|---|
| `stand` | play | 32 | 12 | 높이 52.9 cm, 무릎 35.6도, 회전 0.40도/초, 다시 걷기 0, 발 너비 19.7 cm, 넘어짐 0% |
| `stand` | train | 32 | 12 | 높이 47.3 cm, 무릎 72.2도, 회전 10.2도/초, 다시 걷기 2.45, 발 너비 20.4 cm, 넘어짐 3.1%(1대) |
| `landing` | play | 32 | 12 | 착지 속도 0.81 m/s, 발 각도 2.7도, 넘어짐 0% |
| `landing` | train | 32 | 12 | 착지 속도 0.57 m/s, 발 각도 4.7도, 넘어짐 3.1%(1대) |
| `straight` | play | 32 | 3 | 몸이 돌아간 각도 -1.9도, 비틀림 97.1도/초, 옆으로 휜 거리 3.3 cm, 걸은 거리 3.99 m |
| `arrive --side-goal-m 0.5` | play | 32 | 12 | 32대 도착, `arrival_s` 0.96초, 멈춘 자리의 오차 8.7 cm |
| `arrive --side-goal-m 1.0` | play | 32 | 12 | 32대 도착, `arrival_s` 1.54초, 멈춘 자리의 오차 7.6 cm |
| `stop` | play | 32 | 12 | 밀린 거리 0.61 m, 되돌아온 거리 0.00 m |

- **29999는 학습 조건에서 Play보다 낮게 섭니다**(52.9 → 47.3 cm, 무릎을 더 굽힘). 같은 정책이 play에서는 52.9 cm로
  서므로 변환이나 게인의 문제가 아닙니다. train은 랜덤화, 센서 잡음, 외란, 무작위 시작 상태가 켜진 조건입니다.
- 평가의 train 조건은 관절 오차가 처음부터 최종 크기입니다. 학습은 관절 오차 0에서 시작하므로, 같은 두 시험을 관절
  오차 0으로 따로 쟀습니다(평가에 이 옵션은 없음. 로봇 32대, 12초): 높이 48.3 cm, 착지 속도 0.53 m/s, 발 각도 3.9도,
  넘어짐 0%.
- DESIGN.md 13.1절에 적힌 29999의 지난 값은 서 있는 높이 53.8 cm, 착지 속도 0.71 m/s(지연 24 ms, 1.5 m/s 직진),
  발 각도 3~4도, 정지 회전 0.28도/초, 몸통 비틀림 93도/초입니다. 착지 속도는 play의 0.81 m/s가 14% 높습니다. 재는 방법과
  조건이 다르고, 차이의 원인은 재지 않았습니다. 나머지는 play의 값과 가깝습니다.
- `stand`의 높이는 1 m를 걸어가 도착한 뒤의 자세입니다. play에서 걷지 않고 `0 0 0`으로만 5초 서 있게 따로 재면
  53.8 cm(무릎 29.1도)로 DESIGN.md의 값과 같습니다.
- **옆걸음:** 왼쪽 0.5 m에 0.96초, 1.0 m에 1.54초입니다. 멈추는 시간이 들어 있으므로 거리 / 시간(0.52, 0.65 m/s)은
  실제 옆걸음 속도보다 작습니다. 슛의 좌우 범위가 쓰는 `ShotCfg.side_speed`(`mdp/shots.py`)는 0.5 m/s이고 재지 않은
  값입니다. 바꾸지 않았습니다.

## 학습 중에 볼 것

tensorboard의 `Metrics/motion/` 아래에 남습니다.

| 로그 | 뜻 | 볼 것 |
|---|---|---|
| `stand_height_m` | 서 있을 때 발밑 땅에서 잰 몸통 높이(m) | 0.54가 아니라 0.48 근처에서 시작합니다(아래 설명). 더 내려가면 `base-height.weight`를 올립니다 |
| `stand_yaw_rate_deg_s` | 서 있을 때 몸통 yaw 각속도 크기의 평균(도/초) | 좌우 흔들림까지 들어갑니다. 29999는 학습 조건에서 10~27(DESIGN.md 9.3절) |
| `stand_yaw_drift_deg_s` | 서 있는 동안 한쪽으로 돈 속도(도/초) | 멈추는 동안 돈 것과 외란이 들어가므로 추세만 봅니다. 정확한 값은 `--test stand --condition play` |
| `landing_speed_m_s` | 걸음의 착지에서 발이 닿기 직전의 하강 속도(m/s) | 29999는 학습 조건의 직진에서 0.53~0.57(위 "학습 전 기준"). 오르면 세게 딛는 중 |
| `landing_foot_yaw_deg` | 착지 때 발이 몸통에서 돌아가 있는 각도의 크기(도) | 29999는 학습 조건의 직진에서 3.9~4.7. 오르면 발을 돌려 딛는 중 |
| `restarts` | 도착해서 선 뒤 새 목표 없이 다시 걷기 시작한 횟수 | |
| `keeper_share` | 새 episode가 키퍼 episode일 확률 | 1500번까지 0, 3000번에 0.5 |
| `keeper_level` | 공의 종류 단계(1~6) | 내려가지 않습니다 |
| `cap_ground`, `cap_mid`, `cap_high` | 땅볼, 중간, 높은 슛의 속도 상한(m/s) | 1.5 / 3.5 / 3.5에서 0.5씩 8.0까지. 내려가지 않고, 못 넘으면 그 속도에 머뭅니다 |
| `success/<종류>_<left\|right>` | 가장 최근에 계산한 종류별, 좌우별 성공률. 종류는 `near`, `far`, `ground`, `mid`, `high` | 아직 계산한 적이 없으면 0 |
| `events`, `clears`, `saves`, `traps`, `conceded`, `wrong_touches` | episode 하나에서 시작한 이벤트, 걷어냄, 막음, 발 앞에 멈춤, 실점, 잘못 건드림의 횟수 | |
| `goals`, `settle_goals`, `settle_reached`, `switched_while_walking`, `stop_slide_m` | 받은 걷기 목표, 그 가운데 도착할 때까지 유지된 목표와 도착한 횟수, 걷는 중에 바뀐 목표의 횟수, `0 0 0` 뒤 밀린 거리(m) | v3와 같습니다 |
| `events_cancelled`, `events_ball_out` | 무작위로 취소된 이벤트, 공이 지형 칸 밖으로 나가 끝난 이벤트의 횟수 | |

- 걷기 지표 다섯(`stand_*`, `landing_*`)은 잰 것이 없는 iteration에는 점이 없습니다. 신호가 1인 동안은 재지 않습니다.
- **`stand_height_m`의 출발점:** 29999는 학습 조건에서 Play(52.9 cm)보다 낮게 섭니다. 위 "학습 전 기준"에서 관절 오차
  0이면 48.3 cm, 관절 오차가 최종 크기이면 47.3 cm입니다. 관절 오차는 처음 500번 동안 오르므로, 그동안 1 cm쯤
  내려가는 것은 정책이 그대로여도 생깁니다.
- 단계는 1 → 2, 2 → 3, 5 → 6이 이벤트 5000개의 성공률(전체 70%, 좌우 각각 60%)로, 3 → 4가 땅볼 상한 4.5 m/s로,
  4 → 5가 땅볼과 중간 슛의 상한 6.0 m/s로 넘어갑니다.

## 파일

| 알고 싶은 것 | 파일 |
|---|---|
| 무엇에 점수를 주는가 | `config/k1/reward_cfgs.py` → `mdp/rewards_keeper.py`, `rewards_goal.py`, `rewards_body.py`, `rewards_feet.py` |
| **공의 종류 여섯 단계와 속도 상한** | `mdp/keeper_levels.py` |
| 어떤 공과 슛을 주는가 | `mdp/keeper_sampling.py`, `mdp/shots.py` |
| 신호를 언제 켜고 끄는가 | `mdp/keeper_signal.py` |
| 막음, 걷어냄, 실점을 어떻게 판정하는가 | `mdp/keeper_tracking.py`, `mdp/keeper_success.py`, `mdp/shots.py` |
| 정책이 보는 공 좌표의 잡음, 지연, 놓침 | `mdp/ball_sight.py` |
| 키퍼 episode의 차례(골문, 이벤트, 사이의 걷기) | `mdp/keeper_episode.py` |
| Play 입력과 평가가 주는 공과 슛 | `mdp/goal_input.py`, `mdp/keeper_typed.py` |
| 걷기 목표를 어떻게 주는가 | `mdp/goal_sampling.py`, `mdp/goal_command.py` |
| 키퍼 비율과 관절 오차의 시간표 | `mdp/curriculum.py` |
| 학습 중에 기록하는 걷기 지표 | `mdp/metrics.py` |
| 정책이 무엇을 보는가 | `config/k1/observation_cfgs.py`, `policy_contract.py` |
| 29999에서 시작하고 이어 하는 법 | `config/k1/start_policy.py`, `runner.py`, `rl_cfg.py` |
| 랜덤화, 외란, 지형 | `config/k1/event_cfgs.py`, `terrain_cfgs.py` |
| 로봇, 모터, 공의 물성 | `robots/k1/goalkeeper.py` |

## 검사

```bash
.venv/bin/python -m pytest -q tests
.venv/bin/ruff check src tests export_torchscript.py
```
