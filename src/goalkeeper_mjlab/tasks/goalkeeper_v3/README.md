# K1 Goalkeeper v3

골대 앞에서 공을 **막고 그 자리에서 걷어내는** 키퍼 정책입니다. 걷기와 멀리 있는 공은 걷고 차는 정책(35100)이 맡습니다.
값과 이유는 [`docs/PLAN_V3.md`](../../../../docs/PLAN_V3.md)에 있습니다. 평가와 Play 입력은 아직 없습니다.

## 서버에서 학습

`inha_mjlab` conda 환경을 그대로 씁니다. 이 저장소를 이미 설치했다면 다시 설치하지 않아도 됩니다.

```bash
# 본 학습 전에 20번만 돌려 오류가 없는지 본다
train Mjlab-Goalkeeper-V3-INHA-K1 --agent.max-iterations 20
# 본 학습. 이 폴더의 model_25600.pt에서 시작한다
train Mjlab-Goalkeeper-V3-INHA-K1
# 가장 최근 run에서 이어서 학습
train Mjlab-Goalkeeper-V3-INHA-K1 --agent.resume True
```

- 처음 100번은 critic만 학습하므로 동작이 바뀌지 않습니다.
- 로그와 checkpoint는 `logs/rsl_rl/inha_k1_goalkeeper_v3/`에 100번마다 남습니다. 새 단계에 들어가면
  `model_before_stage_<번호>.pt`가 따로 남습니다.

## 학습 중에 볼 것 (`Metrics/keeper/`)

| 로그 | 뜻 |
|---|---|
| `stage` | 단계 1~4 (땅볼, 중간 공, 팔 들기, 점프) |
| `lunge_G_m` | 발 뻗기 난이도. 0.05에서 0.35 m까지 오름 |
| `arm_A_m` | 중간 공을 팔로 막는 거리. 2단계부터 0에서 0.25 m까지 |
| `cap_ground`, `cap_mid`, `cap_high` | 슛의 속도 상한(m/s) |
| `ground_<left\|right>`, `lunge_...`, `mid_...`, `high_...`, `near_...` | 가장 최근에 계산한 성공률. 재기 전에는 점이 없음 |
| `lunge_foot_gap_m` | 발 뻗기 공에 닿을 때 두 발 간격. **커져야 정상**(영상은 0.5~0.7 m) |
| `front_fast_stopped`, `front_fast_speed_out` | 정면의 빠른 공을 멈춘 비율, 닿은 뒤 공 속도 |
| `blocked_then_cleared` | 막은 공 가운데 걷어낸 비율 |
| `kick_toe`, `kick_inside`, `kick_outside` | 차는 부위의 비율 |
| `settle_fall` | 막은 뒤 1초 안에 넘어진 비율 |
| `landing_speed` | 발이 닿기 직전의 하강 속도(m/s) |

`Loss/output_max`가 수십을 넘은 채 내려오지 않으면 멈추고 그 전 checkpoint로 돌아갑니다.
