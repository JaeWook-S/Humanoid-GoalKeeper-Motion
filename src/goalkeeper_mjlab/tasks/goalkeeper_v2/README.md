# K1 Goalkeeper v2

[goalkeeper](../goalkeeper/README.md)에 **좌우 대칭 학습**을 더한 task입니다. v1은 7500번에서 걷어내기의 91%를 왼발로만
찼습니다. 환경, 보상, 정책 입력 542개와 출력 21개는 v1과 같으므로 배포 규칙과 평가 방법도 같습니다.

## 학습

```bash
# v1의 checkpoint를 이어받아 시작 (단계, 속도 상한, iteration도 이어진다)
train Mjlab-Goalkeeper-V2-INHA-K1 --agent.init-goalkeeper /path/to/model_7500.pt
# 29999에서 처음부터 시작
train Mjlab-Goalkeeper-V2-INHA-K1
# v2의 run을 이어서 학습
train Mjlab-Goalkeeper-V2-INHA-K1 --agent.resume True
# 보기
play Mjlab-Goalkeeper-V2-INHA-K1 --agent trained --checkpoint-file /path/to/model.pt --device cuda:0
```

로그는 `logs/rsl_rl/inha_k1_goalkeeper_v2/`에 남습니다. 평가는 v1의 `evaluate`에 v2 checkpoint를 그대로 줍니다.

## v1과 다른 것

| 항목 | v2 |
|---|---|
| 뒤집은 경험도 학습 | 켬 |
| 뒤집은 상황에서 뒤집은 동작을 내게 맞추기(mirror loss) | 켬, 세기 10 [제안] |
| `standing_yaw_hold` | 0 (켜면 학습이 무너졌음) |
| `base_height` | -40 (v1과 같음) |

- tensorboard의 `Loss/symmetry`는 좌우 동작 차이의 제곱 평균입니다. **내려가야 정상입니다.**
- 세기 바꾸기: `--agent.algorithm.symmetry-cfg.mirror-loss-coeff 5`

## 파일

| 알고 싶은 것 | 파일 |
|---|---|
| 좌우로 뒤집는 규칙 | `config/k1/symmetry.py` |
| 대칭 학습의 설정 | `config/k1/rl_cfg.py` |
| v1과 다른 환경 값 | `config/k1/env_cfgs.py` |
| v1 checkpoint 이어받기 | `config/k1/runner.py` |

나머지는 모두 v1의 코드를 불러 씁니다. **v1의 환경이나 입력 배치를 바꾸면 v2도 바뀝니다.**
