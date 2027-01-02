"""골키퍼의 MDP. 파일 이름이 곧 역할이다(docs/PLAN_V3.md 12장).

| 공과 이벤트 | 내용 |
|---|---|
| ``command`` | 아래의 것들과 걸음 위상을 묶은 MJLab 명령 ``keeper`` |
| ``keeper`` | 이벤트의 시작, 끝, 마무리, 다음 공, 성공 세기 |
| ``judges`` | 걷어냄, 막음, 멈춤 판정과 성공의 기준 |
| ``stages`` | 학습의 네 단계와 난이도 G, A, 속도 상한 |
| ``sampling`` | 학습에서 줄 골문과 공 뽑기 |
| ``given_balls`` | 사람이 정한 슛과 공(Play, 평가) |
| ``typed_input``, ``drawing`` | Play: 터미널에 적은 슛과 공, 화면에 그리는 골문과 킥 방향 |
| ``ball``, ``shots`` | 진짜 공을 놓고 굴리기, 슛의 물리와 예측 통과점, 실점 |
| ``ball_sight`` | 정책이 보는 공 좌표: 주기, 지연, 잡음, 놓침, 10프레임과 옛 시점 기록 |
| ``metrics`` | 학습 중에 tensorboard에 남기는 값 |

| 로봇 | 내용 |
|---|---|
| ``actions`` | 관절 목표 20개, 걸음 박자 1개 |
| ``observations`` | 정책과 critic 입력 |
| ``rewards_keeper``, ``rewards_body``, ``rewards_feet`` | 보상과, 공이 올 때 끄는 조건 |
| ``events_robot``, ``events_reset``, ``events_push`` | 로봇과 공 랜덤화, 서 있는 시작 상태, 외란 |
| ``walk_start`` | 35100이 걷던 순간에서 시작하기 |
| ``terminations``, ``state`` | 종료 조건, 발 접촉과 착지 |
"""
