"""goalkeeper의 MDP. 파일 이름이 곧 역할이다.

걷기는 v3와 같은 파일에 같은 이름으로 있고, 골키퍼는 아래 파일에 모았다(DESIGN.md 15장).

| 골키퍼 파일 | 내용 |
|---|---|
| ``ball`` | 진짜 공을 3차원으로 놓고 굴리고 치우기 |
| ``ball_sight`` | 정책이 보는 공 좌표: 주기, 지연, 잡음, 놓침, 10프레임과 옛 시점 기록 |
| ``shots`` | 슛 만들기, 예측 통과점, 골문과 실점 |
| ``keeper_sampling`` | 학습에서 줄 골문과 홈, 공 상황(이벤트), 걷어낼 방향, 지나가는 공 |
| ``keeper_signal`` | 신호를 켜고 끄기(BT 흉내). 위아래 파일을 묶는 곳 |
| ``keeper_tracking`` | 공을 돌아가는 거리, 걷어냄과 잘못 건드림, 막음과 발 앞에 멈춤 판정 |
| ``keeper_success`` | 끝난 이벤트를 성공률에 넣을지와 성공인지 |
| ``keeper_levels`` | 공의 종류 여섯 단계와 슛의 속도 상한, 성공률로 올라가는 기준 |
| ``keeper_episode`` | 키퍼 episode의 차례: 골문, 이벤트, 이벤트 사이의 걷기. ``goal_command``의 명령이 이어받는다 |
| ``keeper_typed`` | Play와 평가에서 직접 주는 공과 슛. ``goal_command``의 명령이 이어받는다 |
| ``rewards_keeper`` | 골키퍼 보상과, 신호 1에서 걷기 보상을 바꾸는 조건 |
| ``metrics`` | 학습 중에 남기는 걷기 지표: 서 있는 높이와 회전, 착지 속도와 발 각도 |

| 걷기 파일 | 내용 |
|---|---|
| ``goal_sampling`` | 학습에서 줄 목표 뽑기 |
| ``goal_tracking`` | 오차, 흔들림, 필터, 도착 판단, 기준 속도 |
| ``goal_command`` | 목표와 골키퍼 이벤트를 묶어 매 step 명령을 만드는 곳 |
| ``goal_input`` | Play 터미널 입력(목표와 공) |
| ``actions`` | 관절 목표 20개, 걸음 박자 1개 |
| ``observations``, ``sensor_noise`` | 정책과 critic 입력, 센서 잡음 |
| ``rewards_goal``, ``rewards_body``, ``rewards_feet`` | 보상 |
| ``events_robot``, ``events_reset``, ``events_push`` | 로봇과 공 랜덤화, 시작 상태, 외란 |
| ``terrain``, ``curriculum`` | 요철 지형, 관절 오차의 배율과 키퍼 episode의 비율(시간표), 지형 단계 |
| ``terminations``, ``state`` | 종료 조건, 발밑 높이와 발 접촉, 착지 |
"""
