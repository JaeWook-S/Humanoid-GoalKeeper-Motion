"""정책 입력과 출력의 배치. 배포 코드도 이 순서로 입력을 만들어야 한다(DESIGN.md 4장).

``PROJECTED_GRAVITY``, ``BASE_ANG_VEL``, ``JOINT_POS``, ``LAST_ACTION``, ``KEEPER_SIGNAL``은 최근
10프레임을 담는다. 블록 안에서는 오래된 프레임이 앞, 지금 프레임이 맨 뒤이다. 예를 들어
``JOINT_POS``는 ``[9 step 전 20개, 8 step 전 20개, ..., 지금 20개]``이다.

앞 486개(``GOAL_ERROR``까지)는 v3와 배치가 같다. 그 뒤가 골키퍼 입력 56개이다: 신호 10프레임과,
``mdp/ball_sight.py``의 ``BallSight``가 만드는 공 46개(최근 10 step, 옛 시점 5개, 마지막으로 본 뒤
지난 시간). 공의 기록은 ``BallSight``가 직접 들고 있어서 이 세 블록에는 프레임 history를 쌓지 않는다.
"""

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER

HISTORY_LENGTH = 10  # 지금 프레임을 포함한 개수(0.2초). B-Human 걷기의 history_size.
JOINT_ACTION_DIM = len(WALK_JOINT_ORDER)
ACTION_DIM = JOINT_ACTION_DIM + 1  # 관절 20 + 걸음 박자 1


def _block(start: int, size: int, frames: int = 1) -> slice:
    """``start``에서 시작해 ``size``개짜리 값을 ``frames``프레임 담는 구간을 만든다."""
    return slice(start, start + size * frames)


GAIT_FREQUENCY = _block(0, 1)
GAIT_PHASE = _block(GAIT_FREQUENCY.stop, 2)
PROJECTED_GRAVITY = _block(GAIT_PHASE.stop, 3, HISTORY_LENGTH)
BASE_ANG_VEL = _block(PROJECTED_GRAVITY.stop, 3, HISTORY_LENGTH)
JOINT_POS = _block(BASE_ANG_VEL.stop, JOINT_ACTION_DIM, HISTORY_LENGTH)
JOINT_VEL = _block(JOINT_POS.stop, JOINT_ACTION_DIM)
LAST_ACTION = _block(JOINT_VEL.stop, JOINT_ACTION_DIM, HISTORY_LENGTH)
GOAL_ERROR = _block(LAST_ACTION.stop, 3)
# 신호(0 또는 1). v3의 킥 신호 자리이다. 지금 신호가 0이면 아래의 공 46개는 모두 0이다.
KEEPER_SIGNAL = _block(GOAL_ERROR.stop, 1, HISTORY_LENGTH)  # 486:496
BALL_FRAMES = _block(KEEPER_SIGNAL.stop, 3 * HISTORY_LENGTH)  # 496:526  BallSight.frames()
BALL_OLD = _block(BALL_FRAMES.stop, 15)  # 526:541  BallSight.old(): 옛 시점 5개의 x, y, z
BALL_AGE = _block(BALL_OLD.stop, 1)  # 541:542  공을 마지막으로 본 뒤 지난 시간(초)
POLICY_OBS_DIM = BALL_AGE.stop  # 542

HISTORY_BLOCKS = (PROJECTED_GRAVITY, BASE_ANG_VEL, JOINT_POS, LAST_ACTION, KEEPER_SIGNAL)


def newest_frame(block: slice) -> slice:
    """history 블록에서 지금 프레임이 있는 구간을 돌려준다."""
    size = (block.stop - block.start) // HISTORY_LENGTH
    return slice(block.stop - size, block.stop)


# Critic: 잡음 없는 현재 값 70개 + 시뮬레이터만 아는 값 18개, 그 뒤에 골키퍼 값 25개(DESIGN.md 4.3절).
WALK_CRITIC_OBS_DIM = (1 + 2 + 3 + 3 + 20 + 20 + ACTION_DIM) + (4 + 3 + 1 + 3 + 3 + 3 + 1)  # 88
# 공 위치 3, 속도 3, 신호 1, 단계 1, 속도 상한 3, 종류 6, 통과점 3, 걷어낼 방향 2, 골대 중심 2, 반폭 1
CRITIC_OBS_DIM = WALK_CRITIC_OBS_DIM + 25  # 113

# 평균과 폭을 배우지 않고 값을 그대로 쓰는 입력. 처음 1500번은 키퍼 episode가 없어 신호와 공이 항상
# 0이므로, 폭을 배우면 0에 가깝게 잡혀 공이 처음 나타날 때 입력이 수백 배로 튄다 [v3].
ACTOR_UNSCALED = slice(KEEPER_SIGNAL.start, POLICY_OBS_DIM)
CRITIC_UNSCALED = slice(WALK_CRITIC_OBS_DIM, CRITIC_OBS_DIM)
