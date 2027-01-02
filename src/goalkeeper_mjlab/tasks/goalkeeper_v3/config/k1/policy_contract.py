"""정책 입력 530개, critic 입력 106개, 출력 21개의 배치(docs/PLAN_V3.md 3장).

배포 코드도 이 순서로 입력을 만들어야 한다. ``PROJECTED_GRAVITY``, ``BASE_ANG_VEL``, ``JOINT_POS``,
``LAST_ACTION``은 최근 10프레임을 담는다. 블록 안에서는 오래된 프레임이 앞, 지금 프레임이 맨 뒤이다.
공의 기록은 ``mdp/ball_sight.py``가 직접 들고 있어서 이 파일의 블록 순서만 같다.
"""

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER

HISTORY_LENGTH = 10  # 지금 프레임을 포함한 개수(0.2초). B-Human 걷기의 history_size
JOINT_ACTION_DIM = len(WALK_JOINT_ORDER)
ACTION_DIM = JOINT_ACTION_DIM + 1  # 관절 20 + 걸음 박자 1


def _block(start: int, size: int, frames: int = 1) -> slice:
    """``start``에서 시작해 ``size``개짜리 값을 ``frames``프레임 담는 구간을 만든다."""
    return slice(start, start + size * frames)


GAIT_FREQUENCY = _block(0, 1)
GAIT_PHASE = _block(GAIT_FREQUENCY.stop, 2)  # 1:3
PROJECTED_GRAVITY = _block(GAIT_PHASE.stop, 3, HISTORY_LENGTH)  # 3:33
BASE_ANG_VEL = _block(PROJECTED_GRAVITY.stop, 3, HISTORY_LENGTH)  # 33:63
JOINT_POS = _block(BASE_ANG_VEL.stop, JOINT_ACTION_DIM, HISTORY_LENGTH)  # 63:263
JOINT_VEL = _block(JOINT_POS.stop, JOINT_ACTION_DIM)  # 263:283
LAST_ACTION = _block(JOINT_VEL.stop, JOINT_ACTION_DIM, HISTORY_LENGTH)  # 283:483
KICK_DIRECTION = _block(LAST_ACTION.stop, 1)  # 483  몸에서 본 걷어낼 방향 θ(rad)
BALL_FRAMES = _block(KICK_DIRECTION.stop, 3, HISTORY_LENGTH)  # 484:514
BALL_OLD = _block(BALL_FRAMES.stop, 3, 5)  # 514:529  옛 시점 5개(1.0, 0.8, 0.6, 0.44, 0.3초 전)
BALL_AGE = _block(BALL_OLD.stop, 1)  # 529  공을 마지막으로 본 뒤 지난 시간(초)
POLICY_OBS_DIM = BALL_AGE.stop  # 530


def newest_frame(block: slice) -> slice:
    """10프레임 블록에서 지금 프레임이 있는 구간을 돌려준다."""
    size = (block.stop - block.start) // HISTORY_LENGTH
    return slice(block.stop - size, block.stop)


# Critic: 잡음 없는 현재 값 70개와 시뮬레이터만 아는 값 14개, 그 뒤에 진짜 공 6개와 이벤트의 상태 16개
_BODY_DIM = (1 + 2 + 3 + 3 + 20 + 20 + ACTION_DIM) + (4 + 3 + 1 + 3 + 3)  # 84
CRITIC_TRUE_BALL = _block(_BODY_DIM, 6)  # 84:90
CRITIC_KEEPER = _block(CRITIC_TRUE_BALL.stop, 16)  # 90:106
CRITIC_OBS_DIM = CRITIC_KEEPER.stop  # 106

# 평균과 폭을 배우지 않고 값을 그대로 쓰는 입력 [v1]
ACTOR_UNSCALED = slice(BALL_FRAMES.start, POLICY_OBS_DIM)
CRITIC_UNSCALED = slice(CRITIC_TRUE_BALL.start, CRITIC_OBS_DIM)
