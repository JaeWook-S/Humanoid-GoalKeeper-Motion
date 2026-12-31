"""정책 입력, critic 입력, 정책 출력을 좌우로 뒤집는다. 좌우 대칭 학습에 쓴다.

세상을 로봇의 앞뒤 축을 지나는 거울에 비춘 것이다. 규칙은 네 가지이다.

- **벡터**(중력, 속도, 힘, 공, 목표): y의 부호를 바꾼다.
- **회전**(각속도, 비트는 힘): x와 z의 부호를 바꾼다. 각도 θ도 부호를 바꾼다.
- **관절**: 왼쪽과 오른쪽을 바꾼다. K1은 좌우 관절의 축 방향이 같으므로 Pitch는 그대로, Roll과 Yaw는
  부호를 바꾼다. 기본 자세가 좌우 대칭이라 "기본 자세에서 벗어난 각도"에 그대로 쓸 수 있다.
- **걸음 위상**: 왼발은 0.25, 오른발은 0.75에 들므로 반 바퀴 옮긴다(cos, sin의 부호가 바뀐다). 서 있을
  때는 박자와 위상이 0으로 고정되므로 그대로 둔다.

입력 배치는 v1의 ``policy_contract.py``와 ``observation_cfgs.py``이다. 그것이 바뀌면 여기도 바꿔야 한다.
``tests/test_goalkeeper_v2.py``가 거울상으로 놓은 로봇 두 대를 실제로 움직여 이 규칙을 확인한다.
"""

from __future__ import annotations

import torch
from tensordict import TensorDict

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER
from goalkeeper_mjlab.tasks.goalkeeper.config.k1 import policy_contract as io

_VECTOR = (1.0, -1.0, 1.0)
_ROTATION = (-1.0, 1.0, -1.0)
_GOAL = (1.0, -1.0, -1.0)  # x, y, θ


def _other_side(name: str) -> str:
    """왼쪽 관절의 이름을 오른쪽으로, 오른쪽은 왼쪽으로 바꾼다."""
    if name.startswith("Left_"):
        return "Right_" + name.removeprefix("Left_")
    return "Left_" + name.removeprefix("Right_")


_JOINT_SOURCE = [WALK_JOINT_ORDER.index(_other_side(name)) for name in WALK_JOINT_ORDER]
_JOINT_SIGN = [1.0 if name.endswith("_Pitch") else -1.0 for name in WALK_JOINT_ORDER]


def _table(blocks: list[tuple[int, tuple[float, ...] | str]]) -> tuple[list[int], list[float]]:
    """블록 목록으로 (가져올 자리, 곱할 부호)를 만든다.

    블록은 ``(반복 수, 부호들)``이고, 부호 대신 ``"joints"``를 주면 관절 20개이다.
    """
    source: list[int] = []
    sign: list[float] = []
    for repeat, signs in blocks:
        for _ in range(repeat):
            start = len(source)
            if signs == "joints":
                source += [start + index for index in _JOINT_SOURCE]
                sign += _JOINT_SIGN
            else:
                source += range(start, start + len(signs))
                sign += signs
    return source, sign


_HISTORY = io.HISTORY_LENGTH
_ACTION = _table([(1, "joints"), (1, (1.0,))])  # 관절 20, 걸음 박자 1
_ACTOR = _table(
    [
        (1, (1.0,)),  # 걸음 박자
        (2, (1.0,)),  # 걸음 위상. 걷는 동안의 부호는 _mirror_obs가 바꾼다.
        (_HISTORY, _VECTOR),  # 중력 방향
        (_HISTORY, _ROTATION),  # 각속도
        (_HISTORY, "joints"),  # 관절 각도
        (1, "joints"),  # 관절 속도
        (_HISTORY, "joints"),  # 직전 action
        (1, _GOAL),  # 목표 오차
        (_HISTORY, (1.0,)),  # 신호
        (_HISTORY + 5, _VECTOR),  # 공 10프레임과 옛 시점 5개
        (1, (1.0,)),  # 공을 본 뒤 지난 시간
    ]
)
_CRITIC = _table(
    [
        (1, (1.0,)),  # 걸음 박자
        (2, (1.0,)),  # 걸음 위상
        (1, _VECTOR),  # 중력 방향
        (1, _ROTATION),  # 각속도
        (2, "joints"),  # 관절 각도, 관절 속도
        (1, "joints"),  # 직전 action의 관절
        (1, (1.0,)),  # 직전 action의 박자
        (1, _VECTOR),  # 몸통 무게중심을 옮긴 양
        (1, (1.0,)),  # 몸통 질량 배율
        (1, _VECTOR),  # 이동 속도
        (1, (1.0,)),  # 몸통 높이
        (1, _VECTOR),  # 미는 힘
        (1, _ROTATION),  # 비트는 힘
        (1, _GOAL),  # 실제 목표 오차
        (1, (1.0,)),  # 목표가 바뀌기까지 남은 시간
        (2, _VECTOR),  # 진짜 공의 위치와 속도
        (11, (1.0,)),  # 신호 1, 단계 1, 속도 상한 3, 이벤트 종류 6
        (1, (-1.0, 1.0, 1.0)),  # 통과점의 좌우, 높이, 남은 시간
        (1, (1.0, -1.0)),  # 걷어낼 방향의 cos, sin
        (1, (1.0, -1.0)),  # 골대 중심
        (1, (1.0,)),  # 골대 반폭
    ]
)


def _apply(table: tuple[list[int], list[float]], values: torch.Tensor) -> torch.Tensor:
    """``values``의 마지막 차원을 표대로 바꾼다. 크기가 다르면 입력 배치가 바뀐 것이므로 멈춘다."""
    source, sign = table
    if values.shape[-1] != len(source):
        raise ValueError(f"좌우 표는 {len(source)}개인데 값은 {values.shape[-1]}개입니다.")
    return values[..., source] * values.new_tensor(sign)


def _mirror_obs(table: tuple[list[int], list[float]], values: torch.Tensor) -> torch.Tensor:
    """정책이나 critic의 입력을 뒤집는다. 걷고 있으면(박자가 0보다 크면) 걸음 위상도 옮긴다."""
    mirrored = _apply(table, values)
    phase = io.GAIT_PHASE
    walking = values[..., io.GAIT_FREQUENCY] > 0.0
    mirrored[..., phase] = torch.where(walking, -mirrored[..., phase], mirrored[..., phase])
    return mirrored


def mirror_actor(values: torch.Tensor) -> torch.Tensor:
    """정책 입력 542개를 좌우로 뒤집는다."""
    return _mirror_obs(_ACTOR, values)


def mirror_critic(values: torch.Tensor) -> torch.Tensor:
    """Critic 입력 113개를 좌우로 뒤집는다."""
    return _mirror_obs(_CRITIC, values)


def mirror_action(values: torch.Tensor) -> torch.Tensor:
    """정책 출력 21개를 좌우로 뒤집는다."""
    return _apply(_ACTION, values)


def augment(
    env, obs: TensorDict | None = None, actions: torch.Tensor | None = None
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """RSL-RL의 ``Symmetry``가 부르는 함수. 원래 값 뒤에 뒤집은 값을 붙여 두 배로 돌려준다."""
    del env
    if obs is not None:
        mirrored = obs.clone()
        mirrored["actor"] = mirror_actor(obs["actor"])
        mirrored["critic"] = mirror_critic(obs["critic"])
        obs = torch.cat((obs, mirrored), dim=0)
    if actions is not None:
        actions = torch.cat((actions, mirror_action(actions)), dim=0)
    return obs, actions
