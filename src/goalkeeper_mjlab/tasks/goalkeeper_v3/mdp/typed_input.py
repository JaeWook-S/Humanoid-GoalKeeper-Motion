"""Play에서 터미널에 적은 슛과 공을 시뮬레이션을 멈추지 않고 읽는다.

| 입력 | 뜻 |
|---|---|
| ``s dy z v`` | 슛: 왼쪽 ``dy`` m, 높이 ``z`` m를 ``v`` m/s로 지난다. 떠나서 0.8초 만에 온다. |
| ``s dy z v T`` | 그 슛이 ``T``초 만에 온다. 거리는 약 ``v x T``이다. |
| ``b x y`` | 로봇의 앞 ``x`` m, 왼쪽 ``y`` m에 멈춘 공을 놓는다. |
| ``b x y vx vy`` | 그 공이 로봇 기준 ``(vx, vy)`` m/s로 구른다. |

글자는 대소문자를 가리지 않는다. 높이가 0.3 m보다 낮은 슛은 땅볼이다(``given_balls.py``).
"""

from __future__ import annotations

import math
from typing import NamedTuple

from goalkeeper_mjlab.utils.terminal_velocity import TerminalVelocityInput

_HELP = (
    "s dy z v [T]  슛: 왼쪽 dy m, 높이 z m, 속도 v m/s, 오는 시간 T초(기본 0.8)."
    " 예: s 0.3 0 3.5, s 0 0.6 5 0.6\n"
    "b x y [vx vy] 바닥의 공: 앞 x m, 왼쪽 y m, 속도 vx vy m/s. 예: b 0.5 0.1, b 1.2 0 -1 0"
)


class TypedShot(NamedTuple):
    """터미널에 적은 슛. 명령의 ``give_shot``이 받는 순서이다."""

    lateral: float  # 로봇의 왼쪽이 +(m)
    height: float  # 로봇 면을 지나는 높이(m)
    speed: float  # 그때의 수평 속도(m/s)
    time: float = 0.8  # 떠나서 로봇 면까지의 시간(초)


class TypedBall(NamedTuple):
    """터미널에 적은 바닥의 공. 명령의 ``give_ball``이 받는 순서이고 로봇 기준이다."""

    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0


# 줄의 첫 글자마다 만들 값과, 받을 수 있는 숫자의 개수
_LINES = {"s": (TypedShot, (3, 4)), "b": (TypedBall, (2, 4))}


class TerminalBallInput(TerminalVelocityInput):
    """터미널에서 슛이나 공 한 줄을 시뮬레이션을 멈추지 않고 읽는다."""

    def poll(self) -> TypedShot | TypedBall | None:
        """가장 최근에 적은 올바른 슛이나 공을 돌려준다. 새 입력이 없으면 ``None``이다."""
        if self._fd is not None and not self._announced:
            print(f"\n공을 적고 Enter를 누르세요.\n{_HELP}", flush=True)
            self._announced = True  # 부모 클래스의 속도 명령 안내문은 출력하지 않는다.
        return super().poll()

    @staticmethod
    def _parse(line: bytes) -> TypedShot | TypedBall | None:
        """한 줄을 슛이나 공으로 바꾼다. 형식이 틀리면 안내하고 무시한다.

        슛의 속도와 시간은 0보다 커야 한다. 0 이하로는 로봇 쪽으로 오는 공을 만들 수 없다.
        """
        if not line.strip():
            return None
        try:
            letter, *words = line.decode().lower().split()
            make, counts = _LINES[letter]
            values = [float(word) for word in words]
            if len(values) not in counts or not all(math.isfinite(value) for value in values):
                raise ValueError
            typed = make(*values)
            if isinstance(typed, TypedShot) and min(typed.speed, typed.time) <= 0.0:
                raise ValueError
        except (UnicodeError, ValueError, KeyError):
            print(f"읽을 수 없는 줄입니다.\n{_HELP}", flush=True)
            return None
        if isinstance(typed, TypedShot):
            left, height, speed, time = typed
            print(
                f"슛: 왼쪽 {left:g} m, 높이 {height:g} m, {speed:g} m/s, {time:g}초"
                f" (약 {speed * time:.1f} m 앞에서 출발)",
                flush=True,
            )
        else:
            x, y, vx, vy = typed
            print(f"공: 앞 {x:g} m, 왼쪽 {y:g} m, 속도 ({vx:g}, {vy:g}) m/s", flush=True)
        return typed
