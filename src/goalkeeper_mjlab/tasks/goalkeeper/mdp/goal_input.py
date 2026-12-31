"""Play에서 터미널에 입력한 목표, 공, 슛을 시뮬레이션을 멈추지 않고 읽는다(DESIGN.md 15장 [제안]).

| 입력 | 뜻 |
|---|---|
| ``x y theta`` | 로봇 기준 목표로 걷는다. ``0 0 0``이면 멈춘다. |
| ``c bx by theta`` | 로봇 기준 ``(bx, by)``에 공을 놓고 theta 방향으로 걷어낸다. |
| ``c bx by theta vx vy`` | 그 공을 로봇 기준 ``(vx, vy)`` m/s로 굴린다. |
| ``s dy z v`` | 슛: 로봇 중심의 왼쪽 ``dy`` m, 높이 ``z`` m를 ``v`` m/s로 지나는 공이 4 m 앞에서 온다. |
| ``s dy z v D`` | 그 슛이 ``D`` m 앞에서 출발한다. |

글자는 대소문자를 가리지 않는다. 슛의 ``z``가 0.3 m보다 낮으면 땅볼이다(``keeper_typed.py``의 ``set_shot``).
"""

from __future__ import annotations

import math
from typing import NamedTuple

from goalkeeper_mjlab.utils.terminal_velocity import TerminalVelocityInput


class TypedBall(NamedTuple):
    """터미널에 입력한 공. 모두 로봇 기준이다."""

    ball: tuple[float, float]
    theta: float
    ball_velocity: tuple[float, float] = (0.0, 0.0)


class TypedShot(NamedTuple):
    """터미널에 입력한 슛. 로봇 면(DESIGN.md 7.4절)을 지나는 곳과 속도, 출발하는 거리이다."""

    lateral: float  # 로봇 중심에서 왼쪽으로 벗어난 거리(m)
    height: float  # 통과 높이(m)
    speed: float  # 도착 속도(m/s)
    # 출발하는 곳: 로봇 면에서 앞으로 이 거리(m).
    # [제안] 입력에 ``D``를 적지 않으면 4 m이다(DESIGN.md 15장: "거리를 생략하면 4 m").
    distance: float = 4.0


# 줄의 첫 글자마다 받을 수 있는 숫자의 개수. 글자가 없으면 걷기 목표이다.
_VALUE_COUNTS = {"": (3,), "c": (3, 5), "s": (3, 4)}


class TerminalGoalInput(TerminalVelocityInput):
    """터미널에서 목표, 공, 슛 한 줄을 시뮬레이션을 멈추지 않고 읽는다."""

    def poll(self) -> tuple[float, float, float] | TypedBall | TypedShot | None:
        """가장 최근에 입력된 올바른 목표, 공, 슛을 돌려준다. 새 입력이 없으면 ``None``이다."""
        if self._fd is not None and not self._announced:
            print(
                "\nEnter goal error x y theta [m m rad] from the robot, then Enter "
                "(e.g. 4 0 0 to walk 4 m forward; 0 0 0 to stop here).\n"
                "Enter c bx by theta to place the ball and clear it "
                "(e.g. c 1 0 0; c 1 0.3 0.8; c 1.4 0 0 -0.4 0 for a rolling ball).\n"
                "Enter s dy z v [D] for a shot that passes dy m to the left at height z m "
                "with v m/s, from D m ahead (e.g. s 0.2 0 2; s -0.3 0.6 5; s 0.2 1.0 5 3).",
                flush=True,
            )
            self._announced = True  # 부모 클래스의 속도 명령 안내문은 출력하지 않는다.
        return super().poll()

    @staticmethod
    def _parse(line: bytes) -> tuple[float, float, float] | TypedBall | TypedShot | None:
        """한 줄을 목표, 공, 슛으로 바꾼다. 형식이 틀리면 안내하고 무시한다.

        슛의 도착 속도와 거리는 0보다 커야 한다. 0 이하로는 로봇 쪽으로 오는 공을 만들 수 없다.
        """
        if not line.strip():
            return None
        try:
            words = line.decode().split()
            first = words[0].lower()
            letter = first if first in ("c", "s") else ""
            numbers = words[1:] if letter else words
            values = tuple(float(part) for part in numbers)
            if len(values) not in _VALUE_COUNTS[letter]:
                raise ValueError
            if not all(math.isfinite(value) for value in values):
                raise ValueError
            if letter == "s" and min(values[2:]) <= 0.0:
                raise ValueError
        except (UnicodeError, ValueError):
            print(
                "Invalid input. Enter x y theta, c bx by theta [vx vy], or s dy z v [D].",
                flush=True,
            )
            return None
        if letter == "s":
            shot = TypedShot(*values)
            print(
                f"Shot: left={shot.lateral:g}, height={shot.height:g}, "
                f"speed={shot.speed:g}, from={shot.distance:g}",
                flush=True,
            )
            return shot
        x, y, theta = values[:3]
        if letter == "c":
            velocity = values[3:] or (0.0, 0.0)
            print(f"Ball: ball=({x:g}, {y:g}), theta={theta:g}, ball speed={velocity}", flush=True)
            return TypedBall((x, y), theta, velocity)
        print(f"Goal error: x={x:g}, y={y:g}, theta={theta:g}", flush=True)
        return x, y, theta
