"""Play의 터미널 입력과 화면 그리기(``mdp/typed_input.py``, ``mdp/drawing.py``)."""

import math
import os

import pytest

from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.drawing import draw_keeper
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.stages import BallKind
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.typed_input import (
    TerminalBallInput,
    TypedBall,
    TypedShot,
)

from .world import World


@pytest.mark.parametrize(
    ("line", "typed"),
    [
        (b"s 0.3 0 3.5", TypedShot(0.3, 0.0, 3.5, 0.8)),
        (b"S -0.2 0.6 5 0.6", TypedShot(-0.2, 0.6, 5.0, 0.6)),
        (b"b 0.5 0.1", TypedBall(0.5, 0.1, 0.0, 0.0)),
        (b"  b 1.2 0 -1 0.5 ", TypedBall(1.2, 0.0, -1.0, 0.5)),
        (b"", None),
        (b"s 0.3 0", None),  # 숫자가 모자란다
        (b"s 0.3 0 0", None),  # 멈춘 슛
        (b"s 0.3 0 3 -1", None),  # 시간이 거꾸로
        (b"b 0.5 0.1 1", None),  # 속도가 하나뿐
        (b"b 0.5 nan", None),
        (b"0.5 0.1", None),  # 글자가 없다
        (b"x 1 2 3", None),
        (b"\xff\xfe", None),
    ],
)
def test_lines(line, typed) -> None:
    """맞는 줄은 슛이나 공이 되고, 틀린 줄은 버린다."""
    assert TerminalBallInput._parse(line) == typed


def test_typed_lines_give_balls_while_play_runs(make_env, start_policy) -> None:
    """적은 줄의 공이 그 step에 놓이고, 놓인 그대로 정책 입력에 보인다. 실점 같은 판정은 나지 않는다."""
    env = make_env(1, play=True)
    act, term = start_policy(env), env.unwrapped.command_manager.get_term("keeper")
    read, write = os.pipe()
    obs = env.get_observations()
    with os.fdopen(read) as stream:
        term._typed = TerminalBallInput(stream)
        for line, kind, place in (
            (b"s 0.1 0 3 1\n", BallKind.GROUND, (3.15, 0.1)),
            (b"s -0.2 0.6 5 0.6\n", BallKind.MID, (3.0, -0.2)),
            (b"b 0.5 -0.1\n", BallKind.NEAR, (0.5, -0.1)),
        ):
            obs, *_ = env.step(act(obs))
            os.write(write, line)
            obs, *_ = env.step(act(obs))
            keeper = term.keeper
            assert keeper.kind.item() == kind and not keeper.conceded.item()
            assert keeper.ball_b[0, :2].tolist() == pytest.approx(place, abs=1e-3)
            assert obs["actor"][0, 511:513].tolist() == pytest.approx(place, abs=1e-3)
        os.close(write)
        env.step(act(obs))
        assert term._typed._fd is None  # 입력이 끝나도 Play는 계속 돈다


class _Drawing:
    """그리라고 받은 선과 점을 이름표로 적어 두는 가짜 화면."""

    def __init__(self) -> None:
        """아무것도 그리지 않은 상태."""
        self.arrows, self.spheres = {}, {}

    def add_arrow(self, start, end, color, label) -> None:
        """선의 두 끝을 적는다."""
        self.arrows[label] = [pytest.approx(list(point), abs=1e-4) for point in (start, end)]

    def add_sphere(self, center, radius, color, label) -> None:
        """점의 중심을 적는다."""
        self.spheres[label] = list(center)


def test_drawing() -> None:
    """골문은 늘, 킥 방향은 공이 있을 때, 예측 통과점은 공이 올 때만 그린다."""
    world = World()
    drawn = _Drawing()
    draw_keeper(drawn, world.keeper, 0)
    assert set(drawn.arrows) == {"goal_post_left_0", "goal_post_right_0", "goal_crossbar_0"}
    width, height = world.keeper.goal.width.item(), world.keeper.goal.height.item()
    assert [[-0.65, width / 2, height], [-0.65, -width / 2, height]] == drawn.arrows[
        "goal_crossbar_0"
    ]

    world.shoot(lateral=0.3, height=0.6, speed=5.0, time=0.6)
    draw_keeper(drawn, world.keeper, 0)
    start = world.keeper.ball.position[0].tolist()
    assert [start, [start[0] + 0.6, *start[1:]]] == drawn.arrows["kick_direction_0"]
    assert not drawn.spheres  # 아직 떠나지 않았다
    world.run(0.4)
    draw_keeper(drawn, world.keeper, 0)
    x, y, z = drawn.spheres["crossing_0"]
    assert (x, y) == pytest.approx((0.0, 0.3), abs=1e-3) and math.isfinite(z)
