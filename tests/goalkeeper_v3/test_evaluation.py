"""평가(``evaluate.py``, ``evaluation/``): 결과를 맞게 세는지, 모든 시험이 도는지 본다."""

import math
from types import SimpleNamespace

import pytest
import torch
from mjlab.utils.lab_api.math import wrap_to_pi

from goalkeeper_mjlab.tasks.goalkeeper_v3 import evaluate as script
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1 import policy_contract as io
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1.start_policy import START_POLICY
from goalkeeper_mjlab.tasks.goalkeeper_v3.evaluation import swap as swap_test
from goalkeeper_mjlab.tasks.goalkeeper_v3.evaluation import trial as trials
from goalkeeper_mjlab.tasks.goalkeeper_v3.evaluation.ball_tests import near
from goalkeeper_mjlab.tasks.goalkeeper_v3.evaluation.record import BODY_SENSOR, PARTS, BallRecord
from goalkeeper_mjlab.tasks.goalkeeper_v3.evaluation.tables import table
from goalkeeper_mjlab.tasks.goalkeeper_v3.evaluation.walk_policy import WALK_OBS_DIM, WalkPolicy
from goalkeeper_mjlab.tasks.goalkeeper_v3.mdp.metrics import KeeperMetrics

from .world import DT, World

OUTCOME = {"balls", "conceded_percent", "cleared_percent", "fell_percent"}
KEYS = {
    "ground": {"time_s", "lateral_m", "foot_gap_m", "foot_reach_m"} | OUTCOME,
    "front": {
        "speed_mps", "stopped_percent", "knee_touch_deg", "knee_max_deg", "trunk_min_m",
        "speed_before_mps", "speed_after_mps",
    } | OUTCOME,
    "mid": {"height_m", "lateral_m", "first_part"} | OUTCOME,
    "high": {"height_m", "lateral_m", "first_part", "foot_lift_cm"} | OUTCOME,
    "near": {
        "ball", "left_foot_percent", "right_foot_percent", "toe_percent", "inside_percent",
        "outside_percent", "kick_error_deg",
    } | OUTCOME,
    "swap": {
        "state", "walk_speed_mps", "balls", "conceded_percent", "cleared_percent",
        "fell_before_percent", "fell_during_percent", "fell_after_percent",
    },
}  # fmt: skip
ROWS = {"ground": 16, "front": 4, "mid": 9, "high": 9, "near": 4, "swap": 2}


# --- 손으로 움직인 공 -----------------------------------------------------------------------


def _recorded() -> tuple[World, BallRecord]:
    """step마다 기록하는 가짜 환경. 공은 부르는 쪽이 주고, 닿는 부위는 왼발이다."""
    world = World()
    world.robot.joint_pos = torch.deg2rad(torch.tensor([[50.0, 60.0]]))
    world.entity.find_joints = lambda names, preserve_order: ([0, 1], names)
    world.env.scene.sensors[BODY_SENSOR] = SimpleNamespace(
        data=SimpleNamespace(force_history=world.contact), primary_names=["robot/left_foot_link"]
    )
    measured = KeeperMetrics(world.env, world.entity, world.keeper)
    record = BallRecord(world.env, world.entity, world.keeper, measured)

    def after_step() -> None:
        """환경이 한 step 움직인 뒤에 하는 일."""
        measured.update(torch.full((1,), DT))
        record.update(torch.tensor([False]))

    world.after_step = after_step
    return world, record


def _results(record: BallRecord) -> set[str]:
    """일어난 결과들의 이름."""
    names = ("conceded", "cleared", "stopped", "fell", "kicked", "over", "done")
    return {name for name in names if getattr(record, name).item()}


def test_an_untouched_shot_is_conceded() -> None:
    """닿지 않고 들어간 공은 실점이고, 닿은 순간의 값은 없다."""
    world, record = _recorded()
    world.shoot(lateral=0.5)
    world.run(3.0, until=lambda: record.done.item())
    assert _results(record) == {"conceded", "over", "done"}
    assert record.first_part.item() == -1
    assert record.knee_at_touch.isnan().item() and record.speed_after.isnan().item()
    assert record.knee_max.item() == pytest.approx(55.0, abs=1e-3)
    assert record.trunk_min.item() == pytest.approx(0.52)


def test_a_kicked_ball_is_cleared() -> None:
    """멈춘 공을 30도 틀어 3 m/s로 차면 걷어냄이고, 찬 발과 방향 오차가 남는다."""
    world, record = _recorded()
    world.ball_at(0.3, 0.1)
    world.run(0.1)
    world.strike(3.0, angle=math.radians(30))
    world.run(3.0, until=lambda: record.done.item())
    assert _results(record) == {"cleared", "kicked", "over", "done"}
    assert PARTS[record.first_part.item()] == "발" and record.kick_foot.item() == 0
    assert record.kick_part.item() == 0  # 발끝
    assert record.kick_error.item() == pytest.approx(30.0, abs=1.0)
    assert record.foot_gap.item() == pytest.approx(0.2)
    assert record.knee_at_touch.item() == pytest.approx(55.0, abs=1e-3)


def test_a_ball_kicked_the_wrong_way_is_kicked_but_not_cleared() -> None:
    """100도 틀어 찬 공은 걷어냄이 아니지만 방향 오차에는 들어간다."""
    world, record = _recorded()
    world.ball_at(0.3, 0.1)
    world.run(0.1)
    world.strike(3.0, angle=math.radians(100))
    world.run(0.6)
    assert _results(record) >= {"kicked"} and not record.cleared.item()
    assert record.kick_error.item() == pytest.approx(100.0, abs=1.0)


@pytest.mark.parametrize("speed", [2.0, 5.0])  # 2 m/s는 학습의 "정면의 빠른 땅볼"이 아니다.
def test_a_held_ball_is_stopped(speed) -> None:
    """정면의 공을 0.3 m/s로 줄여 발 앞에 두면 빠르기와 상관없이 멈춤이다. 걷어냄은 아니다."""
    world, record = _recorded()
    world.shoot(speed=speed)
    world.run(2.0, until=lambda: world.keeper.ball_b[0, 0].item() < 0.3)
    world.strike(0.3, swing=0.0)
    world.run(0.5)
    assert _results(record) == {"stopped"}
    assert record.speed_before.item() == pytest.approx(speed, abs=0.1)
    assert record.speed_after.item() < 0.3


def test_a_bounced_ball_is_not_stopped() -> None:
    """5 m/s 공이 2.4 m/s로 튕겨 나가면 멈춤이 아니고, 닿고 0.3초 뒤의 속도가 남는다."""
    world, record = _recorded()
    world.shoot(speed=5.0)
    world.run(2.0, until=lambda: world.keeper.ball_b[0, 0].item() < 0.3)
    world.strike(2.4, swing=0.0)
    world.run(0.5)
    assert "stopped" not in _results(record)
    assert record.speed_after.item() == pytest.approx(2.3, abs=0.1)


def test_nothing_is_measured_after_a_fall() -> None:
    """넘어진 로봇은 넘어짐으로 세고, 그 뒤에 들어간 공은 실점으로 세지 않는다."""
    world, record = _recorded()
    world.shoot(lateral=0.5)
    world.run(0.6)
    record.update(torch.tensor([True]))
    world.run(2.0)
    assert world.keeper._conceded.item()  # 공은 정말로 들어갔다
    assert _results(record) == {"fell", "done"}


# --- 진짜 환경 ------------------------------------------------------------------------------


@pytest.fixture
def walk_checkpoint(tmp_path):
    """늘 0을 내는 가짜 걷는 정책. 로봇은 기본 자세로 서 있는다."""
    actor = {
        "mlp.0.weight": torch.zeros(8, WALK_OBS_DIM),
        "mlp.0.bias": torch.zeros(8),
        "mlp.2.weight": torch.zeros(21, 8),
        "mlp.2.bias": torch.zeros(21),
        "obs_normalizer._mean": torch.zeros(1, WALK_OBS_DIM),
        "obs_normalizer._std": torch.ones(1, WALK_OBS_DIM),
    }
    path = tmp_path / "model_walk.pt"
    torch.save({"actor_state_dict": actor}, path)
    return path


@pytest.mark.parametrize("test", KEYS)
def test_every_test_runs(test, monkeypatch, walk_checkpoint) -> None:
    """적은 로봇과 짧은 시간으로 모든 시험이 돌고, 정해진 칸과 조건을 돌려주고, 표가 된다."""
    for module in (trials, swap_test):
        monkeypatch.setattr(module, "WATCH_S", 1.3)
    monkeypatch.setattr(swap_test, "BEFORE_S", 0.3)
    monkeypatch.setattr(swap_test, "AFTER_S", 0.2)
    result = script.evaluate(
        script.EvaluateConfig(test=test, num_envs=4, seed=3, walk_checkpoint=walk_checkpoint)
    )
    about = {name: result[name] for name in ("test", "policy", "condition", "robots", "seed")}
    assert about == {
        "test": test, "policy": START_POLICY.name, "condition": "train", "robots": 4, "seed": 3,
    }  # fmt: skip
    assert len(result["rows"]) == ROWS[test] and sum(row["balls"] for row in result["rows"]) == 4
    assert all(set(row) == KEYS[test] for row in result["rows"])
    assert len(table(result["rows"]).splitlines()) == 2 + ROWS[test]


def test_swap_needs_the_walking_policy() -> None:
    """걷는 정책을 주지 않으면 환경을 만들기 전에 알려 준다."""
    with pytest.raises(ValueError, match="--walk-checkpoint"):
        script.evaluate(script.EvaluateConfig(test="swap"))


def test_the_same_seed_gives_the_same_balls(monkeypatch) -> None:
    """같은 seed면 그 전에 난수를 얼마나 썼든 로봇, 골문, 공이 모두 같고, 다른 seed면 다르다."""
    monkeypatch.setattr(trials, "WATCH_S", 0.0)

    def balls(seed: int, used: int) -> torch.Tensor:
        """학습 분포로 뽑은 공의 자리, 떠날 속도, 킥 방향과 골문, 로봇의 자리."""
        trial = trials.Trial(None, "train", 16, seed, "cpu")
        torch.rand(used)  # 정책에 따라 달라지는 것(넘어진 로봇의 reset 등)을 흉내 낸다.
        with torch.inference_mode():
            near(trial)
            keeper = trial.keeper
            turned = wrap_to_pi(keeper.direction - keeper.goal.outward_yaw)
            given = (
                keeper.ball.position, keeper._launch_velocity, keeper.goal.center,
                keeper.direction.unsqueeze(-1), trial.command.robot_pose(),
            )  # fmt: skip
            trial.close()
            # 공을 뽑을 때 본 골문이 실제로 놓인 골문이다.
            assert turned.abs().max() <= keeper.cfg.sampling.kick_spread + 1e-5
            return torch.cat(given, dim=-1).clone()

    first = balls(1, used=0)
    torch.testing.assert_close(balls(1, used=7), first, rtol=0, atol=0)
    assert not torch.allclose(balls(2, used=0), first)


def test_the_walking_inputs_match_the_keeper_inputs(walk_checkpoint) -> None:
    """두 정책의 입력에서 몸 상태 482개는 자리와 값이 같다. 목표는 로봇 기준이고 킥과 공은 0이다."""
    trial = trials.Trial(None, "play", 2, 0, "cpu")
    with torch.inference_mode():
        walker = WalkPolicy(trial.env, trial.command, walk_checkpoint)
        everyone = torch.ones(2, dtype=torch.bool)
        for step in range(15):
            noise = 0.3 * torch.sin(torch.arange(42.0) + step).reshape(2, 21)
            trial.step(noise)
            walker.after_step(everyone)
        seen, body = walker.observations(), slice(io.PROJECTED_GRAVITY.start, io.LAST_ACTION.stop)
        torch.testing.assert_close(seen[:, body], trial.observations["actor"][:, body])
        assert seen.shape == (2, WALK_OBS_DIM) and walker.standing.all()
        assert (seen[:, :3] == torch.tensor([0.0, 1.0, 0.0])).all() and (seen[:, 483:] == 0).all()
        assert (trial.command.gait_process == 0).all()  # 키퍼는 위상 0에서 이어받는다.

        # 첫 로봇만 5 m 밖의 목표로 걷는다. 거리는 3 m로 줄고, 박자와 위상이 켜진다.
        rows = torch.tensor([True, False])
        walker.set_goal(rows, torch.tensor([[3.0, 4.0, 0.5], [1.0, 0.0, 0.0]]))
        seen = walker.observations()
        torch.testing.assert_close(seen[0, 483:486], torch.tensor([1.8, 2.4, 0.5]))
        assert walker.standing.tolist() == [False, True]
        assert seen[0, 0] >= 1.0 and (seen[1, 483:] == 0).all() and (seen[:, 486:] == 0).all()
    trial.close()
