"""goalkeeper 평가 도구와 Play 입력 검사."""

import functools
import itertools
import math
import re

import pytest
import torch
from goalkeeper_world import DT, QUIET, Drawing, World
from mjlab.envs import ManagerBasedRlEnv

from goalkeeper_mjlab import GOALKEEPER_MJLAB_SRC_PATH
from goalkeeper_mjlab.robots.k1.goalkeeper import (
    WALK_HOME_JOINT_REFERENCE_BY_JOINT,
    WALK_JOINT_ORDER,
)
from goalkeeper_mjlab.tasks.goalkeeper import evaluate as evaluation
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.env_cfgs import inha_k1_goalkeeper_env_cfg
from goalkeeper_mjlab.tasks.goalkeeper.evaluate import (
    EvaluateConfig,
    _cancel,
    _check_shot_options,
    _far,
    _give_balls,
    _give_shots,
    _make_env,
    _pass,
    _shots,
    _Trial,
    evaluate,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp import keeper_typed
from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSightCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_command import WalkGoalCommand
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_input import TerminalGoalInput
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_sampling import GoalKind
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import (
    KEEPER_LEVELS,
    BallKind,
    KeeperProgressCfg,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_sampling import KeeperSamplingCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_signal import KeeperCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.shots import (
    on_target,
    predict_crossing,
    sample_shots,
)

START_POLICY = GOALKEEPER_MJLAB_SRC_PATH / "tasks/goalkeeper/checkpoints/model_29999.pt"

# 시험마다 돌려주기로 한 키(``evaluate.py`` 맨 위의 표). 모든 시험이 ``robots``, ``fallen_percent``를 함께 준다.
# ``shots``가 목표가 잘린 관절마다 더 돌려주는 ``limit_<관절 이름>_percent``는 넣지 않는다.
EXPECTED_KEYS = {
    "shots": {
        "conceded_percent",
        "cleared_percent",
        "clear_time_s",
        "direct_percent",
        "trap_percent",
        "block_only_percent",
        "left_success_percent",
        "right_success_percent",
        "joint_limit_percent",
        "joint_limit_speed_rad_s",
        "hard_landing_percent",
        "max_landing_speed_m_s",
    },
    "landing": {"landing_speed_m_s", "landing_foot_yaw_deg"},
    "stand": {"turning_deg_per_s", "restarts", "feet_width_cm", "height_cm", "knee_deg"},
    "clear": {
        "success_percent",
        "kicked_percent",
        "wrong_touch_percent",
        "time_to_kick_s",
        "angle_error_deg",
        "ball_speed_mps",
    },
    "far": {"approached_m"},
    "pass": {"moved_m"},
    "cancel": {"cancelled", "ball_inputs_after_cancel"},
    "arrive": {"reached", "arrival_s", "restarts", "final_distance_m", "final_heading_rad"},
}


@pytest.fixture(scope="module")
def walker():
    """저장소에 있는 29999. 평가가 goalkeeper의 actor로 옮겨서 쓴다. 실제로 걷는다."""
    return START_POLICY


def test_start_policy_reaches_a_goal_on_flat_ground(walker) -> None:
    """변환한 29999가 새 환경에서 실제로 걸어가 멈추는지 확인한다."""
    result = evaluate(
        EvaluateConfig(
            start_policy=walker, test="arrive", condition="play", num_envs=4, seconds=7.0
        )
    )
    assert result["fallen_percent"] == 0.0 and result["reached"] == 4
    assert result["final_distance_m"] < 0.12
    assert EXPECTED_KEYS["arrive"] <= set(result)


def test_a_side_goal_reports_the_time_to_step_sideways(walker) -> None:
    """``side_goal_m``을 주면 모든 로봇이 왼쪽으로 그만큼 떨어진 목표만 받는다. 걸린 시간은 ``arrival_s``이다."""
    result = evaluate(
        EvaluateConfig(
            start_policy=walker,
            test="arrive",
            condition="play",
            num_envs=2,
            seconds=5.0,
            side_goal_m=0.5,
        )
    )
    assert EXPECTED_KEYS["arrive"] <= set(result)
    assert "arrive_time_s" not in result, "같은 값인 arrival_s가 이미 있다"
    assert result["fallen_percent"] == 0.0 and result["reached"] == 2
    assert result["final_distance_m"] < 0.12
    # 0.5 m를 옆으로 간다. 2 m/s로도 0.25초는 걸리고, 5초 안에 도착했다.
    assert 0.25 < result["arrival_s"] < 5.0


def test_stop_reports_the_slide_and_the_way_back(walker) -> None:
    """걷는 중 0 0 0을 주고 밀린 거리와 되돌아온 거리를 잰다."""
    result = evaluate(
        EvaluateConfig(
            start_policy=walker, test="stop", condition="play", num_envs=4, seconds=6.0
        )
    )
    assert result["fallen_percent"] == 0.0
    assert 0.2 < result["slide_m"] < 1.0
    assert result["came_back_m"] < 0.15


def test_stand_reports_how_fast_the_body_turns(walker) -> None:
    """가만히 서 있는 동안 몸이 도는 속도, 다시 걷기 시작한 횟수, 몸통 높이와 무릎 각도를 잰다."""
    result = evaluate(
        EvaluateConfig(
            start_policy=walker, test="stand", condition="play", num_envs=4, seconds=8.0
        )
    )
    assert result["fallen_percent"] == 0.0 and result["restarts"] == 0.0
    assert 0.0 <= result["turning_deg_per_s"] < 1.0
    assert 15.0 < result["feet_width_cm"] < 25.0
    assert 40.0 < result["height_cm"] < 56.0
    assert 10.0 < result["knee_deg"] < 90.0


def test_straight_reports_body_heading_twist_and_sideways_drift(walker) -> None:
    """정면 목표로 곧게 걸을 때 몸이 돌아간 각도, 좌우로 비틀리는 속도, 옆으로 휜 거리를 잰다."""
    result = evaluate(
        EvaluateConfig(start_policy=walker, test="straight", condition="play", num_envs=4)
    )
    assert result["fallen_percent"] == 0.0
    assert abs(result["heading_deg"]) < 15.0
    assert 0.0 < result["twist_deg_per_s"] < 180.0
    assert abs(result["side_max_cm"]) < 60.0
    assert result["walked_m"] > 2.0


@pytest.mark.parametrize("terrain", ("flat", "rough"))
def test_switch_and_push_run_on_every_terrain(walker, terrain) -> None:
    """학습 조건에서 방향 변경과 밀기 시험이 모든 지형에서 오류 없이 돈다."""
    for test in ("switch", "push"):
        result = evaluate(
            EvaluateConfig(
                start_policy=walker, test=test, terrain=terrain, num_envs=4, seconds=1.0
            )
        )
        assert result["robots"] == 4 and 0.0 <= result["fallen_percent"] <= 100.0


def test_train_condition_has_the_full_joint_errors_from_the_first_reset() -> None:
    """train 조건의 평가는 첫 reset부터 학습 최종 크기의 관절 오차(토크 손실, 영점 오차, 게인 폭)로 잰다.

    학습은 이 셋을 처음 500번에 걸쳐 0에서 올리는데(DESIGN.md 11.1절) 평가 환경은 iteration 0에서
    시작한다. 시간표를 그대로 두면 관절 오차가 없는, 학습 때보다 쉬운 로봇으로 재게 된다.
    """
    cfg = EvaluateConfig(start_policy=START_POLICY, num_envs=4)
    assert cfg.condition == "train"
    env = _make_env(cfg)
    try:
        env.reset(seed=cfg.seed)
        robot = env.scene["robot"]
        # 토크 손실: 다리 관절마다 0~2 Nm. 손실 값이 없는 모터(팔)는 뺀다.
        losses = [
            actuator.torque_loss.max().item()
            for actuator in robot.actuators
            if actuator.torque_loss is not None
        ]
        assert losses, "다리 모터는 손실 값을 가진다"
        assert 1.0 < max(losses) <= 2.0
        # 영점 오차: 관절의 기본 자세가 설정의 홈 자세에서 벗어나 있다(σ 0.05 / 0.025 rad).
        home = torch.tensor(
            [WALK_HOME_JOINT_REFERENCE_BY_JOINT[name] for name in robot.joint_names]
        )
        offset = robot.data.default_joint_pos - home
        assert not torch.allclose(robot.data.default_joint_pos, home.expand_as(offset))
        assert offset.square().mean().sqrt().item() > 0.015
        # 게인 폭: kp와 kd가 기본값에서 벗어나 있다.
        ratios = []
        for actuator in robot.actuators:
            ratios.append((actuator.stiffness / actuator.default_stiffness - 1.0).flatten())
            ratios.append((actuator.damping / actuator.default_damping - 1.0).flatten())
        assert torch.cat(ratios).square().mean().sqrt().item() > 0.02
    finally:
        env.close()


def test_clear_reports_what_happened_to_the_ball(walker) -> None:
    """걷어내기를 배우지 않은 정책도 시험이 끝까지 돌고, 비율이 서로 맞는다."""
    for ball_speed in (0.0, 1.0):
        result = evaluate(
            EvaluateConfig(
                start_policy=walker, test="clear", num_envs=8, seconds=4.0, ball_speed=ball_speed
            )
        )
        assert 0.0 <= result["success_percent"] <= result["kicked_percent"] <= 100.0
        assert 0.0 <= result["wrong_touch_percent"] <= 100.0


def test_cancel_switches_the_signal_off(walker) -> None:
    """걷는 정책은 신호가 꺼지면 평소처럼 걷거나 멈추고 넘어지지 않는다."""
    result = evaluate(
        EvaluateConfig(
            start_policy=walker, test="cancel", condition="play", num_envs=8, seconds=5.0
        )
    )
    assert result["cancelled"] >= 4 and result["fallen_percent"] <= 25.0
    assert result["ball_inputs_after_cancel"] == 0.0


def test_evaluation_rejects_a_bump_height_that_does_not_exist(walker) -> None:
    """요철은 1~2 cm뿐이다. 없는 높이를 다른 지형으로 조용히 바꿔 재면 안 된다."""
    for bump_cm in (0, 3, 4):
        with pytest.raises(ValueError, match="1~2"):
            evaluate(EvaluateConfig(start_policy=walker, terrain="rough", bump_cm=bump_cm))


def test_evaluation_requires_exactly_one_policy() -> None:
    """평가할 정책을 정확히 하나만 받는다."""
    with pytest.raises(ValueError, match="하나만"):
        evaluate(EvaluateConfig())


# --- 골키퍼 시험 ----------------------------------------------------------------------------


@functools.cache
def _measured(test: str) -> dict[str, float | int]:
    """학습 전 정책으로 시험 하나를 작게(로봇 4대, 3초) 돌린 결과. 같은 시험을 보는 테스트들이 함께 쓴다."""
    return evaluate(
        EvaluateConfig(start_policy=START_POLICY, test=test, num_envs=4, seconds=3.0, device="cpu")
    )


@pytest.mark.parametrize("test", ["stand", "landing", "clear", "far", "shots", "cancel", "pass"])
def test_each_test_runs_with_the_start_policy(test) -> None:
    """학습 전 정책으로도 각 시험이 오류 없이 돌고 약속한 키를 돌려준다."""
    result = _measured(test)
    assert EXPECTED_KEYS[test] <= set(result)
    assert {"robots", "fallen_percent"} <= set(result)
    # 비율과 개수는 늘 숫자이다. 시간, 속도, 각도는 그런 일이 한 번도 없었으면 nan이다.
    assert all(
        math.isfinite(float(result[key]))
        for key in result
        if key.endswith("_percent") or key in ("robots", "cancelled")
    )
    assert all(0.0 <= result[key] <= 100.0 for key in result if key.endswith("_percent"))


def test_cancel_turns_ball_inputs_off() -> None:
    """신호를 끈 다음 step부터 정책 입력의 공 46개가 모두 0이다(Review Focus 3)."""
    result = _measured("cancel")
    assert result["cancelled"] > 0 and result["ball_inputs_after_cancel"] == 0.0


def test_shots_put_each_event_in_one_category() -> None:
    """슛 하나는 실점, 바로 걷어냄, 멈추고 걷어냄, 막기만 함 가운데 많아야 하나로 센다."""
    result = _measured("shots")
    cleared = result["direct_percent"] + result["trap_percent"]
    assert result["cleared_percent"] == pytest.approx(cleared)
    counted = result["conceded_percent"] + cleared + result["block_only_percent"]
    assert counted <= 100.0 + 1e-6


def test_shots_name_the_joints_whose_targets_were_cut() -> None:
    """진짜 환경에서 관절별 키는 정책의 관절 이름으로 나오고, 전체 비율은 관절별 비율과 맞는다.

    어느 관절이든 잘린 step의 비율은 가장 자주 잘린 관절의 비율보다 작지 않고, 관절별 비율의 합보다
    크지 않다(값마다 소수 첫째 자리로 맞춘 만큼의 차이는 둔다).
    """
    result = _measured("shots")
    joints = {
        key.removeprefix("limit_").removesuffix("_percent"): value
        for key, value in result.items()
        if key.startswith("limit_")
    }
    assert set(joints) <= set(WALK_JOINT_ORDER)
    overall = result["joint_limit_percent"]
    if not joints:
        assert overall == 0.0
        return
    assert max(joints.values()) - 0.05 <= overall <= sum(joints.values()) + 0.05 * len(joints)


def test_landing_measures_the_walk_of_the_start_policy() -> None:
    """정면으로 걷는 동안의 착지 속도와 발 각도를 걷기 지표에서 꺼낸다. 29999는 발을 살살 딛는다."""
    result = _measured("landing")
    # 학습 조건에서 잰 29999의 값은 착지 0.44~0.49 m/s, 발 각도 4.0~4.6도였다.
    assert 0.1 < result["landing_speed_m_s"] < 1.5
    assert 0.0 < result["landing_foot_yaw_deg"] < 20.0


def test_a_shot_is_cancelled_a_fifth_of_a_second_after_its_signal() -> None:
    """cancel 시험의 홀수 번째 로봇은 슛을 받고, 정책이 신호 1을 0.2초(10 step) 본 뒤에 신호가 꺼진다."""
    trial = _Trial(
        EvaluateConfig(
            start_policy=START_POLICY,
            test="cancel",
            condition="play",
            num_envs=4,
            seconds=4.0,
            speed=(2.0, 2.5),
        )
    )
    try:
        keeper = trial.command.keeper
        signals, kinds = [], keeper.kind.clone()
        step = trial.step

        def watched() -> None:
            """정책이 이번 step에 보는 신호를 적고 한 step 돈다."""
            signals.append(keeper.active.clone())
            if len(signals) == 1:
                kinds.copy_(keeper.kind)
            step()

        trial.step = watched
        result = _cancel(trial)
    finally:
        trial.env.close()
    assert all(kind in (BallKind.NEAR, BallKind.FAR) for kind in kinds[0::2].tolist())
    assert kinds[1::2].tolist() == [BallKind.GROUND, BallKind.GROUND]
    # 2 m/s가 넘는 땅볼은 신호가 켜지고 0.2초 뒤에도 로봇에서 2 m 넘게 떨어져 있다. 이벤트가 스스로
    # 끝날 수 없으므로, 신호 1인 step이 정확히 10개라는 것은 시험이 0.2초 뒤에 껐다는 뜻이다.
    assert torch.stack(signals)[:, 1::2].sum(dim=0).tolist() == [10, 10]
    assert result["cancelled"] >= 2 and result["ball_inputs_after_cancel"] == 0.0


@pytest.mark.parametrize("test", ["clear", "far", "shots", "cancel", "pass"])
def test_typed_balls_are_refused_on_rough_terrain(test) -> None:
    """직접 주는 공과 슛은 평지에서만 받는다. 요철 지형으로 부르면 환경을 만들기 전에 끝낸다."""
    with pytest.raises(ValueError, match="평지에서만"):
        evaluate(
            EvaluateConfig(
                start_policy=START_POLICY,
                test=test,
                terrain="rough",
                num_envs=4,
                seconds=1.0,
                device="cpu",
            )
        )


SHOT_TESTS = ("shots", "cancel", "pass")  # ``--speed``와 ``--level``을 쓰는 시험


@pytest.fixture
def no_simulator(monkeypatch) -> None:
    """평가가 환경을 만들려고 하면 실패하게 한다. 조건이 틀린 평가는 환경을 만들기 전에 끝나야 한다."""

    def build(*arguments, **options) -> None:
        """환경을 만드는 대신 실패한다."""
        raise AssertionError("환경을 만들기 전에 끝내야 한다")

    monkeypatch.setattr(evaluation, "ManagerBasedRlEnv", build)


@pytest.mark.parametrize("test", SHOT_TESTS)
@pytest.mark.parametrize("speed", ((0.0, 2.5), (-1.0, 2.5), (3.0, 2.0)))
def test_evaluation_refuses_a_speed_range_that_is_not_a_range(no_simulator, test, speed) -> None:
    """도착 속도 구간은 0보다 크고 앞의 값이 뒤의 값보다 크지 않아야 한다. 세 시험이 같은 검사를 쓴다."""
    with pytest.raises(ValueError, match="--speed.*크지 않아야"):
        evaluate(EvaluateConfig(start_policy=START_POLICY, test=test, speed=speed, num_envs=4))


@pytest.mark.parametrize(
    ("test", "kind", "speed", "slowest"),
    (
        ("shots", "ground", (0.4, 2.5), "0.5"),
        ("shots", "mid", (0.5, 2.5), "3"),
        ("shots", "high", (2.9, 4.5), "3"),
        ("cancel", "mid", (0.5, 2.5), "3"),
        ("cancel", "ground", (0.2, 0.4), "0.5"),
        ("pass", "ground", (0.4, 2.5), "0.5"),
        ("pass", "high", (0.3, 4.5), "0.5"),  # 지나가는 공은 --kind와 상관없이 땅볼이다.
    ),
)
def test_evaluation_refuses_shots_slower_than_training_makes(
    no_simulator, test, kind, speed, slowest
) -> None:
    """``--speed``의 앞의 값이 그 종류에서 학습이 만드는 가장 느린 슛보다 느리면, 그 속도를 알려 주고 끝낸다.

    땅볼은 0.5, 중간과 높은 슛은 3.0 m/s부터이다(``KeeperProgressCfg.cap_slowest``). 더 느린 뜬 공은
    학습에 없고 로봇 바로 앞에서 출발하게 된다(0.5 m/s x 0.4초 = 0.2 m).
    """
    cfg = EvaluateConfig(start_policy=START_POLICY, test=test, kind=kind, speed=speed, num_envs=4)
    with pytest.raises(ValueError, match=rf"--speed.*가장 느린 .* {re.escape(slowest)} m/s"):
        evaluate(cfg)


@pytest.mark.parametrize("test", SHOT_TESTS)
@pytest.mark.parametrize("level", (0, len(KEEPER_LEVELS) + 1, 9, -1))
def test_evaluation_refuses_a_level_that_does_not_exist(no_simulator, test, level) -> None:
    """고정할 단계는 1부터 마지막 단계(6)까지이다. 없는 단계를 가까운 단계로 조용히 바꿔 재면 안 된다."""
    with pytest.raises(ValueError, match="--level.*1~6"):
        evaluate(EvaluateConfig(start_policy=START_POLICY, test=test, level=level, num_envs=4))


def test_the_speed_and_level_check_accepts_what_training_makes() -> None:
    """경계의 값은 받는다: 가장 느린 슛과 같은 속도, 첫 단계와 마지막 단계, 기본값.

    ``pass``는 ``--kind``가 무엇이든 땅볼의 값(0.5 m/s)으로 본다.
    """
    progress = KeeperProgressCfg()
    assert progress.cap_slowest == (0.5, 3.0, 3.0)
    for kind, slowest in zip(("ground", "mid", "high"), progress.cap_slowest, strict=True):
        for level in (1, len(KEEPER_LEVELS)):
            for test in ("shots", "cancel"):
                cfg = EvaluateConfig(test=test, kind=kind, speed=(slowest, slowest), level=level)
                _check_shot_options(cfg, progress)
    _check_shot_options(EvaluateConfig(test="pass", kind="mid", speed=(0.5, 2.5)), progress)
    for test in SHOT_TESTS:
        _check_shot_options(EvaluateConfig(test=test), progress)  # 땅볼 0.5~2.5 m/s, 5단계


# --- 적어 둔 대로 움직이는 가짜 시험 ----------------------------------------------------------
#
# 학습 전 정책은 걷어내지도 뛰지도 않아서, 진짜 환경으로는 재는 코드의 대부분을 지나가지 못한다.
# 아래 테스트는 가짜 세계의 로봇과 공을 손으로 움직이고, 재는 코드는 진짜 그대로 돌린다.


def _scripted_trial(world: World, command: WalkGoalCommand, cfg: EvaluateConfig, script) -> _Trial:
    """시뮬레이터와 정책 대신 ``script``가 로봇과 공을 움직이는 시험을 만든다.

    ``script(step)``은 step마다 가짜 세계를 고친다. 넘어뜨릴 로봇의 번호들을 돌려주면, 환경이 하듯
    그 로봇의 episode를 새로 시작하고(그 로봇만 dt 0으로 갱신) 넘어진 로봇으로 적는다.
    """
    trial = _Trial.__new__(_Trial)
    trial.cfg, trial.env, trial.command = cfg, world.env, command
    trial.rng = torch.Generator().manual_seed(cfg.seed)
    trial.fallen = torch.zeros(world.count, dtype=torch.bool)
    steps = itertools.count()

    def step() -> None:
        """적어 둔 일을 하고 공과 명령을 한 step 진행한다."""
        fell = script(next(steps))
        world._advance((0.0, 0.0))
        dt = torch.full((world.count,), DT)
        if fell:
            ids = torch.tensor(fell)
            command.reset(ids)
            dt[ids] = 0.0
            trial.fallen[ids] = True
        command.compute(dt)

    trial.step = step
    return trial


def _quiet_keeper(**sampling) -> KeeperCfg:
    """잡음 없는 공 좌표. ``sampling``으로 공 상황을 뽑는 설정을 바꾼다."""
    return KeeperCfg(sight=BallSightCfg(**QUIET), sampling=KeeperSamplingCfg(**sampling))


def _spy_on_sampled_shots(command: WalkGoalCommand) -> list[tuple[torch.Tensor, ...]]:
    """``command.set_sampled_shot``이 불릴 때마다 (종류, 도착 속도, 로봇 번호, 돌려준 좌우)를 모은다."""
    given: list[tuple[torch.Tensor, ...]] = []
    sampled = command.set_sampled_shot

    def spy(kind, speed, env_ids=None) -> torch.Tensor:
        """원래 함수를 부르고, 받은 값과 돌려준 좌우를 적는다."""
        lateral = sampled(kind, speed, env_ids)
        given.append((kind, speed, env_ids, lateral))
        return lateral

    command.set_sampled_shot = spy
    return given


def test_evaluation_takes_its_near_balls_from_the_training_sampler() -> None:
    """``clear``와 ``cancel``의 공은 학습의 가까운 공이고, 같은 seed이면 환경이 난수를 더 써도 같다."""
    count = 200
    placed = []
    for wasted in (0, 7):
        torch.manual_seed(0)
        world = World(count)
        command = world.command()
        cfg = EvaluateConfig(test="clear", num_envs=count, ball_speed=0.4)
        trial = _scripted_trial(world, command, cfg, lambda step: None)
        torch.rand(wasted)  # 자세를 잡는 동안 넘어진 로봇의 reset이 쓴 난수
        _give_balls(trial)
        keeper = command.keeper
        assert torch.all(keeper.kind == int(BallKind.NEAR)) and keeper.active.all()
        assert keeper.progress.level_index == len(KEEPER_LEVELS) - 1
        speed = torch.linalg.vector_norm(keeper.ball.velocity[:, :2], dim=-1)
        torch.testing.assert_close(speed, torch.full((count,), 0.4))
        placed.append(keeper.ball.position.clone())
    assert torch.equal(*placed)


def test_evaluation_takes_its_shots_from_the_training_sampler(monkeypatch) -> None:
    """평가는 도착 속도만 뽑고, 슛은 학습과 같은 함수로 뽑은 것을 준다(``set_sampled_shot``).

    좌우, 거리, 높이를 평가가 따로 만들지 않는다. 슛이 골문으로 향하는지와 좌우가 막을 수 있는 범위
    안인지는 그 함수의 검사(``test_goalkeeper_goal.py``)가 본다. 여기서는 평가가 그 함수에 무엇을
    넘기고, 돌려받은 좌우를 그대로 쓰는지를 본다.
    """
    torch.manual_seed(0)
    count = 400
    world = World(count)
    command = world.command()  # 학습과 같이 골문의 방향, 거리, 크기를 무작위로 놓는다.
    keeper = command.keeper
    assert keeper.progress.level.reach_scale == 0.75, "1단계에서 시작한다"
    cfg = EvaluateConfig(test="shots", kind="mid", speed=(3.0, 4.5), level=5, num_envs=count)
    trial = _scripted_trial(world, command, cfg, lambda step: None)
    given = _spy_on_sampled_shots(command)
    scales: list[float] = []  # 슛을 뽑는 함수가 받은 좌우 범위 배율

    def sampler(*arguments):
        """받은 좌우 범위 배율을 적고 진짜 함수로 뽑는다."""
        scales.append(arguments[5])
        return sample_shots(*arguments)

    def hand_made(*arguments) -> None:
        """평가가 슛을 직접 만들어 주면 실패한다."""
        raise AssertionError("평가는 좌우, 높이, 거리를 직접 정하지 않는다")

    monkeypatch.setattr(keeper_typed, "sample_shots", sampler)
    command.set_shot = hand_made
    everyone = torch.arange(count)
    lateral = _give_shots(trial, everyone)

    ((kind, speed, env_ids, drawn),) = given
    assert torch.equal(env_ids, everyone) and torch.all(kind == int(BallKind.MID))
    assert speed.min() >= 3.0 and speed.max() <= 4.5
    assert speed.min() < 3.1 and speed.max() > 4.4, "구간에서 고르게 뽑는다"
    assert lateral is drawn, "돌려준 좌우를 그대로 쓴다"
    # 단계와 그 종류의 속도 상한을 고정한 뒤에 뽑았다. 5단계의 좌우 범위 배율은 1.0이다.
    assert keeper.progress.level_index == 4 and keeper.progress.caps[BallKind.MID] == 4.5
    assert scales == [KEEPER_LEVELS[4].reach_scale] == [1.0]
    assert torch.all(keeper.kind == int(BallKind.MID)) and keeper.pending.all()
    assert on_target(keeper.ball.position, keeper.ball.velocity, keeper.goal).all()
    crossing = predict_crossing(
        keeper.ball.position, keeper.ball.velocity, world.pose()[:, :2], keeper.ball.radius
    )
    assert crossing.valid.all()
    torch.testing.assert_close(crossing.lateral, lateral, atol=1e-3, rtol=0)
    assert (lateral > 0).float().mean().item() == pytest.approx(0.5, abs=0.1), "좌우 반반"

    # 일부 로봇에만 줄 수 있다(cancel 시험). 받지 않은 로봇의 공은 그대로이다.
    before = keeper.ball.position.clone()
    some = torch.tensor([1, 3])
    assert _give_shots(trial, some).shape == (2,)
    assert torch.equal(given[-1][2], some)
    rest = torch.ones(count, dtype=torch.bool)
    rest[some] = False
    assert torch.equal(keeper.ball.position[rest], before[rest])


def test_shots_sort_each_outcome_and_measure_joint_limits_and_landings() -> None:
    """슛 여섯 개가 서로 다르게 끝나는 장면으로 결과 분류, 걷어낸 시간, 관절 한계, 착지를 확인한다.

    | 로봇 | 일어나는 일 | 세는 곳 |
    |---|---|---|
    | 0 | 아무것도 하지 않는다. 공이 골문에 들어간다. | 실점 |
    | 1 | 발 앞에 온 공을 바로 세게 찬다. 관절 목표가 두 번 잘리고, 한 발을 살살 내려 디딘다. | 바로 걷어냄 |
    | 2 | 공을 발 앞에 세우고 그대로 둔다. | 막기만 함 |
    | 3 | 공을 발 앞에 세우고 0.3초 뒤에 찬다. 그 사이에 뛰었다가 쿵 내려 디딘다. | 멈추고 걷어냄 |
    | 4 | 슛이 오기 전에 넘어진다. 그 뒤에 쿵 내려 디딘다. | 어디에도 세지 않는다 |
    | 5 | 약하게 차서 공이 홈 근처에 멈추고, 다시 켜진 신호에서 자책골이 난다. | 바로 걷어냄 |

    슛은 학습과 같은 함수로 뽑은 것이어서 오는 방향과 좌우가 로봇마다 다르다. 좌우 성공률은 뽑힌
    좌우의 부호로 나눈 것과 견준다.
    """
    torch.manual_seed(0)
    count = 6
    world = World(count)
    robot, ball, joints = world.robot, world.ball, world.gait
    # 관절은 셋이고 90% 범위는 모두 -1~1 rad이다. 명령이 읽는 박자 action이 관절 action 노릇도 한다.
    robot.soft_joint_pos_limits = torch.tensor([-1.0, 1.0]).repeat(count, 3, 1)
    robot.joint_vel = torch.zeros((count, 3))
    joints.position_target, joints.target_ids = torch.zeros((count, 3)), torch.arange(3)
    joints.target_names = ["Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch"]
    # 골문은 로봇 바로 뒤 0.5 m의 중형이다. 골라인은 x = -0.5이고 공은 +x에서 온다.
    command = world.command(
        keeper=_quiet_keeper(goal_yaw_spread=0.0, home_distance=(0.5, 0.5), large_goal_share=0.0)
    )
    keeper = command.keeper
    # 4.5 m/s로 도착하는 땅볼. 4 m/s보다 빨라서 발 앞에 세우면 "발 앞에 멈춤" 판정이 난다.
    # seed 0이면 여섯 슛에 왼쪽과 오른쪽이 모두 있다(아래에서 좌우 성공률을 따로 견준다).
    cfg = EvaluateConfig(
        test="shots", kind="ground", speed=(4.5, 4.5), num_envs=count, seconds=4.0, seed=0
    )
    arrived: dict[int, int] = {}  # 공이 발 앞에 온 step
    signal_on: dict[int, int] = {}  # 신호가 켜진 것을 본 step
    watched = [0]  # 넘어지지 않은 로봇의 정책이 신호 1을 본 step의 수(로봇-step)
    given = _spy_on_sampled_shots(command)

    def touch(index: int, speed: float, swing: float = 0.0) -> None:
        """로봇 ``index``가 발 앞 0.25 m의 공에 닿아 공이 +x로 ``speed``(m/s)가 된 한 step을 만든다."""
        world.contact[index, ..., 0] = 10.0
        ball.root_link_pos_w[index] = torch.tensor([0.25, 0.0, 0.103])
        ball.root_link_lin_vel_w[index] = torch.tensor([speed, 0.0, 0.0])
        robot.body_link_lin_vel_w[index, :, 0] = swing

    def hop(index: int, since: int, feet: list[int], falling: float) -> None:
        """``since`` step 전에 발을 떼고, 다음 step에 ``falling``(m/s)으로 내려오고, 그다음 step에 닿는다."""
        if since == 0:
            world.feet_contact[index, feet] = 0.0
            robot.body_link_lin_vel_w[index, feet, 2] = 0.5
        elif since == 1:
            robot.body_link_lin_vel_w[index, feet, 2] = -falling
        elif since == 2:
            world.feet_contact[index, feet, :, 2] = 50.0
            robot.body_link_lin_vel_w[index, feet, 2] = 0.0

    def script(step: int) -> list[int]:
        """이번 step에 일어나는 일을 가짜 세계에 적는다. 넘어지는 로봇의 번호들을 돌려준다."""
        world.contact[:] = 0.0
        robot.body_link_lin_vel_w[..., 0] = 0.0
        joints.position_target[:] = 0.0
        robot.joint_vel[:] = 0.0
        for index in range(count):
            if keeper.active[index] and index not in signal_on:
                signal_on[index] = step
            if ball.root_link_pos_w[index, 0] < 0.3 and index not in arrived:
                arrived[index] = step
            # 로봇 4는 step 3에 넘어진다. 넘어지는 step부터는 세지 않는다.
            watched[0] += int(keeper.active[index] and not (index == 4 and step >= 3))
        since = {index: step - first for index, first in arrived.items()}
        if since.get(1) == 0:
            touch(1, 3.5, swing=1.0)
            # 셋째 관절의 목표가 범위를 넘는다. 더 빠른 둘째 관절은 잘리지 않았으므로 세지 않는다.
            joints.position_target[1, 2] = 1.2
            robot.joint_vel[1] = torch.tensor([0.5, 9.0, 4.0])
        if since.get(1) == 1:
            joints.position_target[1, 0] = -1.5
            robot.joint_vel[1] = torch.tensor([-6.0, 0.0, 0.0])
        if since.get(1) == 60:  # 신호가 꺼진 뒤에 잘린 목표는 세지 않는다.
            joints.position_target[1, 1] = 2.0
            robot.joint_vel[1] = torch.tensor([0.0, 20.0, 0.0])
        if 1 in since:
            hop(1, since[1] - 3, [0], falling=0.6)
        for index in (2, 3):
            if since.get(index) == 0:
                touch(index, 0.0)
        if since.get(3) == 15:
            touch(3, 3.5)
        if 3 in since:
            hop(3, since[3] - 1, [0, 1], falling=2.5)
        if since.get(5) == 0:
            touch(5, 1.2, swing=1.0)
        if since.get(5) == 30:  # 굴러가던 공이 홈에서 0.8 m 앞에 멈춘다. 신호가 다시 켜진다.
            ball.root_link_pos_w[5] = torch.tensor([0.8, 0.0, 0.103])
            ball.root_link_lin_vel_w[5] = 0.0
        if since.get(5) == 40:  # 다시 켜진 신호에서 공이 골문으로 들어간다.
            ball.root_link_pos_w[5] = torch.tensor([-0.3, 0.0, 0.103])
            ball.root_link_lin_vel_w[5] = torch.tensor([-3.0, 0.0, 0.0])
        if step == 10:  # 넘어진 로봇의 신호는 0이다. 잘린 목표를 세지 않는다.
            joints.position_target[4, 0] = 3.0
        hop(4, step - 30, [0, 1], falling=2.5)
        return [4] if step == 3 else []

    result = _shots(_scripted_trial(world, command, cfg, script))
    assert set(arrived) == {0, 1, 2, 3, 5}, "넘어진 로봇의 공은 치워져서 오지 않는다"
    # 신호는 공이 오기 전에 켜진다.
    assert all(signal_on[index] < arrived[index] for index in arrived)
    sixth, third = pytest.approx(100.0 / 6, abs=0.05), pytest.approx(100.0 / 3, abs=0.05)
    assert result["conceded_percent"] == sixth, "자책골은 준 슛의 실점이 아니다"
    assert result["direct_percent"] == third and result["trap_percent"] == sixth
    assert result["cleared_percent"] == 50.0 and result["block_only_percent"] == sixth
    # 좌우는 뽑힌 좌우의 부호이다(왼쪽이 +). 성공은 실점하지 않고 넘어지지 않은 것이다.
    ((_, _, _, lateral),) = given
    left = lateral >= 0.0
    succeeded = torch.tensor([False, True, True, True, False, True])
    expected = {
        side: 100.0 * (succeeded & chosen).sum().item() / chosen.sum().item()
        for side, chosen in (("left", left), ("right", ~left))
    }
    assert expected["left"] != expected["right"], "좌우를 바꿔 세면 드러나는 장면이어야 한다"
    assert result["left_success_percent"] == pytest.approx(expected["left"], abs=0.05)
    assert result["right_success_percent"] == pytest.approx(expected["right"], abs=0.05)
    # 걷어냄 판정은 닿은 step을 넣어 10 step 뒤에 나고, 그다음 step을 시작할 때 읽힌다.
    judged = {1: arrived[1] + 10, 3: arrived[3] + 15 + 10, 5: arrived[5] + 10}
    times = [(judged[index] - signal_on[index]) * DT for index in judged]
    assert result["clear_time_s"] == pytest.approx(sum(times) / 3, abs=1e-3)
    # 관절 한계는 신호가 1인 로봇-step 가운데의 비율이다. 로봇 1이 2 step에 관절 하나씩 잘렸다.
    # 신호가 꺼진 뒤에만 잘린 무릎과, 넘어진 로봇의 잘린 목표는 세지 않는다.
    assert watched[0] > 100
    assert result["joint_limit_percent"] == pytest.approx(100.0 * 2 / watched[0], abs=0.05)
    each = pytest.approx(100.0 * 1 / watched[0], abs=0.05)
    assert result["limit_Left_Hip_Yaw_percent"] == each
    assert result["limit_Left_Ankle_Pitch_percent"] == each
    assert "limit_Left_Knee_Pitch_percent" not in result
    assert result["joint_limit_speed_rad_s"] == 6.0
    assert result["hard_landing_percent"] == sixth
    assert result["max_landing_speed_m_s"] == pytest.approx((0.6 + 2.5) / 2)


def _two_robots_watching_a_fast_shot() -> tuple[World, WalkGoalCommand, EvaluateConfig]:
    """관절 한계를 세는 장면: 로봇 둘이 8 m/s의 땅볼을 받고, 정책이 신호 1을 10 step씩 본다.

    8 m/s의 땅볼은 놓자마자 골라인까지 1.5초 안이어서 신호가 첫 갱신에 켜진다. 0.22초(11 step) 가운데
    정책은 첫 step만 신호 0을 보고 나머지 10 step은 신호 1을 본다. 3 m 넘게 떨어져 출발한 공은 그동안
    로봇에 닿지 않는다. 관절은 셋이고 90% 범위는 모두 -1~1 rad이다.
    """
    torch.manual_seed(0)
    world = World(2)
    robot, joints = world.robot, world.gait
    robot.soft_joint_pos_limits = torch.tensor([-1.0, 1.0]).repeat(2, 3, 1)
    robot.joint_vel = torch.zeros((2, 3))
    joints.position_target, joints.target_ids = torch.zeros((2, 3)), torch.arange(3)
    joints.target_names = ["Left_Hip_Yaw", "Left_Knee_Pitch", "Left_Ankle_Pitch"]
    command = world.command(
        keeper=_quiet_keeper(goal_yaw_spread=0.0, home_distance=(0.5, 0.5), large_goal_share=0.0)
    )
    cfg = EvaluateConfig(test="shots", kind="ground", speed=(8.0, 8.0), num_envs=2, seconds=0.22)
    return world, command, cfg


def test_joint_limits_are_a_share_of_the_signal_on_steps_overall_and_per_joint() -> None:
    """관절 한계는 로봇의 비율이 아니라 시간의 비율이다: 신호가 1인 로봇-step 가운데 목표가 잘린 step.

    로봇 둘의 정책이 신호 1을 10 step씩 본다. 로봇 0의 무릎 목표가 그 가운데 3 step에 잘리면 전체도
    무릎도 3 / 20 = 15 %이다. "한 번이라도 잘린 로봇의 비율"로 세면 50 %가 된다. 한 step에 관절 둘이
    잘려도 그 step은 한 번만 세고, 한 번도 잘리지 않은 관절은 키가 없다.
    """
    world, command, cfg = _two_robots_watching_a_fast_shot()
    robot, joints, keeper = world.robot, world.gait, command.keeper
    watched = torch.zeros(2, dtype=torch.long)  # 로봇마다 정책이 신호 1을 본 step 수

    def script(step: int) -> None:
        """로봇 0의 무릎 목표가 step 3, 4, 7에, 발목 목표가 step 4에 범위를 넘는다."""
        watched.add_(keeper.active)
        joints.position_target[:] = 0.0
        robot.joint_vel[:] = 0.0
        if step == 0:  # 신호가 0일 때 잘린 목표는 세지 않는다.
            joints.position_target[1, 0] = 2.0
            robot.joint_vel[1, 0] = 30.0
        if step in (3, 4, 7):
            joints.position_target[0, 1] = 1.3
            robot.joint_vel[0, 1] = 2.0 + step
        if step == 4:
            joints.position_target[0, 2] = -1.1
            robot.joint_vel[0, 2] = -3.0

    result = _shots(_scripted_trial(world, command, cfg, script))
    assert watched.tolist() == [10, 10]
    assert result["joint_limit_percent"] == 15.0
    assert result["limit_Left_Knee_Pitch_percent"] == 15.0
    assert result["limit_Left_Ankle_Pitch_percent"] == 5.0
    limit_keys = {key for key in result if key.startswith("limit_")}
    assert limit_keys == {"limit_Left_Knee_Pitch_percent", "limit_Left_Ankle_Pitch_percent"}
    # 잘린 step에 잘린 관절의 속도 가운데 가장 큰 값(step 7의 무릎). 잘린 적이 없는 로봇 1은 평균에 없다.
    assert result["joint_limit_speed_rad_s"] == 9.0
    assert EXPECTED_KEYS["shots"] <= set(result)


def test_joint_limits_count_a_robot_that_falls_only_until_it_falls() -> None:
    """넘어진 로봇의 step은 넘어지기 전까지만 분모와 분자에 넣고, 속도의 평균에서는 그 로봇을 뺀다.

    로봇 1이 step 6에 넘어진다. 그 로봇의 신호 1인 step은 1~5의 다섯 개만 세므로 분모는 10 + 5 = 15이다.
    무릎 목표는 로봇 0이 3 step, 로봇 1이 step 2와 넘어지는 step 6에 잘렸다. 넘어지는 step은 세지
    않으므로 4 / 15 = 26.7 %이다.
    """
    world, command, cfg = _two_robots_watching_a_fast_shot()
    robot, joints, keeper = world.robot, world.gait, command.keeper
    watched = torch.zeros(2, dtype=torch.long)

    def script(step: int) -> list[int]:
        """로봇 0의 무릎 목표가 step 3, 4, 7에, 로봇 1의 것이 step 2와 6에 범위를 넘는다. 로봇 1은 step 6에 넘어진다."""
        watched.add_(keeper.active)
        joints.position_target[:] = 0.0
        robot.joint_vel[:] = 0.0
        if step in (3, 4, 7):
            joints.position_target[0, 1] = 1.3
            robot.joint_vel[0, 1] = 2.0 + step
        if step in (2, 6):
            joints.position_target[1, 1] = 1.3
            robot.joint_vel[1, 1] = 50.0
        return [1] if step == 6 else []

    result = _shots(_scripted_trial(world, command, cfg, script))
    # 로봇 1의 정책은 넘어지는 step까지 신호 1을 여섯 번 보았다. 넘어진 뒤에는 신호가 0이다.
    assert watched.tolist() == [10, 6]
    assert result["joint_limit_percent"] == pytest.approx(100.0 * 4 / 15, abs=0.05)
    assert result["limit_Left_Knee_Pitch_percent"] == pytest.approx(100.0 * 4 / 15, abs=0.05)
    assert {key for key in result if key.startswith("limit_")} == {"limit_Left_Knee_Pitch_percent"}
    assert result["joint_limit_speed_rad_s"] == 9.0, "넘어진 로봇 1의 50 rad/s는 평균에 넣지 않는다"


def test_far_measures_how_much_closer_the_robot_came_to_a_ball_that_stayed() -> None:
    """먼 공 2.5 m 쪽으로 다가간 거리를 재고, 공이 움직인 로봇은 평균에서 뺀다."""
    world = World(3)
    command = world.command(keeper=_quiet_keeper())

    def script(step: int) -> None:
        """로봇 0과 2가 공 쪽으로 1 m 걷는다. 로봇 2는 걷는 도중에 공을 건드려 굴린다."""
        if step < 100:
            world.robot.root_link_pos_w[[0, 2], 0] += 0.01
        if step == 50:
            world.ball.root_link_lin_vel_w[2, 0] = 1.0

    cfg = EvaluateConfig(test="far", num_envs=3, seconds=2.5)
    result = _far(_scripted_trial(world, command, cfg, script))
    assert result == {"approached_m": pytest.approx(0.5, abs=1e-3)}  # 로봇 0은 1 m, 로봇 1은 0 m


def test_pass_measures_the_farthest_move_and_refuses_a_signal() -> None:
    """지나가는 공을 주고 처음 자리에서 가장 멀리 벗어난 거리를 잰다. 신호가 켜지면 오류로 끝낸다."""
    cfg = EvaluateConfig(test="pass", num_envs=2, seconds=1.0, speed=(2.0, 2.5))
    world = World(2)
    command = world.command(keeper=_quiet_keeper())

    def sidestep(step: int) -> None:
        """로봇 0이 옆으로 0.4 m 갔다가 제자리로 돌아온다."""
        world.robot.root_link_pos_w[0, 1] += 0.02 if step < 20 else -0.02 if step < 40 else 0.0

    result = _pass(_scripted_trial(world, command, cfg, sidestep))
    assert result == {"moved_m": pytest.approx(0.2, abs=1e-3)}  # 0.4 m와 0 m의 평균
    speed = torch.linalg.vector_norm(world.ball.root_link_lin_vel_w[:, :2], dim=-1)
    assert torch.all(speed > 1.5), "공은 구르고 있다"
    assert not command.keeper.active.any() and command.guarding.all()

    world = World(2)
    command = world.command(keeper=_quiet_keeper())

    def give_a_ball(step: int) -> None:
        """도중에 로봇 1에 가까운 공을 준다. 신호가 켜진다."""
        if step == 5:
            command.set_ball(torch.tensor([[0.8, 0.0]]), torch.zeros(1), env_ids=torch.tensor([1]))

    with pytest.raises(RuntimeError, match="신호"):
        _pass(_scripted_trial(world, command, cfg, give_a_ball))


# --- Play --------------------------------------------------------------------------------


def test_play_puts_the_goal_straight_behind_the_robot() -> None:
    """Play에서는 골문을 로봇의 바로 뒤, 거리 범위의 가운데에 놓는다. 학습은 그대로 무작위이다."""
    cfg = inha_k1_goalkeeper_env_cfg(play=True).commands["motion"].keeper.sampling
    assert cfg.goal_yaw_spread == 0.0 and cfg.home_distance == (0.65, 0.65)
    low, high = KeeperSamplingCfg().home_distance
    assert cfg.home_distance[0] == pytest.approx((low + high) / 2.0)
    training = inha_k1_goalkeeper_env_cfg(num_envs=4).commands["motion"].keeper.sampling
    assert training == KeeperSamplingCfg()


def test_play_places_typed_balls_and_shots_and_draws_the_goal() -> None:
    """Play 화면 없이 확인한다: 입력한 공이 놓이고, 입력한 슛이 굴러오고, 골문이 선으로 그려진다."""
    env_cfg = inha_k1_goalkeeper_env_cfg(play=True)
    env_cfg.commands["motion"].play_terminal_input = False  # 줄은 아래에서 직접 넣는다.
    env = ManagerBasedRlEnv(env_cfg, device="cpu")
    try:
        env.reset(seed=1)
        command: WalkGoalCommand = env.command_manager.get_term("motion")
        keeper, ball = command.keeper, env.scene["ball"].data
        still = torch.zeros((env.num_envs, 21))

        def typed(line: bytes) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            """줄 하나를 입력한 것처럼 넣고, 그때 로봇의 ``[x, y]``와 앞, 왼쪽 방향을 돌려준다."""
            pose = command.robot_pose()[0]
            command._apply_typed(TerminalGoalInput._parse(line))
            forward = torch.stack((pose[2].cos(), pose[2].sin()))
            return pose[:2].clone(), forward, torch.stack((-forward[1], forward[0]))

        # 공: 로봇 앞 0.8 m, 왼쪽 0.2 m의 바닥에 놓이고 신호가 바로 켜진다.
        robot, forward, left = typed(b"c 0.8 0.2 0")
        assert keeper.active.all() and command.kind.item() == GoalKind.KEEPER
        for _ in range(5):
            env.step(still)
        spot = robot + 0.8 * forward + 0.2 * left
        torch.testing.assert_close(ball.root_link_pos_w[0, :2], spot, atol=0.01, rtol=0)
        height = ball.root_link_pos_w[0, 2].item()
        assert height == pytest.approx(keeper.ball.radius.item(), abs=0.01), "바닥에 놓였다"

        # 슛: 4 m 앞에서 왼쪽 0.2 m를 지나는 길로 굴러온다. 로봇은 신호가 켜질 때까지 0 0 0으로 서 있다.
        robot, forward, left = typed(b"s 0.2 0 2")
        assert keeper.pending.all() and (keeper.kind == BallKind.GROUND).all()
        assert command.kind.item() == GoalKind.HOLD
        start = robot + 4.0 * forward + 0.2 * left
        torch.testing.assert_close(keeper.ball.position[0, :2], start, atol=1e-5, rtol=0)
        for _ in range(10):
            env.step(still)
        rolled = ball.root_link_pos_w[0, :2] - start
        # 0.2초 동안 sqrt(2^2 + 2 x 0.3 x 4) = 2.53 m/s쯤으로 로봇 쪽으로 굴렀고 옆으로는 벗어나지 않았다.
        assert (rolled * forward).sum().item() == pytest.approx(-math.sqrt(6.4) * 0.2, abs=0.03)
        assert (rolled * left).sum().abs().item() < 0.01

        # 골문: 로봇 바로 뒤 0.65 m에 두 기둥과 가로대가 그려진다.
        drawing = Drawing()
        command._debug_vis_impl(drawing)
        center = robot - 0.65 * forward
        half, height = keeper.goal.width[0] / 2, keeper.goal.height[0].item()
        assert (round(half.item() * 2, 3), round(height, 3)) in ((2.4, 1.6), (3.0, 2.0))
        tops = {}
        for side, sign in (("left", 1.0), ("right", -1.0)):
            foot, top = drawing.arrows[f"goal_post_{side}_0"]
            expected = (center + sign * half * left).tolist()
            assert foot == pytest.approx([*expected, 0.0], abs=1e-4), "기둥은 바닥에서 시작한다"
            assert top == pytest.approx([*expected, height], abs=1e-4), "골문 높이에서 끝난다"
            tops[side] = top
        assert drawing.arrows["goal_crossbar_0"] == (tops["left"], tops["right"])
    finally:
        env.close()
