"""goalkeeper 시간표, 관절 오차의 배율, 지형 비율, 종료 조건 검사(DESIGN.md 11.1절, 12.1~12.3절)."""

import math
from types import SimpleNamespace

import pytest
import torch
from conftest import torque_loss_max
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_HOME_JOINT_REFERENCE_BY_JOINT
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.env_cfgs import inha_k1_goalkeeper_env_cfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.curriculum import TrainingScheduleCfg, training_stage
from goalkeeper_mjlab.tasks.goalkeeper.mdp.terminations import tilted

ROBOTS = 8  # 실제 환경의 로봇 수. 관절 20개 x 8대면 오차의 폭을 보기에 충분하다.


# --- 시간표 ---------------------------------------------------------------------------------


def test_schedule() -> None:
    """관절 오차는 0~500번에, 키퍼 episode의 비율은 1500~3000번에 0에서 최종값까지 선형으로 오른다."""
    cfg = TrainingScheduleCfg()
    assert training_stage(0, cfg).keeper_share == 0.0
    assert training_stage(0, cfg).joint_error_scale == 0.0
    assert training_stage(250, cfg).joint_error_scale == pytest.approx(0.5)
    assert training_stage(1500, cfg).keeper_share == 0.0
    assert training_stage(1500, cfg).joint_error_scale == 1.0
    assert training_stage(2250, cfg).keeper_share == pytest.approx(0.25)
    assert training_stage(9000, cfg).keeper_share == 0.5


def test_schedule_windows_can_be_changed_when_running() -> None:
    """두 구간은 서로 상관없이 바꿀 수 있고, 구간 밖에서는 0이나 최종값에 머문다."""
    cfg = TrainingScheduleCfg(joint_error_window=(100, 300), keeper_window=(10, 20))
    assert cfg.joint_error_window == (100, 300)
    scales = [training_stage(i, cfg).joint_error_scale for i in (0, 100, 150, 300, 30_000)]
    assert scales == pytest.approx([0.0, 0.0, 0.25, 1.0, 1.0])
    shares = [training_stage(i, cfg).keeper_share for i in (0, 10, 15, 20, 30_000)]
    assert shares == pytest.approx([0.0, 0.0, 0.25, 0.5, 0.5])
    # 시작과 끝이 같은 구간은 그 iteration에 한 번에 오른다.
    at_once = TrainingScheduleCfg(joint_error_window=(0, 0), keeper_window=(100, 100))
    assert training_stage(0, at_once).joint_error_scale == 1.0
    assert [training_stage(i, at_once).keeper_share for i in (99, 100)] == [0.0, 0.5]
    assert TrainingScheduleCfg().joint_error_window == (0, 500)


# --- 실제 환경의 관절 오차 ------------------------------------------------------------------


@pytest.fixture
def training_env_at():
    """학습 설정 그대로인 작은 환경을 ``iteration`` 시점으로 고정해 만드는 함수. 끝나면 모두 닫는다."""
    opened: list[ManagerBasedRlEnv] = []

    def make(iteration: int) -> ManagerBasedRlEnv:
        """환경을 만들어 그 시점의 단계로 episode를 시작한다.

        새 학습과 똑같이 reset을 한 번만 한다. 고정한 시간표는 곧바로 쓰이므로, 시작할 때 뽑은 토크
        손실이 이 첫 reset에서 그 시점의 배율(iteration 0이면 0)을 받는다.
        """
        cfg = inha_k1_goalkeeper_env_cfg(num_envs=ROBOTS)
        cfg.seed = 0
        env = ManagerBasedRlEnv(cfg, device="cpu")
        opened.append(env)
        env.command_manager.get_term("motion").pin_schedule(iteration)
        env.reset()
        return env

    yield make
    for env in opened:
        env.close()


def _calibration_std(env: ManagerBasedRlEnv) -> float:
    """관절 영점이 설정의 기본 자세에서 벗어난 양의 표준편차(rad). 모든 로봇과 관절을 합쳐 본다."""
    robot = env.scene["robot"]
    home = torch.tensor([WALK_HOME_JOINT_REFERENCE_BY_JOINT[name] for name in robot.joint_names])
    error = robot.data.default_joint_pos - home
    return error.square().mean().sqrt().item()


def _gain_spread(env: ManagerBasedRlEnv) -> float:
    """PD 게인이 기본값에서 벗어난 비율의 표준편차. kp와 kd, 모든 로봇과 관절을 합쳐 본다."""
    ratios = []
    for actuator in env.scene["robot"].actuators:
        ratios.append(actuator.stiffness / actuator.default_stiffness - 1.0)
        ratios.append(actuator.damping / actuator.default_damping - 1.0)
    return torch.cat([ratio.flatten() for ratio in ratios]).square().mean().sqrt().item()


def test_joint_errors_follow_the_scale(training_env_at) -> None:
    """iteration 0에서는 영점 오차, 토크 손실, 게인 변화가 0이고 iteration 500부터 v3 크기이다."""
    early = training_env_at(iteration=0)
    late = training_env_at(iteration=500)
    assert _calibration_std(early) == pytest.approx(0.0, abs=1e-6)
    assert _calibration_std(late) > 0.015
    assert torque_loss_max(early) == 0.0
    assert 1.0 < torque_loss_max(late) <= 2.0
    assert _gain_spread(early) == pytest.approx(0.0, abs=1e-6)
    assert _gain_spread(late) > 0.02


# --- 지형과 종료 조건 -----------------------------------------------------------------------


def test_terrain_and_terminations() -> None:
    """평지 80%, 요철 20%(±2 cm까지)이고 블록은 없다. 몸통 0.30 m 아래나 60도 넘는 기울기에서 끝난다."""
    cfg = inha_k1_goalkeeper_env_cfg()
    subs = cfg.scene.terrain.terrain_generator.sub_terrains
    assert set(subs) == {"flat", "rough"}
    assert subs["flat"].proportion == 0.8
    assert subs["rough"].max_height == 0.02
    assert cfg.terminations["base_height"].params["minimum_height"] == 0.30
    assert cfg.terminations["tilted"].params["max_tilt"] == pytest.approx(math.radians(60))


def test_other_terminations_stay_as_in_v3() -> None:
    """시간 초과, 비정상 속도, 지형 밖은 그대로이고 요철은 20%이다. 높이는 아래쪽만 본다."""
    cfg = inha_k1_goalkeeper_env_cfg()
    assert set(cfg.terminations) == {
        "time_out", "base_height", "tilted", "root_velocity", "left_terrain"
    }  # fmt: skip
    assert cfg.terminations["time_out"].time_out is True and cfg.episode_length_s == 30.0
    assert not cfg.terminations["tilted"].time_out
    # 점프한 로봇이 높다고 끝나면 안 된다. 높이 조건의 값은 아래쪽 기준 하나뿐이다.
    assert set(cfg.terminations["base_height"].params) == {"minimum_height", "sensor_cfg"}
    subs = cfg.scene.terrain.terrain_generator.sub_terrains
    assert subs["rough"].proportion == 0.2


def _tilt_env(gravity: tuple[float, float, float], count: int = 3) -> SimpleNamespace:
    """몸통 기준 중력 방향만 가진 가짜 환경. 로봇 ``count``대가 모두 같은 기울기이다."""
    data = SimpleNamespace(projected_gravity_b=torch.tensor([gravity]).repeat(count, 1))
    return SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data)}, num_envs=count, device="cpu"
    )


def test_tilt_termination() -> None:
    """똑바로 선 로봇은 끝나지 않고, 64도 기운 로봇은 끝난다."""
    upright = _tilt_env(gravity=(0.0, 0.0, -1.0))
    fallen = _tilt_env(gravity=(0.9, 0.0, -0.436))  # 64도
    assert not tilted(upright).any()
    assert tilted(fallen).all()


def test_tilt_is_judged_at_sixty_degrees_in_any_direction() -> None:
    """기준은 60도이고 앞뒤, 좌우를 가리지 않는다. 뒤집힌 로봇도 넘어진 것이다."""

    def leaning(degrees: float, heading: float) -> tuple[float, float, float]:
        """``heading`` 쪽으로 ``degrees``만큼 기운 몸통이 보는 중력 방향."""
        tilt = math.radians(degrees)
        return (
            math.sin(tilt) * math.cos(heading), math.sin(tilt) * math.sin(heading), -math.cos(tilt)
        )  # fmt: skip

    for heading in (0.0, math.pi / 2, math.pi, -2.0):
        assert not tilted(_tilt_env(leaning(58.0, heading))).any(), heading
        assert tilted(_tilt_env(leaning(62.0, heading))).all(), heading
    assert tilted(_tilt_env((0.0, 0.0, 1.0))).all()
    # 반올림으로 길이가 1을 조금 넘는 값이 들어와도 판정은 그대로이다.
    assert not tilted(_tilt_env((0.0, 0.0, -1.0000001))).any()
    assert tilted(_tilt_env((0.0, 0.0, 1.0000001))).all()
    # 기준을 바꿔 줄 수 있다.
    assert tilted(_tilt_env(leaning(45.0, 0.0)), max_tilt=math.radians(40)).all()


def test_a_tilted_robot_ends_its_episode_and_a_high_one_does_not(training_env_at) -> None:
    """실제 환경에서 60도 넘게 기운 로봇만 ``tilted``로 끝난다. 높이 뜬 로봇과 40도 기운 로봇은 이어진다.

    몸통 높이 조건은 아래쪽만 보므로 점프한 로봇을 끝내지 않는다. 세 로봇 모두 땅에서 떨어져 있어
    높이 조건(0.30 m 아래)에는 걸리지 않는다.
    """
    env = training_env_at(iteration=0)
    robot = env.scene["robot"]
    high, leaning, fallen = 0, 1, 2
    pose = torch.cat((robot.data.root_link_pos_w, robot.data.root_link_quat_w), dim=-1)[:3].clone()
    pose[:, 2] += 0.3  # 기울여도 몸이 땅에 닿지 않게 조금 띄운다.
    pose[high, 2] += 1.0  # 점프로 닿는 높이보다 훨씬 위
    pitch = torch.zeros(3)
    pitch[leaning], pitch[fallen] = math.radians(40), math.radians(70)
    lean = quat_from_euler_xyz(torch.zeros(3), pitch, torch.zeros(3))
    pose[:, 3:] = quat_mul(pose[:, 3:], lean)  # 지금 보는 방향에서 앞으로 숙인다.
    robot.write_root_link_pose_to_sim(pose, env_ids=torch.arange(3))
    env.step(torch.zeros((ROBOTS, 21)))
    expected = [index == fallen for index in range(ROBOTS)]
    assert env.termination_manager.get_term("tilted").tolist() == expected
    assert not env.termination_manager.get_term("base_height").any()
    assert env.reset_terminated.tolist() == expected
