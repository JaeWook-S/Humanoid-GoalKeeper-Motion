"""goalkeeper 정책 입출력 검사: 관절 action, 걸음 박자 action, 센서 잡음, 입력 배치, 골키퍼 입력."""

import math
from types import SimpleNamespace

import pytest
import torch
from goalkeeper_world import QUIET, World
from mjlab.utils.noise import GaussianNoiseCfg, UniformNoiseCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import (
    WALK_HOME_JOINT_REFERENCE_BY_JOINT,
    WALK_JOINT_ORDER,
)
from goalkeeper_mjlab.tasks.goalkeeper.config.k1 import policy_contract as io
from goalkeeper_mjlab.tasks.goalkeeper.mdp import observations
from goalkeeper_mjlab.tasks.goalkeeper.mdp.actions import (
    DefaultOffsetJointPositionActionCfg,
    GaitFrequencyActionCfg,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp.ball_sight import BallSightCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import BallKind
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_sampling import KeeperSamplingCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_signal import KeeperCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.sensor_noise import SensorNoise


def _gait_action(num_envs=4):
    """시뮬레이터 없이 걸음 박자 action만 만든다."""
    env = SimpleNamespace(scene={"robot": object()}, num_envs=num_envs, device="cpu")
    return GaitFrequencyActionCfg(entity_name="robot").build(env)


def test_gait_action_chooses_between_one_and_two_hertz() -> None:
    """출력 0이면 29999와 같은 1.5 Hz이고, 1.0~2.0 Hz 밖으로는 나가지 않는다(B-Human)."""
    action = _gait_action()
    assert action.action_dim == 1
    assert action.frequency.tolist() == [1.5] * 4
    action.process_actions(torch.tensor([[0.0], [0.3], [2.0], [-2.0]]))
    torch.testing.assert_close(action.frequency, torch.tensor([1.5, 1.8, 2.0, 1.0]))
    # 범위를 넘은 만큼은 벌점을 주기 위해 남긴다.
    torch.testing.assert_close(action.excess, torch.tensor([0.0, 0.0, 1.5, 1.5]))
    action.reset(torch.tensor([2]))
    torch.testing.assert_close(action.frequency, torch.tensor([1.5, 1.8, 1.5, 1.0]))


class _JointRobot:
    """관절 action만 시험하는 가짜 로봇. 자르는 범위(관절 범위의 90%)는 기본 자세에서 ±1 rad이다."""

    def __init__(self, num_envs: int) -> None:
        """기본 자세와 관절 범위를 만든다."""
        home = torch.tensor(tuple(WALK_HOME_JOINT_REFERENCE_BY_JOINT.values()))
        self.data = SimpleNamespace(
            default_joint_pos=home.repeat(num_envs, 1),
            soft_joint_pos_limits=torch.stack((home - 1.0, home + 1.0), dim=-1).repeat(num_envs, 1, 1),
            encoder_bias=torch.zeros((num_envs, len(home))),
        )
        self.target = torch.zeros((num_envs, len(home)))
        """모터에 마지막으로 보낸 관절 목표."""

    def find_joints_by_actuator_names(self, names):
        """정책의 관절 순서 그대로 번호를 돌려준다."""
        return list(range(len(names))), list(names)

    def set_joint_position_target(self, target, joint_ids=None, env_ids=None) -> None:
        """모터에 보낸 목표를 기록한다."""
        del joint_ids
        self.target[slice(None) if env_ids is None else env_ids] = target


def _joint_action(num_envs: int = 2):
    """시뮬레이터 없이 관절 action과 가짜 로봇을 만든다."""
    robot = _JointRobot(num_envs)
    env = SimpleNamespace(scene={"robot": robot}, num_envs=num_envs, device="cpu")
    cfg = DefaultOffsetJointPositionActionCfg(
        entity_name="robot", actuator_names=WALK_JOINT_ORDER, scale=1.0, use_default_offset=True
    )
    return cfg.build(env), robot


def test_motors_only_get_joint_targets_inside_the_joint_range() -> None:
    """모터에는 관절 범위 안으로 자른 목표가 간다(B-Human). 정책 출력과 벌점이 보는 목표는 그대로이다."""
    action, robot = _joint_action()
    home, limits = robot.data.default_joint_pos, robot.data.soft_joint_pos_limits
    raw = torch.stack((torch.full((20,), 1.75), torch.full((20,), -1.75)))
    action.process_actions(raw)
    action.apply_actions()
    assert torch.equal(robot.target[0], limits[0, :, 1])
    assert torch.equal(robot.target[1], limits[1, :, 0])
    assert torch.equal(action.raw_action, raw)
    torch.testing.assert_close(action.position_target, home + raw)
    # 범위 안의 목표는 그대로 간다.
    inside = torch.full((2, 20), 0.3)
    action.process_actions(inside)
    action.apply_actions()
    torch.testing.assert_close(robot.target, home + inside)
    torch.testing.assert_close(action.position_target, home + inside)


def test_reset_returns_both_joint_targets_to_the_default_pose() -> None:
    """reset하면 모터에 가는 목표와 벌점이 보는 목표가 모두 기본 자세로 돌아간다."""
    action, robot = _joint_action()
    action.process_actions(torch.full((2, 20), 1.75))
    action.apply_actions()
    action.reset(torch.tensor([1]))
    home = robot.data.default_joint_pos
    torch.testing.assert_close(robot.target[1], home[1])
    torch.testing.assert_close(action.position_target[1], home[1])
    assert torch.equal(robot.target[0], robot.data.soft_joint_pos_limits[0, :, 1]), "다른 로봇은 그대로이다"
    torch.testing.assert_close(action.position_target[0], home[0] + 1.75)


def test_sensor_noise_is_larger_while_standing() -> None:
    """서 있는 로봇과 걷는 로봇이 서로 다른 잡음을 받는지 확인한다."""
    torch.manual_seed(0)
    standing = torch.arange(20_000) % 2 == 0
    noise = SensorNoise(
        walking=UniformNoiseCfg(n_min=-0.2, n_max=0.2), standing=GaussianNoiseCfg(std=0.5)
    )
    values = noise.apply(torch.zeros((20_000, 3)), standing)
    assert values[~standing].abs().max() <= 0.2
    assert values[standing].std().item() == pytest.approx(0.5, abs=0.02)


def test_policy_layout_covers_every_channel_once() -> None:
    """입력 542개가 겹치거나 비지 않고, 가장 최근 프레임의 위치가 맞는지 확인한다."""
    blocks = [
        io.GAIT_FREQUENCY, io.GAIT_PHASE, io.PROJECTED_GRAVITY, io.BASE_ANG_VEL, io.JOINT_POS,
        io.JOINT_VEL, io.LAST_ACTION, io.GOAL_ERROR, io.KEEPER_SIGNAL, io.BALL_FRAMES,
        io.BALL_OLD, io.BALL_AGE,
    ]  # fmt: skip
    channels = [index for block in blocks for index in range(block.start, block.stop)]
    assert channels == list(range(542)) and io.POLICY_OBS_DIM == 542
    assert io.HISTORY_LENGTH == 10 and io.ACTION_DIM == 21 and io.JOINT_ACTION_DIM == 20
    # mjlab의 history는 오래된 것부터 쌓이므로 최근 프레임은 블록의 맨 뒤이다.
    newest = io.newest_frame(io.JOINT_POS)
    assert newest == slice(io.JOINT_POS.stop - len(WALK_JOINT_ORDER), io.JOINT_POS.stop)
    assert io.newest_frame(io.PROJECTED_GRAVITY).stop == io.PROJECTED_GRAVITY.stop
    assert io.newest_frame(io.KEEPER_SIGNAL) == slice(495, 496)


def test_walking_inputs_stay_where_v3_had_them() -> None:
    """앞 486개의 배치가 v3와 같다(DESIGN.md 4.1절). 29999의 값을 옮길 자리도 여기에 있다."""
    assert io.GAIT_FREQUENCY == slice(0, 1) and io.GAIT_PHASE == slice(1, 3)
    assert io.PROJECTED_GRAVITY == slice(3, 33) and io.BASE_ANG_VEL == slice(33, 63)
    assert io.JOINT_POS == slice(63, 263) and io.JOINT_VEL == slice(263, 283)
    assert io.LAST_ACTION == slice(283, 483) and io.GOAL_ERROR == slice(483, 486)
    assert io.WALK_CRITIC_OBS_DIM == 88


def test_layout_is_542_and_keeper_inputs_are_unscaled() -> None:
    """신호 10개와 공 46개가 486번부터 놓이고, 자동 크기 맞춤에서 빠진다(DESIGN.md 4.1절, 4.3절)."""
    assert (io.KEEPER_SIGNAL, io.BALL_FRAMES, io.BALL_OLD, io.BALL_AGE) == (
        slice(486, 496),
        slice(496, 526),
        slice(526, 541),
        slice(541, 542),
    )
    assert io.POLICY_OBS_DIM == 542 and io.ACTION_DIM == 21 and io.CRITIC_OBS_DIM == 113
    assert io.ACTOR_UNSCALED == slice(486, 542) and io.CRITIC_UNSCALED == slice(88, 113)


def test_only_the_signal_keeps_a_frame_history_among_the_keeper_inputs() -> None:
    """mjlab이 10프레임을 쌓는 블록은 몸 상태 넷과 신호이다. 공의 기록은 ``BallSight``가 만든다."""
    assert io.HISTORY_BLOCKS == (
        io.PROJECTED_GRAVITY, io.BASE_ANG_VEL, io.JOINT_POS, io.LAST_ACTION, io.KEEPER_SIGNAL
    )  # fmt: skip


# --- 골키퍼 입력 ----------------------------------------------------------------------------


def _keeper_world(count: int = 2):
    """로봇 ``count``대와 명령. 공 좌표에 잡음이 없고, 골문은 로봇 바로 뒤 0.5 m에 정면으로 놓인다."""
    sampling = KeeperSamplingCfg(
        goal_yaw_spread=0.0, home_distance=(0.5, 0.5), large_goal_share=0.0
    )
    world = World(count)
    world.turn_robot(math.pi / 2)  # 로봇은 world의 +y를 본다.
    keeper = KeeperCfg(sight=BallSightCfg(**QUIET), sampling=sampling)
    return world, world.command(keeper=keeper)


def test_actor_gets_the_signal_and_the_ball_in_three_blocks() -> None:
    """신호 1개와 공 46개(최근 10 step 30, 옛 시점 15, 지난 시간 1)가 블록 크기대로 나온다.

    신호가 0인 로봇의 공 입력은 모두 0이다. 값은 ``KeeperSignal.ball_input``을 자른 것이다.
    """
    world, command = _keeper_world()
    command.set_ball(torch.tensor([[0.8, 0.2]]), torch.zeros(1), env_ids=torch.tensor([0]))
    world.step(command, seconds=0.1)
    env = world.env
    assert observations.keeper_signal(env).tolist() == [[1.0], [0.0]]
    blocks = (
        observations.ball_frames(env), observations.ball_old(env), observations.ball_age(env)
    )  # fmt: skip
    sizes = [block.stop - block.start for block in (io.BALL_FRAMES, io.BALL_OLD, io.BALL_AGE)]
    assert [block.shape[1] for block in blocks] == sizes == [30, 15, 1]
    assert torch.equal(torch.cat(blocks, dim=-1), command.keeper.ball_input())
    frames, old, age = blocks
    assert frames[0, -3:].tolist() == pytest.approx([0.8, 0.2, 0.103])  # 지금 프레임이 맨 뒤
    # 공을 처음 본 시각보다 앞선 시점은 가장 오래된 검출값으로 채운다.
    assert old[0, :3].tolist() == pytest.approx([0.8, 0.2, 0.103]) and age[0].item() == 0.0
    assert all(torch.count_nonzero(block[1]) == 0 for block in blocks)


def test_critic_gets_the_true_ball_and_the_keeper_state() -> None:
    """critic의 골키퍼 값 25개(DESIGN.md 4.3절): 진짜 공 6개와 신호, 단계, 상한, 종류, 통과점, 방향, 골대 19개."""
    world, command = _keeper_world()
    # 로봇 0에 중간 슛: 왼쪽 0.2 m, 높이 0.6 m를 4 m/s로 지난다. 로봇 1은 걷기만 한다.
    command.set_shot(
        torch.tensor([0.2]), torch.tensor([0.6]), torch.tensor([4.0]), torch.tensor([2.4]),
        torch.tensor([0]),
    )  # fmt: skip
    # 가짜 환경에는 중력이 없으므로 한 step 동안 떨어지는 속도를 손으로 넣는다.
    world.ball.root_link_lin_vel_w[0, 2] -= 9.81 * 0.02
    world.step(command)
    env, keeper = world.env, command.keeper
    assert keeper.active.tolist() == [True, False]

    ball = observations.true_ball(env)
    assert ball.shape == (2, 6)
    # 로봇 기준: 공은 앞 2.4 m에서 한 step(4 m/s x 0.02 s) 다가왔고 왼쪽 0.2 m에 있다.
    assert ball[0, :2].tolist() == pytest.approx([2.4 - 0.08, 0.2], abs=1e-4)
    assert ball[0, 3:5].tolist() == pytest.approx([-4.0, 0.0], abs=1e-4) and ball[0, 5] > 0
    # 치워 둔 공(9.4 m 모서리)은 수평 거리 6 m에서 자른다.
    assert torch.linalg.vector_norm(ball[1, :2]).item() == pytest.approx(6.0, abs=1e-4)
    assert torch.count_nonzero(ball[1, 3:]) == 0

    state = observations.keeper_state(env)
    assert state.shape == (2, 19) and ball.shape[1] + state.shape[1] == 25
    signal, level, caps = state[:, 0], state[:, 1], state[:, 2:5]
    kind, crossing, direction = state[:, 5:11], state[:, 11:14], state[:, 14:16]
    goal_center, half_width = state[:, 16:18], state[:, 18]
    assert signal.tolist() == [1.0, 0.0] and level.tolist() == [0.0, 0.0]
    assert caps.tolist() == [pytest.approx([1.5 / 8, 3.5 / 8, 3.5 / 8])] * 2
    assert kind.argmax(dim=-1).tolist() == [int(BallKind.MID), int(BallKind.NONE)]
    assert kind.sum(dim=-1).tolist() == [1.0, 1.0]
    # 예측 통과점: 좌우 0.2 m, 높이 0.6 m, 남은 시간 0.6초에서 한 step 지났다.
    assert crossing[0].tolist() == pytest.approx([0.2, 0.6, 0.58], abs=5e-3)
    assert direction[0].tolist() == pytest.approx([1.0, 0.0], abs=1e-5)  # 걷어낼 방향은 정면
    assert goal_center[0].tolist() == pytest.approx([-0.5, 0.0], abs=1e-5)
    assert half_width[0].item() == pytest.approx(1.2)
    # 이벤트도 골문도 없는 로봇은 통과점, 방향, 골대가 모두 0이다.
    assert torch.count_nonzero(state[1, 11:]) == 0

    # 단계와 속도 상한이 오르면 critic도 안다.
    keeper.progress.pin(5, {BallKind.GROUND: 8.0})
    state = observations.keeper_state(env)
    assert state[:, 1].tolist() == [1.0, 1.0] and state[0, 2].item() == 1.0
