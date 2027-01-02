"""35100이 걷던 순간에서 시작하기 검사(docs/PLAN_V3.md 5장 1번)."""

import pytest
import torch

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1 import policy_contract as io

BLOCKS = {
    "gravity": io.PROJECTED_GRAVITY,
    "ang_vel": io.BASE_ANG_VEL,
    "joint_pos_rel": io.JOINT_POS,
    "last_action": io.LAST_ACTION,
}


@pytest.fixture
def walk(make_env):
    """로봇 12대의 학습 환경과 걷던 순간을 넣는 event. 절반이 걷던 자세로 시작하게 한다."""
    env = make_env(12)
    event = env.unwrapped.event_manager.get_term_cfg("walk_start")
    event.params["share"] = 0.5
    torch.manual_seed(3)
    return env, event.func


def _check_first_input(env, start, obs, ids) -> None:
    """``ids`` 가운데 걷던 로봇의 첫 입력과 몸 상태가 그 순간의 것과 같은지 본다."""
    world, term = env.unwrapped, env.unwrapped.command_manager.get_term("keeper")
    walking = ids[start.picked[ids] >= 0]
    assert 0 < len(walking) < len(ids)
    moment = {name: value[start.picked[walking]] for name, value in start.moments.items()}
    for name, block in BLOCKS.items():
        shown = obs["actor"][walking][:, block]
        torch.testing.assert_close(shown, moment[name].flatten(1), atol=1e-6, rtol=0)
    phase = 2 * torch.pi * moment["gait_process"]
    seen = obs["actor"][walking][:, :3]
    want = torch.stack((moment["gait_frequency"], phase.cos(), phase.sin()), dim=-1)
    torch.testing.assert_close(seen, want, atol=1e-3, rtol=0)

    data = world.scene["robot"].data
    joints = [world.scene["robot"].joint_names.index(name) for name in WALK_JOINT_ORDER]
    torch.testing.assert_close(data.joint_pos[walking][:, joints], moment["joint_pos"])
    torch.testing.assert_close(data.root_link_pos_w[walking, 2], moment["height"])
    # 시뮬레이터가 계산한 값도 기록의 마지막 프레임과 같은 순간이다(기록에는 센서 잡음이 있다).
    gravity = data.projected_gravity_b[walking]
    torch.testing.assert_close(gravity, moment["gravity"][:, -1], atol=0.06, rtol=0)
    turning = data.root_link_ang_vel_b[walking]
    torch.testing.assert_close(turning, moment["ang_vel"][:, -1], atol=0.25, rtol=0)
    relative = data.joint_pos - data.default_joint_pos
    shown = moment["joint_pos_rel"][:, -1]
    torch.testing.assert_close(relative[walking][:, joints], shown, atol=1e-3, rtol=0)
    # 직전 action도 기록의 마지막 프레임이다.
    manager = world.action_manager
    last = moment["last_action"]
    torch.testing.assert_close(manager.action[walking, :20], last[:, -1])
    torch.testing.assert_close(manager.prev_action[walking, :20], last[:, -2])
    torch.testing.assert_close(manager.get_term("joint_pos").raw_action[walking], last[:, -1])
    # 걷던 로봇의 공은 0.1~0.5초 뒤에 떠난다.
    assert (term.keeper._wait_s[walking] <= 0.5 + 1e-6).all()
    standing = ids[start.picked[ids] < 0]
    frames = obs["actor"][standing][:, io.LAST_ACTION]
    assert (frames == 0).all() and (term.gait_process[standing] == 0).all()


@pytest.mark.parametrize("inference", (False, True))
def test_the_first_policy_input_shows_the_recorded_frames(walk, inference) -> None:
    """밖에서 부른 reset 뒤의 첫 입력에 10프레임 기록이 그대로 보이고, 다음 step에 한 칸 밀린다."""
    env, start = walk
    with torch.inference_mode(inference):
        for _ in range(3):
            env.step(torch.zeros(12, 21))
        obs, _ = env.reset()
        _check_first_input(env, start, obs, torch.arange(12))
        walking = start.picked >= 0
        first = obs["actor"][walking].clone()
        after, *_ = env.step(torch.zeros(12, 21))
    for block in BLOCKS.values():
        size = (block.stop - block.start) // 10
        old, new = first[:, block], after["actor"][walking][:, block]
        torch.testing.assert_close(new[:, :-size], old[:, size:])


def test_a_robot_that_fell_restarts_with_its_own_recorded_frames(walk) -> None:
    """Step 안에서 reset된 로봇도 같고, 나머지 로봇의 기록은 이어진다."""
    env, start = walk
    world, ids = env.unwrapped, torch.arange(0, 12, 2)
    for _ in range(4):
        before, *_ = env.step(torch.zeros(12, 21))
    pose = world.scene["robot"].data.root_link_pose_w.clone()
    pose[ids, 2] = 0.1
    world.scene["robot"].write_root_link_pose_to_sim(pose[ids], env_ids=ids)
    others = torch.arange(1, 12, 2)
    kept = before["actor"][others].clone()
    obs, _, done, _ = env.step(torch.zeros(12, 21))
    assert done[ids].all() and not done[others].any()
    _check_first_input(env, start, obs, ids)
    for block in BLOCKS.values():
        size = (block.stop - block.start) // 10
        shifted = obs["actor"][others][:, block][:, :-size]
        torch.testing.assert_close(shifted, kept[:, block][:, size:])


def test_one_in_five_episodes_starts_walking(make_env) -> None:
    """걷던 자세로 시작하는 비율은 20 ± 2%이고, 바라보는 방향은 무작위이다."""
    env = make_env(1000).unwrapped
    start = env.event_manager.get_term_cfg("walk_start").func
    picked, yaws = [], []
    for _ in range(4):
        env.reset()
        picked.append(start.picked >= 0)
        pose = env.command_manager.get_term("keeper").robot_pose()
        yaws.append(pose[picked[-1], 2])
    assert torch.cat(picked).float().mean().item() == pytest.approx(0.2, abs=0.02)
    yaw = torch.cat(yaws)
    assert yaw.cos().mean().abs() < 0.1 and yaw.sin().mean().abs() < 0.1
