"""좌우로 뒤집는 표 검사(docs/PLAN_V3.md 8장의 좌우 대칭 학습)."""

import pytest
import torch

from goalkeeper_mjlab.robots.k1.goalkeeper import WALK_JOINT_ORDER
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1 import policy_contract as io
from goalkeeper_mjlab.tasks.goalkeeper_v3.config.k1 import symmetry


@pytest.mark.parametrize(
    ("mirror", "size"),
    ((symmetry.mirror_actor, 530), (symmetry.mirror_critic, 106), (symmetry.mirror_action, 21)),
)
def test_mirroring_twice_gives_the_original(mirror, size) -> None:
    """두 번 뒤집으면 제자리이고, 크기가 다른 값은 받지 않는다."""
    values = torch.randn(50, size)
    assert not torch.allclose(mirror(values), values)
    torch.testing.assert_close(mirror(mirror(values)), values)
    with pytest.raises(ValueError, match="좌우 표"):
        mirror(torch.zeros(1, size + 1))


def test_the_signs_of_the_new_inputs() -> None:
    """킥 방향 θ, 통과점의 좌우, 골대 중심의 y만 부호가 바뀐다."""
    actor = symmetry.mirror_actor(torch.ones(1, 530))[0]
    assert actor[io.KICK_DIRECTION] == -1.0 and actor[io.BALL_AGE] == 1.0
    assert actor[io.BALL_FRAMES].unflatten(0, (10, 3))[0].tolist() == [1, -1, 1]
    assert actor[io.GAIT_PHASE].tolist() == [-1, -1]
    keeper = symmetry.mirror_critic(torch.ones(1, 106))[0, io.CRITIC_KEEPER]
    flipped = (keeper < 0).nonzero().flatten().tolist()
    assert flipped == [5, 9, 15]


def test_two_mirrored_robots_stay_mirrored(make_env) -> None:
    """거울상으로 놓은 두 로봇에 거울상 action을 주면, 실제 시뮬레이터의 모든 입력이 계속 거울상이다.

    로봇 1은 로봇 0을 뒤집은 것이다. 관절, 몸통 속도, 공, 걷어낼 방향을 모두 좌우가 다르게 준다.
    """
    env = make_env(2, play=True).unwrapped
    robot, command = env.scene["robot"], env.command_manager.get_term("keeper")
    keeper = command.keeper
    joints = [robot.joint_names.index(name) for name in WALK_JOINT_ORDER]
    offset = 0.15 * torch.randn(1, 21)
    offset = torch.cat((offset, symmetry.mirror_action(offset)))[:, :20]
    position = robot.data.default_joint_pos.clone()
    position[:, joints] += offset
    robot.write_joint_state_to_sim(position, torch.zeros_like(position))
    velocity = torch.tensor([0.4, 0.3, 0.0, 0.5, 0.3, 0.6])
    both = torch.stack((velocity, velocity * torch.tensor([1.0, -1, 1, -1, 1, -1])))
    robot.write_root_link_velocity_to_sim(both)
    other = torch.tensor([1.0, -1.0])
    command.give_ball(1.0, 0.4 * other, -1.2, 0.1 * other)
    with torch.inference_mode():
        keeper.direction[:] = 0.3 * other
        keeper.goal.center[:, 1] += 0.2 * other
        command.gait_process[:] = torch.tensor([0.1, 0.6])
    env.base_mass_scaled = torch.tensor([[0.01, 0.02, 0.03, 1.1], [0.01, -0.02, 0.03, 1.1]])

    for step in range(5):  # 6번째 step에 발이 닿고, 그 뒤에는 접촉 계산의 작은 차이가 커진다.
        action = 0.2 * torch.randn(1, 21)
        obs, *_ = env.step(torch.cat((action, symmetry.mirror_action(action))))
        for name, mirror in (
            ("actor", symmetry.mirror_actor), ("critic", symmetry.mirror_critic)
        ):  # fmt: skip
            gap = (obs[name][1:] - mirror(obs[name][:1])).abs()
            assert gap.max() < 0.05, (step, name, int(gap.argmax()), gap.max().item())
    state = obs["critic"][0, io.CRITIC_KEEPER]
    assert keeper.crossing.valid.all() and keeper.launched.all()
    assert min(state[5].abs(), state[9].abs(), state[15].abs()) > 0.05, "부호를 가릴 수 있다"
