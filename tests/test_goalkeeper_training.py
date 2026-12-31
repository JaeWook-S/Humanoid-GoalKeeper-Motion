"""goalkeeper 학습 연결 검사: 29999 변환, 실제 환경, critic 먼저 학습, 실제 환경의 보상과 이벤트의 차례.

runner가 checkpoint에 넣고 되살리는 것(단계와 속도 상한, 시간표)과 6단계 전 checkpoint도 여기서 본다.
"""

from dataclasses import asdict

import pytest
import torch
from conftest import torque_loss_max
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_runner_cls
from mjlab.utils.os import get_checkpoint_path
from tensordict import TensorDict

from goalkeeper_mjlab import GOALKEEPER_MJLAB_SRC_PATH
from goalkeeper_mjlab.tasks.goalkeeper.config.k1 import TASK_ID
from goalkeeper_mjlab.tasks.goalkeeper.config.k1 import policy_contract as io
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.env_cfgs import inha_k1_goalkeeper_env_cfg
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.rl_cfg import inha_k1_goalkeeper_ppo_runner_cfg
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.runner import GoalkeeperRunner
from goalkeeper_mjlab.tasks.goalkeeper.config.k1.start_policy import (
    POSITION_WALK_OBS_DIM,
    load_start_actor,
)
from goalkeeper_mjlab.tasks.goalkeeper.mdp import observations
from goalkeeper_mjlab.tasks.goalkeeper.mdp.goal_sampling import GoalKind, GoalSamplingCfg
from goalkeeper_mjlab.tasks.goalkeeper.mdp.keeper_levels import BallKind
from goalkeeper_mjlab.tasks.goalkeeper.mdp.rewards_keeper import BLOCKERS

START_POLICY = GOALKEEPER_MJLAB_SRC_PATH / "tasks/goalkeeper/checkpoints/model_29999.pt"
OLD_LAYERS = (POSITION_WALK_OBS_DIM, 512, 256, 128, 20)  # position_walk 29999의 actor


def _runner(env, log_dir: str | None = None, **overrides) -> GoalkeeperRunner:
    """실제 학습 설정에서 CPU로 빨리 도는 크기만 줄인 runner를 만든다.

    ``log_dir``를 주면 ``learn``이 그 폴더에 로그와 checkpoint를 남긴다. 주지 않으면 남기지 않는다.
    """
    cfg = inha_k1_goalkeeper_ppo_runner_cfg()
    cfg.num_steps_per_env = 4
    cfg.algorithm.num_learning_epochs = 1
    cfg.algorithm.num_mini_batches = 1
    cfg.algorithm.critic_warmup_updates = 2
    for name, value in overrides.items():
        setattr(cfg, name, value)
    return GoalkeeperRunner(env, asdict(cfg), log_dir=log_dir, device="cpu")


@pytest.fixture
def walk_policy(tmp_path):
    """position_walk가 저장하는 것과 같은 모양(입력 75개, 출력 20개)의 checkpoint. 가중치는 무작위이다."""
    torch.manual_seed(0)
    actor = {
        "obs_normalizer._mean": torch.randn((1, OLD_LAYERS[0])),
        "obs_normalizer._std": torch.rand((1, OLD_LAYERS[0])) + 0.5,
        "obs_normalizer.count": torch.tensor(1_000_000),
        "distribution.std_param": torch.linspace(0.07, 0.2, OLD_LAYERS[-1]),
    }
    actor["obs_normalizer._var"] = actor["obs_normalizer._std"].square()
    for index, (size_in, size_out) in enumerate(zip(OLD_LAYERS, OLD_LAYERS[1:], strict=False)):
        actor[f"mlp.{2 * index}.weight"] = 0.1 * torch.randn((size_out, size_in))
        actor[f"mlp.{2 * index}.bias"] = 0.1 * torch.randn(size_out)
    path = tmp_path / "model_29999.pt"
    torch.save({"actor_state_dict": actor}, path)
    return path


def _weights(model) -> torch.Tensor:
    """모델의 MLP 가중치를 비교하기 쉽게 한 줄로 펼친다."""
    return torch.cat([value.flatten() for value in model.mlp.state_dict().values()]).clone()


# --- 시작 정책 변환 -------------------------------------------------------------------------


def _current_channels() -> torch.Tensor:
    """29999의 입력 3~74번(현재 값 72개)이 새 입력에서 놓이는 자리. 29999의 순서대로이다."""
    newest = io.newest_frame
    blocks = (
        io.GAIT_FREQUENCY,
        io.GAIT_PHASE,
        newest(io.PROJECTED_GRAVITY),
        newest(io.BASE_ANG_VEL),
        newest(io.JOINT_POS),
        io.JOINT_VEL,
        newest(io.LAST_ACTION),
        io.GOAL_ERROR,
    )
    return torch.cat([torch.arange(block.start, block.stop) for block in blocks])


def _to_new_layout(old_obs: torch.Tensor) -> torch.Tensor:
    """29999의 입력 75개를 새 입력 542개로 옮긴다. 현재 값은 새 자리로, 나머지는 0이다."""
    new_obs = torch.zeros((len(old_obs), io.POLICY_OBS_DIM))
    new_obs[:, _current_channels()] = old_obs[:, 3:]
    return new_obs


def _forward(old: dict[str, torch.Tensor], old_obs: torch.Tensor) -> torch.Tensor:
    """29999의 actor를 손으로 계산한다: ``(x - 평균) / (폭 + 0.01)`` → MLP(ELU)."""
    values = (old_obs - old["obs_normalizer._mean"]) / (old["obs_normalizer._std"] + 1e-2)
    for index in (0, 2, 4, 6):
        values = values @ old[f"mlp.{index}.weight"].T + old[f"mlp.{index}.bias"]
        values = torch.nn.functional.elu(values) if index < 6 else values
    return values


def test_converted_policy_moves_exactly_like_29999(training_env, walk_policy) -> None:
    """변환 직후의 관절 출력은 옮기기 전과 같고, 박자는 1.5 Hz(출력 0)이다.

    지난 프레임, 신호, 공 입력이 무엇이든 결과에 영향을 주면 안 된다. 길잡이 속도 세 개는 배포처럼
    0이고, 그 입력의 평균이 만들던 값은 첫 층의 bias에 들어가 있어야 한다.
    """
    runner = _runner(training_env)
    runner.load_start_policy(walk_policy)
    old = torch.load(walk_policy, weights_only=True)["actor_state_dict"]
    inputs = torch.randn((256, io.POLICY_OBS_DIM))
    old_obs = torch.cat((torch.zeros((256, 3)), inputs[:, _current_channels()]), dim=-1)
    actor = runner.alg.actor
    with torch.inference_mode():
        converted = actor.mlp(actor.obs_normalizer(inputs))
    assert converted.shape == (256, 21)
    torch.testing.assert_close(converted[:, :20], _forward(old, old_obs), atol=2e-5, rtol=1e-5)
    assert torch.count_nonzero(converted[:, 20]) == 0


def test_past_frames_start_with_the_statistics_of_the_current_frame(
    training_env, walk_policy
) -> None:
    """지난 프레임은 지금 프레임과 같은 평균과 폭으로 시작하고, 신호와 공의 가중치는 0이다."""
    runner = _runner(training_env)
    runner.load_start_policy(walk_policy)
    state = runner.alg.actor.state_dict()
    for block in (io.PROJECTED_GRAVITY, io.BASE_ANG_VEL, io.JOINT_POS, io.LAST_ACTION):
        for name in ("_mean", "_std"):
            frames = state[f"obs_normalizer.{name}"][0, block].reshape(io.HISTORY_LENGTH, -1)
            torch.testing.assert_close(frames, frames[-1:].expand_as(frames))
        # 지난 9프레임의 가중치는 0이다. 지금 프레임만 29999의 값을 받는다.
        past = slice(block.start, io.newest_frame(block).start)
        assert torch.count_nonzero(state["mlp.0.weight"][:, past]) == 0
        assert torch.count_nonzero(state["mlp.0.weight"][:, io.newest_frame(block)]) > 0
    for block in (io.KEEPER_SIGNAL, io.BALL_FRAMES, io.BALL_OLD, io.BALL_AGE):
        assert torch.count_nonzero(state["mlp.0.weight"][:, block]) == 0
        assert torch.all(state["obs_normalizer._std"][0, block] == 1.0)
        assert torch.count_nonzero(state["obs_normalizer._mean"][0, block]) == 0


def test_start_policy_keeps_its_exploration_and_the_gait_starts_fresh(
    training_env, walk_policy
) -> None:
    """관절 20개의 탐색 크기는 29999의 값을 이어받고, 박자만 새 값(0.1)으로 시작한다."""
    current = _runner(training_env).alg.actor.state_dict()
    old = torch.load(walk_policy, weights_only=True)["actor_state_dict"]
    std = load_start_actor(walk_policy, current)["distribution.std_param"]
    torch.testing.assert_close(std, torch.cat((old["distribution.std_param"], torch.tensor([0.1]))))


def test_real_29999_gives_same_joint_outputs_after_conversion(training_env) -> None:
    """실제 model_29999.pt를 옮긴 actor는, 같은 몸 상태에서 29999와 같은 관절 출력을 낸다."""
    path = GOALKEEPER_MJLAB_SRC_PATH / "tasks/goalkeeper/checkpoints/model_29999.pt"
    old = torch.load(path, map_location="cpu", weights_only=True)["actor_state_dict"]
    runner = _runner(training_env)
    runner.load_start_policy(path)
    actor = runner.alg.get_policy()
    torch.manual_seed(0)
    old_obs = torch.randn(64, 75)
    old_obs[:, :3] = 0.0  # 길잡이 속도는 0
    new_obs = _to_new_layout(old_obs)  # 현재 값은 새 자리로, 나머지는 0
    expected = _forward(old, old_obs)  # (x - mean) / (std + 0.01) → MLP(ELU)
    with torch.inference_mode():
        result = actor(TensorDict({"actor": new_obs}, batch_size=[64]), stochastic_output=False)
    assert torch.allclose(result[:, :20], expected, atol=1e-4)
    assert torch.all(result[:, 20] == 0.0)


@pytest.mark.parametrize("problem", ("missing", "wrong_size", "not_a_policy"))
def test_unusable_start_policy_explains_why(training_env, tmp_path, problem) -> None:
    """쓸 수 없는 파일이면 학습 전에 이유를 말하며 멈춘다."""
    current = _runner(training_env).alg.actor.state_dict()
    path = tmp_path / "policy.pt"
    if problem == "missing":
        error, reason = FileNotFoundError, "찾을 수 없습니다"
    elif problem == "wrong_size":
        # 이미 goalkeeper 모양(542개)인 정책은 시작 정책이 아니다.
        actor = {"obs_normalizer._mean": torch.zeros((1, io.POLICY_OBS_DIM))}
        torch.save({"actor_state_dict": actor}, path)
        error, reason = ValueError, f"{POSITION_WALK_OBS_DIM}차원"
    else:
        torch.save({"weights": 1}, path)
        error, reason = ValueError, "actor_state_dict"
    with pytest.raises(error, match=reason):
        load_start_actor(path, current)


# --- 실제 환경 ------------------------------------------------------------------------------


def test_real_env_gives_542_inputs_and_zero_ball_without_signal(training_env) -> None:
    """실제 환경의 입력은 542개, critic 입력은 113개이고, 처음에는 신호가 없어 골키퍼 입력이 모두 0이다."""
    obs = training_env.get_observations()
    assert obs["actor"].shape[1] == 542 and obs["critic"].shape[1] == 113
    assert torch.all(obs["actor"][:, io.KEEPER_SIGNAL.start :] == 0.0)  # 처음에는 신호가 없다


def test_training_environment_runs_with_the_declared_layout(training_env) -> None:
    """실제 지형 위에서 입력 크기, 순서, history가 정한 대로인지 확인한다."""
    env = training_env.unwrapped
    assert env.action_manager.total_action_dim == io.ACTION_DIM == 21
    obs, _ = env.reset(seed=1)
    previous = None
    for _ in range(15):
        action = 0.05 * torch.randn((4, 21))
        obs, reward, terminated, timeout, _ = env.step(action)
        assert obs["actor"].shape == (4, io.POLICY_OBS_DIM)
        assert obs["critic"].shape == (4, io.CRITIC_OBS_DIM)
        assert all(torch.isfinite(value).all() for value in (obs["actor"], obs["critic"], reward))
        kept = ~(terminated | timeout)
        if previous is not None:
            for block in io.HISTORY_BLOCKS:
                size = (block.stop - block.start) // io.HISTORY_LENGTH
                # 지난 step의 프레임들이 한 칸씩 앞으로 밀려 있어야 한다. 잡음도 그대로이다.
                older = obs["actor"][kept, block.start : block.stop - size]
                torch.testing.assert_close(older, previous[kept, block.start + size : block.stop])
        torch.testing.assert_close(
            obs["actor"][kept][:, io.newest_frame(io.LAST_ACTION)], action[kept, :20]
        )
        previous = obs["actor"].clone()
    term = env.command_manager.get_term("motion")
    torch.testing.assert_close(obs["actor"][:, io.GOAL_ERROR], term.policy_error)
    torch.testing.assert_close(obs["actor"][:, io.GAIT_FREQUENCY], term.gait_frequency[:, None])
    assert torch.count_nonzero(obs["actor"][:, io.KEEPER_SIGNAL.start :]) == 0, "처음에는 신호가 없다"


def test_the_simulator_never_gets_a_joint_target_outside_the_joint_range(training_env) -> None:
    """정책 출력이 아주 커도 시뮬레이터에 가는 목표는 관절 범위의 90% 안이고, 벌점은 넘은 관절을 센다."""
    env = training_env.unwrapped
    env.reset(seed=1)
    robot, action = env.scene["robot"], env.action_manager.get_term("joint_pos")
    env.step(torch.cat((torch.full((4, 20), 2.0), torch.zeros((4, 1))), dim=-1))
    limits = robot.data.soft_joint_pos_limits[:, action.target_ids]
    sent = robot.data.joint_pos_target[:, action.target_ids]
    assert (sent >= limits[..., 0]).all() and (sent <= limits[..., 1]).all()
    assert (sent == limits[..., 1]).any(), "한계에서 잘린 관절이 있어야 한다"
    assert (action.position_target > limits[..., 1]).any(), "벌점은 자르기 전의 목표를 본다"
    penalty = env.reward_manager.get_term_cfg("joint_target_limits")
    assert (penalty.func(env, **penalty.params) > 0).any()


def test_whole_body_spin_is_measured_as_angular_momentum(training_env) -> None:
    """로봇 전체를 위에서 봐서 돌리면 각운동량 센서가 위쪽(z) 성분을 재고, 벌점은 그 크기의 제곱이다."""
    env = training_env.unwrapped
    env.reset(seed=1)
    robot = env.scene["robot"]
    spin = torch.zeros((4, 6))
    spin[:, 5] = 2.0  # 초당 2 rad로 제자리 회전
    robot.write_root_link_velocity_to_sim(spin)
    env.sim.forward()
    momentum = env.scene["robot/root_angmom"].data
    assert (momentum[:, 2] > 0.1).all(), momentum
    penalty = env.reward_manager.get_term_cfg("angular_momentum")
    torch.testing.assert_close(
        penalty.func(env, **penalty.params), momentum.square().sum(dim=-1)
    )


def test_robots_start_above_their_own_terrain_patch(training_env) -> None:
    """가장 낮은 단계에서 시작하고, 발이 땅에 묻히지 않으며, 목표와 치워 둔 공은 칸 안에 있다."""
    env = training_env.unwrapped
    env.reset(seed=2)
    assert torch.count_nonzero(env.scene.terrain.terrain_levels) == 0
    robot = env.scene["robot"]
    offset = robot.data.root_link_pos_w[:, :2] - env.scene.env_origins[:, :2]
    assert offset.abs().max() <= 0.2 + 1e-4
    feet = robot.find_bodies(("left_foot_link", "right_foot_link"))[0]
    assert robot.data.body_link_pos_w[:, feet, 2].min() > 0.0
    goal = env.command_manager.get_term("motion").goal_w[:, :2]
    assert (goal - env.scene.env_origins[:, :2]).abs().max() <= 8.5 + 1e-4
    ball = env.scene["ball"].data.root_link_pos_w - env.scene.env_origins
    torch.testing.assert_close(ball[:, :2], torch.full((4, 2), 9.4))


def test_a_robot_that_leaves_the_terrain_only_ends_its_own_episode(training_env) -> None:
    """지형 밖으로 나간 로봇은 그 episode만 끝난다. 학습 전체가 오류로 멈추면 안 된다."""
    env = training_env.unwrapped
    env.reset(seed=3)
    assert "left_terrain" in env.termination_manager.active_terms
    robot = env.scene["robot"]
    pose = torch.cat((robot.data.root_link_pos_w[:1], robot.data.root_link_quat_w[:1]), dim=-1)
    pose[:, 0] += 500.0  # 지형 전체의 바깥
    robot.write_root_link_pose_to_sim(pose.clone(), env_ids=torch.tensor([0]))
    ended = torch.zeros(4, dtype=torch.bool)
    for _ in range(3):
        obs, reward, terminated, _, _ = env.step(torch.zeros((4, 21)))
        ended |= terminated
        assert all(torch.isfinite(value).all() for value in (obs["actor"], obs["critic"], reward))
    assert ended.tolist() == [True, False, False, False]
    back = robot.data.root_link_pos_w[0, :2] - env.scene.env_origins[0, :2]
    assert back.abs().max() < 1.0, "새 episode는 자기 칸에서 시작한다"


def test_terrain_is_mostly_flat_like_the_ground_in_front_of_a_goal() -> None:
    """평지 80%, 요철 20%(±2 cm까지)이고 블록은 없다(DESIGN.md 12.2절)."""
    terrains = inha_k1_goalkeeper_env_cfg().scene.terrain.terrain_generator.sub_terrains
    assert {name: cfg.proportion for name, cfg in terrains.items()} == {"flat": 0.8, "rough": 0.2}
    assert terrains["rough"].max_height == 0.02


def test_every_robot_gets_its_own_ball() -> None:
    """반지름 10.3 ± 1 cm, 질량 370 ± 10 g이고 관성은 속이 빈 공에 맞는다.

    가장 큰 공도 놓을 때 바닥에 묻히지 않아야 한다. 묻히면 놓는 순간 튀어 오른다.
    """
    env = ManagerBasedRlEnv(inha_k1_goalkeeper_env_cfg(num_envs=32), device="cpu")
    try:
        ball, model = env.scene["ball"], env.sim.model
        radius = model.geom_size[:, ball.indexing.geom_ids[0], 0]
        mass = model.body_mass[:, ball.indexing.body_ids[0]]
        assert 0.093 <= radius.min() < 0.098 and 0.108 < radius.max() <= 0.113 + 1e-6
        keeper = env.command_manager.get_term("motion").keeper
        placed = keeper.cfg.ball.placing_height
        assert radius.max() < placed < radius.max() + 0.02
        # 슛과 실점 판정이 쓰는 반지름도 로봇마다 그 공의 크기이다.
        torch.testing.assert_close(keeper.ball.radius, radius)
        assert 0.36 <= mass.min() < 0.365 and 0.375 < mass.max() <= 0.38 + 1e-6
        torch.testing.assert_close(
            model.body_inertia[:, ball.indexing.body_ids[0], 0], 2 / 3 * mass * radius**2
        )
        bound = model.geom_rbound[:, ball.indexing.geom_ids[0]]
        torch.testing.assert_close(bound, radius)
    finally:
        env.close()


def test_play_is_flat_quiet_and_waits_for_a_goal() -> None:
    """Play는 평지에서 랜덤화 없이 서서 목표 입력을 기다린다. 공 좌표에도 잡음, 지연, 놓침이 없다."""
    cfg = inha_k1_goalkeeper_env_cfg(play=True)
    assert cfg.scene.terrain.terrain_type == "plane" and cfg.scene.num_envs == 1
    assert cfg.curriculum == {} and cfg.episode_length_s >= 3600.0
    assert cfg.commands["motion"].debug_vis is True
    assert cfg.commands["motion"].noise.scale_range == (0.0, 0.0)
    sight = cfg.commands["motion"].keeper.sight
    assert sight.scale_range == (0.0, 0.0) and sight.delay_s == (0.0, 0.0)
    shares = (sight.miss_share, sight.gap_share, sight.lost_share, sight.freeze_share)
    assert shares == (0.0, 0.0, 0.0, 0.0) and sight.outlier_share == 0.0
    cfg.commands["motion"].play_terminal_input = False
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        first, _ = env.reset(seed=1)
        second, _ = env.reset(seed=2)
        torch.testing.assert_close(first["actor"], second["actor"])
        assert env.command_manager.get_term("motion").arrived.all()
    finally:
        env.close()


# --- 실제 환경의 골키퍼 이벤트와 보상 -------------------------------------------------------


class _Recorder:
    """보상 함수가 돌려준 값을 그대로 적어 두는 덮개.

    보상 manager는 NaN과 inf를 0으로 바꿔서 더하므로, 합친 보상만 보면 잘못된 값이 숨는다.
    """

    def __init__(self, func, values: list[torch.Tensor]) -> None:
        """``func``가 돌려주는 값을 ``values``에 모은다."""
        self.func, self.values = func, values

    def __call__(self, env, **params) -> torch.Tensor:
        """원래 함수를 부르고 값을 적는다."""
        value = self.func(env, **params)
        self.values.append(value.clone())
        return value

    def reset(self, env_ids=None) -> None:
        """상태를 가진 보상의 reset을 그대로 부른다. 보상 manager는 그런 보상에만 이 함수를 부른다."""
        self.func.reset(env_ids=env_ids)


def test_every_reward_is_finite_while_real_keeper_events_run(training_env) -> None:
    """실제 환경에서 키퍼 이벤트가 진행되는 동안 모든 보상 항목이 로봇마다 유한한 값을 낸다.

    가까운 공 하나와 중간 높이의 슛 하나를 평지 칸의 로봇에 준다. 보상 함수가 읽는 진짜
    ``KeeperSignal``의 이름과, ``intercept_cover``가 찾는 몸 부위 이름이 실제 로봇에 있는지도 함께
    확인한다(Task 8의 보상 검사는 가짜 신호와 가짜 로봇을 썼다).

    step마다 환경이 낸 관측도 신호가 가진 값과 견준다. 정책 입력의 공 블록 셋(최근 10 step, 옛 시점
    5개, 지난 시간)과 critic의 골키퍼 값 25개가 ``policy_contract.py``에 적은 자리에 그 순서로
    들어 있어야 한다. 순서가 바뀌어도 입력 크기는 같으므로 값으로 견줘야 드러난다.
    """
    env = training_env.unwrapped
    env.reset(seed=4)
    command = env.command_manager.get_term("motion")
    robot = env.scene["robot"]
    wanted = [name for names in BLOCKERS.values() for name in names]
    assert robot.find_bodies(tuple(wanted), preserve_order=True)[1] == wanted

    values: dict[str, list[torch.Tensor]] = {name: [] for name in env.reward_manager.active_terms}
    for name, recorded in values.items():
        term = env.reward_manager.get_term_cfg(name)
        term.func = _Recorder(term.func, recorded)

    flat = command.on_flat_tile.nonzero(as_tuple=False).flatten()
    assert len(flat) >= 2, "평지 칸의 로봇이 둘은 있어야 한다"
    near, shot = flat[:1], flat[1:2]
    command.set_ball(torch.tensor([[0.6, 0.1]]), torch.zeros(1), env_ids=near)
    command.set_shot(
        torch.tensor([0.1]), torch.tensor([0.6]), torch.tensor([4.0]), torch.tensor([2.4]), shot
    )
    keeper = command.keeper
    assert keeper.active[near].all() and keeper.pending[shot].all()
    signal_steps, ball_steps = torch.zeros(4), torch.zeros(4)
    for _ in range(40):
        obs, reward, _, _, _ = env.step(torch.zeros((4, 21)))
        signal_steps += keeper.active
        assert torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all()
        assert torch.isfinite(reward).all()
        signal = obs["actor"][:, io.newest_frame(io.KEEPER_SIGNAL)]
        assert torch.equal(signal, keeper.active[:, None].float())
        # 신호가 0인 로봇의 공 입력은 0이다.
        ball = obs["actor"][:, io.BALL_FRAMES.start :]
        assert torch.count_nonzero(ball[~keeper.active]) == 0
        # 공 블록 셋은 신호가 만든 공 입력 46개를 배치(policy_contract.py)대로 나눈 것이다.
        seen = keeper.ball_input()
        assert torch.equal(obs["actor"][:, io.BALL_FRAMES], seen[:, :30])
        assert torch.equal(obs["actor"][:, io.BALL_OLD], seen[:, 30:45])
        assert torch.equal(obs["actor"][:, io.BALL_AGE], seen[:, 45:])
        ball_steps += seen.abs().sum(dim=-1) > 0
        # critic의 마지막 25개는 진짜 공 6개, 골키퍼 상태 19개의 순서이다.
        truth = torch.cat((observations.true_ball(env), observations.keeper_state(env)), dim=-1)
        assert io.CRITIC_UNSCALED == slice(obs["critic"].shape[1] - 25, obs["critic"].shape[1])
        assert torch.equal(obs["critic"][:, io.CRITIC_UNSCALED], truth)
    assert signal_steps[near].item() > 0 and signal_steps[shot].item() > 0
    # 견준 공 입력이 0만은 아니었다. 0뿐이면 블록의 순서가 바뀌어도 같아 보인다.
    assert ball_steps[near].item() > 0 and ball_steps[shot].item() > 0
    for name, recorded in values.items():
        assert len(recorded) == 40, name
        stacked = torch.stack(recorded)
        assert stacked.shape == (40, 4) and torch.isfinite(stacked).all(), name
    # 신호 1의 보상이 실제로 계산되었다: 가까운 공은 걷어내지 못한 시간, 슛은 예측 통과점 가리기
    assert torch.stack(values["clear_time"])[:, near].sum() > 0
    assert torch.stack(values["intercept_cover"])[:, shot].sum() > 0
    # 공을 받지 않은 로봇(요철 칸)에는 신호 1의 보상이 없다.
    others = ~command.on_flat_tile
    assert others.any() and signal_steps[others].sum() == 0
    assert torch.stack(values["clear_time"])[:, others].sum() == 0
    assert torch.stack(values["intercept_cover"])[:, others].sum() == 0


def test_sampled_events_alternate_with_walking_in_the_real_environment() -> None:
    """실제 환경에서 시작 정책(29999)으로 걸으며, 뽑아 준 이벤트 → 걷기 → 다음 이벤트의 차례를 확인한다.

    가짜 환경의 검사는 로봇을 손으로 옮긴다. 여기서는 실제 로봇이 공 뒤의 목표로 걷고, 공에 걸리고,
    때로는 넘어진다. 로봇 8대를 모두 평지 칸에 두고, 키퍼 episode의 비율은 학습 마지막 값으로,
    단계는 1단계(가까운 공)로 고정한다. 공을 직접 주지 않는다(``set_ball``, ``set_shot`` 없음).

    정책이 공을 걷어내는지에는 기대지 않는다. 이벤트는 걷어내지 못해도 신호가 켜진 뒤 8초
    (``time_limit_s``, 400 step)면 끝난다. 그래서 그 시간을 넘겨 450 step은 돌리고, 그때까지 "다음
    이벤트"가 없으면 700 step까지 더 돌린다.

    테스트에서만 쓰는 값: 이벤트 사이의 걷기를 0.5초로 줄였다(학습은 0 0 0이 2초, 홈으로 가는
    목표가 걸어갈 시간 + 2초이다). 로봇 8대로 14초 안에 이벤트가 여러 번 돌게 하려는 것이다.
    """
    min_steps, max_steps = 450, 700
    cfg = inha_k1_goalkeeper_env_cfg(num_envs=8)
    cfg.seed = 1
    motion = cfg.commands["motion"]
    motion.between_events = GoalSamplingCfg(goal_margin_s=0.5, hold_time_s=(0.5, 0.5))
    env = ManagerBasedRlEnv(cfg, device="cpu")
    try:
        command = env.command_manager.get_term("motion")
        keeper = command.keeper
        # 키퍼 비율이 최종값인 때로 고정한다. 고정한 값은 곧바로 쓰인다.
        command.pin_schedule(motion.schedule.keeper_window[1])
        keeper.progress.pin(0)
        # 모든 로봇을 평지 칸으로 옮긴다(평가와 같은 방법).
        terrain = env.scene.terrain
        kinds = list(terrain.cfg.terrain_generator.sub_terrains)
        terrain.terrain_types[:] = kinds.index(motion.flat_terrain)
        terrain.env_origins[:] = terrain.terrain_origins[
            terrain.terrain_levels, terrain.terrain_types
        ]
        # 여기서 한 번 reset하며 최종 비율로 키퍼 episode를 뽑는다.
        wrapped = RslRlVecEnvWrapper(env, clip_actions=2.0)
        runner = _runner(wrapped)
        runner.load_start_policy(START_POLICY)
        policy = runner.get_inference_policy(device="cpu")

        def in_event() -> torch.Tensor:
            """이벤트가 진행 중인 로봇: 켜지기를 기다리는 슛이거나 신호 1이다."""
            return keeper.pending | keeper.active

        obs = wrapped.get_observations()
        assert command.stage.keeper_share == motion.schedule.keeper_share
        assert command.on_flat_tile.all() and keeper.progress.level_index == 0

        # 키퍼 episode는 이벤트로 시작한다. 첫 reset에서 시작된 것도 뽑아 준 이벤트이다.
        before = in_event().clone()
        started = int(before.sum())  # 뽑아서 시작한 이벤트 수
        ended_in_play = torch.zeros(8, dtype=torch.bool)  # 이번 episode에서 이벤트가 끝난 적이 있다
        ends, again, steps = 0, 0, 0
        while steps < max_steps and not (steps >= min_steps and again > 0):
            with torch.inference_mode():
                actions = policy(obs)
            obs, _, dones, _ = wrapped.step(actions)
            steps += 1
            reset = dones.bool()  # 이번 step에 episode가 새로 시작된 로봇
            now = in_event()

            # (1) 관측은 유한하고, 신호 입력은 지금 신호이며, 신호 1인 로봇은 0 0 0 상태가 아니다.
            assert torch.isfinite(obs["actor"]).all() and torch.isfinite(obs["critic"]).all()
            signal = obs["actor"][:, io.newest_frame(io.KEEPER_SIGNAL)]
            assert torch.equal(signal, keeper.active[:, None].float())
            assert not (command.stopping & keeper.active).any()

            # reset은 지난 이벤트를 끝낸다. 그 로봇에서 켜진 것은 새 episode의 첫 이벤트이다.
            before &= ~reset
            ended_in_play &= ~reset
            # 약하게 걷어낸 공이 홈 근처에 멈춰 다시 켜진 것(rearmed)은 뽑아 준 이벤트가 아니다.
            sampled = now & ~before & ~keeper.rearmed
            fell = before & ~now
            started += int(sampled.sum())
            # (3) Episode가 이어지는 동안 이벤트가 끝난 step: 걷기 목표(시간이 정해진)를 받았다.
            ends += int(fell.sum())
            assert torch.all(command.kind[fell] != GoalKind.KEEPER)
            assert torch.isfinite(command.time_left[fell]).all()
            # (4) 그런 로봇이 reset 없이 다음 이벤트를 받았다.
            again += int((sampled & ended_in_play).sum())
            ended_in_play |= fell
            before = now.clone()

        seen = f"{steps} step 동안 시작 {started}번, episode 안에서 끝남 {ends}번, 그 뒤 다음 이벤트 {again}번"
        assert started > 0, f"(2) 뽑아 준 이벤트가 시작되지 않았다: {seen}"
        assert ends > 0, f"(3) episode가 이어지는 동안 끝난 이벤트가 없다: {seen}"
        assert again > 0, f"(4) 이벤트가 끝난 뒤 reset 없이 다음 이벤트를 받은 로봇이 없다: {seen}"
    finally:
        env.close()


# --- 학습 -----------------------------------------------------------------------------------


def test_task_is_registered_with_its_own_runner() -> None:
    """train, play 명령이 이 task를 찾을 수 있는지 확인한다."""
    assert TASK_ID == "Mjlab-Goalkeeper-INHA-K1"
    assert load_runner_cls(TASK_ID) is GoalkeeperRunner
    assert load_env_cfg(TASK_ID).scene.num_envs == 4096
    cfg = inha_k1_goalkeeper_ppo_runner_cfg()
    assert cfg.experiment_name == "inha_k1_goalkeeper" and cfg.clip_actions == 2.0
    assert cfg.init_walk_policy is None, "주지 않으면 패키지 안의 model_29999.pt에서 시작한다"


def test_training_warms_up_the_critic_then_moves_the_actor_and_resumes(
    training_env, tmp_path, walk_policy
) -> None:
    """29999 적용 → critic만 학습 → actor 학습 → 저장 → 이어하기가 차례로 동작한다."""
    runner = _runner(training_env, init_walk_policy=str(walk_policy))
    critic_before = _weights(runner.alg.critic)
    runner.learn(2)
    started = _weights(runner.alg.actor)
    fresh = _runner(training_env)
    fresh.load_start_policy(walk_policy)
    assert torch.equal(started, _weights(fresh.alg.actor)), "warm-up 중에 actor가 바뀌었다"
    assert not torch.equal(_weights(runner.alg.critic), critic_before)

    runner.learn(1)
    trained = _weights(runner.alg.actor)
    assert not torch.equal(trained, started)

    progress = training_env.unwrapped.command_manager.get_term("motion").keeper.progress
    progress.level_index = 2
    runner.save(str(tmp_path / "model.pt"))
    progress.level_index = 0
    resumed = _runner(training_env, init_walk_policy="/does/not/exist.pt")
    resumed.load(str(tmp_path / "model.pt"))
    assert progress.level_index == 2, "골키퍼 단계가 이어지지 않는다"
    assert torch.equal(_weights(resumed.alg.actor), trained)
    assert resumed.alg.completed_updates == 3
    resumed.learn(1)


def test_new_training_starts_from_the_packaged_29999(training_env) -> None:
    """시작 정책을 주지 않으면 패키지 안의 model_29999.pt를 옮겨서 시작한다."""
    runner = _runner(training_env)
    runner.learn(1)  # critic만 학습하는 동안이어서 actor는 옮긴 그대로이다.
    fresh = _runner(training_env)
    fresh.load_start_policy(START_POLICY)
    assert torch.equal(_weights(runner.alg.actor), _weights(fresh.alg.actor))


def test_training_starts_from_packaged_29999_without_arguments(training_env, tmp_path) -> None:
    """시작 정책 인자 없이 로그 폴더만 주고 학습해도, 패키지 안의 29999에서 시작해 끝까지 돈다."""
    runner = _runner(training_env, log_dir=str(tmp_path))
    runner.learn(2)
    assert runner._has_policy and torch.isfinite(_weights(runner.alg.get_policy())).all()


def test_keeper_inputs_are_never_rescaled(training_env, walk_policy) -> None:
    """처음에는 신호와 공이 늘 0이다. 폭을 배우면 공이 처음 나타날 때 입력이 수백 배로 튄다."""
    runner = _runner(training_env, init_walk_policy=str(walk_policy))
    runner.learn(2)
    for model, unscaled in (
        (runner.alg.actor, io.ACTOR_UNSCALED), (runner.alg.critic, io.CRITIC_UNSCALED)
    ):  # fmt: skip
        normalizer = model.obs_normalizer
        assert torch.all(normalizer._std[:, unscaled] == 1.0)
        assert torch.count_nonzero(normalizer._mean[:, unscaled]) == 0
        assert not torch.all(normalizer._std[:, : unscaled.start] == 1.0), "나머지는 배워야 한다"


# --- checkpoint와 이어하기 ------------------------------------------------------------------


def test_checkpoint_restores_level_and_caps(training_env, tmp_path) -> None:
    """checkpoint에서 불러오면 저장할 때의 단계와 속도 상한 세 개가 그대로이다.

    이어서 학습할 때 단계와 상한이 처음으로 돌아가면 안 된다(PLAN의 Review Focus 1).
    """
    runner = _runner(training_env)
    runner.load_start_policy(START_POLICY)
    progress = training_env.unwrapped.command_manager.get_term("motion").keeper.progress
    progress.level_index = 3
    progress.caps[BallKind.GROUND] = 6.5
    progress.caps[BallKind.MID] = 4.0
    progress.caps[BallKind.HIGH] = 5.0
    runner.save(str(tmp_path / "model_10.pt"))
    progress.level_index = 0
    progress.caps[BallKind.GROUND] = 1.5
    progress.caps[BallKind.MID] = 3.5
    progress.caps[BallKind.HIGH] = 3.5
    runner.load(str(tmp_path / "model_10.pt"))
    assert (
        progress.level_index == 3
        and progress.caps[BallKind.GROUND] == 6.5
        and progress.caps[BallKind.MID] == 4.0
    )
    assert progress.caps[BallKind.HIGH] == 5.0


def test_checkpoint_without_keeper_progress_restores_the_first_level(
    training_env, tmp_path
) -> None:
    """단계와 속도 상한이 들어 있지 않은 checkpoint를 불러오면 처음 상태(1단계, 처음 상한)가 된다."""
    runner = _runner(training_env)
    runner.load_start_policy(START_POLICY)
    # MJLab 기본 runner의 저장은 골키퍼 단계를 넣지 않는다.
    MjlabOnPolicyRunner.save(runner, str(tmp_path / "model_10.pt"))
    progress = training_env.unwrapped.command_manager.get_term("motion").keeper.progress
    progress.level_index = 3
    progress.caps[BallKind.GROUND] = 6.5
    runner.load(str(tmp_path / "model_10.pt"))
    assert progress.level_index == 0
    kinds = (BallKind.GROUND, BallKind.MID, BallKind.HIGH)
    assert progress.caps == dict(zip(kinds, progress.cfg.cap_start, strict=True))


def test_checkpoint_is_kept_before_the_jump_level(training_env, tmp_path) -> None:
    """6단계(점프, index 5)에 들어가면 로그 폴더에 ``model_before_jump.pt``가 따로 남는다.

    6단계 정책이 착지 기준을 넘으면 5단계 정책을 쓰기 때문이다(DESIGN.md 11.4절).
    """
    runner = _runner(training_env, log_dir=str(tmp_path))
    runner.load_start_policy(START_POLICY)
    training_env.unwrapped.command_manager.get_term("motion").keeper.progress.level_index = 5
    runner.learn(1)
    assert (tmp_path / "model_before_jump.pt").is_file()


def test_checkpoint_before_the_jump_level_is_kept_only_once(training_env, tmp_path) -> None:
    """``model_before_jump.pt``는 6단계에 들어간 run에서 한 번만 남는다.

    뒤의 저장이 다시 쓰면 6단계를 학습한 정책으로 바뀐다. 이미 6단계인 checkpoint에서 이어 하는 run도
    남기지 않는다. 그 run의 정책은 6단계 전의 정책이 아니다.
    """
    first, second = tmp_path / "first", tmp_path / "second"
    runner = _runner(training_env, log_dir=str(first))
    runner.load_start_policy(START_POLICY)
    training_env.unwrapped.command_manager.get_term("motion").keeper.progress.level_index = 5
    runner.learn(1)
    kept = first / "model_before_jump.pt"
    assert kept.is_file()
    kept.unlink()
    runner.save(str(first / "model_later.pt"))
    assert not kept.exists(), "뒤의 저장이 다시 썼다"

    resumed = _runner(training_env, log_dir=str(second))
    resumed.load(str(first / "model_0.pt"))
    resumed.learn(1)
    assert (second / "model_0.pt").is_file(), "이어 한 run이 저장하지 않았다"
    assert not (second / "model_before_jump.pt").exists()


def test_resume_picks_the_latest_numbered_checkpoint(tmp_path) -> None:
    """이어하기의 기본 설정은 번호가 가장 큰 checkpoint를 고른다. ``model_before_jump.pt``가 아니다.

    MJLab의 기본 이름 규칙(``model_.*.pt``)은 ``model_before_jump.pt``에도 맞고, MJLab이 고르는 순서에서
    그 파일이 늘 마지막이다. 그대로 두면 6단계에 들어간 run을 이어 할 때 가장 최근 정책 대신 6단계 전의
    정책과 그때의 속도 상한에서 다시 시작한다. 그 파일은 이름을 직접 주면 고를 수 있다.
    """
    run = tmp_path / "2026-01-01_00-00-00"
    run.mkdir()
    for name in ("model_0.pt", "model_100.pt", "model_12400.pt", "model_before_jump.pt"):
        (run / name).touch()
    cfg = inha_k1_goalkeeper_ppo_runner_cfg()
    latest = get_checkpoint_path(tmp_path, cfg.load_run, cfg.load_checkpoint)
    assert latest.name == "model_12400.pt"
    chosen = get_checkpoint_path(tmp_path, cfg.load_run, "model_before_jump.pt")
    assert chosen.name == "model_before_jump.pt"


def test_pin_schedule_takes_effect_at_once(training_env) -> None:
    """``pin_schedule``로 고정한 시간표는 명령을 갱신하지 않아도 곧바로 ``command.stage``에 보인다."""
    command = training_env.unwrapped.command_manager.get_term("motion")
    assert command.stage.joint_error_scale == 0.0
    command.pin_schedule(500)
    assert command.stage.joint_error_scale == 1.0 and command.stage.keeper_share == 0.0
    command.pin_schedule(3000)
    assert command.stage.keeper_share == 0.5


def test_resumed_training_starts_its_first_episode_at_the_restored_schedule(
    training_env, tmp_path
) -> None:
    """이어하기의 첫 episode는 되살린 iteration의 시간표로 뽑힌다.

    wrapper의 첫 reset은 ``load``보다 먼저라 iteration 0의 값(관절 오차 0)으로 뽑힌다. ``load``가
    step 수를 되살리면 ``command.stage``는 곧바로 그 iteration의 값이고, ``learn``이 시작하면서 모든
    로봇을 다시 reset한다.
    """
    env = training_env.unwrapped
    command = env.command_manager.get_term("motion")
    runner = _runner(training_env, log_dir=str(tmp_path))
    runner.load_start_policy(START_POLICY)
    assert torque_loss_max(env) == 0.0  # 새로 켠 환경: 첫 reset은 배율 0
    env.common_step_counter = 600 * command.cfg.num_steps_per_iteration
    runner.save(str(tmp_path / "model_600.pt"))
    env.common_step_counter = 0
    runner.load(str(tmp_path / "model_600.pt"))
    assert command.stage.joint_error_scale == 1.0  # load 직후, 갱신 없이
    runner.learn(1)
    assert 1.0 < torque_loss_max(env) <= 2.0  # 첫 episode가 되살린 시간표로 뽑혔다
