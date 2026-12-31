"""여러 테스트 파일이 함께 쓰는 fixture와 도구.

fixture는 시뮬레이터의 컴파일 폴더와 학습 설정 그대로인 작은 환경이고, 도구는 토크 손실 읽기이다.
"""

import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def _warp_cache():
    """시뮬레이터가 컴파일한 파일을 임시 폴더에 둔다."""
    import warp as wp

    wp.config.kernel_cache_dir = os.path.join(
        tempfile.gettempdir(), "goalkeeper_mjlab_warp_test_cache"
    )


@pytest.fixture
def training_env():
    """학습 설정 그대로인 작은 환경을 만들고 끝나면 닫는다."""
    # 시뮬레이터가 필요 없는 테스트 파일까지 느려지지 않게, 환경을 쓰는 테스트에서만 불러온다.
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper

    from goalkeeper_mjlab.tasks.goalkeeper.config.k1.env_cfgs import inha_k1_goalkeeper_env_cfg

    env = ManagerBasedRlEnv(inha_k1_goalkeeper_env_cfg(num_envs=4), device="cpu")
    yield RslRlVecEnvWrapper(env, clip_actions=2.0)
    env.close()


def torque_loss_max(env) -> float:
    """모터가 지금 쓰는 토크 손실 가운데 가장 큰 값(Nm). 손실 값이 없는 모터(팔)는 뺀다.

    ``env``는 실제 환경(``ManagerBasedRlEnv``)이다. fixture가 아니라서 테스트 파일이 import해서 쓴다.
    """
    losses = [
        actuator.torque_loss.max().item()
        for actuator in env.scene["robot"].actuators
        if actuator.torque_loss is not None
    ]
    assert losses, "다리 모터는 손실 값을 가진다"
    return max(losses)
