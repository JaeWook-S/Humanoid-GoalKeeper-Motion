"""goalkeeper_v2 task를 MJLab에 등록한다."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import inha_k1_goalkeeper_v2_env_cfg
from .rl_cfg import inha_k1_goalkeeper_v2_ppo_runner_cfg
from .runner import GoalkeeperV2Runner

TASK_ID = "Mjlab-Goalkeeper-V2-INHA-K1"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=inha_k1_goalkeeper_v2_env_cfg(),
    play_env_cfg=inha_k1_goalkeeper_v2_env_cfg(play=True),
    rl_cfg=inha_k1_goalkeeper_v2_ppo_runner_cfg(),
    runner_cls=GoalkeeperV2Runner,
)

__all__ = ["TASK_ID", "inha_k1_goalkeeper_v2_env_cfg", "inha_k1_goalkeeper_v2_ppo_runner_cfg"]
