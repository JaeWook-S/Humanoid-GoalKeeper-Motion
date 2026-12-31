"""v2의 환경. goalkeeper의 환경을 그대로 쓰고 다른 값만 여기서 바꾼다."""

from mjlab.envs import ManagerBasedRlEnvCfg

from goalkeeper_mjlab.tasks.goalkeeper.config.k1.env_cfgs import inha_k1_goalkeeper_env_cfg


def inha_k1_goalkeeper_v2_env_cfg(**options) -> ManagerBasedRlEnvCfg:
    """goalkeeper의 환경 설정을 만들어 v2의 값으로 바꾼다. ``options``는 v1의 인자 그대로이다."""
    cfg = inha_k1_goalkeeper_env_cfg(**options)
    # 켜 두면 500번 만에 action std가 0.26까지 커지고 걷기가 무너졌다(2026-12-31 학습). v1의 값과
    # 상관없이 끈다.
    cfg.rewards["standing_yaw_hold"].weight = 0.0
    # [사용자] 우선 -40을 유지한다.
    cfg.rewards["base_height"].weight = -40.0
    return cfg
