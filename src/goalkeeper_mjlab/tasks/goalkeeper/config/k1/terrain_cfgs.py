"""학습에 쓰는 지형. 평지 80%, 요철 20%이고 요철만 단계에 따라 높아진다(DESIGN.md 12.2절).

v3는 평지 60%, 요철 20%(±3 cm까지), 블록 20%(±2 cm)였다. 골문 앞은 평평하고 경기장은 잔디라서 평지를
늘리고 요철을 ±2 cm까지로 줄였으며 블록은 없앴다 [제안]. 키퍼 episode는 평지 칸에서만 한다
(``mdp/goal_command.py``의 ``on_flat_tile``). 단계는 로봇마다 따로 오르내린다.
"""

from __future__ import annotations

from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.terrains.primitive_terrains import BoxFlatTerrainCfg

from goalkeeper_mjlab.robots.k1.goalkeeper import get_goalkeeper_terrain_collisions
from goalkeeper_mjlab.tasks.goalkeeper.mdp.terrain import RoughTerrainCfg

PATCH_SIZE = 20.0  # 지형 한 칸의 한 변(m). 목표도 이 안에서만 뽑는다. [제안]
LEVELS = 2  # 요철 ±1, 2 cm. [제안]


def rough_terrain_generator_cfg(seed: int | None = None) -> TerrainGeneratorCfg:
    """단계(행)와 종류(열)로 나눈 지형을 만든다."""
    return TerrainGeneratorCfg(
        seed=seed,
        curriculum=True,
        size=(PATCH_SIZE, PATCH_SIZE),
        num_rows=LEVELS,
        difficulty_range=(1.0 / LEVELS, 1.0),
        border_width=5.0,
        add_lights=True,
        sub_terrains={
            "flat": BoxFlatTerrainCfg(proportion=0.8),
            "rough": RoughTerrainCfg(proportion=0.2, max_height=0.02),
        },
    )


def walk_terrain_cfg(*, play: bool, rough: bool) -> TerrainEntityCfg:
    """학습은 단계가 있는 지형, Play와 평지 평가는 평평한 바닥을 쓴다."""
    collisions = get_goalkeeper_terrain_collisions(play=play)
    if not rough:
        return TerrainEntityCfg(terrain_type="plane", env_spacing=2.5, collisions=collisions)
    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=rough_terrain_generator_cfg(),
        max_init_terrain_level=0,  # 모든 로봇이 ±1 cm에서 시작한다.
        collisions=collisions,
    )
