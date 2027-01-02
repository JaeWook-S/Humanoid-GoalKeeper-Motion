"""v1, v2를 지우고 이름을 바꿔도 이 task가 그대로 도는지 본다(docs/PLAN_V3.md 1장)."""

import ast
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import goalkeeper_mjlab
from goalkeeper_mjlab.tasks import goalkeeper_v3

TASK = Path(goalkeeper_v3.__file__).parent
PACKAGE = Path(goalkeeper_mjlab.__file__).parent
# 환경을 만들어 시작 정책으로 학습을 한 번 하고, 평가를 한 번 하는 프로그램. {name}은 task 폴더의 이름이다.
_TRAIN_ONCE = """
import importlib, os, sys, tempfile
from dataclasses import asdict
import warp as wp
wp.config.kernel_cache_dir = os.path.join(tempfile.gettempdir(), "goalkeeper_mjlab_warp_test_cache")
config = importlib.import_module("goalkeeper_mjlab.tasks.{name}.config.k1")
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(config.inha_k1_goalkeeper_env_cfg(num_envs=2), device="cpu"), clip_actions=2.0
)
cfg = load_rl_cfg(config.TASK_ID)
cfg.num_steps_per_env, cfg.algorithm.num_mini_batches, cfg.algorithm.num_learning_epochs = 4, 1, 1
runner = load_runner_cls(config.TASK_ID)(env, asdict(cfg), device="cpu")
runner.learn(1)
evaluate = importlib.import_module("goalkeeper_mjlab.tasks.{name}.evaluate")
importlib.import_module("goalkeeper_mjlab.tasks.{name}.evaluation.trial").WATCH_S = 0.5
sys.argv = ["evaluate", "--test", "front", "--num-envs", "2"]
evaluate.main()
others = [m for m in sys.modules if m.startswith("goalkeeper_mjlab.tasks.") and ".{name}" not in m]
assert not others, others
print("TRAINED", config.TASK_ID)
"""


def _run(source: Path, name: str) -> str:
    """``source``를 import 경로로 하는 새 프로세스에서 학습과 평가를 한 번씩 돌리고 출력을 돌려준다."""
    done = subprocess.run(
        [sys.executable, "-c", _TRAIN_ONCE.replace("{name}", name)],
        env={**os.environ, "PYTHONPATH": str(source)}, capture_output=True, text=True, cwd=source,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr[-3000:]
    return done.stdout


def _copy_package(target: Path, name: str) -> Path:
    """task 폴더 밖의 공용 파일과 이 task만 ``name``이라는 이름으로 복사한다."""
    package = target / "goalkeeper_mjlab"
    shutil.copytree(PACKAGE, package, ignore=shutil.ignore_patterns("tasks", "__pycache__"))
    skip = shutil.ignore_patterns("__pycache__", "20*")
    shutil.copytree(TASK, package / "tasks" / name, ignore=skip)
    (package / "tasks" / "__init__.py").write_text("")
    return package / "tasks" / name


def test_no_file_mentions_another_task_folder() -> None:
    """모든 파일이 다른 task를 import하지 않고, 자기 폴더의 이름도 글자로 적지 않는다."""
    files = sorted(TASK.rglob("*.py"))
    assert len(files) > 20
    for path in files:
        text = path.read_text()
        if path.name == "names.py":  # 이 task의 이름을 적는 유일한 파일이다.
            continue
        assert not re.search(r"goalkeeper_v\d|goalkeeper_mjlab\.tasks", text), path
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ImportFrom) and node.level:
                depth = len(path.relative_to(TASK).parts)
                assert node.level <= depth, f"{path}: 자기 폴더 밖을 상대 경로로 import한다"


def test_it_works_without_the_other_tasks_and_under_another_name(tmp_path) -> None:
    """이 task만 ``goalkeeper``로 복사하고 이름 파일만 바꿔도 학습과 평가가 한 번씩 돈다."""
    task = _copy_package(tmp_path, "goalkeeper")
    names = task / "config" / "k1" / "names.py"
    text = names.read_text().replace("-V3-", "-").replace("goalkeeper_v3", "goalkeeper")
    names.write_text(text)
    printed = _run(tmp_path, "goalkeeper")
    assert "TRAINED Mjlab-Goalkeeper-INHA-K1" in printed
    assert "front | 정책 model_25600.pt | 조건 train | 로봇 2대 | seed 1" in printed
