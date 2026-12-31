"""INHA K1 골키퍼 학습 패키지."""

from pathlib import Path

GOALKEEPER_MJLAB_SRC_PATH = Path(__file__).resolve().parent

# Import mjlab only after the package path exists.  mjlab discovers task entry
# points during its own import; this order also keeps direct robot-module imports
# from observing a half-initialized goalkeeper_mjlab package.
import mjlab as _mjlab  # noqa: E402, F401

__all__ = ["GOALKEEPER_MJLAB_SRC_PATH"]
