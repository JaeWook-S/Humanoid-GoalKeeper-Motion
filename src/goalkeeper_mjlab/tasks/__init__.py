"""mjlab이 불러오는 task 등록 진입점."""

# K1 설정을 import하면 task가 등록된다.
from goalkeeper_mjlab.tasks.goalkeeper.config import k1 as _goalkeeper_k1  # noqa: F401
from goalkeeper_mjlab.tasks.goalkeeper_v2.config import k1 as _goalkeeper_v2_k1  # noqa: F401
from goalkeeper_mjlab.tasks.goalkeeper_v3.config import k1 as _goalkeeper_v3_k1  # noqa: F401
