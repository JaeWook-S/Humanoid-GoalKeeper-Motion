"""끝난 이벤트를 성공률에 넣을지와 성공인지를 정한다(DESIGN.md 11.6절의 "성공의 정의").

시뮬레이터가 필요 없는 계산이다. ``keeper_signal.py``가 이벤트를 끝낼 때 부르고, 결과는
``KeeperProgress.record``에 들어가 단계와 속도 상한을 올린다.
"""

from __future__ import annotations

import torch

from .keeper_levels import BallKind

# [제안] 먼 공이 홈 1.5 m 밖에 있는 동안 공 쪽으로 이보다 많이 다가가면 실패이다(m). 11.6절
FAR_ADVANCE_LIMIT = 0.5


def judge_ending(
    kind: torch.Tensor,
    *,
    kicked: torch.Tensor,
    safe: torch.Tensor,
    timed_out: torch.Tensor,
    conceded: torch.Tensor,
    cleared_well: torch.Tensor,
    went_out: torch.Tensor,
    entered: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """끝난 이벤트마다 (성공률에 넣는가, 성공인가)를 돌려준다. 모두 ``(N,)``이다.

    ``kind``는 ``BallKind`` 정수이고 나머지는 bool이다.

    - ``kicked``: 걷어냄 판정이 났다. ``cleared_well``: 그 걷어냄이 성공 기준(2 m/s, 45도)까지 통과했다.
    - ``safe``: 위협이 없어져서 끝났다. 로봇에 맞은 뒤 빗나감으로 끝난 것도 여기에 든다. 로봇이
      공의 길을 골문 밖으로 바꾼 것이다.
    - ``timed_out``: 신호가 켜진 뒤 8초가 지나서 끝났다.
    - ``conceded``: 이 이벤트에서 실점했다.
    - ``went_out``: 공이 홈 1.5 m 밖에 있는 동안 로봇이 공 쪽으로 ``FAR_ADVANCE_LIMIT`` 넘게 다가간
      적이 있다. ``entered``: 신호가 켜진 동안 공이 홈 1.5 m 안에 있던 적이 있다.

    실점했으면 실패이고, 그 밖에는 끝난 방법과 종류로 정한다.

    | 끝난 방법 | 가까운 공 | 먼 공 | 땅볼, 중간 슛 | 높은 슛 |
    |---|---|---|---|---|
    | 걷어냄 | 2 m/s, 45도 기준을 통과 | 같은 기준을 통과하고 나가지 않음 | 성공 | 성공 |
    | 위협 없음 | 실패 | 나가지 않았고 공이 홈 근처에 들어온 적 없음 | 성공 | 성공 |
    | 8초 초과 | 실패 | 실패 | 실패 | 성공 |

    "걷어냄"은 걷어냄 판정이 난 뒤에 끝난 모든 이벤트이다. 판정 뒤 신호가 꺼지기 전에 공을
    잃거나(좌표가 멈춘 이벤트) 공이 칸 밖으로 나가도 걷어낸 것은 그대로 센다.

    위 세 가지도 실점도 아닌 끝은 세지 않는다: 걷어내기 전의 취소와 잃음, 지형 칸 밖, 로봇이 닿지
    않은 공의 빗나감(처음부터 골문을 벗어난 슛), 신호가 켜지지 못한 채 시간이 지난 슛.
    """
    near, far, high = kind == BallKind.NEAR, kind == BallKind.FAR, kind == BallKind.HIGH
    stayed = ~went_out
    by_clear = torch.where(near | far, cleared_well & (stayed | near), True)
    by_safe = torch.where(near, False, torch.where(far, stayed & ~entered, True))
    success = torch.where(kicked, by_clear, torch.where(safe, by_safe, high)) & ~conceded
    return conceded | kicked | safe | timed_out, success
