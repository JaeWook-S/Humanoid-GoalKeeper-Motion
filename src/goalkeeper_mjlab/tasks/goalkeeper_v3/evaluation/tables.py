"""시험 결과를 비율과 평균으로 줄이고 표로 출력한다.

시험은 표의 줄마다 사전 하나를 만든다. 사전의 키가 칸이고, 키마다의 제목과 자릿수는 ``COLUMNS``에 있다.
잰 것이 없는 값은 nan이고 표에는 ``-``로 나온다.
"""

from __future__ import annotations

import math
import unicodedata

import torch

Row = dict[str, float | int | str]

# 키: (표의 제목, 소수 자릿수)
COLUMNS = {
    "ball": ("공", 0),
    "state": ("바꿀 때", 0),
    "time_s": ("시간(초)", 1),
    "lateral_m": ("좌우(m)", 2),
    "height_m": ("높이(m)", 2),
    "speed_mps": ("속도(m/s)", 1),
    "balls": ("공 수", 0),
    "walk_speed_mps": ("바꿀 때 로봇(m/s)", 2),
    "conceded_percent": ("실점%", 0),
    "cleared_percent": ("걷어냄%", 0),
    "stopped_percent": ("멈춤%", 0),
    "fell_percent": ("넘어짐%", 0),
    "fell_before_percent": ("넘어짐% 전", 1),
    "fell_during_percent": ("키퍼 중", 1),
    "fell_after_percent": ("뒤", 1),
    "foot_gap_m": ("두 발 간격(m)", 2),
    "foot_reach_m": ("가장 먼 발(m)", 2),
    "foot_lift_cm": ("발 뜬 높이(cm)", 1),
    "knee_touch_deg": ("닿을 때 무릎(도)", 0),
    "knee_max_deg": ("최대 무릎(도)", 0),
    "trunk_min_m": ("최저 몸통(m)", 2),
    "speed_before_mps": ("닿기 전 공(m/s)", 1),
    "speed_after_mps": ("닿은 뒤 공(m/s)", 1),
    "first_part": ("처음 닿은 부위(%)", 0),
    "left_foot_percent": ("왼발%", 0),
    "right_foot_percent": ("오른발%", 0),
    "toe_percent": ("발끝%", 0),
    "inside_percent": ("안쪽%", 0),
    "outside_percent": ("바깥쪽%", 0),
    "kick_error_deg": ("방향 오차(도)", 0),
}


def percent(happened: torch.Tensor, among: torch.Tensor) -> float:
    """``among``인 로봇 가운데 ``happened``인 비율(0~100). 로봇이 없으면 nan이다."""
    return mean(100.0 * happened.float(), among)


def mean(values: torch.Tensor, among: torch.Tensor) -> float:
    """``among``인 로봇이 잰 값의 평균. 재지 못한 값(nan)은 빼고, 남은 것이 없으면 nan이다."""
    return torch.nanmean(values[among].float()).item()


def shares(number: torch.Tensor, names: tuple[str, ...], among: torch.Tensor) -> str:
    """``names``의 번호 ``number``마다의 비율을 큰 것부터 ``이름 비율``로 적는다. -1은 ``안 닿음``이다."""
    counted = {name: percent(number == index, among) for index, name in enumerate(names)}
    counted["안 닿음"] = percent(number < 0, among)
    ordered = sorted(counted.items(), key=lambda item: -item[1])
    return ", ".join(f"{name} {share:.0f}" for name, share in ordered if share > 0.0)


def table(rows: list[Row]) -> str:
    """줄들을 README에 그대로 붙일 수 있는 Markdown 표로 만든다. 터미널에서도 칸이 맞는다."""
    keys = list(rows[0])
    lines = [[COLUMNS[key][0] for key in keys]]
    lines += [[_text(row[key], COLUMNS[key][1]) for key in keys] for row in rows]
    widths = [max(_width(line[i]) for line in lines) for i in range(len(keys))]
    written = [
        "| "
        + " | ".join(" " * (w - _width(v)) + v for v, w in zip(line, widths, strict=True))
        + " |"
        for line in lines
    ]
    written.insert(1, "|" + "|".join("-" * (w + 1) + ":" for w in widths) + "|")
    return "\n".join(written)


def _text(value: float | int | str, digits: int) -> str:
    """칸에 적을 글자."""
    if isinstance(value, str):
        return value
    return "-" if math.isnan(value) else f"{value:.{digits}f}"


def _width(text: str) -> int:
    """터미널에서 차지하는 칸 수. 한글은 두 칸이다."""
    return sum(2 if unicodedata.east_asian_width(letter) in "WF" else 1 for letter in text)
