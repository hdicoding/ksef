"""app.py의 계산 결과가 논문(노트북)의 계산 결과와 같은지 확인하는 코드.

사용법: app.py와 같은 폴더에 두고 실행한다.
    python verify_app.py
필요한 패키지: numpy, scipy, streamlit (app.py를 불러올 때 필요)

확인하는 것
  1) 물량 100가지         : 네 방법의 스택 수, 팔레트 수, 트럭 수
  2) 같은 물량의 6배      : 네 방법의 스택 수, 팔레트 수, 트럭 수
  3) 작은 물량 511가지    : 220형, 320형, 420형이 각각 0~7개 (모두 0인 경우는 제외)
  4) 모든 계산에서 상자를 빠짐없이 사용했고, 스택 높이가 쌓는 높이를 넘지 않았는지

기준이 되는 계산은 노트북의 코드 ⑥~⑩, ⑫와 같은 방식으로 이 파일 안에 따로 구현했다.
"""
import io
import itertools
import logging
import math
import contextlib
from functools import lru_cache

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

logging.disable(logging.CRITICAL)          # streamlit 경고 숨기기

# ---------------------------------------------------------------------------
# 기준 계산 (노트북과 같은 방식)
# ---------------------------------------------------------------------------
BOX = (220, 320, 420)       # 상자 높이 (mm): 220형, 320형, 420형
H_MAX = 2480 - 150          # 쌓는 높이 2,330 mm
SLOTS = 4                   # 팔레트 1개에 스택 4개
PER_TRUCK = 18              # 트럭 1대에 팔레트 18개


def height(p):
    return sum(n * h for n, h in zip(p, BOX))


@lru_cache(maxsize=None)
def all_patterns(H=H_MAX):
    return tuple((a, b, c) for a in range(H // 220 + 1) for b in range(H // 320 + 1)
                 for c in range(H // 420 + 1) if 0 < height((a, b, c)) <= H)


@lru_cache(maxsize=None)
def ordered_patterns(H=H_MAX):
    """높이 높은 순, 같으면 상자 수 많은 순, 그다음은 420형이 적은 쪽 먼저"""
    return tuple(sorted(all_patterns(H), key=lambda p: (height(p), sum(p), -p[2]), reverse=True))


def ref_first_fit(cargo, descending):
    order = (2, 1, 0) if descending else (0, 1, 2)
    stacks = []
    for k in order:
        for _ in range(cargo[k]):
            for s in stacks:
                if s[3] + BOX[k] <= H_MAX:
                    s[k] += 1
                    s[3] += BOX[k]
                    break
            else:
                s = [0, 0, 0, BOX[k]]
                s[k] = 1
                stacks.append(s)
    return [tuple(s[:3]) for s in stacks]


def ref_height_combo(cargo):
    rem = list(cargo)
    stacks = []
    while any(rem):
        for p in ordered_patterns():
            if p[0] <= rem[0] and p[1] <= rem[1] and p[2] <= rem[2]:
                rem = [rem[i] - p[i] for i in range(3)]
                stacks.append(p)
                break
    return stacks


def ref_optimal(cargo):
    pats = [p for p in all_patterns() if all(p[i] <= cargo[i] for i in range(3))]
    A = np.asarray(pats, float).T
    b = np.asarray(cargo, float)
    r = milp(c=np.ones(len(pats)), constraints=LinearConstraint(A, b, b),
             integrality=np.ones(len(pats)), bounds=Bounds(0, np.inf),
             options={"mip_rel_gap": 0.0})
    assert r.status == 0, r.message
    x = np.rint(r.x).astype(int)
    return [pats[j] for j in range(len(pats)) for _ in range(x[j])]


def counts(n_stacks):
    pal = math.ceil(n_stacks / SLOTS)
    return n_stacks, pal, math.ceil(pal / PER_TRUCK)


def make_sets(n=100, lo=17, hi=18, alpha=1.0, seed=2027):
    per_pallet = SLOTS * H_MAX
    rng = np.random.default_rng(seed)
    sets = []
    for target in np.linspace(lo, hi, n):
        while True:
            ratio = rng.dirichlet([alpha] * 3)
            total = round(target * per_pallet / float(np.dot(ratio, BOX)))
            c = tuple(int(v) for v in rng.multinomial(total, ratio))
            if min(c) >= 1:
                sets.append(c)
                break
    return sets


# ---------------------------------------------------------------------------
# app.py 불러오기
# ---------------------------------------------------------------------------
with contextlib.redirect_stderr(io.StringIO()):
    import app


def check_stacks(cargo, stacks, who):
    used = tuple(sum(s[i] for s in stacks) for i in range(3))
    assert used == tuple(cargo), f"{who}: 상자를 모두 사용하지 않았습니다 {cargo}"
    assert all(height(s) <= H_MAX for s in stacks), f"{who}: 쌓는 높이를 넘었습니다 {cargo}"


def app_results(cargo):
    """app.py의 함수로 네 방법의 (스택 수, 팔레트 수, 트럭 수)를 구한다."""
    plans = {
        "높은 상자 우선": app.first_fit(cargo, H_MAX, True),
        "낮은 상자 우선": app.first_fit(cargo, H_MAX, False),
        "높이 조합 우선": app.height_combo_first(cargo, H_MAX),
        "최적 조합": app.solve_milp(cargo, H_MAX)["stacks"],
    }
    out = {}
    for name, stacks in plans.items():
        check_stacks(cargo, stacks, "app " + name)
        stat = app.pallet_stats(cargo, H_MAX, stacks)
        out[name] = (stat["stack_count"], stat["pallet_count"], stat["truck_count"])
    return out


def ref_results(cargo):
    plans = {
        "높은 상자 우선": ref_first_fit(cargo, True),
        "낮은 상자 우선": ref_first_fit(cargo, False),
        "높이 조합 우선": ref_height_combo(cargo),
        "최적 조합": ref_optimal(cargo),
    }
    out = {}
    for name, stacks in plans.items():
        check_stacks(cargo, stacks, "기준 " + name)
        out[name] = counts(len(stacks))
    return out


def compare(label, sets):
    diff = 0
    for i, cargo in enumerate(sets, 1):
        a, r = app_results(cargo), ref_results(cargo)
        for name in r:
            if a[name] != r[name]:
                diff += 1
                print(f"  [불일치] {label} {i}번 {cargo} {name}: app {a[name]} / 기준 {r[name]}")
    print(f"{label}: {len(sets)}가지 확인, 불일치 {diff}건")
    return diff


if __name__ == "__main__":
    sets = make_sets()
    sets6 = [tuple(6 * v for v in c) for c in sets]
    small = [c for c in itertools.product(range(8), repeat=3) if sum(c) > 0]
    total = 0
    total += compare("물량 100가지", sets)
    total += compare("6배 물량 100가지", sets6)
    total += compare("작은 물량 511가지", small)
    print()
    print("모든 계산에서 상자를 빠짐없이 사용했고 스택 높이가 %d mm를 넘지 않았습니다." % H_MAX)
    print("결과:", "모두 같았습니다." if total == 0 else f"불일치 {total}건이 있습니다.")
