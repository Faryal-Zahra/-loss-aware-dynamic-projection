"""
Tests for src/hrr_reencoding.py, STAGE 1: pure CPU region selection (which windows of the patch grid to revisit).

* The primary rule (densest compact window by the SUM of S) is compared with an independent brute-force reference
  in exact rational arithmetic (loops over every window, no summed-area table).
* Tie-breaking is "highest summed S, then lowest row-major start index"; the loss L plays no role.
* Overlap suppression, margins, image/grid boundaries, the center / seeded-random / bounding-box controls,
  budgets, configuration and invalid inputs.
* The windows are checked against src/patch_geometry (they always lie inside the model-visible region).

Nothing here crops an image, runs a model or touches a GPU; no data, checkpoint or held-out split is read.
"""

import random
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.hrr_reencoding import (ALT_SIDE, DEFAULT_CROPS, DEFAULT_MARGIN, DEFAULT_SIDE, MAX_CROPS,  # noqa: E402
                                MAX_VISUAL_TOKENS, OVERLAP_MAX, REGIONS, HighResReencoder, RegionWindow)
from src.patch_geometry import visible_box_int, window_box, window_patch_indices  # noqa: E402


# ============================================================================ independent brute-force reference
def ref_sums(S, g, side):
    """Exact sum of S over every side x side window: plain loops over Fractions (no summed-area table)."""
    F = [Fraction(float(x)) for x in S]
    m = g - side + 1
    return {(r, c): sum(F[(r + i) * g + c + j] for i in range(side) for j in range(side)) for r in range(m) for c in range(m)}


def ref_enlarge(r, c, side, margin, g):
    s = min(g, side + 2 * margin)
    return (min(max(r - margin, 0), g - s), min(max(c - margin, 0), g - s), s)


def ref_overlap_ok(w, chosen, limit):
    for (r2, c2, s2) in chosen:
        ix = max(0, min(w[0] + w[2], r2 + s2) - max(w[0], r2))
        iy = max(0, min(w[1] + w[2], c2 + s2) - max(w[1], c2))
        if Fraction(ix * iy, w[2] * w[2]) > limit:
            return False
    return True


def ref_pick(score_of, cands, g, side, n_crops, margin, overlap_max):
    """Greedy best-first choice: highest score, ties -> lowest row-major index, overlap limit on the FINAL windows."""
    limit = Fraction(str(overlap_max))
    finals, out = [], []
    for _ in range(n_crops):
        best = None
        for (r, c) in cands:                                   # row-major
            fw = ref_enlarge(r, c, side, margin, g)
            if not ref_overlap_ok(fw, finals, limit):
                continue
            sc = score_of(r, c)
            if best is None or sc > best[0]:                   # strict: the first (lowest index) of equal scores wins
                best = (sc, r, c, fw)
        _, r, c, fw = best
        finals.append(fw)
        out.append((fw, (r, c)))
    return out


def ref_densest(S, g, side, n_crops=1, margin=0, overlap_max=0.5):
    sums = ref_sums(S, g, side)
    return ref_pick(lambda r, c: sums[(r, c)], sorted(sums), g, side, n_crops, margin, overlap_max), sums


def ref_center(g, side, n_crops=1, margin=0, overlap_max=0.5):
    m = g - side + 1
    cands = [(r, c) for r in range(m) for c in range(m)]
    def closeness(r, c):                                       # minus the squared distance of the window centre to the grid centre
        return -((Fraction(2 * r + side - g, 2)) ** 2 + (Fraction(2 * c + side - g, 2)) ** 2)
    return ref_pick(closeness, cands, g, side, n_crops, margin, overlap_max)


def got(windows):
    return [((w.row, w.col, w.side), (w.core_row, w.core_col)) for w in windows]


def scores(kind, g, seed=0, dtype=np.float64):
    rng = np.random.default_rng(seed)
    if kind == "uniform":
        return rng.random(g * g).astype(dtype)
    if kind == "ties":
        return rng.choice([0.0, 0.25, 0.5], size=g * g).astype(dtype)
    if kind == "sparse":
        s = np.zeros(g * g, dtype)
        s[rng.choice(g * g, size=max(1, g * g // 20), replace=False)] = 1.0
        return s
    if kind == "wide":                                         # wide dynamic range: float rounding would matter
        return rng.choice([0.9, 1e-9, 3e-12, 0.25], size=g * g).astype(dtype)
    raise ValueError(kind)


KINDS = ["uniform", "ties", "sparse", "wide"]


# ============================================================================ defaults, constants, validation
def test_approved_defaults_and_constants():
    assert (DEFAULT_CROPS, MAX_CROPS, DEFAULT_SIDE, ALT_SIDE, DEFAULT_MARGIN) == (1, 2, 12, 8, 0)
    assert OVERLAP_MAX == 0.5 and MAX_VISUAL_TOKENS == 1728 and REGIONS == ("densest", "center", "random", "bbox")
    h = HighResReencoder()
    assert (h.n_crops, h.side, h.margin, h.region, h.overlap_max, h.max_visual_tokens, h.grid) == (1, 12, 0, "densest", 0.5, 1728, 24)
    assert h.zoom == 2.0 and h.window_side == 12 and h.visual_tokens == 1152 and h.top_k == 144
    assert HighResReencoder(side=8).zoom == 3.0
    assert HighResReencoder(n_crops=2).visual_tokens == 1728 and HighResReencoder(n_crops=0).visual_tokens == 576


@pytest.mark.parametrize("kw,exc,match", [
    ({"n_crops": 3}, ValueError, "n_crops must be in"), ({"n_crops": -1}, ValueError, "n_crops must be in"),
    ({"n_crops": 1.0}, TypeError, "integer"), ({"n_crops": True}, TypeError, "integer"), ({"n_crops": "1"}, TypeError, "integer"),
    ({"side": 0}, ValueError, "side must be in"), ({"side": 25}, ValueError, "side must be in"), ({"side": 12.0}, TypeError, "integer"),
    ({"side": None}, TypeError, "integer"),
    ({"margin": -1}, ValueError, "margin must be >= 0"), ({"margin": 1.5}, TypeError, "integer"), ({"margin": True}, TypeError, "integer"),
    ({"side": 12, "margin": 7}, ValueError, "does not fit"), ({"side": 24, "margin": 1}, ValueError, "does not fit"),
    ({"region": "dense"}, ValueError, "region must be"), ({"region": None}, ValueError, "region must be"), ({"region": 1}, ValueError, "region must be"),
    ({"seed": 1.5}, TypeError, "integer"), ({"seed": True}, TypeError, "integer"),
    ({"overlap_max": 1.0}, ValueError, "overlap_max must be in"), ({"overlap_max": -0.1}, ValueError, "overlap_max must be in"),
    ({"overlap_max": float("nan")}, ValueError, "finite"), ({"overlap_max": "0.5"}, TypeError, "real number"), ({"overlap_max": True}, TypeError, "real number"),
    ({"top_k": 0}, ValueError, "top_k must be in"), ({"top_k": 577}, ValueError, "top_k must be in"), ({"top_k": 2.0}, TypeError, "integer"),
    ({"max_visual_tokens": 575}, ValueError, "below the 576"), ({"max_visual_tokens": 1151}, ValueError, "need 1152"),
    ({"n_crops": 2, "max_visual_tokens": 1727}, ValueError, "need 1728"), ({"max_visual_tokens": 1728.0}, TypeError, "integer"),
    ({"grid": 0}, ValueError, "grid must be"), ({"grid": 24.0}, TypeError, "integer"),
    ({"region": "bbox", "n_crops": 2}, ValueError, "one bounding box"),
])
def test_invalid_configuration_is_refused(kw, exc, match):
    with pytest.raises(exc, match=match):
        HighResReencoder(**kw)


def test_the_token_budget_boundary_is_exact():
    assert HighResReencoder(n_crops=2, max_visual_tokens=1728).visual_tokens == 1728
    assert HighResReencoder(n_crops=1, max_visual_tokens=1152).visual_tokens == 1152
    assert HighResReencoder(n_crops=0, max_visual_tokens=576).visual_tokens == 576
    with pytest.raises(ValueError, match="need 1728"):
        HighResReencoder(n_crops=2, max_visual_tokens=1727)
    assert HighResReencoder(n_crops=1, side=2, grid=4, max_visual_tokens=32).visual_tokens == 32   # tiny grid: (1 + 1) * 16


def test_two_crops_that_cannot_always_be_placed_are_refused_at_construction():
    HighResReencoder(n_crops=2, side=12)                                          # 12 on 24: opposite quadrants always exist
    HighResReencoder(n_crops=2, side=8, margin=2)                                 # effective side 12
    with pytest.raises(ValueError, match="cannot always be placed"):
        HighResReencoder(n_crops=2, side=16)                                      # a centred 16-window blocks every other (56% overlap)
    with pytest.raises(ValueError, match="cannot always be placed"):
        HighResReencoder(n_crops=2, side=12, margin=2)
    HighResReencoder(n_crops=2, side=16, overlap_max=0.6)                         # a looser limit makes it feasible
    with pytest.raises(ValueError, match="cannot always be placed"):
        HighResReencoder(n_crops=2, side=24)                                      # the whole grid
    HighResReencoder(n_crops=1, side=24)                                          # one crop of the whole grid is fine (zoom 1x)


def test_the_two_crop_feasibility_check_matches_brute_force():
    from src.hrr_reencoding import _two_crops_always_placeable
    for g in (4, 6, 8, 12, 24):
        for side in range(1, g + 1):
            for limit in (Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)):
                m = g - side
                brute = all(any(ref_overlap_ok((r2, c2, side), [(r, c, side)], limit) for r2 in range(m + 1) for c2 in range(m + 1))
                            for r in range(m + 1) for c in range(m + 1))
                assert _two_crops_always_placeable(g, side, limit) == brute, (g, side, limit)


# ============================================================================ the primary rule vs brute force
@pytest.mark.parametrize("g,sides", [(4, [1, 2, 3, 4]), (6, [1, 2, 3, 5]), (12, [1, 4, 6, 12]), (24, [1, 8, 12, 24])])
@pytest.mark.parametrize("kind", KINDS)
def test_densest_window_matches_brute_force_for_one_crop(g, sides, kind):
    for seed in range(3 if g == 24 else 8):
        S = scores(kind, g, seed)
        for side in sides:
            window, sums = ref_densest(S, g, side)
            h = HighResReencoder(n_crops=1, side=side, grid=g)
            assert got(h.select(S)) == [(w[0], w[1]) for w in window], (g, side, kind, seed)
            best = max(sums.values())
            assert float(Fraction(best)) == h.select(S)[0].mass or abs(h.select(S)[0].mass - float(best)) < 1e-12 * max(1, abs(float(best)))


@pytest.mark.parametrize("g,side,margin", [(4, 1, 0), (6, 2, 0), (12, 3, 0), (12, 3, 1), (24, 8, 0), (24, 8, 2), (24, 12, 0), (24, 6, 3)])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("overlap_max", [0.5, 0.0, 0.25])
def test_densest_two_crops_with_overlap_suppression_match_brute_force(g, side, margin, kind, overlap_max):
    eff = side + 2 * margin
    try:
        h = HighResReencoder(n_crops=2, side=side, margin=margin, overlap_max=overlap_max, grid=g)
    except ValueError:                                                            # infeasible combination: refused up front
        with pytest.raises(ValueError, match="cannot always be placed"):
            HighResReencoder(n_crops=2, side=side, margin=margin, overlap_max=overlap_max, grid=g)
        return
    for seed in range(2 if g == 24 else 5):
        S = scores(kind, g, seed)
        window, _ = ref_densest(S, g, side, 2, margin, overlap_max)
        assert got(h.select(S)) == [(w[0], w[1]) for w in window], (g, side, margin, kind, seed, eff)


def test_second_window_never_scores_more_than_the_first_and_masses_are_exact_sums():
    for seed in range(10):
        S = scores("uniform", 24, seed)
        a, b = HighResReencoder(n_crops=2).select(S)
        assert a.mass >= b.mass
        sums = ref_sums(S, 24, 12)
        assert a.mass == pytest.approx(float(sums[(a.core_row, a.core_col)]), rel=1e-12)
        assert b.mass == pytest.approx(float(sums[(b.core_row, b.core_col)]), rel=1e-12)


@pytest.mark.parametrize("region", REGIONS)
def test_zero_crops_selects_nothing_for_every_region(region):
    h = HighResReencoder(n_crops=0, region=region, seed=2)
    assert h.select(scores("uniform", 24, 1)) == [] and h.visual_tokens == 576


@pytest.mark.parametrize("region", ["densest", "center", "random"])
def test_the_reported_mass_is_the_exact_sum_over_the_core_window_even_with_a_margin(region):
    for seed in range(6):
        S = scores("uniform", 24, seed)
        sums = ref_sums(S, 24, 8)
        for w in HighResReencoder(n_crops=1, side=8, margin=3, region=region, seed=seed).select(S):
            assert (w.core_side, w.side) == (8, 14)
            assert w.mass == pytest.approx(float(sums[(w.core_row, w.core_col)]), rel=1e-12)


# ============================================================================ deterministic tie-breaking (S, then row-major index)
@pytest.mark.parametrize("v", [0.0, 0.1, 0.3, 1 / 3, 0.7, 1.0, 0.123456789012345])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_a_flat_score_map_selects_the_lowest_row_major_window(v, dtype):
    S = np.full(576, v, dtype)
    w = HighResReencoder(n_crops=1).select(S)
    assert (w[0].row, w[0].col) == (0, 0)
    a, b = HighResReencoder(n_crops=2).select(S)
    # (0, 6) overlaps (0, 0) by exactly 50%: allowed, and it is the lowest row-major window that is
    assert (a.row, a.col, b.row, b.col) == (0, 0, 0, 6)


def test_a_floating_point_summed_area_table_would_fail_the_tie_rule_so_the_table_is_exact():
    g, side, n = 24, 12, 13
    def naive(S):
        A = np.asarray(S, np.float64).reshape(g, g)
        c = np.zeros((g + 1, g + 1)); c[1:, 1:] = A.cumsum(0).cumsum(1)
        sums = np.array([[c[r + side, k + side] - c[r, k + side] - c[r + side, k] + c[r, k] for k in range(n)] for r in range(n)])
        return tuple(int(x) for x in np.unravel_index(np.argmax(sums), sums.shape))
    broken = [v for v in (0.1, 0.3, 1 / 3, 0.7, 0.123456789012345) if naive(np.full(576, v)) != (0, 0)]
    assert broken, "expected the float table to mis-break at least one tie (this is what the exact table prevents)"
    for v in broken:
        assert (HighResReencoder().select(np.full(576, v))[0].row, HighResReencoder().select(np.full(576, v))[0].col) == (0, 0)


def test_ties_between_equal_sum_windows_go_to_the_lowest_row_major_start():
    S = np.zeros(576)
    for r in range(6, 18):                                       # two identical 12 x 12 blocks of ones, far apart columns
        for c in list(range(0, 12)) + list(range(12, 24)):
            S[r * 24 + c] = 1.0
    w = HighResReencoder(n_crops=1).select(S)[0]
    assert (w.row, w.col, w.mass) == (6, 0, 144.0)               # (6, 0) and (6, 12) tie; the lower index wins
    S2 = S.copy(); S2[:] = S2[::-1]                              # mirror: the tie is now between other starts, still the lowest index
    window, _ = ref_densest(S2, 24, 12)
    w2 = HighResReencoder(n_crops=1).select(S2)[0]
    assert (w2.row, w2.col) == window[0][0][:2]


def test_the_loss_is_not_used_to_break_ties():
    S = np.full(576, 0.4)
    L = np.random.default_rng(3).random(576)                     # a loss that would favour some other window
    with_loss = SimpleNamespace(S=S, L=L, R=L, L_bar=L, R_bar=L)
    h = HighResReencoder(n_crops=2)
    assert got(h.select(with_loss)) == got(h.select(S)) and (h.select(with_loss)[0].row, h.select(with_loss)[0].col) == (0, 0)
    import inspect
    assert list(inspect.signature(HighResReencoder.select).parameters) == ["self", "scores"]      # no loss argument exists
    # and a loss that would flip every tie changes nothing: all attributes of the scores object other than S are ignored
    for seed in range(5):
        S5 = scores("ties", 24, seed)
        flipped = SimpleNamespace(S=S5, L=-np.arange(576.0), L_bar=np.arange(576.0))
        assert got(h.select(flipped)) == got(h.select(S5))


@pytest.mark.parametrize("hot", [(10, 13), (0, 0), (23, 23), (0, 23), (23, 0), (11, 11), (12, 12), (5, 20)])
def test_a_single_hot_patch_is_covered_by_the_lowest_index_window_that_contains_it(hot):
    S = np.zeros(576); S[hot[0] * 24 + hot[1]] = 1.0
    w = HighResReencoder(n_crops=1).select(S)[0]
    assert (w.row, w.col) == (max(0, hot[0] - 11), max(0, hot[1] - 11)) and w.mass == 1.0
    assert hot[0] in range(w.row, w.row + 12) and hot[1] in range(w.col, w.col + 12)


def test_hot_blocks_in_each_corner_select_the_corner_windows():
    corners = {(0, 0): (0, 0), (0, 12): (0, 12), (12, 0): (12, 0), (12, 12): (12, 12)}
    for (r0, c0), expected in corners.items():
        S = np.zeros(576)
        for r in range(r0, r0 + 12):
            for c in range(c0, c0 + 12):
                S[r * 24 + c] = 1.0
        w = HighResReencoder(n_crops=1).select(S)[0]
        assert (w.row, w.col) == expected and w.mass == 144.0
        assert w.row + w.side <= 24 and w.col + w.side <= 24      # the last valid start is grid - side


# ============================================================================ overlap suppression
def strip(g=24, rows=12, cols=18):
    S = np.zeros(g * g)
    for r in range(rows):
        for c in range(cols):
            S[r * g + c] = 1.0
    return S


def test_a_second_window_may_overlap_the_first_by_exactly_the_limit_but_not_more():
    S = strip()                                                   # ones on rows 0-11, cols 0-17
    a, b = HighResReencoder(n_crops=2, overlap_max=0.5).select(S)
    assert (a.row, a.col) == (0, 0) and (b.row, b.col) == (0, 6)  # (0, 5) would overlap 58% (refused); (0, 6) exactly 50% (allowed)
    assert b.overlap_fraction(a) == 0.5 and a.overlap_fraction(b) == 0.5
    c, d = HighResReencoder(n_crops=2, overlap_max=0.49).select(S)
    assert (d.row, d.col) != (0, 6) and d.overlap_fraction(c) <= 0.49
    window, _ = ref_densest(S, 24, 12, 2, 0, 0.49)
    assert got([c, d]) == [(w[0], w[1]) for w in window]


@pytest.mark.parametrize("limit", [0.0, 0.1, 0.25, 0.5, 0.75])
def test_selected_windows_never_overlap_more_than_the_limit(limit):
    for seed in range(15):
        S = scores("ties" if seed % 2 else "uniform", 24, seed)
        for side in (6, 8, 12):
            if side * 2 > 24 and limit < 0.25:
                continue
            try:
                h = HighResReencoder(n_crops=2, side=side, overlap_max=limit)
            except ValueError:
                continue
            a, b = h.select(S)
            assert Fraction(b.overlap_fraction(a)).limit_denominator(10 ** 6) <= Fraction(str(limit)) + Fraction(1, 10 ** 9)
            assert a.mass >= b.mass


def test_disjoint_windows_when_the_limit_is_zero():
    with pytest.raises(ValueError, match="cannot always be placed"):              # a centred 12-window leaves no disjoint 12-window
        HighResReencoder(n_crops=2, side=12, overlap_max=0.0)
    for seed in range(10):
        a, b = HighResReencoder(n_crops=2, side=8, overlap_max=0.0).select(scores("uniform", 24, seed))
        assert set(a.patch_indices().tolist()).isdisjoint(b.patch_indices().tolist())


# ============================================================================ margins
def test_a_margin_enlarges_the_chosen_window_square_and_inside_the_grid():
    def S_block(r0, c0):
        S = np.zeros(576)
        S[[(r * 24 + c) for r in range(r0, r0 + 12) for c in range(c0, c0 + 12)]] = 1.0
        return S
    h = HighResReencoder(side=12, margin=2)
    w = h.select(S_block(6, 6))[0]                                # interior: grows evenly (6 - 2 = 4), 12 + 4 = 16
    assert (w.core_row, w.core_col, w.core_side) == (6, 6, 12) and (w.row, w.col, w.side) == (4, 4, 16)
    w = h.select(S_block(0, 0))[0]                                # top-left corner: cannot grow outward, shifted inward
    assert (w.core_row, w.core_col) == (0, 0) and (w.row, w.col, w.side) == (0, 0, 16)
    w = h.select(S_block(12, 12))[0]                              # bottom-right corner: the 16-window ends at the grid edge
    assert (w.core_row, w.core_col) == (12, 12) and (w.row, w.col, w.side) == (8, 8, 16) and w.row + w.side == 24
    w = h.select(S_block(0, 12))[0]                               # top-right: only the column is shifted
    assert (w.row, w.col, w.side) == (0, 8, 16)
    assert h.zoom == pytest.approx(1.5) and h.window_side == 16 and w.zoom == pytest.approx(1.5)


@pytest.mark.parametrize("side,margin", [(12, 0), (12, 1), (12, 6), (8, 2), (8, 8), (4, 10), (1, 11)])
def test_with_any_margin_every_window_is_square_inside_the_grid_and_contains_its_core(side, margin):
    for seed in range(12):
        S = scores(KINDS[seed % 4], 24, seed)
        w = HighResReencoder(n_crops=1, side=side, margin=margin).select(S)[0]
        assert w.side == side + 2 * margin <= 24
        assert 0 <= w.row and w.row + w.side <= 24 and 0 <= w.col and w.col + w.side <= 24
        assert w.row <= w.core_row and w.core_row + w.core_side <= w.row + w.side            # the core is inside the final window
        assert w.col <= w.core_col and w.core_col + w.core_side <= w.col + w.side


def test_margin_zero_leaves_the_core_window_unchanged_and_the_overlap_uses_the_final_windows():
    w = HighResReencoder(margin=0).select(scores("uniform", 24, 1))[0]
    assert (w.row, w.col, w.side) == (w.core_row, w.core_col, w.core_side)
    S = strip()
    a, b = HighResReencoder(n_crops=2, side=8, margin=2).select(S)            # final windows are 12 wide; they, not the cores, must overlap <= 50%
    assert a.side == b.side == 12 and a.overlap_fraction(b) <= 0.5 and b.overlap_fraction(a) <= 0.5


# ============================================================================ controls
@pytest.mark.parametrize("g,side", [(24, 12), (24, 8), (24, 11), (24, 24), (12, 5), (6, 4), (4, 2)])
@pytest.mark.parametrize("margin", [0, 1])
def test_center_control_matches_brute_force(g, side, margin):
    if side + 2 * margin > g:
        return
    S = scores("uniform", g, 1)
    for n in (1, 2):
        try:
            h = HighResReencoder(n_crops=n, side=side, margin=margin, region="center", grid=g)
        except ValueError:
            continue
        assert got(h.select(S)) == [(w[0], w[1]) for w in ref_center(g, side, n, margin)], (g, side, margin, n)
    if (g, side, margin) == (24, 12, 0):
        w = HighResReencoder(region="center").select(S)[0]
        assert (w.core_row, w.core_col) == (6, 6)


def test_center_control_ignores_the_scores_and_second_window_is_the_nearest_allowed():
    h = HighResReencoder(n_crops=2, region="center")
    a, b = h.select(scores("uniform", 24, 0))
    assert got([a, b]) == got(h.select(np.zeros(576))) == got(h.select(scores("sparse", 24, 5)))
    # nearest to the centre with <= 50% overlap: (2, 3) has squared centre distance 4^2 + 3^2 = 25 (vs 36 for (0, 6));
    # (3, 2), (2, 9) ... tie at 25 and the lowest row-major start wins
    assert (a.row, a.col) == (6, 6) and (b.row, b.col) == (2, 3) and b.overlap_fraction(a) == 0.5


def test_random_control_is_seeded_deterministic_and_independent_of_the_scores():
    assert random.Random(0).random() == 0.8444218515250481                    # the documented, version-stable Mersenne Twister stream
    h = HighResReencoder(n_crops=2, region="random", seed=7)
    a = got(h.select(scores("uniform", 24, 0)))
    assert a == got(h.select(scores("uniform", 24, 0))) == got(h.select(np.zeros(576))) == got(h.select(scores("ties", 24, 9)))
    assert got(HighResReencoder(n_crops=2, region="random", seed=8).select(np.zeros(576))) != a
    # pinned algorithm: one priority per core position (row-major), best = smallest priority, ties lowest index
    m = 24 - 12 + 1
    rng = random.Random(7); prio = [rng.random() for _ in range(m * m)]
    order = sorted(range(m * m), key=lambda i: (prio[i], i))
    first = divmod(order[0], m)
    assert (a[0][1][0], a[0][1][1]) == first


def test_random_control_covers_the_positions_and_respects_the_overlap_limit():
    firsts = set()
    for seed in range(400):
        a, b = HighResReencoder(n_crops=2, region="random", seed=seed).select(np.zeros(576))
        firsts.add((a.row, a.col))
        assert b.overlap_fraction(a) <= 0.5 and 0 <= a.row <= 12 and 0 <= a.col <= 12
    assert len(firsts) > 0.6 * 169                                            # 400 seeds reach most of the 13 x 13 positions


def test_random_control_with_margin_and_boundaries():
    for seed in range(50):
        for w in HighResReencoder(n_crops=1, side=8, margin=3, region="random", seed=seed).select(np.zeros(576)):
            assert w.side == 14 and 0 <= w.row <= 10 and 0 <= w.col <= 10


def bbox_ref(S, g, k, margin):
    F = [Fraction(float(x)) for x in S]
    top = sorted(range(g * g), key=lambda i: (-F[i], i))[:k]
    rows, cols = [i // g for i in top], [i % g for i in top]
    h, w = max(rows) - min(rows) + 1, max(cols) - min(cols) + 1
    core = max(h, w)
    cr = min(max(min(rows) - (core - h) // 2, 0), g - core)
    cc = min(max(min(cols) - (core - w) // 2, 0), g - core)
    return ref_enlarge(cr, cc, core, margin, g), (cr, cc, core)


@pytest.mark.parametrize("g", [4, 6, 12, 24])
@pytest.mark.parametrize("margin", [0, 1, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_bbox_control_matches_brute_force(g, margin, kind):
    for seed in range(4):
        S = scores(kind, g, seed)
        for k in sorted({1, 2, max(1, g * g // 4), g * g}):
            h = HighResReencoder(n_crops=1, region="bbox", top_k=k, margin=margin, side=1, grid=g)
            (fr, fc, fs), (cr, cc, core) = bbox_ref(S, g, k, margin)
            w = h.select(S)[0]
            assert (w.row, w.col, w.side, w.core_row, w.core_col, w.core_side) == (fr, fc, fs, cr, cc, core), (g, margin, kind, seed, k)


def test_bbox_control_examples_and_the_degenerate_case_the_report_rule_runs_into():
    S = np.zeros(576)
    for r, c in [(2, 3), (2, 9), (8, 3), (8, 9)]:
        S[r * 24 + c] = 1.0
    w = HighResReencoder(region="bbox", top_k=4).select(S)[0]
    assert (w.row, w.col, w.side) == (2, 3, 7) and w.zoom == pytest.approx(24 / 7)        # rows 2-8, cols 3-9: a 7 x 7 box
    S = np.zeros(576)
    for r, c in [(2, 3), (2, 20), (8, 3)]:
        S[r * 24 + c] = 1.0
    w = HighResReencoder(region="bbox", top_k=3).select(S)[0]
    # rows 2-8 (7), cols 3-20 (18): the square takes the longer side; centred on the rows it would start at -3, so it is shifted to 0
    assert (w.core_row, w.core_col, w.core_side) == (0, 3, 18) and w.side == 18
    for seed in range(5):                                                                  # scattered top-144: essentially the whole grid
        w = HighResReencoder(region="bbox").select(scores("uniform", 24, seed))[0]
        assert w.side >= 22 and w.zoom < 1.1
    assert HighResReencoder(region="bbox").top_k == 144 and HighResReencoder(region="bbox", grid=4).top_k == 4     # default side 12 is ignored on a 4-grid
    assert HighResReencoder(region="bbox", side=99).describe()["side"] == 99                                 # `side` is unused by the bbox control
    with pytest.raises(ValueError, match="side must be in"):
        HighResReencoder(region="bbox", side=0)
    with pytest.raises(ValueError, match="side must be in"):
        HighResReencoder(region="densest", grid=4)                                                           # the default side 12 does not fit a 4-grid
    assert HighResReencoder(region="bbox").zoom is None and HighResReencoder(region="bbox", margin=30).select(scores("uniform", 24, 0))[0].side == 24


def test_bbox_ranking_ties_go_to_the_lowest_patch_index_and_the_loss_is_not_used():
    S = np.full(576, 0.5)
    L = np.random.default_rng(0).random(576)
    w = HighResReencoder(region="bbox", top_k=5).select(SimpleNamespace(S=S, L=L))[0]
    assert (w.core_row, w.core_col) == (0, 0) and w.core_side == 5                          # patches 0..4 are the first row
    w = HighResReencoder(region="bbox", top_k=30).select(S)[0]
    assert (w.core_row, w.core_col, w.core_side) == (0, 0, 24)                              # indices 0..29: rows 0-1, all columns


# ============================================================================ inputs
def test_scores_may_be_an_array_a_tensor_or_a_patchscores_like_object_and_are_not_modified():
    S = scores("uniform", 24, 4)
    want = got(HighResReencoder(n_crops=2).select(S))
    before = S.copy()
    assert got(HighResReencoder(n_crops=2).select(SimpleNamespace(S=S))) == want
    assert got(HighResReencoder(n_crops=2).select(torch.from_numpy(S))) == want
    assert np.array_equal(S, before)
    t = torch.from_numpy(S.astype(np.float32)); t0 = t.clone()
    HighResReencoder().select(t)
    assert torch.equal(t, t0)


@pytest.mark.parametrize("dt", [np.float16, np.float32, np.float64, torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_every_float_dtype_is_converted_exactly(dt):
    base = scores("ties", 24, 2)                                   # 0, 0.25, 0.5: exactly representable in every float dtype
    S = torch.tensor(base, dtype=dt) if isinstance(dt, torch.dtype) else base.astype(dt)
    assert got(HighResReencoder(n_crops=2).select(S)) == got(HighResReencoder(n_crops=2).select(base))


def test_float32_and_float64_give_the_same_windows_for_the_same_numbers():
    for kind in KINDS:
        for seed in range(4):
            s32 = scores(kind, 24, seed, np.float32)
            assert got(HighResReencoder(n_crops=2).select(s32)) == got(HighResReencoder(n_crops=2).select(s32.astype(np.float64)))


@pytest.mark.parametrize("bad,exc,match", [
    (np.zeros(575), ValueError, "shape"), (np.zeros(577), ValueError, "shape"), (np.zeros((24, 24)), ValueError, "shape"),
    (np.zeros((1, 576)), ValueError, "shape"), (np.zeros(576, np.int64), TypeError, "floating"), (np.zeros(576, bool), TypeError, "floating"),
    ([0.0] * 576, TypeError, "floating-point array"), (None, TypeError, "floating-point array"), ("abc", TypeError, "floating-point array"),
    (SimpleNamespace(R=np.zeros(576)), TypeError, "floating-point array"), (torch.zeros(576, dtype=torch.int64), TypeError, "floating"),
])
def test_invalid_scores_are_refused(bad, exc, match):
    with pytest.raises(exc, match=match):
        HighResReencoder().select(bad)


def test_floats_wider_than_float64_are_refused_not_silently_rounded():
    wide = np.dtype(np.longdouble)
    if wide.itemsize <= 8:                                         # e.g. Windows / MSVC: longdouble IS float64, nothing wider exists
        pytest.skip("np.longdouble is not wider than float64 on this platform")
    S = np.full(576, 1, dtype=np.longdouble) + np.longdouble(2) ** -60      # not representable in float64
    with pytest.raises(TypeError, match="wider than float64"):
        HighResReencoder().select(S)
    with pytest.raises(TypeError, match="wider than float64"):
        HighResReencoder().select(SimpleNamespace(S=S))


class _FakeWideDtype:
    kind, itemsize = "f", 16
    def __str__(self):
        return "float128"


class _WideArray(np.ndarray):
    """A float64 array that REPORTS a 16-byte float dtype: exercises the width check on platforms without np.longdouble."""
    @property
    def dtype(self):
        return _FakeWideDtype()


def test_the_wide_float_check_fires_on_every_platform_before_any_conversion():
    S = np.zeros(576).view(_WideArray)
    assert S.dtype.itemsize == 16
    with pytest.raises(TypeError, match="wider than float64"):
        HighResReencoder().select(S)
    with pytest.raises(TypeError, match="wider than float64"):
        HighResReencoder(n_crops=0).select(SimpleNamespace(S=S))                  # validated even when nothing is selected


def test_the_width_check_uses_the_dtype_size_and_accepts_every_dtype_up_to_float64():
    from src.hrr_reencoding import _scores_as_floats
    for dt in (np.float16, np.float32, np.float64):
        out = _scores_as_floats(np.zeros(576, dt), 576)
        assert out.dtype == np.float64
    S = np.random.default_rng(0).random(576).astype(np.float32)
    assert np.array_equal(_scores_as_floats(S, 576), S.astype(np.float64))         # float32 -> float64 is exact
    assert np.array_equal(_scores_as_floats(torch.from_numpy(S.astype(np.float64)), 576), S.astype(np.float64))
    with pytest.raises(TypeError, match="floating point"):
        _scores_as_floats(np.zeros(576, np.complex128), 576)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_scores_are_refused(value):
    S = np.zeros(576); S[100] = value
    with pytest.raises(ValueError, match="NaN or Inf"):
        HighResReencoder().select(S)


def test_negative_and_large_scores_work_and_zero_crops_selects_nothing():
    S = scores("uniform", 24, 3) * 1e6 - 5e5                         # negative and positive, large
    window, _ = ref_densest(S, 24, 12, 2)
    assert got(HighResReencoder(n_crops=2).select(S)) == [(w[0], w[1]) for w in window]
    assert HighResReencoder(n_crops=0).select(scores("uniform", 24, 0)) == []
    with pytest.raises(ValueError, match="shape"):
        HighResReencoder(n_crops=0).select(np.zeros(5))             # inputs are validated even when nothing is selected
    S = np.full(576, -1.0); S[300] = -0.5
    assert HighResReencoder().select(S)[0].mass == pytest.approx(-143.5)


def test_exact_arithmetic_on_wide_dynamic_range():
    for seed in range(40):
        S = scores("wide", 24, seed)
        window, _ = ref_densest(S, 24, 12, 2)
        assert got(HighResReencoder(n_crops=2).select(S)) == [(w[0], w[1]) for w in window], seed


# ============================================================================ exact arithmetic: overflow safety
def test_the_integer_table_cannot_overflow_even_for_the_extreme_float64_range():
    big, tiny, sub = 1.7976931348623157e308, 2.2250738585072014e-308, 5e-324       # float64 max, min normal, min subnormal
    rng = np.random.default_rng(0)
    for trial in range(6):
        S = rng.choice([0.0, big, tiny, sub, 1.0, 1e-300, 1e300], size=576)
        window, _ = ref_densest(S, 24, 12, 2)
        h = HighResReencoder(n_crops=2)
        assert got(h.select(S)) == [(w[0], w[1]) for w in window], trial               # exact, no OverflowError, no precision loss


def test_masses_beyond_the_float_range_become_infinite_instead_of_raising():
    big = 1.7976931348623157e308
    S = np.zeros(576)
    S[:5 * 24] = big                                                                      # a window sums to more than float64 max
    assert HighResReencoder().select(S)[0].mass == float("inf")
    S = np.full(576, -big)
    assert HighResReencoder().select(S)[0].mass == float("-inf")                          # every window below -max: -inf, no raise
    w = HighResReencoder().select(np.full(576, big))[0]
    assert (w.row, w.col) == (0, 0)                                                       # all windows tie at +inf-range sums: lowest index


def test_subnormal_and_mixed_magnitude_ties_are_still_exact():
    sub = 5e-324
    S = np.full(576, sub)                                                                  # all windows tie at 144 * 5e-324 exactly
    w = HighResReencoder().select(S)[0]
    assert (w.row, w.col) == (0, 0)
    S2 = S.copy()
    S2[300] = 2 * sub                                                                      # one patch twice as large: exact preference
    window, _ = ref_densest(S2, 24, 12)
    assert got(HighResReencoder().select(S2)) == [(w[0], w[1]) for w in window]


def test_the_table_values_are_exact_python_integers_not_floats():
    from src.hrr_reencoding import _exact_integers, _summed_area_table, _window_sum
    S = scores("wide", 6, 1)
    ints, den = _exact_integers(S)
    assert all(type(v) is int for v in ints) and den & (den - 1) == 0                       # integers over a power-of-two denominator
    assert all(Fraction(v, den) == Fraction(float(x)) for v, x in zip(ints, S))             # reproduces every float exactly
    table = _summed_area_table(ints, 6)
    assert all(type(v) is int for row in table for v in row)
    for (r, c), want in ref_sums(S, 6, 3).items():
        assert Fraction(_window_sum(table, r, c, 3), den) == want


# ============================================================================ two-crop feasibility, end to end
@pytest.mark.parametrize("g,side", [(4, 1), (4, 2), (4, 3), (6, 2), (6, 3), (6, 4), (8, 3), (8, 4), (8, 5), (8, 6)])
@pytest.mark.parametrize("limit", [0.0, 0.25, 0.5, 0.75])
def test_if_the_constructor_accepts_two_crops_selection_can_never_fail_whatever_the_first_window(g, side, limit):
    m = g - side
    lim = Fraction(str(limit))
    try:
        h = HighResReencoder(n_crops=2, side=side, overlap_max=limit, grid=g)
    except ValueError:
        # refused: brute force must confirm that SOME first window leaves no admissible second window
        assert any(all(not ref_overlap_ok((r2, c2, side), [(r, c, side)], lim) for r2 in range(m + 1) for c2 in range(m + 1))
                   for r in range(m + 1) for c in range(m + 1))
        return
    for r in range(m + 1):                                       # force EACH possible first window to be the densest one
        for c in range(m + 1):
            S = np.zeros(g * g)
            for i in range(r, r + side):
                for j in range(c, c + side):
                    S[i * g + j] = 1.0
            a, b = h.select(S)                                   # must not raise
            assert (a.row, a.col) == (r, c) and Fraction(b.overlap_fraction(a)).limit_denominator(10 ** 9) <= lim
    for seed in range(40):                                       # and every random / center first window
        for region in ("random", "center"):
            two = HighResReencoder(n_crops=2, side=side, overlap_max=limit, grid=g, region=region, seed=seed).select(np.zeros(g * g))
            assert len(two) == 2


def test_feasibility_flag_matches_brute_force_with_a_margin_as_well():
    for g in (6, 8, 12):
        for side in range(1, g):
            for margin in range(0, 3):
                eff = side + 2 * margin
                if eff > g:
                    continue
                m = g - eff
                brute = all(any(ref_overlap_ok((r2, c2, eff), [(r, c, eff)], Fraction(1, 2)) for r2 in range(m + 1) for c2 in range(m + 1))
                            for r in range(m + 1) for c in range(m + 1))
                try:
                    HighResReencoder(n_crops=2, side=side, margin=margin, grid=g)
                    accepted = True
                except ValueError:
                    accepted = False
                assert accepted == brute, (g, side, margin)


# ============================================================================ the duplicate control no longer exists
def test_the_duplicate_control_has_been_removed():
    import dataclasses
    import src.hrr_reencoding as mod
    assert "duplicate" not in REGIONS and "duplicate" not in mod._WINDOW_REGIONS
    assert "duplicate" not in [f.name for f in dataclasses.fields(mod.CropInfo)]                  # no data-structure remnant
    assert "duplicate" not in Path(mod.__file__).read_text(encoding="utf8").lower()               # nor any branch, comment or docstring
    with pytest.raises(ValueError, match="region must be"):
        HighResReencoder(region="duplicate")
    with pytest.raises(ValueError, match="region must be"):
        HighResReencoder.from_config({"strategy": {"name": "hrr", "hrr": {"region": "duplicate"}}})


def test_the_patch_parameter_and_config_passthrough():
    h = HighResReencoder(grid=4, patch=14, side=2)
    assert (h.grid, h.patch, h.size) == (4, 14, 56) and HighResReencoder().size == 336
    for bad in (0, -1):
        with pytest.raises(ValueError, match="patch must be"):
            HighResReencoder(patch=bad)
    with pytest.raises(TypeError, match="integer"):
        HighResReencoder(patch=14.0)
    assert HighResReencoder.from_config({"strategy": {"name": "hrr"}}, grid=4, patch=14, side=2).describe()["grid"] == 4


# ============================================================================ determinism
def test_selection_is_deterministic_and_repeatable():
    for region in REGIONS:
        h = HighResReencoder(n_crops=1 if region == "bbox" else 2, region=region, seed=3)
        S = scores("ties", 24, 8)
        first = got(h.select(S))
        for _ in range(3):
            assert got(h.select(S)) == first
        assert got(HighResReencoder(n_crops=h.n_crops, region=region, seed=3).select(S.copy())) == first


def test_a_tiny_grid_works_end_to_end():
    S = scores("uniform", 4, 0)
    window, _ = ref_densest(S, 4, 2, 1)
    h = HighResReencoder(n_crops=1, side=2, grid=4, max_visual_tokens=32)
    assert got(h.select(S)) == [(w[0], w[1]) for w in window] and h.zoom == 2.0 and h.visual_tokens == 32
    two = HighResReencoder(n_crops=2, side=2, grid=4, overlap_max=0.5, max_visual_tokens=48).select(S)
    assert len(two) == 2 and two[0].overlap_fraction(two[1]) <= 0.5


# ============================================================================ geometry (patch_geometry) integration
@pytest.mark.parametrize("w,h", [(640, 480), (480, 640), (333, 500), (336, 336), (1001, 77), (968, 1296), (200, 150)])
def test_selected_windows_lie_inside_the_model_visible_region(w, h):
    vb = visible_box_int(w, h)
    for region in REGIONS:
        for margin in (0, 2):
            for seed in range(8):
                S = scores(KINDS[seed % 4], 24, seed)
                for win in HighResReencoder(n_crops=1 if region == "bbox" else 2, side=8 if margin else 12, margin=margin,
                                            region=region, seed=seed).select(S):
                    x0, y0, x1, y1 = window_box(w, h, win.row, win.col, win.side)
                    assert vb[0] <= x0 < x1 <= vb[2] and vb[1] <= y0 < y1 <= vb[3]


def test_window_patch_indices_reuse_the_patch_geometry_function():
    w = HighResReencoder().select(scores("uniform", 24, 1))[0]
    assert np.array_equal(w.patch_indices(), window_patch_indices(w.row, w.col, w.side))
    idx = w.patch_indices()
    assert len(idx) == w.n_patches == 144 and (np.diff(idx) > 0).all() and idx.dtype == np.int64


def test_region_window_is_immutable_and_reports_its_zoom():
    w = HighResReencoder(side=8).select(scores("uniform", 24, 1))[0]
    assert isinstance(w, RegionWindow) and w.zoom == 3.0 and w.n_patches == 64
    with pytest.raises(Exception):
        w.row = 0


# ============================================================================ configuration
def test_from_config_reads_the_hrr_strategy():
    cfg = {"strategy": {"name": "highres_reencode", "hrr": {"crops": 2, "side": 8, "margin": 1, "region": "random", "seed": 5,
                                                              "overlap_max": 0.25, "top_k": 100, "max_visual_tokens": 1728}}}
    h = HighResReencoder.from_config(cfg)
    assert h.describe() == {"n_crops": 2, "side": 8, "margin": 1, "region": "random", "seed": 5, "overlap_max": 0.25,
                            "top_k": 100, "max_visual_tokens": 1728, "grid": 24, "patch": 14}
    assert HighResReencoder.from_config({"strategy": {"name": "hrr"}}).describe() == HighResReencoder().describe()
    assert HighResReencoder.from_config({"strategy": {"name": "HighRes_Reencode"}, "hrr": {"crops": 0}}).n_crops == 0
    with pytest.raises(ValueError, match="not HRR"):
        HighResReencoder.from_config({"strategy": {"name": "hard_threshold", "top_k": 144}})
    with pytest.raises(ValueError, match="not HRR"):
        HighResReencoder.from_config({})
    # a misspelled / unknown key must not silently fall back to a default (e.g. `n_crops` instead of `crops`)
    for bad_key in ("n_crops", "crop", "duplicate", "Region", "overlap"):
        with pytest.raises(ValueError, match="unknown hrr config key"):
            HighResReencoder.from_config({"strategy": {"name": "hrr", "hrr": {"crops": 2, bad_key: 1}}})
    with pytest.raises(ValueError, match="unknown hrr config key"):
        HighResReencoder.from_config({"strategy": {"name": "hrr"}, "hrr": {"n_crops": 2}})            # also in the top-level fallback
    for not_a_mapping in ([1], "crops", 3):
        with pytest.raises(TypeError, match="must be a mapping"):
            HighResReencoder.from_config({"strategy": {"name": "hrr", "hrr": not_a_mapping}})
    assert HighResReencoder.from_config({"strategy": {"name": "hrr", "hrr": {"crops": None}}}).n_crops == 1        # null = default
    for bad in ({"crops": "2"}, {"side": 12.0}, {"margin": "0"}, {"region": 3}, {"overlap_max": "0.5"}, {"seed": True}):
        with pytest.raises((TypeError, ValueError)):
            HighResReencoder.from_config({"strategy": {"name": "hrr", "hrr": bad}})


def test_shipped_configs_name_hard_thresholding_not_hrr():
    import yaml
    cfg = yaml.safe_load((ROOT / "configs" / "paper_10k_mlp3_paper.yaml").read_text(encoding="utf8"))
    with pytest.raises(ValueError, match="not HRR"):
        HighResReencoder.from_config(cfg)


# ============================================================================ CPU only, no heavy dependencies
def test_stage_one_is_cpu_only_and_imports_neither_torch_nor_pil_nor_transformers():
    code = ("import sys; sys.path.insert(0, %r); import numpy as np; from src.hrr_reencoding import HighResReencoder; "
            "h = HighResReencoder(n_crops=2); w = h.select(np.random.default_rng(0).random(576)); assert len(w) == 2; "
            "bad = [m for m in ('torch', 'transformers', 'PIL', 'yaml') if m in sys.modules]; assert not bad, bad; print('ok')") % str(ROOT)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr
