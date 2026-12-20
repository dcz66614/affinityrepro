"""Independent oracle for AffinityRepro statistics (T008).

Pure-Python reimplementation using math.fsum and explicit pair
counting. This module must never import affinityrepro product code;
it exists so product numbers are checked against an independent
computation (PLAN §7.2).
"""

from __future__ import annotations

import math


def oracle_pearson(x, y):
    """Returns (value|None, status) mirroring BOOK §7.1 guards."""
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    n = len(xs)
    if n == 0 or len(ys) != n:
        return None, "INSUFFICIENT_N"
    if any(not math.isfinite(v) for v in xs + ys):
        return None, "NON_FINITE_INPUT"
    if n < 3:
        return None, "INSUFFICIENT_N"
    # Exact constancy first: fsum centering of non-dyadic constants
    # (e.g. 0.1) can leave sxx != 0.0 from rounding (R1 F1).
    if all(v == xs[0] for v in xs) or all(v == ys[0] for v in ys):
        return None, "CONSTANT_INPUT"
    mx = math.fsum(xs) / n
    my = math.fsum(ys) / n
    sxy = math.fsum((a - mx) * (b - my) for a, b in zip(xs, ys))
    sxx = math.fsum((a - mx) ** 2 for a in xs)
    syy = math.fsum((b - my) ** 2 for b in ys)
    if sxx == 0.0 or syy == 0.0:
        return None, "CONSTANT_INPUT"
    r = sxy / math.sqrt(sxx * syy)
    if r > 1.0 and r - 1.0 < 1e-12:
        r = 1.0
    elif r < -1.0 and -1.0 - r < 1e-12:
        r = -1.0
    return r, "OK"


def oracle_kendall_tau_b(x, y):
    """Kendall tau-b by explicit pair counting."""
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    n = len(xs)
    if n == 0 or len(ys) != n:
        return None, "INSUFFICIENT_N"
    if any(not math.isfinite(v) for v in xs + ys):
        return None, "NON_FINITE_INPUT"
    if n < 3:
        return None, "INSUFFICIENT_N"
    if all(v == xs[0] for v in xs) or all(v == ys[0] for v in ys):
        return None, "CONSTANT_INPUT"
    concordant = discordant = ties_x_only = ties_y_only = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = (xs[i] > xs[j]) - (xs[i] < xs[j])
            dy = (ys[i] > ys[j]) - (ys[i] < ys[j])
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x_only += 1
            elif dy == 0:
                ties_y_only += 1
            elif dx == dy:
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x_only) *
                      (concordant + discordant + ties_y_only))
    if denom == 0:
        return None, "CONSTANT_INPUT"
    return (concordant - discordant) / denom, "OK"


def oracle_mae(x, y):
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    if not xs or len(xs) != len(ys):
        return None, "INSUFFICIENT_N"
    if any(not math.isfinite(v) for v in xs + ys):
        return None, "NON_FINITE_INPUT"
    return math.fsum(abs(a - b) for a, b in zip(xs, ys)) / len(xs), "OK"


def oracle_rmse(x, y):
    xs = [float(v) for v in x]
    ys = [float(v) for v in y]
    if not xs or len(xs) != len(ys):
        return None, "INSUFFICIENT_N"
    if any(not math.isfinite(v) for v in xs + ys):
        return None, "NON_FINITE_INPUT"
    return math.sqrt(math.fsum((a - b) ** 2 for a, b in zip(xs, ys)) / len(xs)), "OK"


def oracle_macro(pairs):
    """pairs: list of (r, n) for valid targets. Returns (value|None, status)."""
    if not pairs:
        return None, "NO_VALID_TARGETS"
    return math.fsum(r for r, _n in pairs) / len(pairs), "OK"


def oracle_n_weighted(pairs):
    if not pairs:
        return None, "NO_VALID_TARGETS"
    total = sum(n for _r, n in pairs)
    return math.fsum(n * r for r, n in pairs) / total, "OK"


def oracle_fisher_z(pairs):
    if any(abs(r) >= 1.0 for r, _n in pairs):
        return None, "UNDEFINED_BOUNDARY"
    eligible = [(r, n) for r, n in pairs if n > 3]
    if not eligible:
        return None, "NO_VALID_TARGETS"
    denom = sum(n - 3 for _r, n in eligible)
    z = math.fsum((n - 3) * math.atanh(r) for r, n in eligible) / denom
    return math.tanh(z), "OK"


def oracle_transform(name, x, mw=None, a=None, b=None):
    """Independent transform expressions; returns float or None if out of domain."""
    x = float(x)
    if name == "identity":
        return x
    if name == "log10":
        return math.log10(x) if x > 0 else None
    if name == "negative_log10":
        return -math.log10(x) if x > 0 else None
    if name == "pIC50_from_M":
        return -math.log10(x) if x > 0 else None
    if name == "pIC50_from_uM":
        return 6.0 - math.log10(x) if x > 0 else None
    if name == "pIC50_from_nM":
        return 9.0 - math.log10(x) if x > 0 else None
    if name == "affine":
        return a * x + b
    if name == "boltz2_mw_v1":
        if mw is None or float(mw) <= 0:
            return None
        return 1.03525938 * x - 0.59992683 * float(mw) ** 0.3 + 2.83288489
    raise ValueError(name)
