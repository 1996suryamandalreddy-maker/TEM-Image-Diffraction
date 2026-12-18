"""V3 CTF reliability flag (post-processing only: reads recorded fit diagnostics, never changes an estimate).

Why: the fresh degraded-image evaluation showed that the first V3 flag (blind route reliable when the ring-order
margin >= 0.02) labelled 3-6 px drifted images "reliable" although they scored 0. Both failure signs are visible in the
blind fit itself, without any truth:
  margin    relative RSS gap between the best fit and the best fit with a DIFFERENT Thon-ring order. A near tie means
            the ring order (and so the defocus) is not determined. No competing order at all -> margin = inf.
  sigma_df  the blind fit's own 1-sigma defocus uncertainty (nm). Smeared rings (drift, blur) widen it.
A twin result is reliable when it passed the compatibility and noise-model residual checks (route "twin").

Thresholds chosen ONLY on development data (V2 stress sets dose/defocus/astig/specimen/imperf and the V3 imperf_val
set, 992 blind fits; script `scripts/v3_31_ctf_reliability.py select`): minimise flagged-reliable fits scoring < 50
subject to at most 3 % of good fits (score >= 90) being flagged unreliable. Evaluated afterwards on the fresh sets.
It lives in temctf/post/ (outside the bench.cache_key code hash, which covers temctf/*.py) because it does not
influence any estimate.
"""
import math

MARGIN_MIN = 0.05        # dimensionless relative RSS gap
SIGMA_DF_MAX_NM = 0.28   # nm


def _f(x, default=math.nan):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def blind_reliable(margin, sigma_df_nm):
    """True when the blind fit has an unambiguous ring order and a narrow defocus uncertainty."""
    m, s = _f(margin, math.inf), _f(sigma_df_nm)
    return bool(m >= MARGIN_MIN and math.isfinite(s) and s <= SIGMA_DF_MAX_NM)


def ctf_reliable(row):
    """Flag and plain-language reason for one result row (dict from a method, a bench CSV or the s10 report).

    Blind rows carry `margin` (blind method) or `blind_margin` (hybrid); the reported sigma_df is the blind sigma
    when the blind route was selected."""
    route = row.get("selected") or "blind"
    if route == "twin":
        return True, "twin: compatible field and residuals consistent with the noise model"
    m = row.get("blind_margin", row.get("margin"))
    s = row.get("sigma_df")
    if _f(m, math.inf) < MARGIN_MIN:
        return False, f"ring order ambiguous (margin {_f(m):.3f} < {MARGIN_MIN}); check drift/blur or record again"
    if not (_f(s) <= SIGMA_DF_MAX_NM):
        return False, f"defocus uncertainty {_f(s):.2f} nm > {SIGMA_DF_MAX_NM} nm (smeared Thon rings?)"
    return True, "blind fit: unambiguous ring order and narrow defocus uncertainty"


def apply(row):
    """Set row['reliable'] and row['reliable_reason'] in place; returns row."""
    ok, why = ctf_reliable(row)
    row["reliable"], row["reliable_reason"] = ok, why
    return row
