"""The bass attacks against the drums stem — a check, nothing is moved.

* **Bass vs kick**: the bass notes (as the XML places them) that start with
  a kick drum hit (±60 ms) and how far from it they start (median). A bassist locks with the kick;
  a constant offset across the whole song means the attacks are detected
  late / early (or the bassist plays behind / ahead of the beat on purpose).
  Within ±15 ms that's the precision of the measurement.
* **Notes away from the drums**: notes that start far from every drum hit
  *and* off the 1/16 grid — often separation
  leftovers (guitar or keys bleeding into the bass stem) or a misplaced
  attack. Listed in bass.review.txt to check, not removed.
"""

from __future__ import annotations

import numpy as np

SR = 11025
HOP = 64                    # 5.8 ms
KICK_HZ = (30.0, 150.0)
PAIR_TOL = 0.06             # s: a bass note "with" a kick
AWAY_DRUMS = 0.05           # s: no drum hit this close …
AWAY_GRID = 0.04            # … and no 1/16 position this close → "away"
AWAY_MAX_SHARE = 0.10       # more than this: a busy / syncopated part or a beat grid off — not listed
WARN_MS = 20.0              # |median| from here on is worth a warning
MIN_PAIRS = 40


def _mono(y: np.ndarray, sr: int) -> np.ndarray:
    import librosa
    y = np.asarray(y, np.float32)
    if y.ndim > 1:
        y = y.mean(axis=0)
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


def _attacks(y: np.ndarray, band: tuple[float, float] | None, rel_db: float) -> np.ndarray:
    """Hit times (s): where the envelope of ``y`` (band-passed, zero phase)
    reaches half of the hit's peak — the attack itself, not the later peak an
    STFT onset curve gives for low drums (~50 ms late on a kick)."""
    from scipy.signal import butter, sosfiltfilt
    if band is not None:
        lo, hi = band
        sos = butter(4, [lo, hi], btype="bandpass", fs=SR, output="sos") if lo > 0 else \
            butter(4, hi, btype="lowpass", fs=SR, output="sos")
        y = sosfiltfilt(sos, y)
    hop, win = 32, 96                                         # 2.9 ms steps, 8.7 ms window
    p2 = np.convolve(y.astype(np.float64) ** 2, np.ones(win) / win, mode="same")[::hop]
    env = np.sqrt(np.maximum(p2, 0.0))
    if not len(env) or env.max() <= 0:
        return np.array([])
    db = 20 * np.log10(env / env.max() + 1e-6)
    rise = np.zeros_like(db)
    k = 4                                                     # rise over ~12 ms
    rise[k:] = db[k:] - db[:-k]
    gap = int(0.06 * SR / hop)
    out, last = [], -gap
    ahead = int(0.05 * SR / hop)
    for i in np.flatnonzero((rise > 6.0) & (db > rel_db)):
        if i - last < gap:
            continue
        j = i + int(np.argmax(rise[i:i + ahead])) if i + ahead <= len(rise) else i
        peak = float(env[j:j + ahead].max()) if j < len(env) else float(env[j - 1])
        a = max(0, j - ahead)
        seg = env[a:j + 1]
        hit = np.flatnonzero(seg >= 0.5 * peak)
        t0 = a + (int(hit[0]) if len(hit) else len(seg) - 1)
        out.append(t0 * hop / SR)
        last = j
    return np.asarray(out, float)


def drum_onsets(y: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(kick hits, all drum hits) in seconds, from the drums stem."""
    y = _mono(y, sr)
    if not len(y) or float(np.max(np.abs(y))) < 1e-4:
        return np.array([]), np.array([])
    return _attacks(y, KICK_HZ, -30.0), _attacks(y, None, -35.0)


def _nearest(t: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Signed distance of each ``t`` to the nearest ``ref`` (t − ref)."""
    if not len(ref):
        return np.full(t.shape, np.inf)
    if len(ref) == 1:
        return t - ref[0]
    i = np.clip(np.searchsorted(ref, t), 1, len(ref) - 1)
    a, b = t - ref[i - 1], t - ref[i]
    return np.where(np.abs(a) < np.abs(b), a, b)


def grid_points(beats, start: float = 0.0, end: float = 0.0) -> np.ndarray:
    """1/16 positions between the beats (the beats carried on at their median
    step to cover ``start`` … ``end``)."""
    b = np.asarray(beats if beats is not None else [], float)
    if len(b) < 2:
        return b
    step = float(np.median(np.diff(b)))
    if step > 0:
        pre = np.arange(b[0] - step, start - step, -step)[::-1]
        post = np.arange(b[-1] + step, end + step, step)
        b = np.concatenate([pre, b, post])
    pts = [b]
    for k in (0.25, 0.5, 0.75):
        pts.append(b[:-1] + k * np.diff(b))
    return np.sort(np.concatenate(pts))


def check(note_times, kick: np.ndarray, hits: np.ndarray, beats=None) -> dict:
    """{"pairs", "share", "median_ms", "iqr_ms", "chance", "away": [t…], "notes"}."""
    t = np.sort(np.asarray(note_times, float))
    out = {"notes": int(len(t)), "kicks": int(len(kick)), "hits": int(len(hits))}
    if not len(t) or not len(kick):
        return {**out, "pairs": 0, "share": 0.0, "median_ms": None, "iqr_ms": None, "chance": 0.0, "away": []}
    d = _nearest(t, np.sort(kick))
    m = np.abs(d) <= PAIR_TOL
    dd = d[m] * 1000.0
    # how many would sit within ±20 ms of a kick by chance (notes moved at random by up to ±1/4 s)
    rng = np.random.default_rng(0)
    rnd = _nearest(t + rng.uniform(-0.25, 0.25, len(t)), np.sort(kick))
    out.update({
        "pairs": int(m.sum()), "share": round(float(m.mean()), 3),
        "median_ms": round(float(np.median(dd)), 1) if len(dd) else None,
        "iqr_ms": [round(float(x), 1) for x in np.percentile(dd, [25, 75])] if len(dd) else None,
        "tight": round(float(np.mean(np.abs(d) <= 0.02)), 3),
        "chance": round(float(np.mean(np.abs(rnd) <= 0.02)), 3),
    })
    grid = grid_points(beats, float(t[0]), float(t[-1]))
    far_drums = np.abs(_nearest(t, np.sort(hits))) > AWAY_DRUMS if len(hits) else np.zeros(len(t), bool)
    far_grid = np.abs(_nearest(t, grid)) > AWAY_GRID if len(grid) else np.ones(len(t), bool)
    out["away"] = [round(float(x), 3) for x in t[far_drums & far_grid]]
    return out


def verdict(c: dict) -> tuple[str, bool]:
    """(one line for the warnings, worth a warning?)"""
    if not c.get("pairs") or c.get("median_ms") is None:
        return "Bass vs drums: no kick drum found in the drums stem to compare with.", False
    med = c["median_ms"]
    when = (f"{abs(med):.0f} ms after" if med > 0 else f"{abs(med):.0f} ms before") if abs(med) >= 1 else "with"
    line = (f"Bass vs drums: {c['pairs']} of {c['notes']} bass notes start with a kick, {when} it "
            f"(median; {c['tight']:.0%} within ±20 ms, {c['chance']:.0%} by chance)")
    warn = abs(med) >= WARN_MS and c["pairs"] >= MIN_PAIRS
    if warn:
        line += (f" — a constant {abs(med):.0f} ms: the attacks may be detected "
                 f"{'late' if med > 0 else 'early'} (or the bassist plays "
                 f"{'behind' if med > 0 else 'ahead of'} the beat); if the notes feel "
                 f"{'late' if med > 0 else 'early'} in the game, move the chart by {-med / 1000:+.3f} s")
    if c.get("away") and len(c["away"]) <= AWAY_MAX_SHARE * max(1, c["notes"]):
        line += f"; {len(c['away'])} note(s) away from the drums and the beat grid (bass.review.txt)"
    return line + ".", warn


def report(c: dict, shift: float = 0.0) -> str:
    """Block for bass.review.txt."""
    def mmss(x):
        m, s = divmod(max(0.0, x), 60)
        return f"{int(m)}:{s:04.1f}"
    lines = ["", "Bass vs drums"]
    if c.get("median_ms") is None:
        lines.append("  no kick drum found in the drums stem.")
        return "\n".join(lines) + "\n"
    lines.append(f"  {c['pairs']} of {c['notes']} notes start with a kick (±{PAIR_TOL * 1000:.0f} ms): "
                 f"median {c['median_ms']:+.0f} ms (bass − kick), half of them between "
                 f"{c['iqr_ms'][0]:+.0f} and {c['iqr_ms'][1]:+.0f} ms. ±15 ms is the precision of this check.")
    away = c.get("away") or []
    if len(away) > AWAY_MAX_SHARE * max(1, c["notes"]):
        lines.append(f"  {len(away)} notes start away from every drum hit and from the beat grid — too many to be "
                     "separation leftovers (a busy or syncopated part, or the beats are off): not listed.")
    elif away:
        lines.append(f"  {len(away)} note(s) start away from every drum hit and from the beat grid — often "
                     "separation leftovers or a misplaced attack; worth a listen"
                     + (" (song time / EOF time):" if shift else " (song time):"))
        show = away[:40]
        lines.append("    " + ", ".join(mmss(t) + (f" / {mmss(t + shift)}" if shift else "") for t in show)
                     + (f" … (+{len(away) - len(show)})" if len(away) > len(show) else ""))
    return "\n".join(lines) + "\n"
