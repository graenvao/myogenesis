"""Dead-channel detection + feature imputation for raw sEMG.

Why this exists: docs/SESSION_ROBUSTNESS.md showed one dead channel fed
to the ridge decoder at amplitude 0 (log10 floor -5, ~8 SD below the
training feature mean) destroys the output (+4 to +61 deg MAE depending
on channel/model), while imputing that channel's features caps the cost
below ~+0.6 deg (docs/DEAD_CHANNEL.md). Detection + imputation is
therefore a deployment requirement, not an optional cleanup.

Detection (per channel, per window or per recording segment). A channel
is flagged dead in a window if ANY of these hold:

- nonfinite: any NaN/Inf sample in the window. (Also a correctness
  issue: window_features uses cumulative sums, so one NaN would poison
  every later window if not sanitised first.)
- flat: within-window SD <= flat_std_abs. Catches a pinned/constant
  channel, including one stuck at a non-zero offset or at an ADC rail.
- near-zero: RMS <= near_zero_rms_abs, OR RMS <= relative_rms_factor x
  median RMS across channels in that window AND RMS <=
  relative_rms_abs_ceiling. The relative arm catches a channel that is
  orders of magnitude quieter than its neighbours; the absolute ceiling
  stops it flagging a merely-quiet channel when the others are huge.
- saturated: >= saturation_frac of samples have |x| >= saturation_abs.

Threshold provenance (device units, KIN-MUS UJI raw sEMG): in the cached
dev features (data/v1_dev_ridge_features.npz, 85,465 windows) the
quietest clean channel-window RMS is ~9e-4 and the smallest
channel/median RMS ratio is ~0.07, so the defaults below sit well
inside the clean distribution's margin (near-zero 2e-4 is ~4.5x below
the quietest clean RMS; relative factor 0.02 is ~3.5x below the
smallest clean ratio). They are still heuristics in device units, NOT
measured from real dead-electrode data (none exists in this dataset):
recalibrate saturation_abs to the actual ADC rail and re-check the
absolute thresholds before using this on different hardware/gain.

Imputation (feature level): a dead channel's RMS/MAV/WL features are
replaced, per window and per feature block separately, by the median
of the live channels' amplitudes in that block, converted back to
log10(x + eps). Amplitude domain, not log domain: the median of log
features would be a geometric-mean-like value biased low. If every
channel is dead there is nothing to impute from: features are set to
the log floor and the all-True mask is the signal to drop the window
(window_features marks such windows invalid).

Nothing here is fitted on data, so there is no train/test leakage
surface; thresholds are fixed constants chosen against dev margins.

Intermittent (partial-window) dropouts, round 11: the whole-window
detector above cannot see a 50-150 ms dropout inside a 200 ms window
(the live remainder keeps SD/RMS above every threshold, except the
nonfinite and saturation arms). `dead_sample_mask` therefore also
masks dead SAMPLES: any nonfinite sample; any constant-value run of
>= min_run_ms (25 ms; pinned-at-zero/offset/rail dropouts are exact
constant runs, and the longest clean constant run observed in dev
recordings is ~20 ms -- raw sEMG is quantised, exact-zero runs up to
~16 ms occur naturally, which is why the run threshold is not
smaller); and any 25 ms block flagged flat / near-zero /
majority-saturated. The saturation arm at block level requires a
majority of the block at the rail: at 25 ms the whole-window 2%
fraction is a single sample, and single large spikes are live EMG
(clean dev max |x| ~1.45), whereas a pinned-rail dropout saturates
the whole block. `window_features` (src/features.py) uses the sample
mask to compute a partially-dead channel's features over its live
samples only, imputing only when >75% of the window is dead.

Attenuated (partial-contact) dropouts, round 12: a x0.01 burst on a
loud channel stays above every near-zero arm (RMS 0.002-0.005), so
round-11 sample recall was only 0.50/0.71/0.77 at 50/100/150 ms.
`dead_sample_mask` therefore also runs a causal gain-drop arm on
5 ms blocks: a block is masked when the channel's RMS / median RMS
of the OTHER given sensors falls to <= gain_drop_factor (0.07, a
~14x drop) of its own geometric-mean ratio over the preceding
500 ms, and the block RMS is <= gain_rms_ceiling (5e-3, so a channel
still delivering substantial signal is never masked just because
its neighbours got louder). The baseline is computed in two passes:
blocks flagged in pass 1 are excluded from the pass-2 baseline, so
a burst does not drag its own reference down; baseline log-ratios
are winsorised at log(0.05) so a dead-at-start stretch cannot poison
it either. Only preceding blocks enter the baseline and only the
given sensor set enters the reference median, so the arm is causal
per block and sensor-scoped (a 3-sensor deployment never reads the
other four channels; with <2 sensors there is no reference and the
arm is off). Stated clean false-positive budget: <=0.25% of clean
samples masked on dev recordings (measured union with the other
arms, channel 2: 0.11% at 7 sensors / 0.24% at 3; mean masked
fraction over channel-windows 0.09% / 0.14%; clean dev MAE cost
<=0.001 deg. Thresholds chosen on dev, so these rates are
in-sample). The price is visible in partial-window rate: ~3-4% of
clean channel-windows now contain a masked 5 ms block (was ~0%),
which is why the budget is stated in masked samples / MAE, not
windows. Honest limits: no gain detection in the
first 125 ms of a recording (no baseline yet); a SUSTAINED
attenuation becomes the new baseline once <125 ms of unflagged
history remains in the 500 ms window (self-release -- the arm is
for intermittent dropouts, whole-session failure is the near-zero /
imputation path); common-mode attenuation of every sensor at once
leaves ratios unchanged and is invisible to this arm; a muscle
genuinely switching off while neighbours stay active looks the
same as attenuation and will be masked within the FP budget above.
"""
import warnings
from dataclasses import dataclass

import numpy as np

EPS = 1e-5  # must match src/features.py EPS (log10(x + EPS))

# Reason bitmask bits (detect_dead_windows / detect_dead_segment).
REASON_NONFINITE = 1
REASON_FLAT = 2
REASON_NEAR_ZERO = 4
REASON_SATURATED = 8
REASON_NAMES = {
    REASON_NONFINITE: "nonfinite",
    REASON_FLAT: "flat",
    REASON_NEAR_ZERO: "near_zero",
    REASON_SATURATED: "saturated",
}


@dataclass(frozen=True)
class DeadChannelConfig:
    """Detection thresholds, raw device units (see module docstring)."""

    flat_std_abs: float = 1e-5
    near_zero_rms_abs: float = 2e-4
    relative_rms_factor: float = 0.02
    relative_rms_abs_ceiling: float = 1e-3
    saturation_abs: float | None = 1.0  # None disables the saturation arm
    saturation_frac: float = 0.02
    # Gain-drop arm (attenuated bursts; see module docstring).
    # gain_drop_factor=None disables it.
    gain_drop_factor: float | None = 0.07
    gain_block_ms: int = 5
    gain_baseline_ms: int = 500
    gain_rms_ceiling: float = 5e-3

    def __post_init__(self):
        if self.flat_std_abs < 0 or self.near_zero_rms_abs < 0:
            raise ValueError("absolute thresholds must be >= 0")
        if not 0.0 < self.relative_rms_factor <= 1.0:
            raise ValueError("relative_rms_factor must be in (0, 1]")
        if self.saturation_abs is not None and self.saturation_abs <= 0:
            raise ValueError("saturation_abs must be > 0 or None")
        if not 0.0 < self.saturation_frac <= 1.0:
            raise ValueError("saturation_frac must be in (0, 1]")
        if self.gain_drop_factor is not None \
                and not 0.0 < self.gain_drop_factor < 1.0:
            raise ValueError("gain_drop_factor must be in (0, 1) or None")
        if int(self.gain_block_ms) < 1 or int(self.gain_baseline_ms) < 1:
            raise ValueError("gain block/baseline ms must be >= 1")
        if self.gain_rms_ceiling <= 0:
            raise ValueError("gain_rms_ceiling must be > 0")


DEFAULT_CONFIG = DeadChannelConfig()


def reason_names(bits):
    """Decode a reason bitmask int into a list of names."""
    return [name for bit, name in REASON_NAMES.items() if int(bits) & bit]


def _reasons_from_stats(n, finite_count, mean, var, rms, sat_count,
                        median_rms, config):
    """Shared threshold logic. All inputs broadcastable arrays over
    (..., channels); n = window length in samples. Returns int bitmask
    array of the broadcast shape."""
    nonfinite = finite_count < n
    flat = np.sqrt(np.maximum(var, 0.0)) <= config.flat_std_abs
    near_zero = (rms <= config.near_zero_rms_abs) | (
        (rms <= config.relative_rms_factor * median_rms)
        & (rms <= config.relative_rms_abs_ceiling))
    if config.saturation_abs is None:
        saturated = np.zeros(np.broadcast_shapes(
            np.shape(rms), np.shape(finite_count)), dtype=bool)
    else:
        saturated = (sat_count / float(n)) >= config.saturation_frac
    reasons = (nonfinite * REASON_NONFINITE + flat * REASON_FLAT
               + near_zero * REASON_NEAR_ZERO
               + saturated * REASON_SATURATED)
    return reasons.astype(int)


def detect_dead_segment(raw_segment, config=DEFAULT_CONFIG):
    """Detect dead channels in one raw segment (m, ch).

    Returns (dead_mask (ch,) bool, reasons (ch,) int bitmask).
    Statistics use finite samples only; any nonfinite sample flags the
    channel regardless. An empty segment flags every channel flat +
    near-zero (no signal is not a live channel)."""
    x = np.asarray(raw_segment, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"raw_segment must be 2-D (m, ch), got {x.shape}")
    m, ch = x.shape
    if m == 0:
        reasons = np.full(ch, REASON_FLAT | REASON_NEAR_ZERO, dtype=int)
        return np.ones(ch, dtype=bool), reasons
    finite = np.isfinite(x)
    xf = np.where(finite, x, 0.0)
    count = finite.sum(axis=0).astype(float)
    safe = np.maximum(count, 1.0)
    mean = xf.sum(axis=0) / safe
    var = (xf ** 2).sum(axis=0) / safe - mean ** 2
    rms = np.sqrt(np.maximum((xf ** 2).sum(axis=0) / safe, 0.0))
    if config.saturation_abs is None:
        sat = np.zeros(ch)
    else:
        sat = (finite & (np.abs(x) >= config.saturation_abs)).sum(axis=0)
    reasons = _reasons_from_stats(
        m, count, mean, var, rms, sat,
        np.median(rms) if ch else 0.0, config)
    return reasons > 0, reasons


def detect_dead_recording(raw_emg, config=DEFAULT_CONFIG, window_ms=200,
                          persistent_frac=0.5):
    """Recording-level summary: chunk into non-overlapping windows of
    window_ms samples (1000 Hz) and report per-channel dead fraction.

    A whole-recording statistic alone would miss a channel that dies
    halfway through, so the fraction over windows is the primary
    output. Returns dict with:
      dead_fraction (ch,)  fraction of full windows flagged dead
      persistent_mask (ch,) dead_fraction >= persistent_frac
      any_dead_mask (ch,)  flagged in at least one window
      n_windows int        full windows examined (tail dropped)
    """
    x = np.asarray(raw_emg, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"raw_emg must be 2-D (m, ch), got {x.shape}")
    m, ch = x.shape
    w = int(window_ms)
    n_win = m // w
    if n_win == 0:
        mask, _ = detect_dead_segment(x, config)
        frac = mask.astype(float)
        return {"dead_fraction": frac,
                "persistent_mask": frac >= persistent_frac,
                "any_dead_mask": mask, "n_windows": 0}
    starts = np.arange(n_win) * w
    ends = starts + w - 1
    mask, _ = detect_dead_windows(x, ends, w, config)
    frac = mask.mean(axis=0)
    return {"dead_fraction": frac,
            "persistent_mask": frac >= persistent_frac,
            "any_dead_mask": mask.any(axis=0),
            "n_windows": int(n_win)}


def detect_dead_windows(raw_emg, end_idx, window_samples,
                        config=DEFAULT_CONFIG):
    """Vectorised per-window detection.

    raw_emg (m, ch); end_idx (n,) inclusive last sample of each window;
    window = last `window_samples` samples ending at end_idx (same
    convention as features.window_features). Callers must pass windows
    fully inside the recording (end_idx - window_samples + 1 >= 0);
    indices are clipped for safety but clipped windows are not
    meaningful. Returns (dead_mask (n, ch) bool, reasons (n, ch) int).
    """
    x = np.asarray(raw_emg, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"raw_emg must be 2-D (m, ch), got {x.shape}")
    m, ch = x.shape
    w = int(window_samples)
    end = np.clip(np.asarray(end_idx, dtype=int), 0, m - 1)
    start = np.clip(end - w + 1, 0, m - 1)

    finite = np.isfinite(x)
    xf = np.where(finite, x, 0.0)

    def csum(a):
        return np.vstack([np.zeros((1, ch)), np.cumsum(a, axis=0)])

    cs_count = csum(finite.astype(float))
    cs_sum = csum(xf)
    cs_sq = csum(xf ** 2)
    if config.saturation_abs is None:
        cs_sat = np.zeros((m + 1, ch))
    else:
        cs_sat = csum((finite
                       & (np.abs(x) >= config.saturation_abs)).astype(float))

    count = cs_count[end + 1] - cs_count[start]
    total = cs_sum[end + 1] - cs_sum[start]
    sq = cs_sq[end + 1] - cs_sq[start]
    sat = cs_sat[end + 1] - cs_sat[start]
    safe = np.maximum(count, 1.0)
    mean = total / safe
    var = sq / safe - mean ** 2
    rms = np.sqrt(np.maximum(sq / safe, 0.0))
    median_rms = np.median(rms, axis=1, keepdims=True) if ch else 0.0
    reasons = _reasons_from_stats(w, count, mean, var, rms, sat,
                                  median_rms, config)
    return reasons > 0, reasons


def impute_dead_features(feats, dead_mask, eps=EPS):
    """Impute dead channels' log10 features from live-channel medians.

    feats (n, 3*ch) in the pipeline layout [RMS(ch), MAV(ch), WL(ch)],
    dead_mask (n, ch) bool. Per window and per block, a dead channel
    gets log10(median live amplitude in that block + eps), where
    amplitude = max(10**feat - eps, 0). Windows with no dead channel
    are returned bit-identical. Windows with every channel dead get
    the log floor log10(eps) in all columns (nothing to impute from;
    the all-True mask flags them for exclusion). Live channels are
    never modified. Input is not mutated.
    """
    feats = np.asarray(feats, dtype=float)
    dead_mask = np.asarray(dead_mask, dtype=bool)
    if feats.ndim != 2 or feats.shape[1] % 3 != 0:
        raise ValueError(f"feats must be (n, 3*ch), got {feats.shape}")
    n, cols = feats.shape
    ch = cols // 3
    if dead_mask.shape != (n, ch):
        raise ValueError(
            f"dead_mask must be {(n, ch)}, got {dead_mask.shape}")
    if not dead_mask.any():
        return feats.copy()

    out = feats.copy()
    amp = np.maximum(10.0 ** feats - eps, 0.0).reshape(n, 3, ch)
    # Median live amplitude per (window, block); dead entries masked to
    # NaN so nanmedian skips them. All-dead windows give NaN -> floor.
    masked = np.where(dead_mask[:, None, :], np.nan, amp)
    with np.errstate(all="ignore"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(masked, axis=2)          # (n, 3)
    fill = np.where(np.isfinite(med), np.log10(np.maximum(med, 0.0) + eps),
                    np.log10(eps))                      # (n, 3)
    dead3 = np.broadcast_to(dead_mask[:, None, :], (n, 3, ch))
    fill3 = np.broadcast_to(fill[:, :, None], (n, 3, ch))
    out3 = out.reshape(n, 3, ch)
    out3[dead3] = fill3[dead3]
    return out


def impute_dead_features_subset(feats, dead_mask, channels, eps=EPS):
    """Impute dead channels using ONLY `channels` (the physical sensor
    set), in the full (n, 3*ch) layout.

    A 3-sensor deployment cannot impute a dead sensor from the other
    four channels of a 7-channel recording: that would leak sensors
    the 3-sensor claim does not have. This restricts the live-median
    to live channels inside `channels` and leaves every non-sensor
    column bit-identical. dead_mask is (n, ch) in the full layout;
    flags outside `channels` are ignored (not sensors, not imputed).
    """
    feats = np.asarray(feats, dtype=float)
    dead_mask = np.asarray(dead_mask, dtype=bool)
    if feats.ndim != 2 or feats.shape[1] % 3 != 0:
        raise ValueError(f"feats must be (n, 3*ch), got {feats.shape}")
    n, cols = feats.shape
    ch = cols // 3
    if dead_mask.shape != (n, ch):
        raise ValueError(f"dead_mask must be {(n, ch)}, got {dead_mask.shape}")
    sensors = [int(c) for c in channels]
    if not sensors or len(set(sensors)) != len(sensors) \
            or min(sensors) < 0 or max(sensors) >= ch:
        raise ValueError(f"channels must be a non-empty subset of "
                         f"range({ch}), got {channels}")
    if len(sensors) == ch:
        return impute_dead_features(feats, dead_mask, eps=eps)
    sub_cols = [b * ch + c for b in range(3) for c in sensors]
    out = feats.copy()
    out[:, sub_cols] = impute_dead_features(
        feats[:, sub_cols], dead_mask[:, sensors], eps=eps)
    return out


def _constant_run_mask(x, min_run):
    """Samples belonging to a run of >= min_run exactly-equal values.
    x (m, ch) finite (nonfinite handled by caller). Vectorised per
    channel via run-boundary indices."""
    m, ch = x.shape
    out = np.zeros((m, ch), dtype=bool)
    if m == 0 or min_run <= 1:
        return np.ones((m, ch), dtype=bool) if min_run <= 1 else out
    for c in range(ch):
        col = x[:, c]
        change = np.flatnonzero(col[1:] != col[:-1]) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [m]])
        long = (ends - starts) >= min_run
        if long.any():
            # Mark via difference array over the long runs.
            diff = np.zeros(m + 1, dtype=int)
            np.add.at(diff, starts[long], 1)
            np.add.at(diff, ends[long], -1)
            out[:, c] = np.cumsum(diff[:m]) > 0
    return out


def dead_sample_mask(raw_emg, config=DEFAULT_CONFIG, block_ms=25,
                     min_run_ms=25):
    """Per-sample dead mask (m, ch) for intermittent dropouts.

    A sample is masked if ANY of:
    - it is nonfinite (NaN/Inf samples are unusable individually);
    - it belongs to a constant-value run of >= min_run_ms samples
      (pinned zero / offset / rail; exact mask regardless of phase);
    - its non-overlapping block_ms block is flat (SD <= flat_std_abs),
      near-zero (same arms as whole-window detection, relative arm
      against the median RMS across the channels GIVEN -- pass only
      the physical sensor set for a scoped deployment), or
      majority-saturated (>= 50% of block samples at/above the rail;
      see module docstring for why block saturation is stricter than
      the whole-window 2% arm);
    - its gain_block_ms block's RMS ratio to the median RMS of the
      other given sensors has dropped to <= gain_drop_factor of the
      channel's own preceding-baseline ratio (attenuated bursts;
      causal, sensor-scoped, see module docstring).

    Thresholds are the same fixed heuristics as whole-window
    detection; nothing is fitted. Clean dev recordings produce a
    small false-positive sample rate (measured in
    results/intermittent_dropout_validation.json), dominated by
    naturally quiet/quantised stretches; masking a few clean samples
    only shortens the live-sample feature estimate slightly.
    """
    x = np.asarray(raw_emg, dtype=float)
    if x.ndim != 2:
        raise ValueError(f"raw_emg must be 2-D (m, ch), got {x.shape}")
    m, ch = x.shape
    if m == 0 or ch == 0:
        return np.zeros((m, ch), dtype=bool)
    if int(block_ms) < 1 or int(min_run_ms) < 1:
        raise ValueError("block_ms and min_run_ms must be >= 1")
    finite = np.isfinite(x)
    mask = ~finite
    # Constant runs on finite samples; nonfinite samples break runs
    # because the sanitised 0.0 placeholder differs from neighbours
    # only sometimes -- force breaks by masking them out afterwards
    # and requiring run samples to be finite.
    xf = np.where(finite, x, 0.0)
    mask |= _constant_run_mask(xf, int(min_run_ms)) & finite
    # Block arms. Tail shorter than one block is its own block.
    b = int(block_ms)
    n_full = m // b
    blocks = []
    if n_full:
        blocks.append(x[:n_full * b].reshape(n_full, b, ch))
    if m > n_full * b:
        blocks.append(x[n_full * b:][None, :, :])
    offset = 0
    for blk in blocks:
        nb, bl, _ = blk.shape
        fin = np.isfinite(blk)
        bf = np.where(fin, blk, 0.0)
        count = fin.sum(axis=1).astype(float)          # (nb, ch)
        safe = np.maximum(count, 1.0)
        mean = bf.sum(axis=1) / safe
        var = (bf ** 2).sum(axis=1) / safe - mean ** 2
        rms = np.sqrt(np.maximum((bf ** 2).sum(axis=1) / safe, 0.0))
        median_rms = np.median(rms, axis=1, keepdims=True)
        flat = np.sqrt(np.maximum(var, 0.0)) <= config.flat_std_abs
        near_zero = (rms <= config.near_zero_rms_abs) | (
            (rms <= config.relative_rms_factor * median_rms)
            & (rms <= config.relative_rms_abs_ceiling))
        if config.saturation_abs is None:
            saturated = np.zeros_like(flat)
        else:
            saturated = ((fin & (np.abs(blk) >= config.saturation_abs))
                         .sum(axis=1) / float(bl)) >= 0.5
        flagged = flat | near_zero | saturated          # (nb, ch)
        if flagged.any():
            mask[offset:offset + nb * bl] |= np.repeat(
                flagged, bl, axis=0)
        offset += nb * bl
    if config.gain_drop_factor is not None and ch >= 2:
        mask |= _gain_drop_mask(x, config)
    return mask


def _gain_drop_mask(x, config):
    """Causal gain-drop (attenuated-burst) sample mask, (m, ch).

    5 ms blocks (config.gain_block_ms); per channel, ratio = block
    RMS / median block RMS of the other channels GIVEN (sensor
    scope is the caller's). Baseline = geometric mean ratio over
    the preceding gain_baseline_ms, requiring >= 1/4 of that window
    as history; two passes, pass-1-flagged blocks excluded from the
    pass-2 baseline. Flag: ratio <= gain_drop_factor * baseline
    and block RMS <= gain_rms_ceiling. Tail shorter than one block
    is not gain-masked (other arms cover it)."""
    m, ch = x.shape
    b = int(config.gain_block_ms)
    nb = m // b
    out = np.zeros((m, ch), dtype=bool)
    if nb == 0:
        return out
    blk = x[:nb * b].reshape(nb, b, ch)
    fin = np.isfinite(blk)
    bf = np.where(fin, blk, 0.0)
    count = fin.sum(axis=1).astype(float)
    rms = np.sqrt((bf ** 2).sum(axis=1) / np.maximum(count, 1.0))
    rms = np.where(count > 0, rms, 0.0)
    other = np.empty_like(rms)
    # A saturated neighbour (RMS near the rail) must not enter the
    # reference median: it would make every live channel look
    # attenuated (found in round-12 full validation, saturated
    # 150 ms bursts dropped ridge3 windows). Exclude near-rail
    # blocks from the reference; no usable reference -> no flag.
    rail = config.saturation_abs
    ref_cap = 0.5 * rail if rail else np.inf
    for i in range(ch):
        vals = np.delete(rms, i, axis=1)
        vals = np.where(vals <= ref_cap, vals, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            other[:, i] = np.nanmedian(vals, axis=1)
    other = np.where(np.isfinite(other), other, 0.0)
    ratio = np.where(other > 0, rms / np.maximum(other, 1e-12),
                     np.where(rms > 0, np.inf, 0.0))
    # Winsorised log-ratio for the baseline only (see docstring).
    lr = np.clip(np.log(np.maximum(ratio, 1e-12)), -3.0, None)
    lr = np.where(np.isfinite(lr), lr, 3.0)
    w = max(2, int(config.gain_baseline_ms) // b)
    min_hist = max(4, w // 4)

    def baseline(exclude):
        vals = np.where(exclude, 0.0, lr)
        cnt = (~exclude).astype(float)
        cs = np.vstack([np.zeros((1, ch)), np.cumsum(vals, axis=0)])
        cc = np.vstack([np.zeros((1, ch)), np.cumsum(cnt, axis=0)])
        t = np.arange(nb)
        lo = np.maximum(t - w, 0)
        c = cc[t] - cc[lo]
        base = np.where(c >= min_hist,
                        np.exp((cs[t] - cs[lo]) / np.maximum(c, 1.0)),
                        np.nan)
        base[:min_hist] = np.nan
        return base

    none_excluded = np.zeros((nb, ch), dtype=bool)
    # Exact-zero blocks are left to the constant-run / near-zero
    # arms (quantised rest has natural exact-zero runs up to ~16 ms;
    # the gain arm is for attenuated-but-nonzero signal).
    live_rms = (rms > 0) & (rms <= config.gain_rms_ceiling)
    flagged = (ratio <= config.gain_drop_factor
               * baseline(none_excluded)) & live_rms
    flagged = (ratio <= config.gain_drop_factor
               * baseline(flagged)) & live_rms
    out[:nb * b] = np.repeat(flagged, b, axis=0)
    return out


def dead_fraction_windows(sample_mask, end_idx, window_samples):
    """Fraction of dead samples per window: sample_mask (m, ch),
    end_idx (n,) inclusive, window = last window_samples samples.
    Returns (n, ch) float in [0, 1]. Indices clipped like
    detect_dead_windows; callers pass in-range windows."""
    sm = np.asarray(sample_mask, dtype=bool)
    if sm.ndim != 2:
        raise ValueError(f"sample_mask must be 2-D (m, ch), got {sm.shape}")
    m, ch = sm.shape
    w = int(window_samples)
    end = np.clip(np.asarray(end_idx, dtype=int), 0, m - 1)
    start = np.clip(end - w + 1, 0, m - 1)
    cs = np.vstack([np.zeros((1, ch)), np.cumsum(sm, axis=0)])
    return (cs[end + 1] - cs[start]) / float(w)
