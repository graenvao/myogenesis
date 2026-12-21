import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from dead_channel import (REASON_FLAT, REASON_NEAR_ZERO, REASON_NONFINITE,
                          REASON_SATURATED, DeadChannelConfig,
                          detect_dead_recording, detect_dead_segment,
                          detect_dead_windows, impute_dead_features,
                          reason_names)
from features import build_dataset, window_features

EPS = 1e-5


def _approx(a, b, tol=1e-9):
    return abs(float(a) - float(b)) <= tol


def _raises_value_error(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def clean_raw(m=5000, seed=0, sd=0.03):
    return np.random.default_rng(seed).normal(0, sd, (m, 7))


# ---------------------------------------------------------------- detection
def test_clean_segment_no_dead():
    mask, reasons = detect_dead_segment(clean_raw())
    assert not mask.any() and not reasons.any()


def test_flat_zero_and_flat_offset_detected():
    raw = clean_raw()
    raw[:, 2] = 0.0          # dead at zero: flat + near-zero
    raw[:, 4] = 0.02         # pinned at offset: flat only
    mask, reasons = detect_dead_segment(raw)
    assert mask.tolist() == [False, False, True, False, True, False, False]
    assert reasons[2] & REASON_FLAT and reasons[2] & REASON_NEAR_ZERO
    assert reasons[4] & REASON_FLAT and not reasons[4] & REASON_NEAR_ZERO
    assert reason_names(reasons[4]) == ["flat"]


def test_near_zero_absolute_and_relative():
    rng = np.random.default_rng(1)
    raw = rng.normal(0, 0.05, (2000, 7))
    raw[:, 1] = rng.normal(0, 1e-4, 2000)    # below absolute floor
    raw[:, 3] = rng.normal(0, 5e-4, 2000)    # 100x quieter than neighbours
    mask, reasons = detect_dead_segment(raw)
    assert mask[1] and reasons[1] & REASON_NEAR_ZERO
    assert mask[3] and reasons[3] & REASON_NEAR_ZERO
    assert not mask[[0, 2, 4, 5, 6]].any()


def test_quiet_but_live_not_flagged():
    # All channels equally quiet (rest): relative arm must not fire,
    # and RMS is above the absolute near-zero floor.
    raw = clean_raw(sd=5e-4)
    mask, _ = detect_dead_segment(raw)
    assert not mask.any()


def test_nonfinite_detected():
    raw = clean_raw()
    raw[100, 0] = np.nan
    raw[200, 5] = np.inf
    mask, reasons = detect_dead_segment(raw)
    assert mask[0] and reasons[0] & REASON_NONFINITE
    assert mask[5] and reasons[5] & REASON_NONFINITE
    assert not mask[[1, 2, 3, 4, 6]].any()


def test_saturated_detected_and_configurable():
    t = np.arange(2000) / 1000.0
    raw = clean_raw(m=2000)
    raw[:, 6] = np.clip(2.0 * np.sin(2 * np.pi * 50 * t), -1.0, 1.0)
    mask, reasons = detect_dead_segment(raw)
    assert mask[6] and reasons[6] & REASON_SATURATED
    # Disabling the saturation arm (unknown rail) unflags it: the
    # clipped sine is neither flat nor near-zero.
    mask2, _ = detect_dead_segment(
        raw, DeadChannelConfig(saturation_abs=None))
    assert not mask2[6]


def test_recording_dead_fraction_and_persistence():
    raw = clean_raw(m=10000)
    raw[:, 1] = 0.0              # dead whole recording
    raw[5000:, 3] = 0.0          # dies halfway
    out = detect_dead_recording(raw, window_ms=200)
    assert out["n_windows"] == 50
    assert out["dead_fraction"][1] == 1.0
    assert _approx(out["dead_fraction"][3], 0.5)
    assert out["persistent_mask"][1] and out["persistent_mask"][3]
    assert not out["any_dead_mask"][[0, 2, 4, 5, 6]].any()


def test_detect_windows_matches_segment():
    raw = clean_raw()
    raw[:, 2] = 0.0
    mask, reasons = detect_dead_windows(raw, np.array([199, 999, 4999]), 200)
    assert mask[:, 2].all() and not mask[:, [0, 1, 3, 4, 5, 6]].any()
    seg_mask, _ = detect_dead_segment(raw[800:1000])
    assert (mask[1] == seg_mask).all()


def test_config_validation():
    assert _raises_value_error(
        lambda: DeadChannelConfig(relative_rms_factor=0.0))
    assert _raises_value_error(
        lambda: DeadChannelConfig(saturation_frac=1.5))


# ---------------------------------------------------------------- imputation
def test_impute_median_amplitude_per_block():
    # ch amplitudes: RMS block [0.01, 0.03, DEAD], MAV [0.02, 0.02, DEAD],
    # WL [0.005, 0.015, DEAD] (3 channels for readability)
    amp = np.array([[0.01, 0.03, 0.0, 0.02, 0.02, 0.0, 0.005, 0.015, 0.0]])
    feats = np.log10(amp + EPS)
    mask = np.array([[False, False, True]])
    out = impute_dead_features(feats, mask)
    # median of live amplitudes per block: 0.02, 0.02, 0.01
    assert _approx(out[0, 2], np.log10(0.02 + EPS))
    assert _approx(out[0, 5], np.log10(0.02 + EPS))
    assert _approx(out[0, 8], np.log10(0.01 + EPS))
    # live channels untouched, input not mutated
    assert np.array_equal(out[0, [0, 1, 3, 4, 6, 7]],
                          feats[0, [0, 1, 3, 4, 6, 7]])
    assert _approx(feats[0, 2], np.log10(EPS))


def test_impute_no_dead_bit_identical_and_all_dead_floor():
    feats = np.random.default_rng(2).normal(-1.7, 0.3, (4, 21))
    out = impute_dead_features(feats, np.zeros((4, 7), dtype=bool))
    assert np.array_equal(out, feats)
    out_all = impute_dead_features(feats, np.ones((4, 7), dtype=bool))
    assert np.allclose(out_all, np.log10(EPS))


def test_impute_shape_validation():
    assert _raises_value_error(lambda: impute_dead_features(
        np.zeros((2, 20)), np.zeros((2, 7), dtype=bool)))
    assert _raises_value_error(lambda: impute_dead_features(
        np.zeros((2, 21)), np.zeros((2, 6), dtype=bool)))


# ------------------------------------------------------- features integration
def test_window_features_default_unchanged_and_clean_identical():
    raw = clean_raw()
    t = np.arange(1, len(raw) + 1) / 1000.0
    pred = np.array([0.05, 1.0, 2.5, 5.0])  # first has no full window
    X0, v0 = window_features(raw, t, pred)
    X1, v1, mask = window_features(raw, t, pred, dead_channel=True)
    assert np.array_equal(X0, X1) and np.array_equal(v0, v1)
    assert not mask.any()  # incl. the invalid window: no false flags


def test_window_features_dead_channel_imputed_and_flagged():
    raw = clean_raw()
    t = np.arange(1, len(raw) + 1) / 1000.0
    pred = np.array([2.0, 3.0])
    X_clean, _ = window_features(raw, t, pred)
    raw_dead = raw.copy()
    raw_dead[:, 3] = 0.0
    X, valid, mask = window_features(raw_dead, t, pred, dead_channel=True)
    assert valid.all()
    assert mask[:, 3].all() and not mask[:, [0, 1, 2, 4, 5, 6]].any()
    # live channels identical to clean; dead channel imputed to the
    # live-median amplitude, far above the -5 log floor
    live_cols = [b * 7 + c for b in range(3) for c in range(7) if c != 3]
    assert np.array_equal(X[:, live_cols], X_clean[:, live_cols])
    assert (X[:, [3, 10, 17]] > -3).all()
    # and without the flag the dead channel sits at the floor (old path)
    X_old, _ = window_features(raw_dead, t, pred)
    assert np.allclose(X_old[:, [3, 10, 17]], np.log10(EPS))


def test_window_features_nan_does_not_poison_later_windows():
    raw = clean_raw()
    t = np.arange(1, len(raw) + 1) / 1000.0
    pred = np.array([1.0, 4.0])
    X_clean, _ = window_features(raw, t, pred)
    raw_nan = raw.copy()
    raw_nan[850:950, 2] = np.nan   # inside first window only (100/200 ms)
    X, valid, mask, partial, frac = window_features(
        raw_nan, t, pred, dead_channel=True, return_partial=True)
    # Partial handling: 50% dead is live-sample territory, not imputed.
    assert partial[0, 2] and not partial[1].any()
    assert not mask.any() and _approx(frac[0, 2], 0.5)
    assert valid.all() and np.isfinite(X).all()
    # Legacy whole-window path flags + imputes the same window.
    _Xl, _vl, mask_l = window_features(
        raw_nan, t, pred, dead_channel=True, dead_partial=False)
    assert mask_l[0, 2] and not mask_l[1].any()
    # later clean window unaffected (cumsum float assoc. may differ ulps)
    assert np.allclose(X[1], X_clean[1], rtol=0, atol=1e-12)


def test_window_features_all_dead_invalid():
    raw = np.zeros((5000, 7))
    t = np.arange(1, 5001) / 1000.0
    X, valid, mask = window_features(raw, t, np.array([2.0]),
                                     dead_channel=True)
    assert mask.all() and not valid.any()
    assert np.allclose(X, np.log10(EPS))


def test_build_dataset_dead_channel_flag():
    from loader import Recording
    raw = clean_raw(m=20000)
    raw[:, 6] = 0.0
    kin_t = np.arange(1, 2001) / 100.0
    rec = Recording(subject=1, adl=1, kin_time=kin_t,
                    angles=np.zeros((2000, 18)), phases=np.ones(2000),
                    raw_time=np.arange(1, 20001) / 1000.0, raw_emg=raw)
    ds0 = build_dataset([rec])
    assert "dead_mask" not in ds0
    # default path: dead channel at floor
    assert np.allclose(ds0["X"][:, [6, 13, 20]], np.log10(EPS))
    ds1 = build_dataset([rec], dead_channel=True)
    assert ds1["dead_mask"].shape == (len(ds1["X"]), 7)
    assert ds1["dead_mask"][:, 6].all()
    assert not ds1["dead_mask"][:, :6].any()
    assert (ds1["X"][:, [6, 13, 20]] > -3).all()
    assert len(ds1["X"]) == len(ds0["X"])  # partial dead: nothing dropped


def test_impute_subset_uses_only_sensor_channels():
    # Round-10 anti-leak: a dead 3-sensor channel must be imputed from
    # the other two sensors only, never from the 4 non-sensor channels.
    from dead_channel import impute_dead_features_subset
    rng = np.random.default_rng(7)
    feats = np.log10(rng.uniform(0.01, 0.05, (50, 21)) + EPS)
    mask = np.zeros((50, 7), bool); mask[:, 2] = True
    out = impute_dead_features_subset(feats, mask, [2, 3, 6])
    # Corrupting every non-sensor channel must not change the result.
    feats2 = feats.copy()
    for c in (0, 1, 4, 5):
        for b in range(3):
            feats2[:, b * 7 + c] = np.log10(1000.0)
    out2 = impute_dead_features_subset(feats2, mask, [2, 3, 6])
    for b in range(3):
        assert np.array_equal(out[:, b * 7 + 2], out2[:, b * 7 + 2])
        # median of the two live sensors' amplitudes
        amp = np.maximum(10 ** feats[:, [b * 7 + 3, b * 7 + 6]] - EPS, 0)
        expect = np.log10(np.median(amp, axis=1) + EPS)
        assert np.allclose(out[:, b * 7 + 2], expect)
    # Non-sensor and live-sensor columns untouched.
    keep = [c for c in range(21) if c % 7 != 2]
    assert np.array_equal(out[:, keep], feats[:, keep])


def test_window_features_sensor_channels_scope():
    raw = clean_raw()
    raw[:, 2] = 0.0      # dead sensor
    raw[:, 0] = 0.0      # dead non-sensor: must be ignored entirely
    t = np.arange(1, 5001) / 1000.0
    pred = np.arange(0.3, 5.0, 0.05)
    feats, valid, mask = window_features(
        raw, t, pred, lag_ms=100, dead_channel=True,
        sensor_channels=[2, 3, 6])
    assert mask[:, 2].all() and not mask[:, [0, 1, 4, 5]].any()
    # Imputed value invariant to non-sensor corruption.
    raw2 = raw.copy(); raw2[:, [0, 1, 4, 5]] = 100.0
    feats2, _, _ = window_features(
        raw2, t, pred, lag_ms=100, dead_channel=True,
        sensor_channels=[2, 3, 6])
    for b in range(3):
        assert np.allclose(feats[:, b * 7 + 2], feats2[:, b * 7 + 2])


# ------------------------------------------------- intermittent dropouts
def test_dead_sample_mask_exact_for_pinned_bursts():
    from dead_channel import dead_sample_mask
    raw = clean_raw(m=10000)
    raw[1003:1053, 2] = 0.0        # 50 ms, odd phase
    raw[2000:2150, 3] = 0.02       # 150 ms flat offset
    raw[3000:3100, 6] = np.nan     # 100 ms NaN
    raw[4000:4100, 1] = 1.0        # 100 ms pinned at rail
    mask = dead_sample_mask(raw)
    for c, a, b in [(2, 1003, 1053), (3, 2000, 2150),
                    (6, 3000, 3100), (1, 4000, 4100)]:
        assert mask[a:b, c].all()
        assert mask[:, c].sum() == b - a  # exact, no edge bleed
    assert not mask[:, [0, 4, 5]].any()


def test_dead_sample_mask_run_threshold_and_clean():
    from dead_channel import dead_sample_mask
    raw = clean_raw(m=10000)
    assert not dead_sample_mask(raw).any()
    raw[1000:1020, 2] = 0.0        # 20 ms constant run: quantised rest
    assert not dead_sample_mask(raw)[:, 2].any()
    raw[2000:2025, 2] = 0.0        # 25 ms: at threshold, masked
    mask = dead_sample_mask(raw)
    assert mask[2000:2025, 2].all() and mask[:, 2].sum() == 25


def test_dead_sample_mask_attenuated_block():
    from dead_channel import dead_sample_mask
    raw = clean_raw(m=10000, sd=0.05)
    raw[1000:1100, 4] *= 0.001     # near-zero noise, not pinned
    mask = dead_sample_mask(raw)
    # Full 25 ms blocks inside the burst are flagged; edges may not be.
    assert mask[1025:1075, 4].all()
    assert not mask[:, [0, 1, 2, 3, 5, 6]].any()


def test_window_features_partial_live_sample_math():
    raw = clean_raw(m=10000)
    t = np.arange(1, 10001) / 1000.0
    pred = np.array([2.0])         # window samples 1800..1999
    X_clean, _ = window_features(raw, t, pred)
    raw_dead = raw.copy()
    raw_dead[1850:1950, 3] = 0.0   # 100 ms dropout inside window
    X, valid, mask, partial, frac = window_features(
        raw_dead, t, pred, dead_channel=True, return_partial=True)
    assert valid.all() and partial[0, 3] and not mask.any()
    assert _approx(frac[0, 3], 0.5)
    # Live-sample RMS/MAV/WL computed by hand over the live remainder.
    seg = raw[1800:2000, 3]
    live = np.ones(200, bool); live[50:150] = False
    rms = np.sqrt((seg[live] ** 2).mean())
    mav = np.abs(seg[live]).mean()
    pairs = live[1:] & live[:-1]
    wl = np.abs(np.diff(seg))[pairs].mean()
    assert _approx(X[0, 3], np.log10(rms + EPS), 1e-12)
    assert _approx(X[0, 10], np.log10(mav + EPS), 1e-12)
    assert _approx(X[0, 17], np.log10(wl + EPS), 1e-12)
    # Other channels bit-identical to clean; legacy path differs
    # (whole-window detector cannot see this dropout at all).
    others = [c for c in range(21) if c % 7 != 3]
    assert np.array_equal(X[0, others], X_clean[0, others])
    X_leg, _, mask_leg = window_features(
        raw_dead, t, pred, dead_channel=True, dead_partial=False)
    assert not mask_leg.any()
    assert X_leg[0, 3] < X[0, 3] - 0.1  # diluted RMS, unhandled


def test_window_features_partial_impute_threshold():
    raw = clean_raw(m=10000)
    t = np.arange(1, 10001) / 1000.0
    pred = np.array([2.0])         # window 1800..1999
    raw_dead = raw.copy()
    raw_dead[1800:1960, 3] = 0.0   # 160/200 = 80% dead -> impute
    X, valid, mask, partial, frac = window_features(
        raw_dead, t, pred, dead_channel=True, return_partial=True)
    assert mask[0, 3] and partial[0, 3] and _approx(frac[0, 3], 0.8)
    assert valid.all() and X[0, 3] > -3  # imputed, not floor


def test_window_features_partial_sensor_scope():
    raw = clean_raw(m=10000)
    raw[1850:1950, 2] = 0.0        # dead sensor burst
    raw[1850:1950, 0] = 0.0        # dead non-sensor burst: ignored
    t = np.arange(1, 10001) / 1000.0
    pred = np.array([2.0])
    X, valid, mask, partial, frac = window_features(
        raw, t, pred, dead_channel=True, sensor_channels=[2, 3, 6],
        return_partial=True)
    assert partial[0, 2] and not partial[0, [0, 1, 4, 5]].any()
    # Corrupting non-sensors must not change the sensor features.
    raw2 = raw.copy(); raw2[:, [0, 1, 4, 5]] = 100.0
    X2, _, _, _, _ = window_features(
        raw2, t, pred, dead_channel=True, sensor_channels=[2, 3, 6],
        return_partial=True)
    for b in range(3):
        assert _approx(X[0, b * 7 + 2], X2[0, b * 7 + 2], 1e-12)


def test_build_dataset_partial_keys():
    from loader import Recording
    raw = clean_raw(m=20000)
    raw[5000:5100, 6] = 0.0        # one 100 ms burst
    kin_t = np.arange(1, 2001) / 100.0
    rec = Recording(subject=1, adl=1, kin_time=kin_t,
                    angles=np.zeros((2000, 18)), phases=np.ones(2000),
                    raw_time=np.arange(1, 20001) / 1000.0, raw_emg=raw)
    ds = build_dataset([rec], dead_channel=True)
    assert ds["partial_dead_mask"].shape == (len(ds["X"]), 7)
    assert ds["dead_fraction"].shape == (len(ds["X"]), 7)
    hit = ds["partial_dead_mask"][:, 6]
    assert hit.any() and not ds["dead_mask"][:, 6].any()
    assert (ds["dead_fraction"][hit, 6] > 0).all()
    assert not ds["partial_dead_mask"][:, :6].any()


# ------------------------------------------------- attenuated (gain-drop)
def _loud_raw(m=20000, seed=3):
    """Channel 2 loud (sd 0.2), neighbours sd 0.03: a x0.01 burst on
    ch2 leaves RMS ~0.002, above every near-zero arm."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0, 0.03, (m, 7))
    raw[:, 2] = rng.normal(0, 0.2, m)
    return raw


def test_gain_drop_catches_loud_attenuated_burst():
    from dead_channel import DeadChannelConfig, dead_sample_mask
    raw = _loud_raw()
    raw[10003:10053, 2] *= 0.01     # 50 ms, odd phase
    raw[15000:15150, 2] *= 0.01     # 150 ms
    mask = dead_sample_mask(raw)
    assert mask[10003:10053, 2].mean() >= 0.8
    assert mask[15000:15150, 2].mean() >= 0.9
    # Clean neighbours essentially unmasked (FP budget, synthetic).
    assert mask[:, [0, 1, 3, 4, 5, 6]].mean() < 0.002
    # With the gain arm disabled the loud attenuated bursts are
    # mostly invisible -- this is the round-11 gap being closed.
    off = dead_sample_mask(
        raw, DeadChannelConfig(gain_drop_factor=None))
    assert off[10003:10053, 2].mean() < 0.5
    assert off[15000:15150, 2].mean() < 0.5


def test_gain_drop_common_mode_and_sustained_limits():
    from dead_channel import dead_sample_mask
    # Every sensor attenuated together: ratios unchanged, arm blind
    # (stated limit). sd 0.2 -> 0.002 RMS stays above near-zero arms.
    raw = np.random.default_rng(4).normal(0, 0.2, (20000, 7))
    raw[10000:10150] *= 0.01
    assert not dead_sample_mask(raw)[10000:10150].any()
    # Sustained attenuation self-releases: it becomes the baseline.
    raw = _loud_raw()
    raw[10000:, 2] *= 0.01
    mask = dead_sample_mask(raw)
    assert mask[10100:10200, 2].mean() >= 0.8      # intermittent part
    assert mask[18000:, 2].mean() < 0.2            # accepted as new gain


def test_gain_drop_sensor_scope_no_leak():
    # Attenuated sensor + corrupted non-sensors: sensor features must
    # be invariant to the non-sensor channels (gain reference median
    # is sensor-scoped like every other arm).
    raw = _loud_raw()
    raw[1850:1950, 2] *= 0.01
    t = np.arange(1, 20001) / 1000.0
    pred = np.array([2.0])
    X, valid, mask, partial, frac = window_features(
        raw, t, pred, dead_channel=True, sensor_channels=[2, 3, 6],
        return_partial=True)
    assert partial[0, 2] and frac[0, 2] >= 0.4
    raw2 = raw.copy(); raw2[:, [0, 1, 4, 5]] = 100.0
    X2, _, _, _, _ = window_features(
        raw2, t, pred, dead_channel=True, sensor_channels=[2, 3, 6],
        return_partial=True)
    for b in range(3):
        assert _approx(X[0, b * 7 + 2], X2[0, b * 7 + 2], 1e-12)


def test_gain_config_validation():
    assert _raises_value_error(
        lambda: DeadChannelConfig(gain_drop_factor=1.0))
    assert _raises_value_error(
        lambda: DeadChannelConfig(gain_block_ms=0))
    assert _raises_value_error(
        lambda: DeadChannelConfig(gain_rms_ceiling=0.0))
    DeadChannelConfig(gain_drop_factor=None)  # disabling is valid


def test_gain_drop_saturated_neighbour_not_reference():
    # Saturated neighbour must not make live channels look attenuated.
    from dead_channel import dead_sample_mask
    raw = _loud_raw()
    raw[10000:10150, 2] = 1.0
    mask = dead_sample_mask(raw[:, [2, 3, 6]])
    assert mask[10000:10150, 0].mean() >= 0.8
    assert mask[10000:10150, 1].mean() < 0.2
    assert mask[10000:10150, 2].mean() < 0.2
