"""Frozen protocol constants for MyoGenesis.

Split was fixed BEFORE any model fitting (2026-12-19): test participants
drawn with numpy.random.default_rng(20261219).choice(1..22, size=5,
replace=False), sorted. Development = the other 17. Nothing in this
project may tune on TEST_SUBJECTS; scripts/evaluate_test.py is run once
by the coordinator after freeze.
"""
import numpy as np

SEED = 20261219
TEST_SUBJECTS = [5, 14, 15, 18, 20]
DEV_SUBJECTS = [s for s in range(1, 23) if s not in TEST_SUBJECTS]
assert len(DEV_SUBJECTS) == 17 and not set(DEV_SUBJECTS) & set(TEST_SUBJECTS)

# 18 anatomical angle columns of KIN_MUS_UJI.mat Kinematic_data.
# Column order is INFERRED (descriptor Table 2 was not machine-readable in
# fetched text): inferred from per-column mean/range/correlation structure
# (MCP/PIP flexion pairs correlate 0.65-0.89; abduction columns have
# near-zero mean/small SD; last two columns match wrist flexion/deviation
# incl. the documented WRIST_F cable artefact in ADL 7/11).
# Verify against descriptor Table 2 / Fig. 5 before any public per-joint
# claim. Primary targets are the 8 non-thumb MCP/PIP flexion columns,
# whose pairing is unambiguous in the data.
# Thumb CMC columns 0-1 are labelled NEUTRALLY (2026-12-20 audit): the
# earlier CMC1_F/CMC1_A assignment appears reversed -- column 0 is
# abduction-like (small SD ~5 deg, like the MCP abduction columns) and
# column 1 is flexion-like (SD ~23 deg) -- but descriptor Table 2 is not
# machine-readable, so the flexion/abduction assignment is unverified and
# must not be asserted. Do not rename these back without Table 2.
ANGLE_NAMES = [
    "CMC1_col0_unverified", "CMC1_col1_unverified", "MCP1_F", "IP1_F",  # thumb
    "MCP2-3_A", "MCP2_F", "PIP2_F",              # index
    "MCP3_F", "PIP3_F", "MCP3-4_A",              # middle
    "MCP4_F", "PIP4_F", "CMC5_F",                # ring + palmar arch
    "MCP4-5_A", "MCP5_F", "PIP5_F",              # little
    "WRIST_F", "WRIST_D",                        # wrist
]
PRIMARY_COLS = [5, 6, 7, 8, 10, 11, 14, 15]  # MCP/PIP index..little
PRIMARY_NAMES = [ANGLE_NAMES[c] for c in PRIMARY_COLS]

EMG_SPOTS = [
    "spot1_wrist_flex_ulnar", "spot2_wrist_flex_radial",
    "spot3_digit_flexion", "spot4_thumb_ext_abd",
    "spot5_finger_extension", "spot6_wrist_ext_ulnar",
    "spot7_wrist_ext_radial",
]

WINDOW_MS = 200          # trailing window, causal only
STRIDE_MS = 50           # prediction every 50 ms (20 Hz)
LAG_CANDIDATES_MS = [0, 50, 100]     # tuned on inner validation only
ALPHA_CANDIDATES = [1.0, 10.0, 100.0, 1000.0]


def draw_test_subjects():
    """Reproduce the frozen draw (documentation / test only)."""
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(np.arange(1, 23), size=5, replace=False).tolist())
