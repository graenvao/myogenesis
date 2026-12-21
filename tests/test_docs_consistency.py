"""Docs/results consistency tests.

The headline numbers in README.md and the rigour docs must match the
frozen result files, the withdrawn 15.79 deg result must never appear
without its withdrawal context, and internal documentation links must
resolve. These tests need no dataset and no GPU, so CI can run them on
every push; they guard documentation honesty, not the MAEs themselves.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DOC_FILES = [
    ROOT / "README.md",
    ROOT / "docs" / "MODEL_CARD.md",
    ROOT / "docs" / "DATASET_CARD.md",
    ROOT / "docs" / "BENCHMARK.md",
    ROOT / "docs" / "REPRODUCIBILITY.md",
    ROOT / "docs" / "ERROR_ANALYSIS.md",
]


def _load(name):
    return json.loads((ROOT / "results" / name).read_text())


def _text(path):
    return path.read_text(encoding="utf-8")


def test_headline_numbers_match_result_files():
    test = _load("test_results.json")
    dev = _load("dev_results.json")
    clean = _load("v2_3ch_clean_results.json")
    multi = _load("v2_7ch_multiseed_results.json")

    expected = {
        # Held-out test, v1 ridge, n=5, evaluated once.
        f"{test['models']['ridge7']['macro_primary_mae_deg']:.2f}",   # 17.08
        f"{test['models']['ridge3']['macro_primary_mae_deg']:.2f}",   # 17.34
        f"{test['models']['median_pose']['macro_primary_mae_deg']:.2f}",  # 18.24
        f"+{test['paired_diff_3minus7_primary_mae_deg']['mean']:.2f}",     # +0.26
        # Development LOSO, n=17.
        f"{dev['models']['ridge7']['macro_primary_mae_deg']:.2f}",    # 16.67
        f"{dev['models']['ridge3_best']['macro_primary_mae_deg']:.2f}",  # 16.86
        f"{dev['models']['median_pose']['macro_primary_mae_deg']:.2f}",  # 18.48
        # v2 GRU development LOSO only.
        f"{multi['macro_primary_mae_deg_mean_over_seeds']:.2f}",  # 15.50
        f"{multi['macro_primary_mae_deg_std_over_seeds']:.2f}",   # 0.07
        f"{clean['macro_primary_mae_deg_mean_over_seeds']:.2f}",      # 15.72
        f"{clean['macro_primary_mae_deg_std_over_seeds']:.2f}",       # 0.05
    }

    for path in (ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md",
                 ROOT / "docs" / "BENCHMARK.md"):
        text = _text(path)
        missing = sorted(n for n in expected if n not in text)
        assert not missing, f"{path.name} missing headline numbers {missing}"


def test_clean_3ch_seed_spread_and_paired_cost_quoted():
    clean = _load("v2_3ch_clean_results.json")
    per_seed = clean["macro_primary_mae_deg_per_seed"]
    assert len(per_seed) == 3
    readme = _text(ROOT / "README.md")
    assert f"{min(per_seed):.2f}" in readme  # 15.68
    assert f"{max(per_seed):.2f}" in readme  # 15.77
    multi = _load("v2_7ch_multiseed_results.json")
    paired = multi["paired_clean3ch_minus_7ch"]["seed_matched_mean_over_seeds"]["mean_diff_deg"]
    assert f"+{paired:.2f}" in readme  # +0.21 seed-matched clean 7->3 cost
    unseen = _load("unseen_activity_results.json")["leave_activity_group_out"]
    assert f"{unseen['gru7']['macro_primary_mae_deg_mean_over_seeds']:.2f}" in readme  # 16.52
    assert f"{unseen['gru3_clean']['macro_primary_mae_deg_mean_over_seeds']:.2f}" in readme  # 16.68


def test_withdrawn_number_only_with_withdrawal_context():
    v2 = _load("v2_dev_results.json")
    withdrawn = v2["configs"]["gru_riem_3ch"]
    assert withdrawn["status"] == "withdrawn_invalid"
    assert withdrawn["valid"] is False
    needle = f"{withdrawn['macro_primary_mae_deg']:.2f}"  # 15.79

    for path in DOC_FILES:
        text = _text(path)
        for match in re.finditer(re.escape(needle), text):
            window = text[max(0, match.start() - 500): match.end() + 500].lower()
            assert "withdrawn" in window or "invalid" in window, (
                f"{path.name} quotes {needle} without withdrawal context"
            )
    # The correction must be visible where readers land first.
    assert needle in _text(ROOT / "README.md")


def test_no_test_claim_for_v2_and_limitations_prominent():
    readme = _text(ROOT / "README.md")
    assert "No held-out test claim is made for either v2" in readme
    assert "not evidence of equivalence" in readme
    assert "not mind-reading" in readme
    assert "No prosthetic, clinical, or rehabilitation claims" in readme
    # Limitations section appears before the method section.
    assert readme.index("## Limitations") < readme.index("## Method")


def test_internal_doc_links_resolve():
    link_re = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
    for path in DOC_FILES:
        for target in link_re.findall(_text(path)):
            target = target.strip()
            if target.startswith(("http://", "https://", "mailto:", "#")):
                continue
            rel = target.split("#", 1)[0]
            if not rel:
                continue
            resolved = (path.parent / rel).resolve()
            assert resolved.exists(), f"{path.name} links to missing {target}"


def test_ci_workflow_runs_tests():
    ci = ROOT / ".github" / "workflows" / "ci.yml"
    assert ci.exists(), "missing .github/workflows/ci.yml"
    text = _text(ci)
    assert "pytest tests/" in text
    assert "requirements.txt" in text
