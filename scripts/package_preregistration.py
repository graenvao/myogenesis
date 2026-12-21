#!/usr/bin/env python3
"""Build the externally-timestampable preregistration package.

Produces one deterministic tarball (plus a GNU-format .sha256 sidecar)
under ``dist/preregistration/`` (git-ignored) containing everything an
external registry record needs to freeze ``docs/PREREGISTRATION.md``
as-is:

    myogenesis-preregistration-v1.0.tar.gz
    myogenesis-preregistration-v1.0.tar.gz.sha256

Tarball contents (single top-level directory, nothing else):

    myogenesis-preregistration-v1.0/
      README_PACKAGE.md              what this is / is not; verify steps
      MANIFEST.json                  git commit + SHA-256 of every
                                     other file in the bundle
      SHA256SUMS                     SHA-256 of every other file in
                                     the bundle, MANIFEST.json included
      ANALYSIS_PLAN_CHECKLIST.md     checklist form of the protocol's
                                     analysis plan (protocol governs)
      OSF_SUBMISSION_INSTRUCTIONS.md exact steps the author must do
                                     himself to register on OSF
      PLACEHOLDER_INVENTORY.md       every bracketed placeholder in the
                                     preregistration, with who fills it
      PLACEHOLDER_INVENTORY.json     same inventory, machine-readable
      docs/PREREGISTRATION.md        the draft protocol, verbatim
      docs/HONESTY.md                claim rules the protocol cites
      docs/MODEL_CARD.md
      docs/DATASET_CARD.md
      results/frozen_config.json     frozen configuration (verified
                                     against results/SHA256SUMS)
      results/SHA256SUMS             repo hash manifest, verbatim

Honesty properties:

  * Building this package registers nothing. The bundle is not a
    preregistration until the placeholders are filled, ethics approval
    exists, and the completed bundle is timestamped in an external
    registry (OSF / Zenodo / RFC 3161 / OpenTimestamps) before the
    first fresh participant is recorded. See
    docs/PREREGISTRATION_PACKAGE.md. This script uploads nothing,
    creates no account, and contacts no network service.
  * While bracketed placeholders remain, MANIFEST.json records
    ``registration_ready: false`` and the build prints a warning.
    ``--strict`` refuses to build at all in that state; use it for
    the bundle that will actually be registered.
  * ``results/frozen_config.json`` is verified against
    ``results/SHA256SUMS`` before packaging; a mismatch or a missing
    required file aborts the build and writes nothing.
  * Output inside the repository must be git-ignored (default
    ``dist/preregistration/``; ``dist/`` is in .gitignore). An
    unignored in-repo output directory is refused. Nothing is ever
    staged or committed by this script.
  * Deterministic: sorted entries, mtime/uid/gid zeroed, fixed modes,
    gzip header mtime 0 and no stored filename, no build timestamps
    anywhere in the generated files. Same inputs (and same git HEAD)
    produce a byte-identical tarball; build twice and compare the
    SHA-256 to prove it.

Stdlib only.
"""
import argparse
import gzip
import hashlib
import io
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOP_DIR = "myogenesis-preregistration-v1.0"
ASSET_NAME = TOP_DIR + ".tar.gz"

PREREG_REL = "docs/PREREGISTRATION.md"
CONFIG_REL = "results/frozen_config.json"
REPO_SUMS_REL = "results/SHA256SUMS"
# Repo files copied verbatim into the bundle, repo-relative paths kept
# so cross-references between the documents still resolve.
SOURCE_RELS = [
    PREREG_REL,
    "docs/HONESTY.md",
    "docs/MODEL_CARD.md",
    "docs/DATASET_CARD.md",
    CONFIG_REL,
    REPO_SUMS_REL,
]

# A bracketed span counts as a placeholder when it asks to be filled
# in. Markdown links ([text](url)), channel/participant lists
# ([2, 3, 6]) and confidence intervals ([+0.09, +0.46]) never match.
_PLACEHOLDER_MARKERS = ("fill in", "todo", "tbd", "placeholder", "xxx")
_BRACKET_RE = re.compile(r"\[([^\]]*)\]", re.DOTALL)
_HEADING_RE = re.compile(r"^#{1,6}\s+.*$", re.MULTILINE)
_VERSION_RE = re.compile(r"DRAFT\s+(v[0-9]+(?:\.[0-9]+)*)", re.IGNORECASE)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git(root, *args):
    try:
        out = subprocess.run(["git", "-C", str(root), *args],
                             capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _check_out_dir(root, out_dir):
    """Refuse an in-repo output dir that git would not ignore."""
    root = Path(root).resolve()
    out_dir = Path(out_dir).resolve()
    try:
        rel = out_dir.relative_to(root)
    except ValueError:
        return  # outside the repo: fine
    if _git(root, "check-ignore", "-q", str(rel / ASSET_NAME)) is not None:
        return  # git says ignored (exit 0; stdout is empty string)
    # git unavailable or path not ignored: only dist/ is known-ignored.
    if rel.parts and rel.parts[0] == "dist" and \
            _git(root, "rev-parse", "HEAD") is None:
        return
    raise SystemExit(
        f"refusing to write the preregistration package to unignored "
        f"in-repo path {rel}/ -- the bundle must not be committed. "
        f"Use dist/preregistration/ (git-ignored) or a directory "
        f"outside the repo."
    )


def _owner_for(placeholder_text, context):
    """Who must fill this placeholder, from its text + preceding prose.

    Deterministic keyword rules, most specific first. The default is
    the author: an unrecognised placeholder is still his to fill, and
    the inventory says so rather than leaving the owner blank.
    """
    hay = (placeholder_text + " " + context).lower()
    rules = [
        (("ethics committee",),
         "Revo, from the institutional ethics committee "
         "(committee name and approval number are issued by the "
         "committee; approval must exist before registration)"),
        (("population/source", "recruit from"),
         "Revo, with supervisor / recruiting institution "
         "(recruitment population and source)"),
        (("device instructions",),
         "Revo, with the device/lab owner "
         "(from the EMG/glove device instructions for use)"),
        (("session length",),
         "Revo (session operator; measured/estimated session duration "
         "for the consent form)"),
        (("amount/terms", "compensation"),
         "Revo, with funder/institution (compensation amount and terms)"),
        (("roles", "access limited"),
         "Revo, with the data manager (who may access the code key "
         "and consent forms)"),
        (("storage location", "retention period", "applicable law"),
         "Revo, with the institution (data-protection: storage "
         "location, retention period, applicable law)"),
        (("funding", "conflicts of interest", "author contributions"),
         "Revo, with co-authors/funder (funding, conflicts of "
         "interest, author contributions)"),
        (("device", "glove", "kinematics"),
         "Revo, with the lab/device owner (kinematics device and its "
         "calibration)"),
    ]
    for keywords, owner in rules:
        if any(k in hay for k in keywords):
            return owner
    return "Revo (author)"


def extract_placeholders(text):
    """Every bracketed placeholder in the preregistration text.

    Returns a list of dicts in document order: 1-based index, the
    bracket contents with whitespace normalised, start/end line
    numbers (1-based), the nearest preceding markdown heading, up to
    ~140 characters of preceding prose as context, and who fills it.
    """
    headings = [(m.start(), m.group(0).lstrip("# ").strip())
                for m in _HEADING_RE.finditer(text)]
    placeholders = []
    for m in _BRACKET_RE.finditer(text):
        inner = " ".join(m.group(1).split())
        if not any(marker in inner.lower()
                   for marker in _PLACEHOLDER_MARKERS):
            continue
        context = " ".join(text[max(0, m.start() - 200):m.start()].split())
        # Keep only the tail of the preceding prose, from the last
        # clause/list boundary, so the context identifies this item
        # (and not the previous placeholder). ". " is not a boundary
        # here: abbreviations like "e.g." would cut real context.
        cut = max(context.rfind(sep) for sep in ("; ", ": ", " - "))
        # Ignore a boundary right before the bracket ("...: [fill
        # in]"): the identifying prose is before that colon.
        if cut >= 0 and len(context) - cut > 8:
            context = context[cut + 2:]
        context = context[-140:].strip(" -*")
        section = ""
        for pos, title in headings:
            if pos < m.start():
                section = title
            else:
                break
        placeholders.append({
            "index": len(placeholders) + 1,
            "text": inner,
            "line_start": text.count("\n", 0, m.start()) + 1,
            "line_end": text.count("\n", 0, m.end()) + 1,
            "section": section,
            "context_before": context,
            "who_fills": _owner_for(inner, context),
        })
    return placeholders


def _placeholder_inventory_md(placeholders, version):
    lines = [
        "# Placeholder inventory",
        "",
        f"Generated by `scripts/package_preregistration.py` from "
        f"`docs/PREREGISTRATION.md` ({version}) by scanning for "
        "bracketed spans that ask to be filled in. Markdown links, "
        "channel/participant lists and confidence intervals are not "
        "placeholders and are not listed.",
        "",
    ]
    if placeholders:
        lines += [
            f"**{len(placeholders)} placeholder(s) remain. The protocol "
            "is not registrable as a preregistration until every one "
            "is filled in** (and ethics approval is in place; see the "
            "protocol's status paragraph). Rebuild with `--strict` "
            "for the bundle that will actually be registered: strict "
            "mode refuses to build while any placeholder remains.",
            "",
            "| # | Line(s) | Section | Placeholder | Context | Who fills it |",
            "|---|---|---|---|---|---|",
        ]
        for p in placeholders:
            span = (str(p["line_start"]) if p["line_start"] == p["line_end"]
                    else f"{p['line_start']}-{p['line_end']}")
            lines.append(
                f"| {p['index']} | {span} | {p['section']} | "
                f"`[{p['text']}]` | ...{p['context_before']} | "
                f"{p['who_fills']} |")
        lines.append("")
    else:
        lines += [
            "**No bracketed placeholders remain.** That alone does not "
            "make this a preregistration: ethics approval and an "
            "external registry timestamp before the first fresh "
            "participant is recorded are still required.",
            "",
        ]
    lines += [
        "## Non-bracketed preconditions (not counted above)",
        "",
        "These carry no brackets in the protocol but must also be "
        "closed before registration/recruitment, per the protocol "
        "itself:",
        "",
        "- [ ] Institutional ethics approval in place, matching the "
        "filled-in protocol (Section 11).",
        "- [ ] Amplitude-unit equivalence established by bench "
        "calibration, or same device/settings confirmed "
        "(Section 4.3). Do not recruit without it.",
        "- [ ] Frozen ridge weights archived where a third party can "
        "verify their hashes (release bundle / DOI archive), not "
        "only hashed locally (Section 3).",
        "- [ ] Every Section 3 hash recomputed at registration time; "
        "any change logged in the amendment log (Section 13).",
        "- [ ] GRU freeze completed and timestamped before "
        "recruitment opens, or H4 stays exploratory (Section 4.2).",
        "- [ ] Analysis/QC code written and tested before unblinding, "
        "its SHA-256 and environment recorded in the amendment log "
        "(Section 7).",
        "",
    ]
    return "\n".join(lines)


_ANALYSIS_CHECKLIST = """\
# Analysis-plan checklist

Checklist form of the analysis plan in `docs/PREREGISTRATION.md`
(Sections 7-13), for use at analysis time. This is a derived summary:
**if this checklist and the protocol ever disagree, the protocol
governs.** Nothing here adds, removes, or softens a protocol rule.

## Before recruitment opens

- [ ] Every bracketed placeholder filled (see PLACEHOLDER_INVENTORY.md).
- [ ] Ethics approval in place; consent form matches the protocol.
- [ ] Completed bundle timestamped in an external registry; DOI /
      registry timestamp recorded in the amendment log (Section 13).
- [ ] Amplitude-unit equivalence shown by bench calibration within
      +/-5%, conversion recorded; or same device/settings (4.3).
- [ ] GRU freeze done and timestamped if H4 is to be confirmatory;
      otherwise H4 is exploratory for the whole study (4.2).

## Blinding and freeze (Section 7)

- [ ] Data manager (not the analyst) holds the participant code key.
- [ ] QC exclusions applied by predeclared numeric rules, by someone
      without access to per-participant errors, before unblinding.
- [ ] Analysis code written/tested pre-unblinding on synthetic and/or
      development data only; its SHA-256, environment, and resampling
      seed 20261222 recorded in the amendment log.
- [ ] Model outputs labelled A/B until the primary table is locked.
- [ ] No interim looks at MAE by condition, participant, or subgroup.

## Sample size and stopping (Sections 8, 12)

- [ ] Target 40 evaluable; recruit at most 48 consented; stop at
      40 evaluable / 48 consented / 12 months, whichever first.
- [ ] Below 32 evaluable: pilot framing, estimates and CIs only,
      no confirmatory claim whatever the point estimates show.
- [ ] No efficacy/futility interim analysis; no optional stopping.

## Evaluability (Section 10, applied blind)

- [ ] Evaluable = >= 22 of 26 ADLs usable in session 1, same valid
      window set for both channel conditions within participant.
- [ ] Per ADL: <= 5% clipped EMG samples on any channel; no flatlined
      channel (frozen variance floor); <= 1% missing/NaN primary-joint
      kinematics; sync uncertainty <= 10 ms; segmentation present.
- [ ] Every exclusion logged with its rule; none based on error size.

## Endpoints and verdict (Section 9, gatekeeping order)

- [ ] Primary MAE per participant: 8 primary joints, all valid
      windows (200 ms trailing, 50 ms stride, 100 ms lag); group
      summaries are macro-averages over participants; paired
      differences computed per participant first.
- [ ] H1: D = MAE(ridge 3 ch) - MAE(ridge 7 ch); passes iff upper
      bound of the two-sided 95% CI for mean D is < +0.50 degrees.
- [ ] H2 (gatekept): G7 = MAE(median pose) - MAE(ridge 7 ch);
      passes iff lower 95% CI bound > 0.
- [ ] H3 (gatekept): G3 = MAE(median pose) - MAE(ridge 3 ch);
      passes iff lower 95% CI bound > 0.
- [ ] Success iff H1+H2+H3 all pass; failure if H2 or H3 fails or
      the CI for D lies entirely above +0.50; otherwise inconclusive,
      reported as inconclusive.
- [ ] Secondary endpoints reported with CIs only (GRU family
      confirmatory only if the 4.2 freeze gate was met, Holm within
      family; per-joint/per-ADL tables; session-2 re-donning effect;
      causal-target sensitivity). Negative R^2 retained; joints at or
      below baseline named. Persistence is an oracle reference only.

## Inference (Section 10)

- [ ] Primary: paired t-based two-sided 95% CIs for mean D, G7, G3.
- [ ] Sensitivities: participant bootstrap percentile CIs (20,000
      resamples, seed 20261222) and Wilcoxon signed-rank; report both
      if they disagree with the primary on a pass/fail boundary
      (t-based rule decides the verdict; describe as borderline).
- [ ] Fixed-sequence gatekeeping H1 -> H2 -> H3; confirmatory
      testing stops at the first failure.
- [ ] No imputation. ADL-macro-averaged MAE sensitivity alongside
      the primary window-pooled MAE.
- [ ] No simulated/synthetic/borrowed participants in any result;
      null and negative results reported with equal prominence.

## Reporting (Section 13)

- [ ] Participant flow (consented -> recorded -> evaluable, with
      exclusion rules), per-participant D/G7/G3 (coded IDs),
      per-joint table vs median pose, untouched-data statement
      (Section 2), amplitude calibration record, HONESTY.md
      limitations.
- [ ] Headline numbers name the fresh cohort, session, and task set;
      never "generalises to hand movement". No real-time, latency,
      prosthetic, or clinical claim.
- [ ] Amendments dated, justified, re-timestamped, appended to the
      log; post-unblinding amendments cannot change endpoints,
      margins, exclusions, or verdict rules.
"""

_OSF_INSTRUCTIONS = """\
# OSF submission instructions (author must do these himself)

Registering this preregistration is a personal, account-bound act:
the OSF account, the registration, and the declarations in it must be
Revo's own. No script or assistant can or should do this for him, and
nothing in this package has been uploaded anywhere.

**Uploading files to an OSF project is not registration.** Project
storage is mutable. Only a submitted OSF *registration* freezes a
timestamped, read-only snapshot and mints a registration DOI.

## Before touching OSF

1. Fill in every placeholder in `docs/PREREGISTRATION.md`
   (PLACEHOLDER_INVENTORY.md lists each one and who fills it) and
   confirm institutional ethics approval is in place and matches.
2. Recompute the Section 3 hashes; log any change in the amendment
   log (Section 13). Archive the frozen weights where a third party
   can verify them (Section 3).
3. Rebuild the package in strict mode and keep the output:
   `python3 scripts/package_preregistration.py --strict`
   Strict mode refuses to build while placeholders remain.
4. Verify the bundle: `sha256sum -c myogenesis-preregistration-v1.0.tar.gz.sha256`,
   then extract it and run `sha256sum -c SHA256SUMS` inside.
   Note the tarball SHA-256; it is what the registry timestamp will
   ultimately vouch for.

## On OSF (osf.io), in order

5. Create/sign in to **your own** OSF account (institutional email
   preferred; link ORCID if you have one). Verify the email address.
6. Create a new OSF project for the study (keep it private for now).
   Add any co-authors/contributors who must be on the record, with
   the right permissions, *before* registering: contributor changes
   after registration are constrained.
7. Upload to the project storage: the `.tar.gz` bundle, its
   `.sha256` sidecar, and an unpacked copy of `PREREGISTRATION.md`
   (so the protocol text is readable without extracting anything).
8. From the project, start a **new registration** (Registrations ->
   New registration). Choose the preregistration template that fits
   (e.g. the OSF Preregistration template; an open-ended registration
   is the fallback if the template cannot express the protocol --
   in that case attach the full protocol file and say so in the
   form). Complete every field from the protocol itself: title,
   authors, description/abstract, hypotheses, methods, analysis
   plan; attach the bundle files where the form asks for materials.
   Do not paste numbers from memory; copy from the protocol.
9. Choose visibility deliberately:
   - **Public immediately**: anyone can verify the timestamp and
     contents from day one. This is the strongest form.
   - **Embargo** (OSF allows embargoing a registration, up to
     4 years, and ending the embargo early): the registration is
     still timestamped at submission, but nobody outside the
     contributors can verify its contents until release. Embargo
     protects against scooping; it weakens public verifiability
     until it lifts. Pick one knowingly and note the embargo end
     date if you embargo.
10. Review the registration draft end to end (it becomes read-only),
    then submit/register it. OSF freezes the snapshot, records the
    registration timestamp, and mints a registration DOI
    (of the form 10.17605/OSF.IO/XXXXX; this is distinct from any
    project DOI).
11. Immediately record in the protocol amendment log (Section 13)
    and in the repository: registration DOI, registration URL,
    timestamp (with timezone), visibility/embargo end date, and the
    bundle SHA-256. Download the registered files back from OSF and
    confirm the downloaded bundle's SHA-256 matches the sidecar;
    a mismatch means the wrong file was registered.
12. **Do not record the first fresh participant before the
    registration timestamp exists.** Recruitment material may be
    prepared, but the timestamp must precede data collection for
    this to be a preregistration at all.

## After registration

- Amendments before unblinding: use OSF's registration update
  mechanism with a written justification, so the amendment gets its
  own timestamped version; mirror it in the Section 13 log. Never
  silently edit the protocol text.
- If the registration was embargoed, calendar the embargo end and
  make it public no later than reporting results.
- Report the DOI in any paper/report of the study, with the
  Section 2 untouched-data statement.
"""


def _readme_package_md(version, placeholders, git_commit):
    status = (
        f"**Status: DRAFT ({version}), NOT REGISTERED, "
        f"{len(placeholders)} placeholder(s) remaining -- not "
        "registrable as a preregistration until they are filled.**"
        if placeholders else
        f"**Status: {version}, placeholders filled, but still NOT "
        "REGISTERED until timestamped in an external registry.**")
    return f"""\
# MyoGenesis preregistration package

{status}

This bundle packages `docs/PREREGISTRATION.md` with the frozen
configuration, the repo hash manifest, and the claim/model/dataset
cards it cites, so the exact bytes can be frozen in an external
registry (OSF, Zenodo, RFC 3161, OpenTimestamps -- see
`docs/PREREGISTRATION_PACKAGE.md` in the repository for an honest
comparison of those routes).

**This package alone is not a preregistration and proves nothing
about timing.** A file on disk, committed or not, has no independent
timestamp. It becomes a preregistration only when (1) every
placeholder is filled, (2) institutional ethics approval is in
place, and (3) the completed bundle is timestamped in an external
registry **before the first fresh participant is recorded**.

Git commit at packaging: `{git_commit or "unknown (not a git checkout)"}`

## Contents

- `docs/PREREGISTRATION.md` -- the protocol, verbatim.
- `docs/HONESTY.md`, `docs/MODEL_CARD.md`, `docs/DATASET_CARD.md` --
  claim rules and cards the protocol cites.
- `results/frozen_config.json` -- frozen configuration, verified
  against `results/SHA256SUMS` at packaging time.
- `results/SHA256SUMS` -- repo hash manifest (code, results, frozen
  weights), verbatim.
- `ANALYSIS_PLAN_CHECKLIST.md` -- checklist form of the analysis
  plan; the protocol governs on any disagreement.
- `PLACEHOLDER_INVENTORY.md` / `.json` -- every bracketed
  placeholder and who fills it, plus non-bracketed preconditions.
- `OSF_SUBMISSION_INSTRUCTIONS.md` -- exact steps the author must
  do himself to register on OSF. Nothing has been uploaded.
- `MANIFEST.json` -- git commit, placeholder count, registration
  readiness, and the SHA-256 of every other file in this bundle.
- `SHA256SUMS` -- SHA-256 of every other file in this bundle,
  `MANIFEST.json` included (GNU format).

## Verify

    sha256sum -c myogenesis-preregistration-v1.0.tar.gz.sha256
    tar xzf myogenesis-preregistration-v1.0.tar.gz
    cd myogenesis-preregistration-v1.0 && sha256sum -c SHA256SUMS

## Rebuild (deterministic)

    python3 scripts/package_preregistration.py           # draft ok
    python3 scripts/package_preregistration.py --strict  # registration

Same inputs and same git HEAD produce a byte-identical tarball;
build twice and compare SHA-256 values to prove it.
"""


def _verify_config_against_repo_sums(root):
    """Refuse to package a frozen config the repo manifest disowns."""
    sums_path = root / REPO_SUMS_REL
    entries = {}
    for lineno, line in enumerate(
            sums_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64})  (\S.*)", line)
        if not m:
            raise SystemExit(
                f"{REPO_SUMS_REL} line {lineno} malformed: {line!r}")
        entries[m.group(2)] = m.group(1)
    if CONFIG_REL not in entries:
        raise SystemExit(
            f"{CONFIG_REL} has no entry in {REPO_SUMS_REL}; refusing")
    actual = sha256_file(root / CONFIG_REL)
    if actual != entries[CONFIG_REL]:
        raise SystemExit(
            f"checksum mismatch for {CONFIG_REL}: manifest "
            f"{entries[CONFIG_REL]} actual {actual}; refusing to "
            f"package an unverified frozen configuration")


def build(root=ROOT, out_dir=None, strict=False):
    """Build the package. Returns dict with paths, hash, size,
    contents, placeholder inventory and registration readiness.
    Raises SystemExit on any verification failure; writes nothing
    in that case."""
    root = Path(root)
    out_dir = Path(out_dir) if out_dir else root / "dist" / "preregistration"
    _check_out_dir(root, out_dir)

    blobs = {}
    for rel in SOURCE_RELS:
        src = root / rel
        if not src.is_file():
            raise SystemExit(f"missing required file: {rel}")
        blobs[rel] = src.read_bytes()
    _verify_config_against_repo_sums(root)

    prereg_text = blobs[PREREG_REL].decode("utf-8")
    version_match = _VERSION_RE.search(prereg_text)
    version = version_match.group(1) if version_match else "unversioned"
    placeholders = extract_placeholders(prereg_text)
    if strict and placeholders:
        listing = "; ".join(
            f"line {p['line_start']}: [{p['text']}]" for p in placeholders)
        raise SystemExit(
            f"strict mode: {len(placeholders)} placeholder(s) remain "
            f"in {PREREG_REL} ({listing}); fill them before building "
            f"the bundle to register")

    head = _git(root, "rev-parse", "HEAD")
    dirty = _git(root, "status", "--porcelain", "--", *SOURCE_RELS)

    blobs["ANALYSIS_PLAN_CHECKLIST.md"] = _ANALYSIS_CHECKLIST.encode("utf-8")
    blobs["OSF_SUBMISSION_INSTRUCTIONS.md"] = _OSF_INSTRUCTIONS.encode("utf-8")
    blobs["PLACEHOLDER_INVENTORY.md"] = _placeholder_inventory_md(
        placeholders, version).encode("utf-8")
    inventory_doc = {
        "source": PREREG_REL,
        "protocol_version": version,
        "placeholder_count": len(placeholders),
        "placeholders": placeholders,
        "note": ("Bracketed placeholders only. Non-bracketed "
                 "preconditions (ethics approval, amplitude-unit "
                 "calibration, weights archive, GRU freeze gate, "
                 "analysis-code freeze) are listed in "
                 "PLACEHOLDER_INVENTORY.md and are not counted here."),
    }
    blobs["PLACEHOLDER_INVENTORY.json"] = (
        json.dumps(inventory_doc, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    blobs["README_PACKAGE.md"] = _readme_package_md(
        version, placeholders, head).encode("utf-8")

    manifest_doc = {
        "package": ASSET_NAME,
        "contents": ("preregistration protocol + frozen config + repo "
                     "hash manifest + honesty/model/dataset cards + "
                     "analysis-plan checklist + placeholder inventory "
                     "+ OSF submission instructions"),
        "protocol_version": version,
        "git_commit": head,
        "git_source_dirty": bool(dirty) if dirty is not None else None,
        "placeholder_count": len(placeholders),
        "registration_ready": not placeholders,
        "registered": False,
        "registration_note": (
            "This package is NOT registered and NOT a preregistration "
            "by itself. It becomes one only when placeholders are "
            "filled, ethics approval is in place, and the completed "
            "bundle is timestamped in an external registry (OSF / "
            "Zenodo / RFC 3161 / OpenTimestamps) before the first "
            "fresh participant is recorded. See "
            "OSF_SUBMISSION_INSTRUCTIONS.md and "
            "docs/PREREGISTRATION_PACKAGE.md in the repository."),
        # Every included file except MANIFEST.json itself (a file
        # cannot contain its own hash); SHA256SUMS covers
        # MANIFEST.json, so every file is hashed somewhere.
        "files": {rel: {"sha256": sha256_bytes(blobs[rel]),
                        "bytes": len(blobs[rel])}
                  for rel in sorted(blobs)},
        "verify": ("sha256sum -c " + ASSET_NAME + ".sha256, then "
                   "inside the extracted directory: "
                   "sha256sum -c SHA256SUMS"),
    }
    blobs["MANIFEST.json"] = (
        json.dumps(manifest_doc, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    blobs["SHA256SUMS"] = "".join(
        f"{sha256_bytes(blobs[rel])}  {rel}\n"
        for rel in sorted(blobs)).encode("utf-8")

    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w",
                      format=tarfile.USTAR_FORMAT) as tar:
        for rel in sorted(blobs):
            data = blobs[rel]
            info = tarfile.TarInfo(f"{TOP_DIR}/{rel}")
            info.size = len(data)
            info.mtime = 0
            info.mode = 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(data))
    gz_buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=gz_buf,
                       compresslevel=9, mtime=0) as gz:
        gz.write(tar_buf.getvalue())
    asset_bytes = gz_buf.getvalue()
    asset_sha = sha256_bytes(asset_bytes)

    out_dir.mkdir(parents=True, exist_ok=True)
    asset_path = out_dir / ASSET_NAME
    sidecar_path = out_dir / (ASSET_NAME + ".sha256")
    asset_path.write_bytes(asset_bytes)
    sidecar_path.write_text(f"{asset_sha}  {ASSET_NAME}\n", encoding="utf-8")
    return {"asset": str(asset_path), "sidecar": str(sidecar_path),
            "sha256": asset_sha, "bytes": len(asset_bytes),
            "contents": sorted(blobs), "placeholders": placeholders,
            "placeholder_count": len(placeholders),
            "registration_ready": not placeholders,
            "protocol_version": version, "git_commit": head}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--out", default=None,
                    help="output directory (default: "
                         "<root>/dist/preregistration, git-ignored)")
    ap.add_argument("--strict", action="store_true",
                    help="refuse to build while bracketed placeholders "
                         "remain in docs/PREREGISTRATION.md (use for "
                         "the bundle that will actually be registered)")
    args = ap.parse_args(argv)
    result = build(root=Path(args.root), out_dir=args.out,
                   strict=args.strict)
    print(f"asset:   {result['asset']} ({result['bytes']} bytes)")
    print(f"sha256:  {result['sha256']}")
    print(f"sidecar: {result['sidecar']}")
    print(f"git_commit: {result['git_commit']}")
    print(f"placeholders: {result['placeholder_count']}")
    if result["placeholder_count"]:
        print("WARNING: placeholders remain; this bundle is a draft "
              "package, NOT registrable as a preregistration yet. "
              "See PLACEHOLDER_INVENTORY.md inside the bundle; "
              "rebuild with --strict once they are filled.")
    print("NOT REGISTERED: building this package uploads nothing. "
          "Registration is the author's own external step "
          "(OSF_SUBMISSION_INSTRUCTIONS.md in the bundle).")
    print("contents:")
    for rel in result["contents"]:
        print(f"  {TOP_DIR}/{rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
