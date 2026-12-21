# Preregistration package and external timestamp routes

`docs/PREREGISTRATION.md` is a draft protocol for validating
MyoGenesis on fresh participants. This document explains the
packaging script that bundles it for external timestamping, and the
routes by which that bundle can acquire a timestamp a third party
can verify.

**The package alone is not registered, and building it registers
nothing.** A tarball on disk — committed to git or not — has no
independent timestamp: commit dates are author-controlled, and a
local file can be edited and rebuilt at any time. The protocol
becomes a preregistration only when (1) every bracketed placeholder
is filled in, (2) institutional ethics approval is in place, and
(3) the completed bundle is timestamped in an external registry
**before the first fresh participant is recorded**. Nothing has
been uploaded, registered, or timestamped externally as of this
writing, and no account has been created for that purpose. The
external step is the author's own (see
`OSF_SUBMISSION_INSTRUCTIONS.md` inside the bundle).

## Building the package

```sh
python3 scripts/package_preregistration.py            # draft package
python3 scripts/package_preregistration.py --strict   # registration build
```

Output (git-ignored, never commit it):

```text
dist/preregistration/myogenesis-preregistration-v1.0.tar.gz
dist/preregistration/myogenesis-preregistration-v1.0.tar.gz.sha256
```

The builder is deterministic: sorted entries, zeroed
mtime/uid/gid, fixed modes, gzip header mtime 0, and no build
timestamps in any generated file. Same inputs and same git HEAD
produce a byte-identical tarball; build twice and compare the
SHA-256 to prove it. It refuses to write to an unignored in-repo
path, refuses a `results/frozen_config.json` whose hash disagrees
with `results/SHA256SUMS`, and in `--strict` mode refuses to build
while bracketed placeholders remain in the protocol.

Bundle contents (single top-level directory):

| File | What it is |
|---|---|
| `README_PACKAGE.md` | Status (draft / not registered), contents, verify steps |
| `MANIFEST.json` | Git commit, placeholder count, registration readiness, SHA-256 + size of every other file |
| `SHA256SUMS` | SHA-256 of every other file, `MANIFEST.json` included (GNU format) |
| `docs/PREREGISTRATION.md` | The protocol, verbatim |
| `docs/HONESTY.md`, `docs/MODEL_CARD.md`, `docs/DATASET_CARD.md` | Claim rules and cards the protocol cites |
| `results/frozen_config.json` | Frozen configuration, verified against the repo manifest at packaging time |
| `results/SHA256SUMS` | Repo hash manifest (code, results, frozen weights), verbatim |
| `ANALYSIS_PLAN_CHECKLIST.md` | Checklist form of the analysis plan; the protocol governs on any disagreement |
| `PLACEHOLDER_INVENTORY.md` / `.json` | Every bracketed placeholder with line, section, context, and who fills it; plus non-bracketed preconditions |
| `OSF_SUBMISSION_INSTRUCTIONS.md` | Exact steps the author must do himself to register on OSF |

`MANIFEST.json` cannot contain its own hash, so it covers every
other file and the bundle `SHA256SUMS` covers `MANIFEST.json`;
every file is hashed somewhere. Verify with:

```sh
sha256sum -c myogenesis-preregistration-v1.0.tar.gz.sha256
tar xzf myogenesis-preregistration-v1.0.tar.gz
cd myogenesis-preregistration-v1.0 && sha256sum -c SHA256SUMS
```

## What an external timestamp does and does not prove

Any route below proves, at most: *these exact bytes existed at or
before time T, in a record the author cannot quietly rewrite.*
That is the property a preregistration needs, and it is all it
needs from the registry.

No route proves that the protocol is good, that ethics approval
exists, that the placeholders were filled sensibly, or that no
fresh data were collected before T. Those rest on the ethics
record, the protocol text itself, and the author's honesty
(`HONESTY.md`). A timestamp applied to a draft with placeholders
still in it timestamps a draft; it does not retroactively become
a preregistration when the placeholders are later filled. Fill
first, rebuild with `--strict`, then timestamp.

## Routes compared

### OSF registration (recommended primary route)

The Open Science Framework is built for exactly this. A submitted
OSF *registration* freezes a read-only snapshot of the project and
its files, records the registration timestamp, and mints a
registration DOI (form `10.17605/OSF.IO/XXXXX`). It can be public
immediately or embargoed (up to 4 years, endable early): an
embargoed registration is still timestamped at submission, but its
contents are not publicly verifiable until the embargo lifts, so
embargo trades verifiability-now for protection against scooping.
Amendments go through OSF's registration-update mechanism and get
their own timestamped version, which matches the protocol's
amendment log (Section 13).

Caveats, stated plainly:

- Uploading files to OSF project storage is **not** registration;
  project files are mutable. Only the submitted registration
  freezes anything.
- The account and the registration must be the author's own; this
  cannot be delegated to a script or an assistant.
- OSF is a third-party service: availability, terms, and embargo
  mechanics are theirs. The DOI and the downloaded-back copy
  (hash-checked against the sidecar) are the durable record.

Exact steps: `OSF_SUBMISSION_INSTRUCTIONS.md` in the bundle.

### Zenodo (DOI archive; good companion, weaker as the registry)

Zenodo mints a DOI per published record/version and preserves the
files; a new version gets a new DOI linked to the concept DOI.
That makes it a solid home for the frozen-weights release bundle
(which the protocol, Section 3, requires to be archived where a
third party can verify its hashes) and a reasonable second archive
of the preregistration bundle itself. Records can be restricted,
but restricted access has the same verifiability trade-off as an
OSF embargo, without OSF's preregistration-specific structure
(templates, amendment versions, registry semantics). Zenodo
proves the bytes existed at deposit time; calling a Zenodo deposit
"the preregistration" is defensible only if the deposit is public
(or its restriction is lifted before results are reported) and the
DOI is cited as such. OSF remains the cleaner primary record.

### RFC 3161 trusted timestamping (proof of existence, no registry)

A Time-Stamp Authority (TSA) returns a signed token binding the
bundle's SHA-256 to a time. Anyone with the token, the TSA's
certificate chain, and the bundle can verify it offline
(e.g. `openssl ts -verify`). Strengths: no account with a research
registry, works on the hash alone (the protocol text itself need
not be disclosed), and it is independent of OSF/Zenodo. Weaknesses:
it proves existence of a hash, not of a readable protocol — the
bundle must still be preserved and later revealed for the proof to
mean anything; trust rests on the TSA and on keeping the token and
chain intact for years; and there is no DOI, no public record, and
no amendment mechanism. Reasonable as a belt-and-braces second
timestamp over the exact tarball hash, not as the only record.

### OpenTimestamps (Bitcoin-anchored proof of existence)

OpenTimestamps aggregates hashes into a Merkle tree anchored in a
Bitcoin block; the `.ots` proof plus the bundle lets anyone verify
the hash existed by that block's time. It is free and needs no
account or trusted authority. Caveats: the proof is only as
precise as block timing (hours, not seconds — adequate here, since
the requirement is "before the first participant", not a photo
finish); a fresh proof must be *upgraded* once the anchoring block
confirms, and the upgraded `.ots` file must be preserved alongside
the bundle; verification needs the OpenTimestamps client or a
compatible verifier; and, like RFC 3161, it timestamps a hash, not
a readable, citable registration. Also belt-and-braces, not the
primary record.

### Not sufficient on their own

- A git commit (author-controlled dates; history rewritable).
- A file in this repository, a release asset, or a cloud-drive
  upload (mutable, no independent timestamp semantics).
- Emailing the bundle to oneself or a supervisor (weak,
  non-public, and dependent on the mailbox provider's records).
  Harmless as an extra copy; not a registry.

## Recommended sequence

1. Fill every placeholder (`PLACEHOLDER_INVENTORY.md` in the bundle
   lists each with who fills it); close the non-bracketed
   preconditions (ethics approval, amplitude-unit calibration,
   weights archive, GRU freeze gate if H4 is to be confirmatory).
2. Recompute the protocol Section 3 hashes; log changes in the
   amendment log.
3. `python3 scripts/package_preregistration.py --strict`; verify
   the sidecar and the in-bundle `SHA256SUMS`.
4. Register on OSF following the bundled instructions; public
   immediately unless there is a concrete reason to embargo.
   Optionally also archive the frozen weights (and the bundle) on
   Zenodo for a DOI, and/or take an RFC 3161 / OpenTimestamps proof
   over the tarball SHA-256 as an independent second timestamp.
5. Record the registration DOI, URL, timestamp, visibility, and
   bundle SHA-256 in the protocol amendment log and the repository;
   download the registered bundle back and hash-check it.
6. Only then record the first fresh participant.
