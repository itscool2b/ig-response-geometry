"""Build curated research drafts from committed blobs or an explicit local snapshot.

The default preserves identified notices. An explicit private anonymous
candidate mode proposes the own-author attribution only for local review and
never represents external distribution approval. Third-party notices remain
intact. Private files, unresolved-rights images and model binaries are excluded.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate_template_provenance import validate_template_bytes
from scripts.review_route import load_review_url, review_binding


ENTRYPOINTS = (
    "analysis/revision/__init__.py", "analysis/revision/analyze.py", "analysis/revision/verify.py", "audit.py",
    "collect_contexts.py", "per_step_ig.py", "paired_comparison.py",
    "faithfulness.py", "sanity.py", "baseline_sensitivity.py", "displacement.py",
    "encode_task_lang.py", "generate_overlays.py", "make_annotations.py",
    "ig_resnet.py", "ig_vit.py", "ig_tinyllama.py",
    "scripts/prepare_models.py", "scripts/runtime_probe.py", "scripts/run_workflow.py",
    "scripts/validate_rdt_numerics.py", "scripts/validate_downstream_precision.py",
    "scripts/validate_gradient_repeatability.py", "scripts/validate_fp32_probe.py",
    "scripts/run_numerical_queue.py", "scripts/run_probe_queue.py",
    # This runner is also opened by path for implementation hashing and runpy;
    # static import discovery cannot establish that dependency.
    "scripts/run_weight_arrangement_control.py",
    "scripts/audit_numerical_cohort.py", "scripts/build_revision_assets.py", "scripts/build_paper.py",
    "scripts/validate_template_provenance.py",
)
PENDING_ADDITIONS = (
    "scripts/review_route.py",
    "scripts/nhsjs_audit_displays.py",
    "paired_study_analysis.py", "scripts/calibrate_paired_intervals.py",
    "analysis/revision/response_geometry_theory.py",
    "analysis/revision/response_geometry_theory.md",
    "analysis/revision/nested_grid_aliasing.py",
    "analysis/revision/examples/nested_grid_aliasing.json",
    "tests/test_paired_study_analysis.py", "tests/test_calibrate_paired_intervals.py",
    "tests/test_response_geometry_theory.py",
)
DOCUMENTS = (
    "LICENSE", "NOTICE", "README.md", "requirements.txt", "requirements-cpu-lock.txt",
    "requirements-gpu.txt", "configs/base_170m.yaml", "analysis/revision/README.md",
    "data/README.md", "data/README-historical-2026-09-30.md",
    "docs/integrated_gradients.md", "docs/per_step_ig.md", "docs/ig_rdt.md",
    "docs/ig_resnet.md", "docs/ig_vit.md", "docs/ig_tinyllama.md", "docs/runtime_verification.md",
    "docs/legacy_workflows.md", "docs/cpu_reproduction.md", "docs/preprint_status.md", "scripts/build_paper.md", "paper/arxiv_abstract.txt",
    "scripts/setup_runtime.sh", "scripts/run_full_pass.sh", "scripts/run_faithfulness.sh",
    "scripts/run_sanity.sh", "scripts/run_displacement.sh", "scripts/run_overlays.sh",
    "paper/paper.tex", "paper/appendix_aliasing.tex", "paper/references.bib", "paper/tmlr.sty", "paper/tmlr.bst",
    "paper/tmlr-LICENSE", "paper/tmlr-source.json",
)
# NHSJS revision R1 (2026-10-23): the CPU revision analyses, the GPU campaign code and its protocols.
# Each is packaged when present, so earlier commits still package exactly as before. Like this packager,
# the reviewer-archive and regeneration-code builders are repository packaging tools and are not packaged.
REVISION_R1_PREFIXES = ("analysis/completeness_audit/", "analysis/language_groups/", "analysis/revision_gpu/",
                        "docs/nhsjs-revision/protocols/", "docs/nhsjs-revision/regeneration/")
REVISION_R1_FILES = (
    "revision_numerics.py", "ig_quadrature.py", "scripts/regenerate_result.py", "scripts/capture_identity.py",
    "scripts/launch_strict.py", "scripts/prepare_pinned_models.py", "scripts/build_regeneration_kit.py",
    "scripts/make_revision_protocol.py", "scripts/build_m8_overlay.py", "scripts/build_deploy_archive.py",
    "scripts/revision_pod.sh",
    "scripts/build_nhsjs_revision_assets.py",
    # The archived historical kernel that the worker's verify gate and its tests compare against.
    "docs/tmlr-readiness/archives/active-originals/2026-10-01-stable-base/integrated_gradients.py.historical",
)
R1_DISPLAY_NAMES = ("r1_design", "r1_saved_geometry", "r1_success_tasks", "r1_methods", "r1_numerics", "r1_tail_geometry", "r1_offline_numerics")
R1_PRESENTATION_FILES = (
    "paper/supplementary_derivations.tex", "paper/figures_revision/r1_lineage.json",
) + tuple(f"paper/figures_revision/{name}.{extension}" for name in R1_DISPLAY_NAMES
          for extension in ("pdf", "png")) + tuple(f"paper/tables_revision/{name}.tex" for name in
          ("r1_experiments", "r1_identities", "r1_saved_summary", "r1_methods_summary",
           "r1_all_methods", "r1_calibration", "r1_diagnostics", "r1_success_summary", "r1_stability", "r1_estimators",
           "r1_interval_sensitivity"))
T5_TOKENIZER = "analysis/language_groups/vendor/spiece.model"
OMITTED_TESTS = frozenset({"tests/test_legacy_workflows.py", "tests/test_paper_packaging.py",
    "tests/test_review_route.py",
    "tests/test_paper_packaging_paths.py", "tests/test_research_supplement.py",
    "tests/test_approved_assembly.py", "tests/test_reviewer_packaging.py"})
# The private anonymous candidate omits these identity-bearing members, each reviewed by name; the
# identified package keeps them. The Online Word exporter carries the author block, so its test goes too.
ANONYMOUS_OMITTED = ("CITATION.cff", "docs/preprint_status.md", "paper/README.md",
    "docs/manuscript_revision/README.md", "docs/manuscript_revision/final_local_verification.md",
    "docs/manuscript_revision/final_v5_checklist.md", "docs/manuscript_revision/revision_checklist.md",
    "scripts/export_online_docx.py", "tests/test_online_docx.py")
# Terms the anonymous candidate must also lack: the parts of the author's name and the word for the
# identified deposit records. Further terms are private. They come from a term file outside this
# source (load_private_terms), so that this list names nothing that is not public anyway.
ANONYMOUS_TOKENS = ("arjun", "bajpai", "zenodo")
# Fixed location of the private term file, relative to the repository root. The public repository
# does not carry it: an anonymous scan there uses the terms above and says that no file was used.
PRIVATE_TERMS_FILE = "docs/nhsjs-revision/anonymous_scan_terms.txt"
# Reviewed forms of the root guide's identity statements. Every substitution of one form must apply
# exactly once; the earlier form is kept so earlier commits still package as before.
README_IDENTITY_FORMS = (
    ((r"^The sole current author is [^\n]*\n", ""), (r"^`CITATION\.cff` identifies [^\n]*\n", "")),
    ((r"\[(October 4, 2026 polished snapshot|October 4 submitted snapshot)\]\(https://github\.com/[^)\s]*\)", r"\1"),
     (r"^The sole author is [^.\n]*\. ", ""),
     (r"^The identified 19-page (?:submitted )?preprint was published [^\n]*\n\r?\n", ""),
     (r"^The earlier Zenodo versions [^\n]*\n\r?\n", ""),
     (r"^`CITATION\.cff` retains [^\n]*\n\r?\n", ""),
     (r"^The current \[Zenodo preprint\]\([^)\s]*\) is licensed under \[[^\]\n]*\]\([^)\s]*\)\. ", "")),
    ((r"\[(October 4, 2026 polished snapshot|October 4 submitted snapshot)\]\(https://github\.com/[^)\s]*\)", r"\1"),
     (r"^The sole author is [^.\n]*\. ", ""),
     (r"^The identified 19-page (?:submitted )?preprint was published [^\n]*\n\r?\n", ""),
     (r"^<!-- zenodo-v4-status:begin -->\r?\n[^\n]*\n<!-- zenodo-v4-status:end -->\r?\n\r?\n", ""),
     (r"^The earlier Zenodo versions [^\n]*\n\r?\n", ""),
     (r"^`CITATION\.cff` describes [^\n]*\n\r?\n", ""),
     (r"^The Zenodo preprint, in every version under DOI \[[^\]\n]*\]\([^)\s]*\), is licensed under \[[^\]\n]*\]\([^)\s]*\)\. ", "")),
)
OUTPUT_PREFIX = "analysis/revision/results/2026-09-30-v2/"
RESULT_FILES = ("diagnostics.json", "duplicate_population_sensitivity.json", "duplicates.json",
    "population_membership.json.gz", "provenance.json", "random_order_counterexample.json",
    "raw_line_ledger.csv.gz", "reconciliation.json", "results.csv", "solver_endpoint_sensitivity.json", "summary.json")
PAPER_ASSETS = tuple("paper/tables_revision/" + name + ".tex" for name in
    ("baseline", "budget", "completeness", "faithfulness", "macros", "oneb", "rescore", "sanity", "variants", "numerical_roster", "numerical_diagnostics", "paired_rescoring", "episode_influence")) + (
    "paper/figures_revision/lineage.json", "paper/figures_revision/response_geometry.pdf",
    "paper/figures_revision/response_geometry.png", "paper/figures_revision/solver_endpoint.pdf",
    "paper/figures_revision/solver_endpoint.png")
REVISION_FILES = (
    "paper/nhsjs.bst", "paper/tables_revision/revision_facts.tex", "paper/tables_revision/paired_results.tex",
    "CITATION.cff", "paper/README.md", "paper/ijcai26.sty", "paper/named.bst", "scripts/export_online_docx.py",
    "docs/manuscript_revision/README.md", "docs/manuscript_revision/claim_map.md",
    "docs/manuscript_revision/factual_corrections.md", "docs/manuscript_revision/template_contract.md",
    "docs/manuscript_revision/final_local_verification.md",
    "docs/manuscript_revision/final_semantic_audit.md",
    "docs/manuscript_revision/revision_checklist.md",
    "docs/manuscript_revision/round3_checklist.md",
    "docs/manuscript_revision/final_v5_checklist.md",
    "docs/manuscript_revision/exact_edits_checklist.md",
    "analysis/manuscript_revision/__init__.py", "analysis/manuscript_revision/report.py",
    "analysis/manuscript_revision/figures.py", "analysis/manuscript_revision/README.md",
) + tuple(f"paper/figures_revision/{name}.{extension}" for name in
          ("pipeline", "response_mechanism", "paired_effects", "analytic_toys", "numerical_diagnostics")
          for extension in ("pdf", "png"))
RIGHTS_EXCLUDED = frozenset({"image.jpg", "output/ig_resnet50.png", "output/ig_vit.png", "output/ig_llava.png"})
IDENTIFIERS = ("arjun bajpai", "arjunbajpai2009", "itscool2b",
               "the-readout-not-the-denoiser-repo", "ig-response-geometry", "22133507")
MACHINE_PATH = re.compile(r"[A-Za-z]:[\\/](?:Users|workspace)[\\/]|/(?:home|root|workspace)/|~[/\\]", re.I)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def member_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*", name):
        raise ValueError("Expected a normalized relative POSIX member name")
    if any(part in {".", ".."} for part in name.split("/")):
        raise ValueError("Dot path components are forbidden")
    return name


def git(root, *arguments):
    return subprocess.run(["git", "-C", str(root), *arguments], check=True, stdout=subprocess.PIPE).stdout


def snapshot(root, revision):
    commit = git(root, "rev-parse", "--verify", revision + "^{commit}").decode().strip()
    entries = git(root, "ls-tree", "-r", "-z", commit).split(b"\0")
    blobs = {}
    for entry in entries:
        if not entry:
            continue
        info, raw_name = entry.split(b"\t", 1)
        mode, kind, oid = info.split()
        # Private repositories also track notes with spaces and other non-export
        # names. Inventory them without exporting them. Every selected member is
        # still checked by read()/working_file() before any package is created.
        name = raw_name.decode("utf-8")
        # A curated package never dereferences a Git symlink or submodule.
        if mode not in {b"100644", b"100755"} or kind != b"blob":
            continue
        blobs[name] = (mode.decode(), oid.decode())
    return commit, blobs


def working_file(root, name):
    """Read one regular, contained file without following aliases or junctions."""
    root = Path(root).resolve()
    path = root / member_name(name)
    current = root
    for part in Path(name).parts:
        current = current / part
        if current.is_symlink() or (hasattr(current, "is_junction") and current.is_junction()):
            raise ValueError("Working-copy aliases are not package inputs: " + name)
    if not path.resolve().is_relative_to(root) or not path.is_file():
        raise ValueError("Required regular working-copy file is missing: " + name)
    return path.read_bytes()


def working_snapshot(root, revision="HEAD"):
    """Add only reviewed new paths to the tracked inventory; never sweep a tree."""
    root = Path(root).resolve()
    commit, index = snapshot(root, revision)
    candidates = set(ENTRYPOINTS) | set(DOCUMENTS) | set(PAPER_ASSETS) | set(PENDING_ADDITIONS) | set(REVISION_FILES) | \
        set(REVISION_R1_FILES) | set(R1_PRESENTATION_FILES)
    for prefix in REVISION_R1_PREFIXES:
        if (root / prefix).is_dir():
            candidates.update(path.relative_to(root).as_posix() for path in (root / prefix).rglob("*")
                              if path.is_file() and "__pycache__" not in path.parts)
    reporting = root / "analysis/manuscript_revision"
    if reporting.is_dir():
        candidates.update(path.relative_to(root).as_posix() for path in reporting.rglob("*")
                          if path.is_file() and path.suffix in {".py", ".md", ".json", ".csv"}
                          and "__pycache__" not in path.parts)
    candidates.update(path.relative_to(root).as_posix() for path in (root / "tests").glob("test_*.py"))
    for name in candidates:
        if (root / name).is_file():
            index.setdefault(member_name(name), ("100644", None))
    return commit, index


def import_dependencies(path, data, available):
    tree = ast.parse(data.decode("utf-8"), filename=path)
    local, external = set(), set()
    parent = path.split("/")[:-1]
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                prefix = parent[:len(parent) - node.level + 1]
                base = ".".join([*prefix, base]).strip(".")
            names = [base] + [base + "." + item.name for item in node.names if item.name != "*"]
        else:
            continue
        found = False
        for module in names:
            stem = module.replace(".", "/")
            for candidate in (stem + ".py", stem + "/__init__.py"):
                if candidate in available:
                    local.add(candidate)
                    found = True
        if names and not found:
            top = names[0].split(".")[0]
            if top and top not in sys.stdlib_module_names and top != "__future__":
                external.add(top)
    return local, external


def audit_tokens(values):
    if not isinstance(values, (list, tuple)) or any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("Additional audit tokens must be a list of nonempty strings")
    return tuple(sorted(set(value.strip().lower() for value in values)))


def load_private_terms(root, path=None):
    """Extra terms for anonymous scans, and one sentence for the report that says where they came from.

    The term file holds one term per line; text after "#" is a comment. A path that is given must
    exist. Without a path, the fixed private location under root is read when it is there.
    """
    source = Path(path) if path is not None else Path(root) / PRIVATE_TERMS_FILE
    if not source.is_file():
        if path is not None:
            raise ValueError("Private term file not found")
        return (), "no private term file used"
    lines = (line.split("#", 1)[0].strip() for line in source.read_text(encoding="utf-8").splitlines())
    terms = audit_tokens([line for line in lines if line])
    return terms, f"private term file used: {len(terms)} term{'' if len(terms) == 1 else 's'}"


def privacy_findings(contents, extra_identifiers=()):
    identifiers = (*IDENTIFIERS, *audit_tokens(extra_identifiers))
    result = []
    for name, data in sorted(contents.items()):
        if name.endswith(".gz"):
            data = gzip.decompress(data)
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            # PDF metadata needs its separate existing manuscript asset review.
            result.append(dict(path=name, category="binary_requires_format_review"))
            continue
        lower = text.lower()
        hits = [value for value in identifiers if value in lower]
        if hits:
            result.append(dict(path=name, category="identifying_text", identifiers=hits))
        lines = [i for i, line in enumerate(text.splitlines(), 1) if MACHINE_PATH.search(line)]
        if lines:
            result.append(dict(path=name, category="machine_path_or_portable_example", lines=lines))
    return result


def collect(root, revision, extra_identifiers=(), *, working_copy=False):
    extra_identifiers = audit_tokens(extra_identifiers)
    commit, index = working_snapshot(root, revision) if working_copy else snapshot(root, revision)
    cache = {}
    def read(name):
        member_name(name)
        if name not in index:
            raise ValueError("Required file absent from source snapshot: " + name)
        if name not in cache:
            cache[name] = working_file(root, name) if working_copy else git(root, "cat-file", "blob", index[name][1])
        return cache[name]
    manifest_path = "analysis/revision/input_manifest.json"
    manifest = json.loads(read(manifest_path))
    if working_copy and index[manifest_path][1] is not None:
        baseline_manifest = json.loads(git(root, "cat-file", "blob", index[manifest_path][1]))
        if manifest != baseline_manifest:
            raise ValueError("The immutable historical input manifest differs from the base commit")
    selected = set(ENTRYPOINTS) | set(DOCUMENTS) | set(PAPER_ASSETS) | {manifest_path}
    selected.update(p for p in index if p.startswith("analysis/numerical_case/"))
    selected.update(p for p in index if p.startswith("analysis/paired_rescoring/"))
    selected.update(p for p in index if p.startswith(REVISION_R1_PREFIXES) or p in REVISION_R1_FILES)
    if b"\\bibliographystyle{nhsjs}" in read("paper/paper.tex"):
        selected.update(REVISION_FILES)
        # Require the complete current presentation when the manuscript uses it;
        # older snapshots keep their existing, separately pinned presentation.
        if active_manuscript_lineage(read("paper/paper.tex")).endswith("/r1_lineage.json"):
            selected.update(R1_PRESENTATION_FILES)
            selected.add("scripts/build_nhsjs_revision_assets.py")
        selected.update(p for p in index if p.startswith("analysis/manuscript_revision/")
                        and p.endswith((".py", ".md", ".json", ".csv")))
    selected.update(OUTPUT_PREFIX + name for name in RESULT_FILES)
    selected.update(p for p in index if p.startswith("tests/") and p.endswith(".py") and p not in OMITTED_TESTS)
    selected.update(p for p in PENDING_ADDITIONS if p in index)
    raw_input_representations = {}
    for item in manifest["files"]:
        path = member_name(item["path"])
        if not path.startswith("data/") or not path.endswith(".jsonl") or path in selected:
            raise ValueError("Unexpected or repeated raw input path")
        raw = read(path)
        representation = "canonical"
        if digest(raw) != item["sha256"]:
            # Match the frozen loader's exact, separately declared Windows
            # checkout variant. Never normalize or replace exported bytes.
            if (digest(raw) != item.get("git_crlf_checkout_sha256")
                    or digest(raw.replace(b"\r\n", b"\n")) != item["sha256"]):
                raise ValueError("Raw input differs from immutable analysis manifest: " + path)
            representation = "declared_git_crlf_checkout"
        raw_input_representations[path] = representation
        selected.add(path)
    dependencies, external = {}, set()
    queue = sorted(selected)
    while queue:
        name = queue.pop()
        data = read(name)
        if name.endswith(".py"):
            local, thirdparty = import_dependencies(name, data, index)
            dependencies[name] = sorted(local)
            external.update(thirdparty)
            for dependency in sorted(local - selected):
                selected.add(dependency)
                queue.append(dependency)
    if selected & RIGHTS_EXCLUDED or any(p.startswith(("legacy/", "notebooks/", "out/", "output/")) for p in selected):
        raise ValueError("Curated scope contains a historical or rights-excluded artifact")
    contents = {name: read(name) for name in sorted(selected)}
    if working_copy:
        frozen_prefixes = (OUTPUT_PREFIX, "analysis/paired_rescoring/results/",
                           "analysis/paired_rescoring/influence_results/", "analysis/numerical_case/2026-10-01-v1/inputs/",
                           "analysis/numerical_case/2026-10-01-v1/outputs/")
        for name, data in contents.items():
            if name.startswith(frozen_prefixes) and index[name][1] is not None:
                if data != git(root, "cat-file", "blob", index[name][1]):
                    raise ValueError("Frozen scientific artifact differs from the base commit: " + name)
    provenance = json.loads(contents[OUTPUT_PREFIX + "provenance.json"])
    for name, expected in provenance["artifacts_sha256"].items():
        if digest(contents[OUTPUT_PREFIX + member_name(name)]) != expected:
            raise ValueError("Canonical analysis artifact hash mismatch: " + name)
    if working_copy:
        changed = [name for name, data in contents.items() if working_file(root, name) != data]
        if changed:
            raise ValueError("Working copy changed while its snapshot was captured: " + ", ".join(changed))
    hashes = {name: digest(data) for name, data in sorted(contents.items())}
    return contents, dict(commit=commit, scope="identified_working_draft_not_submission",
        source_kind="working_copy_snapshot" if working_copy else "committed_git_blobs",
        snapshot_sha256=digest(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()),
        raw_inputs=len(manifest["files"]), raw_input_representations=raw_input_representations,
        import_dependencies=dependencies,
        external_import_roots=sorted(external),
        pending_uncommitted_additions=[p for p in PENDING_ADDITIONS if p not in index],
        additional_audit_tokens_sha256=digest(json.dumps(extra_identifiers,separators=(",", ":")).encode()),
        additional_audit_token_count=len(extra_identifiers),
        privacy_findings=privacy_findings(contents, extra_identifiers),
        excluded_tracked_paths=sorted(set(index)-selected),
        source_members={name:dict(sha256=digest(data),bytes=len(data),mode=index[name][0],
                                 **({"base_git_blob": index[name][1]} if working_copy else {"git_blob": index[name][1]}))
                        for name,data in contents.items()})


GUIDE = """# Identified research supplement working draft

This package preserves the identified author license and third-party notices.
The exact pinned TMLR files retain the upstream repository Apache-2.0 license
and the bibliography header's LPPL-1.0-or-later notice. Neither overrides the
other by assertion here; see paper/tmlr-source.json and paper/tmlr-LICENSE.
It is not an anonymous submission. No model weights, private audit material,
historical photograph, old notebook, or old rendered attribution is included.

Start with README.md and analysis/revision/README.md. The complete immutable
99-file JSONL inventory and canonical v2 analysis outputs are supplied. Run:

    python -m pip install -r requirements.txt
    python -m analysis.revision.verify analysis/revision/results/2026-09-30-v2
    python -m analysis.revision.analyze --output runs/reproduction --draws 10000 --seed 0
    python -m analysis.revision.verify runs/reproduction

The ten scientific and population artifacts should reproduce byte-for-byte;
provenance.json records the actual environment and checkout representation.
scripts/build_revision_assets.py is the preserved October 3 reporting workflow.
It overwrites files in place, so run it only in a separate fresh extraction.

Runtime code and targeted tests are supplied, with separate GPU requirements.
External upstream source, weights, simulator assets, and newly encoded language
inputs must be acquired under their respective terms. See README.md for the
pinned upstream revision and bounded engineering example. No scientific budget
or future experiment is authorized by this package. The numerical case reproduces
saved diagnostics from a frozen partial snapshot; no production setting is approved.
Prospective comparisons are deferred and their broader claims are excluded.
See analysis/numerical_case/README.md for the CPU reproducer and evidence limits.

Additional CPU evidence is documented in analysis/paired_rescoring/README.md:

    python -m analysis.paired_rescoring.analyze --output runs/paired-rescoring
    python -m analysis.paired_rescoring.influence --output runs/episode-influence
    python -m analysis.paired_rescoring.influence --verify runs/episode-influence

The aliasing toy and manuscript asset regeneration require the full
CPU environment with torch2.14.1+cpu, beyond the minimal requirements.txt:

    python -m analysis.revision.nested_grid_aliasing --output runs/aliasing.json

The paired analysis retains all eight cases and reports conditional episode
intervals. The separate exploratory influence artifact retains all 240 whole-
episode omissions without changing the untrimmed primary results. Its ranges
are not confidence intervals. The toy separates exact IG from perturbation
scores and does not establish RDT efficacy or explain actual-model failures.
All these additions leave canonical v2 intact. See docs/cpu_reproduction.md
for the explicit fresh Windows CPU installation route, including wheel index.

Historical legacy executables and their tests are intentionally omitted. Tests
in this package concern retained code. Archive-only documentation links may
refer to the full repository and do not authorize absent legacy workflows.
"""


ANONYMOUS_GUIDE = """# Private anonymous research supplement candidate

This is a local review candidate, unapproved for external distribution or
submission. Its proposed own-author copyright attribution is pending review;
MIT permission/disclaimer terms and all third-party notices are preserved.
The exact pinned TMLR files retain the upstream repository Apache-2.0 license
and the bibliography header's LPPL-1.0-or-later notice. Neither overrides the
other by assertion here; see paper/tmlr-source.json and paper/tmlr-LICENSE.

The package contains the complete 99-file historical JSONL input inventory,
strict retrospective analysis, canonical numerical results, current runtime,
tests, and candidate manuscript sources. It contains no original photograph,
old photo overlays, private notes, model weights or newly collected model bank.

CPU reproduction (Python 3.12):

    python -m pip install -r requirements.txt
    python -m analysis.revision.verify analysis/revision/results/2026-09-30-v2
    python -m analysis.revision.analyze --output runs/reproduction --draws 10000 --seed 0
    python -m analysis.revision.verify runs/reproduction

See analysis/revision/README.md for estimands and historical identity limits.
The ten scientific/population artifacts should reproduce byte-for-byte;
provenance.json records the actual execution environment and checkout bytes.
scripts/build_revision_assets.py is the preserved October 3 reporting workflow.
It overwrites files in place, so run it only in a separate fresh copy. Its
manuscript lineage binds this anonymous candidate.

The full recorded CPU environment is requirements-cpu-lock.txt; GPU dependencies
are separate in requirements-gpu.txt. External RDT source must be the official
revision cd79363a1387e8f81c7724d070ef7e45fd23150f. See docs/ig_rdt.md and
docs/per_step_ig.md. Model weights, simulator assets and language embeddings
must be separately acquired under their original terms and exact identities.
No numerical budget or prospective experiment is selected by this package.

Exported code is committed Git-blob bytes. A modern saved model run checks exact
source hashes and may require its separate frozen source bytes, including line
endings. This candidate includes no such model bank and claims no replay match.
The included CPU demonstrations establish bounded execution only, not accuracy
or GPU validation. The included numerical case reproduces a frozen partial audit
and selected saved tensors; it does not repeat model evaluation or approve a
production setting. Prospective comparisons and their broader claims are deferred.
See analysis/numerical_case/README.md. Technical validation of this exact archive
is recorded in the accompanying local verification. Human submission review
remains open.
The additional paired response analysis uses the minimal saved-data environment:

    python -m analysis.paired_rescoring.analyze --output runs/paired-rescoring
    python -m analysis.paired_rescoring.influence --output runs/episode-influence
    python -m analysis.paired_rescoring.influence --verify runs/episode-influence

The aliasing toy and manuscript asset regeneration require the full
CPU environment with torch2.14.1+cpu, beyond the minimal requirements.txt:

    python -m analysis.revision.nested_grid_aliasing --output runs/aliasing.json

requirements-cpu-lock.txt records package versions. docs/cpu_reproduction.md
supplies the explicit CPU-wheel index and installation procedure checked in
a new isolated Windows x86-64 Python3.12.14 environment. No new Linux or TeX
installation is implied. The influence ranges describe all 240 whole-episode
omissions; they are exploratory diagnostics, not confidence intervals or a
replacement for the original paired results.

See analysis/paired_rescoring/README.md for all cases, endpoint rules and interval
limitations. These additions do not approve a production budget or ranking method.
Archive-only links may refer to omitted historical files.
"""


REVISION_R1_GUIDE = """
NHSJS revision R1 additions. Four saved-record CPU analyses regenerate in a
fresh extraction with the full CPU environment. Each writes a new directory:

    python -m analysis.completeness_audit --output runs/completeness-audit
    python -m analysis.paired_rescoring.oneb_success --output runs/oneb-success
    python -m analysis.paired_rescoring.extra_tasks --output runs/extra-tasks
    python -m analysis.paired_rescoring.residual_geometry --output runs/residual-geometry

Check each with --verify (for example python -m analysis.completeness_audit
--verify runs/completeness-audit) and compare it with the committed directory
under that analysis's results/ folder. completeness_audit records one artifact
as platform dependent. analysis.language_groups regenerates only with the
source repository's git history and the Month 8 language inputs, which are not
included; its --verify checks the committed results here. The GPU campaign code
is revision_numerics.py and ig_quadrature.py, its protocols and analysis plan
are in docs/nhsjs-revision/protocols/r1/, the registered analysis and results
in analysis/revision_gpu/v1/, and the fresh-machine regeneration check in
docs/nhsjs-revision/regeneration/. The GPU phase records are not included;
they are in the separate reviewer archive.
"""


def anonymous_readme(text):
    """Remove the reviewed identity statements of one README form; anything else fails."""
    for form in README_IDENTITY_FORMS:
        result, counts = text, []
        for pattern, replacement in form:
            result, count = re.subn(pattern, replacement, result, flags=re.M)
            counts.append(count)
        if all(count == 1 for count in counts):
            return result
    raise ValueError("Root guide identity paragraphs differ from the reviewed transformation")


ZLIB_HEADER = re.compile(rb"(?=[\x08\x18\x28\x38\x48\x58\x68\x78][\x00-\xff])", re.S)


def zlib_streams(data):
    """Every zlib stream in data, found at any offset with a valid header: PDF objects, PNG chunks."""
    view, streams = memoryview(data), []
    for match in ZLIB_HEADER.finditer(data):
        cmf, flg = data[match.start()], data[match.start() + 1]
        if (cmf << 8 | flg) % 31 or flg & 0x20:
            continue
        try:
            stream = zlib.decompressobj().decompress(view[match.start():], 1 << 26)
        except zlib.error:
            continue
        if stream:
            streams.append(stream)
    return streams


def pdf_reader_available():
    try:
        import fitz  # noqa: F401 (PyMuPDF)
    except ImportError:
        return False
    return True


def pdf_text(data):
    """The drawn text and metadata of a PDF, when PyMuPDF is installed; None when it is not."""
    if not pdf_reader_available():
        return None
    import fitz
    try:
        with fitz.open(stream=data, filetype="pdf") as document:
            return ("\n".join(page.get_text() for page in document) + json.dumps(document.metadata)).encode()
    except Exception as error:  # an unreadable PDF cannot be cleared, so it stops the scan
        raise ValueError(f"PDF that the identity scan cannot read ({error})") from error


def identity_views(data, depth=0):
    """Byte views of a member in which identifying text can hide: the raw bytes and the bytes without
    NULs (UTF-16 text); the decompressed content of gzip data and of compressed zip members (stored
    members are already in the raw bytes); every zlib stream of other binary data (PDF objects, PNG
    text chunks); and a PDF's drawn text, which embedded TrueType fonts keep only as glyph ids."""
    views = [data, data.replace(b"\x00", b"")]
    if depth > 3:
        return views
    if data.startswith(b"\x1f\x8b"):
        return views + identity_views(gzip.decompress(data), depth + 1)
    if data.startswith(b"PK\x03\x04"):
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for info in archive.infolist():
                views.append(info.filename.encode())
                if info.compress_type != zipfile.ZIP_STORED:
                    views += identity_views(archive.read(info), depth + 1)
        return views
    if data.startswith(b"%PDF"):
        text = pdf_text(data)
        views += [text] if text is not None else []
    elif not data.startswith(b"\x89PNG"):
        try:
            data.decode("utf-8")
            return views
        except UnicodeDecodeError:
            pass
    return views + zlib_streams(data)


def identity_hits(name, data, tokens):
    """The tokens found in a member's path or in any of its views."""
    try:
        views = [name.encode().lower()] + [view.lower() for view in identity_views(data)]
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error
    return sorted(token for token in tokens if any(token.encode() in view for view in views))


def active_manuscript_lineage(source):
    """Select the reviewed display lineage from the manuscript's actual references."""
    text = source.decode("utf-8")
    if any(re.search(r"\\includegraphics(?:\[[^\]]*\])?\{figures_revision/" + name + r"\.pdf\}", text)
           for name in R1_DISPLAY_NAMES):
        return "paper/figures_revision/r1_lineage.json"
    return "paper/figures_revision/lineage.json"


def current_presentation(contents):
    """Keep current document dependencies and displays, plus template notices."""
    from scripts import package_paper_sources as source_package
    source=source_package.selected_source(contents['paper/paper.tex'].decode('utf-8'),anonymous=True)
    keep={'paper/paper.tex',*('paper/'+name for name in source_package.BASE_FILES),
          'paper/ijcai26.sty','paper/named.bst'}
    pending=[('paper/paper.tex',source,True,False)];visited=set()
    if r'\bibliographystyle{nhsjs}' in source and 'paper/supplementary_derivations.tex' in contents:
        pending.append(('paper/supplementary_derivations.tex',contents['paper/supplementary_derivations.tex'].decode('utf-8'),True,True))
    while pending:
        name,text,top,supplement=pending.pop()
        if name in visited:continue
        visited.add(name);keep.add(name)
        for relative in source_package.manuscript_dependencies(text,top_level=top,supplement=supplement):
            dependency='paper/'+relative
            if dependency not in contents:raise ValueError('Current manuscript dependency is absent: '+dependency)
            keep.add(dependency)
            if dependency.endswith('.tex'):
                pending.append((dependency,contents[dependency].decode('utf-8'),False,False))
    lineage_path=active_manuscript_lineage(contents['paper/paper.tex'])
    if lineage_path in contents:
        lineage=json.loads(contents[lineage_path]);keep.add(lineage_path)
        keep.update(name for name in lineage.get('outputs_sha256',{}) if name.startswith('paper/'))
        obsolete={name for name in lineage.get('manuscript_inputs_sha256',{}) if name.startswith('paper/')}-keep
        if obsolete:raise ValueError('Unused manuscript fragments remain bound in the current lineage: '+str(sorted(obsolete)))
    omitted=sorted(name for name in contents if name.startswith('paper/') and name not in keep)
    return {name:data for name,data in contents.items() if name not in omitted},omitted


def anonymous_candidate(contents, extra_identifiers, *, authorized_review=False, review_route=None,
                        private_terms=()):
    """Create a marked local proposal; never mutate or relicense canonical files."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from scripts import package_paper_sources
    transformed = {name: data for name, data in contents.items() if name not in ANONYMOUS_OMITTED}
    if authorized_review:
        transformed = {name: data for name, data in transformed.items()
                       if not name.startswith('docs/manuscript_revision/')
                       and name not in {'paper/arxiv_abstract.txt', 'scripts/build_paper.md'}}
    omitted = sorted(set(contents) - set(transformed))
    for name, data in sorted(transformed.items()):
        if not name.endswith(".py"):
            continue
        try:
            local = import_dependencies(name, data, contents)[0]
        except SyntaxError:  # collect() parses every packaged module, so only fixtures reach this
            continue
        if local & set(omitted):
            raise ValueError("A packaged module imports a member the anonymous candidate omits: " + name)
    old_notice = b"Copyright (c) 2026 Arjun Bajpai"
    if transformed["LICENSE"].count(old_notice) != 1:
        raise ValueError("Own-author license notice differs from the reviewed candidate proposal")
    transformed["LICENSE"] = transformed["LICENSE"].replace(old_notice, b"Copyright (c) 2026 Anonymous author")
    # Keep the exact frozen runtime recipes/model revisions, removing only the
    # reviewed identity/deposit statements. New identity syntax fails below.
    readme = (review_readme(contents['paper/paper.tex'].decode('utf-8')) if authorized_review else
              anonymous_readme(contents["README.md"].decode("utf-8")))
    banner = ("PRIVATE ANONYMOUS CANDIDATE. Unapproved for external distribution or submission.\n"
              "The proposed own-author notice is for local review only; third-party notices remain intact.\n"
              "See SUPPLEMENT_README.md for scope and source-byte replay limitations.\n\n")
    if authorized_review:
        banner = ""
    transformed["README.md"] = (banner + readme).encode()
    transformed["paper/paper.tex"] = package_paper_sources.anonymous_source(
        contents["paper/paper.tex"].decode("utf-8"), review_route=review_route).encode()
    if authorized_review and 'NOTICE' in transformed:
        notice = transformed['NOTICE'].decode('utf-8')
        notice = re.sub(r'Existing public Git history is preserved and may contain earlier copies\.\r?\n', '', notice)
        notice = re.sub(r'The root README records the same exception\.\r?\n', '', notice)
        transformed['NOTICE'] = notice.encode('utf-8')
    lineage_path = active_manuscript_lineage(contents["paper/paper.tex"])
    lineage = json.loads(contents[lineage_path])
    if "manuscript_source_sha256" in lineage:
        if lineage["manuscript_source_sha256"] != digest(contents["paper/paper.tex"]):
            raise ValueError("Canonical manuscript lineage differs before transformation")
        lineage["manuscript_source_sha256"] = digest(transformed["paper/paper.tex"])
    manuscript_inputs = lineage.get("manuscript_inputs_sha256", {})
    if "manuscript_source_sha256" not in lineage and "paper/paper.tex" not in manuscript_inputs:
        raise ValueError("Active display lineage does not bind the manuscript source")
    if "paper/paper.tex" in manuscript_inputs:
        if manuscript_inputs["paper/paper.tex"] != digest(contents["paper/paper.tex"]):
            raise ValueError("Canonical manuscript input hash differs before transformation")
        manuscript_inputs["paper/paper.tex"] = digest(transformed["paper/paper.tex"])
    transformed[lineage_path] = (json.dumps(lineage, indent=2)+"\n").encode()
    tokens = audit_tokens([*extra_identifiers, *ANONYMOUS_TOKENS, *private_terms])
    findings = privacy_findings(transformed, tokens)
    for name, data in sorted(transformed.items()):
        hits = identity_hits(name, data, (*IDENTIFIERS, *tokens))
        if hits:
            findings.append(dict(path=name, category="identifying_content", identifiers=hits))
    if any(row["category"] in ("identifying_text", "identifying_content") for row in findings):
        raise ValueError("Known identifying text remains in the private anonymous candidate")
    changes = {name:dict(source_sha256=digest(contents[name]),candidate_sha256=digest(data))
               for name,data in transformed.items() if data != contents[name]}
    required_changes = {"LICENSE", "README.md", "paper/paper.tex", lineage_path}
    allowed_changes = required_changes | ({'NOTICE'} if authorized_review else set())
    if not required_changes <= set(changes) or not set(changes) <= allowed_changes:
        raise ValueError("Anonymous candidate changed an unreviewed source member")
    return transformed, dict(transformations=changes,privacy_findings=findings,
        omitted_members={name: dict(source_sha256=digest(contents[name])) for name in omitted},
        anonymous_token_count=len(tokens), private_term_count=len(audit_tokens(list(private_terms))),
        pdf_drawn_text_scanned=pdf_reader_available(),
        manuscript_transform_sha256=digest(Path(package_paper_sources.__file__).read_bytes()),
        licensing_status=("author_authorized_anonymous_review_copy" if authorized_review else
                          "proposed_review_copy_attribution_not_approved_for_external_distribution"),
        third_party_notices="preserved_exactly",canonical_public_license="unchanged")


def review_readme(source=None):
    from scripts.package_paper_sources import manuscript_summary
    summary = manuscript_summary(source) if source is not None else ''
    return """# Anonymous research supplement

The manuscript source is paper/paper.tex; supplementary material is in
paper/supplementary_derivations.tex. The included input files and recorded
scientific outputs are authenticated by SUPPLEMENT_MANIFEST.json.

""" + summary + """

For CPU saved-record reproduction, install the environment documented in
docs/cpu_reproduction.md and use the analysis-specific README files. The 99
saved JSONL inputs, retained populations and original mean-primary analysis
remain unchanged. The descriptive median reporting layer is separate.

    python -m analysis.revision.verify analysis/revision/results/2026-09-30-v2
    python -m analysis.revision.analyze --output runs/reproduction --draws 10000 --seed 0
    python -m analysis.revision.verify runs/reproduction
    python -m analysis.paired_rescoring.analyze --output runs/paired-rescoring

Regenerate current manuscript displays in a fresh extraction:

    python scripts/build_nhsjs_revision_assets.py
    python scripts/build_paper.py --engine tectonic

Recompute the current retrospective reporting analysis with 10,000 resamples:

    python -m analysis.manuscript_revision.nhsjs_audit_2026_11_01.report --output runs/current-report

The resulting report.json can be compared with the recorded report in
analysis/manuscript_revision/nhsjs_audit_2026_11_01/results/2026-11-01-v1/.

Times New Roman and cached public TeX resources are required. The standalone
supplement compiles with Tectonic. This smaller supplement does not contain the
complete raw model-call tensor bundle. Registered multi-method replay uses the
separate complete data archive and its pinned Linux environment. GPU policy
regeneration additionally requires the recorded models and simulator runtime.

The MIT license and third-party notices are retained, including the TMLR
Apache-2.0 license and bibliography LPPL-1.0-or-later notice.
"""


def build(root, revision, output, extra_identifiers=(), *, private_anonymous_candidate=False,
          working_copy=False, authorized_anonymous_review=False, review_url_file=None, public_release=False,
          private_terms_file=None):
    if private_anonymous_candidate and authorized_anonymous_review:
        raise ValueError("Choose either a private candidate or an author-authorized review copy")
    anonymous = private_anonymous_candidate or authorized_anonymous_review
    if private_terms_file is not None and not anonymous:
        raise ValueError("A private term file applies to anonymous packages only")
    private_terms, private_terms_note = load_private_terms(root, private_terms_file) if anonymous else ((), None)
    if public_release and (anonymous or review_url_file is not None):
        raise ValueError('Public releases cannot receive anonymous review options')
    review = load_review_url(review_url_file)
    if review and not authorized_anonymous_review:
        raise ValueError('A private review route requires an authorized anonymous package')
    if anonymous and Path(output).resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("Private anonymous candidate output must be outside the canonical public repository")
    contents, audit = (collect(root, revision, extra_identifiers, working_copy=True) if working_copy
                       else collect(root, revision, extra_identifiers))
    if authorized_anonymous_review or public_release:
        contents,audit['release_omitted_presentation_members']=current_presentation(contents)
    if public_release:
        omitted = [name for name in contents if name.startswith('docs/manuscript_revision/')
                   or name in ('paper/arxiv_abstract.txt', 'scripts/build_paper.md')]
        audit['release_omitted_members'] = sorted(omitted)
        contents = {name:data for name,data in contents.items() if name not in omitted}
    if anonymous:
        contents, audit["anonymous_candidate"] = anonymous_candidate(contents, extra_identifiers,
            authorized_review=authorized_anonymous_review, review_route=review, private_terms=private_terms)
        audit["anonymous_candidate"]["private_terms"] = private_terms_note
        audit['private_review_route'] = review_binding(review)
    audit["template_provenance"] = validate_template_bytes(contents)
    guide = ANONYMOUS_GUIDE if anonymous else GUIDE
    if authorized_anonymous_review:
        guide = guide.replace("# Private anonymous research supplement candidate", "# Anonymous research supplement for review").replace(
            "This is a local review candidate, unapproved for external distribution or\nsubmission. Its proposed own-author copyright attribution is pending review;",
            "The author authorized this anonymous review copy and its anonymous own-author\ncopyright notice. Canonical public author attribution is unchanged;")
        guide = guide.replace("candidate manuscript sources", "anonymous manuscript sources").replace("this anonymous candidate", "this anonymous review copy")
    contents["SUPPLEMENT_README.md"] = guide.encode()
    if "analysis/manuscript_revision/report.py" in contents:
        contents["SUPPLEMENT_README.md"] += b"""

The manuscript build entry point is the already assembled paper/paper.tex.
This package supports scientific reproduction and compilation of that source.
Compile the current source directly. Historical reconstruction tools and
their preparation records are not required and are not included.

The October 3 reporting layer is analysis/manuscript_revision/. In a separate
fresh extraction, python scripts/build_revision_assets.py --reproduce regenerates
its summaries and October displays in place while checking the frozen evidence.
Current displays come from scripts/build_nhsjs_revision_assets.py.
The current presentation uses a 12-point article layout and nhsjs.bst; the
preserved TMLR files document the historical template and retain their notices.
Build with python scripts/build_paper.py --engine tectonic, or provide its path.
Times New Roman and the public TeX resources must already be available locally.
For first-time TeX setup only, --allow-resource-downloads allows public resource
fetches into Tectonic's cache. It does not upload manuscript files.
Current technical documentation includes the claim map, factual corrections,
template contract, final local verification and scientific meaning audit.
Historical archive paths mentioned in those documents are not build inputs
and are not included. This package does not perform a journal submission.
"""
    if "analysis/revision_gpu/v1/analyze.py" in contents:
        contents["SUPPLEMENT_README.md"] += REVISION_R1_GUIDE.encode()
    if "paper/figures_revision/r1_lineage.json" in contents:
        contents["SUPPLEMENT_README.md"] += b"""

The current main article uses three figures and two tables. Additional results
and derivations are in the supplement. Regenerate the displays with:

    python scripts/build_nhsjs_revision_assets.py

The declared display inputs are in analysis/manuscript_revision/nhsjs_r1/inputs/;
paper/figures_revision/r1_lineage.json binds the active source and every display.
The separate paper/supplementary_derivations.tex contains mathematical
derivations, additional figures and tables. It compiles with the same
Times New Roman/Tectonic environment.

This package carries the revised manuscript. The current large
data archives contain no manuscript text. Their scientific input and result
bytes are unchanged. Keep current document builds in this separate extraction;
do not replace files inside the authenticated complete-archive replay tree.
Use that complete archive and its dedicated lock for registered raw-data replay.
"""
    if working_copy:
        contents["SUPPLEMENT_README.md"] = contents["SUPPLEMENT_README.md"].replace(
            b"Exported code is committed Git-blob bytes.", b"Exported code is an explicit hashed working-copy snapshot.")
        contents["SUPPLEMENT_README.md"] += ("\nSource: exact local working-copy bytes; the recorded commit is a base reference, not the exported source.\n"
            "Snapshot SHA-256: " + audit["snapshot_sha256"] + "\n").encode()
    # This supplements the unchanged embedded notice and also covers the
    # configuration derived from the same pinned upstream project.
    sampler = contents["rdt_sampling.py"].decode("utf-8")
    notice = re.split(r"Original sampler license:\r?\n", sampler, maxsplit=1)[1].split('"""', 1)[0].strip()
    contents["THIRD_PARTY_NOTICES.txt"] = ("rdt_sampling.py and configs/base_170m.yaml derive from the official RDT project.\n"
        "Source: https://github.com/thu-ml/RoboticsDiffusionTransformer/tree/cd79363a1387e8f81c7724d070ef7e45fd23150f\n\n" + notice + "\n").encode()
    if T5_TOKENIZER in contents:
        contents["THIRD_PARTY_NOTICES.txt"] += (
            "\n" + T5_TOKENIZER + " is the SentencePiece model of google/t5-v1_1-xxl at revision\n"
            "3db67ab1af984cf10548a73467f0e5bca2aaaeb2 (https://huggingface.co/google/t5-v1_1-xxl),\n"
            "distributed under the Apache License 2.0 (https://www.apache.org/licenses/LICENSE-2.0).\n").encode()
    if authorized_anonymous_review:
        contents['SUPPLEMENT_README.md'] = review_readme(contents['paper/paper.tex'].decode('utf-8')).encode('utf-8')
    elif public_release:
        contents['SUPPLEMENT_README.md'] = review_readme(contents['paper/paper.tex'].decode('utf-8')).replace(
            '# Anonymous research supplement', '# Research supplement for the current public revision').encode('utf-8')
        contents['README.md'] = contents['SUPPLEMENT_README.md']
    package_manifest = dict(kind=("anonymous_research_supplement_review_copy" if authorized_anonymous_review else
        "private_anonymous_research_supplement_candidate" if anonymous else "identified_research_supplement"),
        status=("public_revision" if public_release else
        "anonymous_review_copy" if authorized_anonymous_review else
        "unapproved_for_external_distribution_or_submission" if anonymous else "working_draft_not_submission"),
        source_kind=audit.get("source_kind", "committed_git_blobs"),
        source_snapshot_sha256=audit.get("snapshot_sha256"),
        **({"omitted_members": sorted(audit["anonymous_candidate"]["omitted_members"])} if anonymous else {}),
        members={p:dict(sha256=digest(b),bytes=len(b)) for p,b in sorted(contents.items())})
    contents["SUPPLEMENT_MANIFEST.json"] = (json.dumps(package_manifest,indent=2)+"\n").encode()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    archive = output / ("research-supplement.zip" if public_release else
        "anonymous-research-supplement.zip" if authorized_anonymous_review else
        "private-anonymous-research-supplement-candidate.zip" if anonymous else "identified-research-supplement-draft.zip")
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=9) as stream:
        for name, data in sorted(contents.items()):
            member_name(name)
            info = zipfile.ZipInfo(name, date_time=(2026,1,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = (0o100755 if name.endswith(".sh") else 0o100644) << 16
            stream.writestr(info,data)
    audit.update(packager_sha256=digest(Path(__file__).read_bytes()),
        distribution_status=("identified_public_revision" if public_release else
            "author_authorized_anonymous_review_copy" if authorized_anonymous_review else
            "not_authorized_private_candidate_only" if anonymous else "identified_working_draft_not_submission"),
        archive=dict(file=archive.name,sha256=digest(archive.read_bytes()),bytes=archive.stat().st_size),
        packaged_members=len(contents),uncompressed_bytes=sum(map(len,contents.values())))
    (output/"packaging-audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    return audit


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path(__file__).resolve().parents[1])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--commit", help="Export the exact files in this Git commit")
    source.add_argument("--working-copy", action="store_true", help="Export current curated files, including reviewed new revision paths, with a byte-hashed snapshot; HEAD is recorded only as the base")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--audit-tokens-file",type=Path,
        help="Optional private JSON list of additional identity tokens. The file is never packaged; findings stay in the external audit.")
    parser.add_argument("--private-terms-file",type=Path,
        help="Optional private term file for the scan of an anonymous package: one term per line, # starts a comment. "
             "The file is never packaged. Without this option the fixed private location is read when it exists.")
    parser.add_argument("--private-anonymous-candidate",action="store_true",
        help="Prepare a private local candidate with proposed own-author attribution. This is not an approved license change or distribution.")
    parser.add_argument("--authorized-anonymous-review", action="store_true",
        help="Use only after the author has authorized an anonymous review copy and its own-author notice. Makes no journal approval claim.")
    parser.add_argument('--review-url-file', type=Path, help='Private anonymous review URL file; not packaged')
    parser.add_argument('--public-release', action='store_true', help='Export identified current revision materials without internal process notes')
    args=parser.parse_args()
    extra_identifiers = audit_tokens(json.loads(args.audit_tokens_file.read_bytes())) if args.audit_tokens_file else ()
    result=build(args.root,args.commit or "HEAD",args.out,extra_identifiers,
                 private_anonymous_candidate=args.private_anonymous_candidate,working_copy=args.working_copy,
                 authorized_anonymous_review=args.authorized_anonymous_review, review_url_file=args.review_url_file,
                 public_release=args.public_release, private_terms_file=args.private_terms_file)
    report = {k:result[k] for k in ("commit","raw_inputs","packaged_members","archive","pending_uncommitted_additions")}
    if "anonymous_candidate" in result:
        report["private_terms"] = result["anonymous_candidate"]["private_terms"]
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
