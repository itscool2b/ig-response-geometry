#!/usr/bin/env python3
"""Build the current research paper and protect the archived historical paper."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zlib

if __package__:
    from .review_route import load_review_url, render_review_route, review_binding
else:
    from review_route import load_review_url, render_review_route, review_binding


def checkout_digests(blob: bytes) -> set[str]:
    """SHA-256 of blob and of its uniform Git LF/CRLF checkout counterpart.

    Lineage records the bytes of the checkout that produced it. A text file can
    differ only by Git's line-ending conversion on another platform, so the
    exact bytes and the uniformly converted counterpart are both accepted.
    Mixed line endings have no counterpart and must match exactly.
    """
    found = {hashlib.sha256(blob).hexdigest()}
    if b"\r" not in blob:
        found.add(hashlib.sha256(blob.replace(b"\n", b"\r\n")).hexdigest())
    elif blob.count(b"\r") == blob.count(b"\r\n") == blob.count(b"\n"):
        found.add(hashlib.sha256(blob.replace(b"\r\n", b"\n")).hexdigest())
    return found


def validate_revision_assets(root: Path) -> None:
    """Reject stale manuscript/display inputs before producing a candidate."""
    # Support both module imports and direct `python scripts/build_paper.py`.
    if __package__:
        from .validate_template_provenance import validate_template_provenance
    else:
        from validate_template_provenance import validate_template_provenance
    validate_template_provenance(root)
    if "{figures_revision/r1_design.pdf}" in (root / "paper/paper.tex").read_text(encoding="utf-8"):
        r1_path = root / "paper/figures_revision/r1_lineage.json"
        if not r1_path.is_file():
            raise RuntimeError("Missing R1 display lineage; run scripts/build_nhsjs_revision_assets.py")
        r1 = json.loads(r1_path.read_text(encoding="utf-8"))
        expected = {**r1["inputs_sha256"], **r1["outputs_sha256"], **r1["manuscript_inputs_sha256"],
                    "scripts/build_nhsjs_revision_assets.py": r1["builder_sha256"]}
        if any(not (root / name).resolve().is_relative_to(root.resolve()) for name in expected):
            raise RuntimeError("R1 display lineage contains a path outside the repository")
        mismatches = [name for name, value in expected.items()
                      if not (root / name).is_file() or value not in checkout_digests((root / name).read_bytes())]
        if mismatches:
            raise RuntimeError("Stale or missing R1 inputs: " + ", ".join(mismatches)
                               + ". Run scripts/build_nhsjs_revision_assets.py")
        return
    registry_path = root / "paper/figures_revision/lineage.json"
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    expected = dict(registry["generated_sha256"])
    expected.update(registry.get("manuscript_inputs_sha256", {}))
    expected.update(registry.get("numerical_case_inputs_sha256", {}))
    expected.update(registry.get("strengthening_inputs_sha256", {}))
    expected.update(registry.get("influence_inputs_sha256", {}))
    expected.update(registry.get("reporting_inputs_sha256", {}))
    if "builder_sha256" in registry:
        expected["scripts/build_revision_assets.py"] = registry["builder_sha256"]
    expected["paper/paper.tex"] = registry["manuscript_source_sha256"]
    if any(not (root / name).resolve().is_relative_to(root.resolve()) for name in expected):
        raise RuntimeError("Manuscript lineage contains a path outside the repository")
    mismatches = [name for name, digest in expected.items()
                  if not (root / name).is_file()
                  or digest not in checkout_digests((root / name).read_bytes())]
    if mismatches:
        raise RuntimeError("Stale or missing manuscript assets: " + ", ".join(mismatches)
                           + ". Run scripts/build_revision_assets.py before compiling.")


class _UnsupportedPdf(Exception):
    """The file is not in the form the text-layer correction understands."""


_PDF_SPACE = b"\x00\t\n\x0c\r "
_SPACE = rb"[\x00\t\n\x0c\r ]"
_OBJECT_HEADER = re.compile(rb"(\d+)" + _SPACE + rb"+(\d+)" + _SPACE + rb"+obj")
_DIRECT_LENGTH = re.compile(rb"/Length" + _SPACE + rb"+(\d+)(?!" + _SPACE + rb"+\d+" + _SPACE + rb"+R)")
_FILE_END = re.compile(rb"startxref" + _SPACE + rb"+(\d+)" + _SPACE + rb"+%%EOF" + _SPACE + rb"*\Z")
_BFCHAR = re.compile(rb"beginbfchar(.*?)endbfchar", re.S)
_BFRANGE = re.compile(rb"beginbfrange(.*?)endbfrange", re.S)


def _skip_space(data: bytes, at: int) -> int:
    while at < len(data) and data[at] in _PDF_SPACE:
        at += 1
    return at


def _dictionary_end(data: bytes, at: int) -> int:
    """Offset after the '>>' that closes the dictionary opening at `at`."""
    depth = 0
    while at < len(data):
        pair = data[at:at + 2]
        if pair == b"<<":
            depth, at = depth + 1, at + 2
        elif pair == b">>":
            depth, at = depth - 1, at + 2
            if not depth:
                return at
        elif data[at] == 0x28:  # literal string: balanced parentheses, backslash escapes
            level, at = 1, at + 1
            while level:
                if at >= len(data):
                    raise _UnsupportedPdf("unterminated string")
                if data[at] == 0x5C:
                    at += 1
                elif data[at] == 0x28:
                    level += 1
                elif data[at] == 0x29:
                    level -= 1
                at += 1
        elif data[at] == 0x3C:  # hexadecimal string
            at = data.find(b">", at) + 1
            if not at:
                raise _UnsupportedPdf("unterminated hexadecimal string")
        else:
            at += 1
    raise _UnsupportedPdf("unterminated dictionary")


def _read_object(data: bytes, offset: int):
    """Number, generation, dictionary and stream bytes of the object at `offset` (None where absent)."""
    header = _OBJECT_HEADER.match(data, _skip_space(data, offset))
    if not header:
        raise _UnsupportedPdf(f"no object at offset {offset}")
    number, generation = int(header[1]), int(header[2])
    at = _skip_space(data, header.end())
    if data[at:at + 2] != b"<<":
        return number, generation, None, None
    end = _dictionary_end(data, at)
    dictionary = data[at:end]
    at = _skip_space(data, end)
    if data[at:at + 6] != b"stream":
        return number, generation, dictionary, None
    at += 6
    if data[at:at + 2] == b"\r\n":
        at += 2
    elif data[at:at + 1] == b"\n":
        at += 1
    else:
        raise _UnsupportedPdf(f"malformed stream in object {number}")
    length = _DIRECT_LENGTH.search(dictionary)
    if not length:
        raise _UnsupportedPdf(f"object {number} has no direct stream length")
    stop = at + int(length[1])
    if data[_skip_space(data, stop):][:9] != b"endstream":
        raise _UnsupportedPdf(f"stream length of object {number} does not match")
    return number, generation, dictionary, data[at:stop]


def _decoded(dictionary: bytes, body: bytes):
    """Stream content for an unfiltered or Flate stream; None for any other stream."""
    if b"/Filter" not in dictionary:
        return body
    if not re.search(rb"/Filter" + _SPACE + rb"*/FlateDecode\b", dictionary) or b"/DecodeParms" in dictionary:
        return None
    try:
        return zlib.decompress(body)
    except zlib.error:
        return None


def _cross_reference(data: bytes):
    """Newest section offset, its dictionary, and each object's uncompressed offset (None if it has none)."""
    end = _FILE_END.search(data)
    if not end:
        raise _UnsupportedPdf("no final cross-reference pointer")
    newest = at = int(end[1])
    trailer, offsets, visited = None, {}, set()
    while at is not None:
        if at in visited:
            raise _UnsupportedPdf("cross-reference sections form a loop")
        visited.add(at)
        _, _, dictionary, body = _read_object(data, at)
        if dictionary is None or body is None or not re.search(rb"/Type" + _SPACE + rb"*/XRef\b", dictionary):
            raise _UnsupportedPdf("no cross-reference stream")
        if b"/Encrypt" in dictionary:
            raise _UnsupportedPdf("encrypted file")
        table = _decoded(dictionary, body)
        widths = re.search(rb"/W" + _SPACE + rb"*\[" + _SPACE + rb"*(\d+)" + _SPACE + rb"+(\d+)" + _SPACE + rb"+(\d+)"
                           + _SPACE + rb"*\]", dictionary)
        size = re.search(rb"/Size" + _SPACE + rb"+(\d+)", dictionary)
        if table is None or not widths or not size:
            raise _UnsupportedPdf("unreadable cross-reference stream")
        first, second, third = (int(value) for value in widths.groups())
        index = re.search(rb"/Index" + _SPACE + rb"*\[([^\]]*)\]", dictionary)
        ranges = [int(value) for value in index[1].split()] if index else [0, int(size[1])]
        position = 0
        for start, count in zip(ranges[0::2], ranges[1::2]):
            for number in range(start, start + count):
                row = table[position:position + first + second + third]
                position += first + second + third
                if len(row) != first + second + third:
                    raise _UnsupportedPdf("truncated cross-reference stream")
                kind = int.from_bytes(row[:first], "big") if first else 1
                if number not in offsets:  # a newer section wins
                    offsets[number] = ((int.from_bytes(row[first:first + second], "big"),
                                        int.from_bytes(row[first + second:], "big")) if kind == 1 else None)
        if trailer is None:
            trailer = dictionary
        previous = re.search(rb"/Prev" + _SPACE + rb"+(\d+)", dictionary)
        at = int(previous[1]) if previous else None
    return newest, trailer, offsets


def _corrected_map(cmap: bytes):
    """A ToUnicode map with its U+037E entry changed to U+003B, or None when it needs no change."""
    if b"begincmap" not in cmap:
        return None
    targets = [target.upper() for block in _BFCHAR.finditer(cmap)
               for target in re.findall(rb"<[0-9A-Fa-f]+>\s*<([0-9A-Fa-f]+)>", block[1])]
    if b"037E" not in targets or b"003B" in targets:
        return None
    for block in _BFRANGE.finditer(cmap):
        if b"[" in block[1]:
            return None
        for low, high, start in re.findall(rb"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block[1]):
            first = int(start, 16)
            if first <= 0x3B <= first + int(high, 16) - int(low, 16):
                return None
    return _BFCHAR.sub(lambda block: re.sub(rb"(<[0-9A-Fa-f]+>\s*)<037[Ee]>", rb"\g<1><003B>", block[0]), cmap)


def correct_semicolon_text(pdf: bytes) -> tuple[bytes, str]:
    """Make semicolons extract as U+003B; return the PDF and one line that says what was done.

    The engine derives each font's ToUnicode map from the font's own character
    table and keeps the highest code point of a glyph. Times New Roman uses one
    glyph for the semicolon (U+003B) and the Greek question mark (U+037E), so
    copied or searched semicolons would be U+037E. A font whose map sends a
    glyph to U+037E and none to U+003B gets a corrected map. The corrected map
    and a cross-reference section are appended as a standard incremental
    update: no existing byte changes, so pages, fonts and links stay as built.
    Anything this reader does not understand is returned unchanged.
    """
    if not pdf.startswith(b"%PDF-"):
        return pdf, "Text layer: the output is not a PDF; left unchanged."
    try:
        newest, trailer, offsets = _cross_reference(pdf)
        corrected = []
        for number in sorted(offsets):
            if offsets[number] is None or offsets[number][1]:
                continue
            _, _, dictionary, body = _read_object(pdf, offsets[number][0])
            if body is None or re.search(rb"/(?:Type|Subtype|Length1)\b", dictionary):
                continue
            content = _decoded(dictionary, body)
            fixed = _corrected_map(content) if content is not None else None
            if fixed is not None:
                corrected.append((number, fixed))
        if not corrected:
            return pdf, "Text layer: no semicolon map needed correction."
        root = re.search(rb"/Root" + _SPACE + rb"*(\d+" + _SPACE + rb"+\d+" + _SPACE + rb"+R)", trailer)
        size = int(re.search(rb"/Size" + _SPACE + rb"+(\d+)", trailer)[1])
        if not root:
            raise _UnsupportedPdf("no document catalog reference")
        pieces = [pdf] if pdf.endswith(b"\n") else [pdf, b"\n"]
        position = sum(len(piece) for piece in pieces)
        rows = []
        for number, cmap in corrected:
            rows.append((number, position))
            pieces.append(b"%d 0 obj\n<</Length %d>>\nstream\n" % (number, len(cmap)) + cmap + b"\nendstream\nendobj\n")
            position += len(pieces[-1])
        rows.append((size, position))
        table = b"".join(b"\x01" + offset.to_bytes(4, "big") + b"\x00\x00" for _, offset in rows)
        head = b"<</Type/XRef/Size %d/Index[%s]/W[1 4 2]/Prev %d/Root %s" % (
            size + 1, b" ".join(b"%d 1" % number for number, _ in rows), newest,
            b" ".join(root[1].split()))
        for key, pattern in ((b"/Info ", rb"/Info" + _SPACE + rb"*(\d+" + _SPACE + rb"+\d+" + _SPACE + rb"+R)"),
                             (b"/ID", rb"/ID" + _SPACE + rb"*(\[[^\]]*\])")):
            found = re.search(pattern, trailer)
            if found:
                head += key + b" ".join(found[1].split())
        pieces.append(b"%d 0 obj\n" % size + head + b"/Length %d>>\nstream\n" % len(table) + table
                      + b"\nendstream\nendobj\nstartxref\n%d\n%%%%EOF\n" % position)
        result = b"".join(pieces)
        _, _, updated = _cross_reference(result)
        for number, cmap in corrected:
            if _read_object(result, updated[number][0])[3] != cmap:
                raise _UnsupportedPdf("the appended map did not read back")
        return result, ("Text layer: semicolon map corrected in %d font(s), object(s) %s."
                        % (len(corrected), ", ".join(str(number) for number, _ in corrected)))
    except (_UnsupportedPdf, ValueError, TypeError, OverflowError) as error:
        return pdf, f"Text layer: left unchanged ({error})."


def resolve_engine(requested: str, source: str) -> tuple[str, str]:
    """Choose an installed engine without installing or downloading anything."""
    if requested == "auto":
        if "\\usepackage{fontspec}" not in source and shutil.which("pdflatex"):
            requested = "pdflatex"
        else:
            cached = Path.home() / ".cache/tmlr-tectonic-0.17.0/tectonic.exe"
            requested = (shutil.which("tectonic") or os.environ.get("TECTONIC")
                         or (str(cached) if cached.is_file() else "tectonic"))
    kind = Path(requested).stem.lower()
    if kind not in {"pdflatex", "tectonic"}:
        raise ValueError("--engine must be auto, pdflatex, tectonic, or a path to one of those executables")
    executable = shutil.which(requested)
    if executable is None and Path(requested).is_file():
        executable = str(Path(requested).resolve())
    if not executable:
        raise ValueError(f"{requested} is unavailable; supply --engine with an installed Tectonic path")
    if kind == "pdflatex" and "\\usepackage{fontspec}" in source:
        raise ValueError("This manuscript uses fontspec; select Tectonic instead of pdfLaTeX")
    if kind == "pdflatex" and not shutil.which("bibtex"):
        raise ValueError("bibtex is required with the pdflatex engine")
    return kind, executable


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anonymous", action="store_true", help="Build an anonymous audit copy and suppress identifying links/acknowledgments.")
    parser.add_argument("--output", type=Path, help="Destination PDF; either current identified filename also updates its compatibility alias.")
    parser.add_argument("--engine", default="auto", help="auto, pdflatex, tectonic, or an executable path. Tectonic uses only its existing cache.")
    parser.add_argument("--allow-resource-downloads", action="store_true", help="Allow Tectonic to fetch missing public TeX resources into its local cache; manuscript files remain local")
    parser.add_argument("--keep-intermediates-dir", type=Path, help="Fresh local directory for the final AUX, BBL, logs and build identities, for document conversion and review")
    parser.add_argument("--review-url-file", type=Path, help="Private URL file for an anonymous output outside the repository")
    parser.add_argument("--correct-text-layer", type=Path, nargs="+", metavar="PDF",
                        help="Only correct the semicolon text of PDFs built elsewhere, such as the supplement, in place")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    paper = root / "paper"
    if args.correct_text_layer:
        if args.anonymous or args.output or args.keep_intermediates_dir or args.review_url_file:
            parser.error("--correct-text-layer takes PDF paths and no build option")
        history = (root / "legacy").resolve()
        for path in args.correct_text_layer:
            if path.resolve().is_relative_to(history):
                parser.error("Preserved historical PDFs must not be rewritten")
        for path in args.correct_text_layer:
            built = path.read_bytes()
            corrected, text_layer = correct_semicolon_text(built)
            if corrected != built:
                path.write_bytes(corrected)
            print(f"{path}: {text_layer}")
        return
    if args.review_url_file and not args.anonymous:
        parser.error("A private review route requires --anonymous")
    review = load_review_url(args.review_url_file)
    requested = args.output or paper / ("paper-anonymous-draft.pdf" if args.anonymous else "paper.pdf")
    output = requested.resolve()
    if review and output.is_relative_to(root):
        parser.error("A PDF containing a private review route must be written outside the repository")
    identified = [(paper / name).resolve() for name in ("paper.pdf", "paper-revision.pdf")]
    if args.anonymous and output in identified:
        parser.error("An anonymous build cannot overwrite either current identified PDF.")
    destinations = identified if not args.anonymous and output in identified else [output]
    if not args.anonymous and (paper / "paper-anonymous-draft.pdf").resolve() in destinations:
        parser.error("The reserved anonymous PDF requires --anonymous.")
    archive = root / "legacy/pre-response-geometry"
    if (requested.absolute().is_relative_to(archive.absolute())
            or any(path.is_relative_to(archive.resolve()) for path in destinations)):
        parser.error("The historical legacy/pre-response-geometry archive must not be overwritten.")
    if args.keep_intermediates_dir:
        args.keep_intermediates_dir = args.keep_intermediates_dir.resolve()
        if review and args.keep_intermediates_dir.is_relative_to(root):
            parser.error('Intermediates containing a private review route must remain outside the repository')
        if args.keep_intermediates_dir.exists():
            parser.error("--keep-intermediates-dir must be a fresh directory")
        if args.keep_intermediates_dir.is_relative_to(archive.resolve()):
            parser.error("Build intermediates must not be written inside the historical archive")
    validate_revision_assets(root)
    source = (paper / "paper.tex").read_text(encoding="utf-8")
    canonical_bytes = (paper / "paper.tex").read_bytes()
    staged_source = render_review_route(canonical_bytes.decode("utf-8"), review, anonymous=args.anonymous)
    registry_path = paper / ("figures_revision/r1_lineage.json"
                            if "{figures_revision/r1_design.pdf}" in source else "figures_revision/lineage.json")
    registry_before = registry_path.read_bytes() if registry_path.is_file() else None
    try:
        engine, executable = resolve_engine(args.engine, source)
    except ValueError as error:
        parser.error(str(error))
    if args.allow_resource_downloads and engine != "tectonic":
        parser.error("--allow-resource-downloads applies only to Tectonic")

    with tempfile.TemporaryDirectory(prefix="research-paper-") as scratch:
        work = Path(scratch)
        for name in ("paper.tex", "appendix_aliasing.tex", "references.bib", "tmlr.sty", "tmlr.bst"):
            shutil.copyfile(paper / name, work / name)
        (work / "paper.tex").write_bytes(staged_source.encode("utf-8"))
        for name in ("nhsjs.bst",):
            if (paper / name).is_file():
                shutil.copyfile(paper / name, work / name)
        for directory in ("figures", "figures_revision", "tables_revision"):
            if (paper / directory).exists():
                shutil.copytree(paper / directory, work / directory)
        entry = (r"\def\TMLRAnonymous{1}" if args.anonymous else "") + r"\input{paper.tex}"
        if engine == "tectonic":
            (work / "revision.tex").write_text(entry + "\n", encoding="utf-8")
            commands = ([executable, *([] if args.allow_resource_downloads else ["--only-cached"]), "--untrusted", "--keep-logs",
                         "--keep-intermediates", "--reruns", "3", "revision.tex"],)
        else:
            latex = [executable, "-interaction=nonstopmode", "-halt-on-error", "-file-line-error", "-jobname=revision", entry]
            commands = (latex, ["bibtex", "revision"], latex, latex, latex)
        transcripts = []
        for command in commands:
            result = subprocess.run(command, cwd=work, text=True, encoding="utf-8", errors="replace",
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            transcripts.append(result.stdout)
            if result.returncode:
                raise RuntimeError(result.stdout[-20000:])
        log = (work / "revision.log").read_text(encoding="utf-8", errors="replace")
        if "There were undefined references" in log or ("Citation" in log and "undefined" in log) or "Label(s) may have changed" in log:
            raise RuntimeError("Undefined reference or citation in final LaTeX pass.\n" + log[-20000:])
        validate_revision_assets(root)
        if ((paper / "paper.tex").read_bytes() != canonical_bytes
                or (registry_before is not None and registry_path.read_bytes() != registry_before)):
            raise RuntimeError("Manuscript or lineage changed during compilation; refresh assets and rebuild")
        if args.review_url_file and load_review_url(args.review_url_file) != review:
            raise RuntimeError("Private review route changed during compilation")
        engine_pdf = (work / "revision.pdf").read_bytes()
        corrected_pdf, text_layer = correct_semicolon_text(engine_pdf)
        if corrected_pdf != engine_pdf:
            (work / "revision.pdf").write_bytes(corrected_pdf)
        if args.keep_intermediates_dir:
            retained = args.keep_intermediates_dir
            retained.mkdir(parents=True, exist_ok=False)
            for extension in ("aux", "bbl", "blg", "log", "out", "xdv"):
                intermediate = work / ("revision." + extension)
                if intermediate.is_file():
                    shutil.copyfile(intermediate, retained / intermediate.name)
            identities = {
                "engine": engine, "executable": executable, "anonymous": args.anonymous,
                "resource_downloads_allowed": args.allow_resource_downloads,
                "manuscript_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
                "compiled_manuscript_sha256": hashlib.sha256((work / "paper.tex").read_bytes()).hexdigest(),
                "private_review_route": review_binding(review),
                "pdf_sha256": hashlib.sha256((work / "revision.pdf").read_bytes()).hexdigest(),
                "engine_pdf_sha256": hashlib.sha256(engine_pdf).hexdigest(),
                "text_layer": text_layer,
                "intermediates_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                         for path in sorted(retained.iterdir())},
            }
            (retained / "build.json").write_text(json.dumps(identities, indent=2) + "\n", encoding="utf-8")
        for destination in dict.fromkeys(destinations):
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(work / "revision.pdf", destination)
            destination.with_suffix(".build.log").write_text("\n".join(transcripts), encoding="utf-8")
        warnings = [line for line in log.splitlines() if "Warning" in line or "Overfull" in line or "Underfull" in line]
        print("Built " + ", ".join(str(path) for path in dict.fromkeys(destinations)))
        print(text_layer)
        print("\n".join(warnings) if warnings else "No final-pass LaTeX warnings or overfull/underfull boxes.")


if __name__ == "__main__":
    main()
