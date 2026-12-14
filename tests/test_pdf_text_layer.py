"""The build corrects the semicolon entry of a font's ToUnicode map without touching existing bytes."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import sys
import zlib

import pytest

from scripts import build_paper

CMAP = (b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        b"/CMapName /AAAAAA+TimesNewRomanPSMT-UTF16 def\n/CMapType 2 def\n"
        b"1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        b"2 beginbfchar\n<0008> <0025>\n<001E> <037E>\nendbfchar\n"
        b"1 beginbfrange\n<0024> <003E> <0041>\nendbfrange\n"
        b"endcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n")


def make_pdf(cmap=CMAP, *, cross_reference_stream=True):
    """A one-page file laid out like the engine's output: plain objects and one cross-reference stream."""
    content = b"BT /F1 12 Tf 20 100 Td <0024001E0025> Tj ET"
    packed = zlib.compress(cmap, 9)
    bodies = {
        1: b"<</Type/Catalog/Pages 2 0 R>>",
        2: b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        3: b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Resources<</Font<</F1 4 0 R>>>>/Contents 8 0 R>>",
        4: b"<</Type/Font/Subtype/Type0/BaseFont/AAAAAA+TimesNewRomanPSMT/Encoding/Identity-H"
           b"/DescendantFonts[5 0 R]/ToUnicode 6 0 R>>",
        5: b"<</Type/Font/Subtype/CIDFontType2/BaseFont/AAAAAA+TimesNewRomanPSMT"
           b"/CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)/Supplement 0>>/FontDescriptor 7 0 R/DW 500>>",
        6: b"<</Length %d/Filter/FlateDecode>>\nstream\n" % len(packed) + packed + b"\nendstream",
        7: b"<</Type/FontDescriptor/FontName/AAAAAA+TimesNewRomanPSMT/Flags 4/FontBBox[0 -200 1000 900]"
           b"/ItalicAngle 0/Ascent 900/Descent -200/CapHeight 700/StemV 80>>",
        8: b"<</Length %d>>\nstream\n" % len(content) + content + b"\nendstream",
        9: b"<</Title(Fixture \\(one page\\))/Producer(test)>>",
    }
    out, offsets = bytearray(b"%PDF-1.5\n%\xe4\xf0\xed\xf8\n"), {}
    for number, body in bodies.items():
        offsets[number] = len(out)
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    start = len(out)
    if cross_reference_stream:
        offsets[10] = start
        rows = b"\x00\x00\x00\x00\xff\xff" + b"".join(
            b"\x01" + offsets[number].to_bytes(3, "big") + b"\x00\x00" for number in range(1, 11))
        table = zlib.compress(rows, 9)
        out += (b"10 0 obj\n<</Type/XRef/ID[<00112233445566778899aabbccddeeff><00112233445566778899aabbccddeeff>]/Root\n"
                b"1 0 R/Info 9 0 R/Size 11/W[1 3 2]/Filter/FlateDecode/Length %d>>\nstream\n" % len(table)
                + table + b"\nendstream\nendobj\n")
    else:
        out += b"xref\n0 10\n0000000000 65535 f \n" + b"".join(
            b"%010d 00000 n \n" % offsets[number] for number in range(1, 10))
        out += b"trailer\n<</Size 10/Root 1 0 R/Info 9 0 R>>\n"
    out += b"startxref\n%d\n%%%%EOF\n" % start
    return bytes(out)


def newest_map(pdf):
    _, _, offsets = build_paper._cross_reference(pdf)
    _, _, dictionary, body = build_paper._read_object(pdf, offsets[6][0])
    return build_paper._decoded(dictionary, body)


def test_correction_appends_one_map_and_keeps_every_existing_byte():
    pdf = make_pdf()
    corrected, message = build_paper.correct_semicolon_text(pdf)
    assert corrected.startswith(pdf) and len(corrected) > len(pdf)
    assert message == "Text layer: semicolon map corrected in 1 font(s), object(s) 6."
    assert newest_map(pdf) == CMAP
    assert newest_map(corrected) == CMAP.replace(b"<001E> <037E>", b"<001E> <003B>")
    newest, trailer, offsets = build_paper._cross_reference(corrected)
    assert newest > len(pdf) and b"/Prev %d" % pdf.rindex(b"10 0 obj") in trailer
    assert b"/Root 1 0 R" in trailer and b"/Info 9 0 R" in trailer and b"00112233445566778899aabbccddeeff" in trailer
    assert offsets[6][0] >= len(pdf) and all(offsets[number][0] < len(pdf) for number in (1, 2, 3, 4, 5, 7, 8, 9))


def test_correction_is_idempotent_and_deterministic():
    pdf = make_pdf()
    once, _ = build_paper.correct_semicolon_text(pdf)
    again, message = build_paper.correct_semicolon_text(once)
    assert again == once and message == "Text layer: no semicolon map needed correction."
    assert build_paper.correct_semicolon_text(pdf)[0] == once


@pytest.mark.parametrize("cmap", [
    CMAP.replace(b"<001E> <037E>", b"<001E> <003B>"),
    CMAP.replace(b"2 beginbfchar", b"3 beginbfchar").replace(b"<001E> <037E>\n", b"<001E> <037E>\n<001F> <003B>\n"),
    CMAP.replace(b"<0024> <003E> <0041>", b"<0024> <003E> <0030>"),
])
def test_maps_without_the_shared_glyph_defect_are_left_alone(cmap):
    pdf = make_pdf(cmap)
    assert build_paper.correct_semicolon_text(pdf) == (pdf, "Text layer: no semicolon map needed correction.")


def test_unknown_inputs_pass_through_unchanged():
    assert build_paper.correct_semicolon_text(b"new compiled PDF") == (
        b"new compiled PDF", "Text layer: the output is not a PDF; left unchanged.")
    table = make_pdf(cross_reference_stream=False)
    unchanged, message = build_paper.correct_semicolon_text(table)
    assert unchanged == table and message.startswith("Text layer: left unchanged (")
    truncated = make_pdf()[:-40]
    assert build_paper.correct_semicolon_text(truncated)[0] == truncated


def test_text_extraction_returns_the_semicolon():
    fitz = pytest.importorskip("fitz")
    pdf = make_pdf()
    corrected, _ = build_paper.correct_semicolon_text(pdf)
    before = fitz.open(stream=pdf, filetype="pdf")[0].get_text()
    after_document = fitz.open(stream=corrected, filetype="pdf")
    after = after_document[0].get_text()
    assert chr(0x37E) in before and ";" not in before
    assert ";" in after and chr(0x37E) not in after
    assert after_document.page_count == 1 and after_document.metadata["title"] == "Fixture (one page)"
    assert before.replace(chr(0x37E), ";") == after


def test_standalone_mode_rewrites_in_place_and_protects_history(tmp_path, monkeypatch, capsys):
    root = tmp_path / "repo"
    (root / "scripts").mkdir(parents=True)
    (root / "legacy/pre-response-geometry").mkdir(parents=True)
    monkeypatch.setattr(build_paper, "__file__", str(root / "scripts/build_paper.py"))
    target = tmp_path / "supplement.pdf"
    target.write_bytes(make_pdf())
    historical = root / "legacy/pre-response-geometry/paper.pdf"
    historical.write_bytes(make_pdf())
    monkeypatch.setattr(sys, "argv", ["build_paper.py", "--correct-text-layer", str(target)])
    build_paper.main()
    assert target.read_bytes() == build_paper.correct_semicolon_text(make_pdf())[0]
    assert "semicolon map corrected in 1 font(s)" in capsys.readouterr().out
    for arguments in (["--correct-text-layer", str(historical)],
                      ["--correct-text-layer", str(target), "--anonymous"]):
        monkeypatch.setattr(sys, "argv", ["build_paper.py", *arguments])
        with pytest.raises(SystemExit):
            build_paper.main()
    assert historical.read_bytes() == make_pdf()


def test_build_records_engine_output_and_delivers_the_corrected_pdf(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    paper = root / "paper"
    paper.mkdir(parents=True)
    for name in ("paper.tex", "appendix_aliasing.tex", "references.bib", "tmlr.sty", "tmlr.bst"):
        (paper / name).write_text("fixture", encoding="utf-8")
    (root / "legacy/pre-response-geometry").mkdir(parents=True)
    monkeypatch.setattr(build_paper, "__file__", str(root / "scripts/build_paper.py"))
    monkeypatch.setattr(build_paper, "validate_revision_assets", lambda supplied: None)
    monkeypatch.setattr(build_paper.shutil, "which", lambda name: "/mock/" + name)
    engine_pdf = make_pdf()

    def compile_mock(command, *, cwd, **kwargs):
        (cwd / "revision.pdf").write_bytes(engine_pdf)
        (cwd / "revision.log").write_text("clean final log", encoding="utf-8")
        return SimpleNamespace(returncode=0, stdout="mock compilation\n")

    monkeypatch.setattr(build_paper.subprocess, "run", compile_mock)
    output, retained = tmp_path / "out/paper.pdf", tmp_path / "intermediates"
    monkeypatch.setattr(sys, "argv", ["build_paper.py", "--engine", "tectonic", "--output", str(output),
                                      "--keep-intermediates-dir", str(retained)])
    build_paper.main()
    expected, message = build_paper.correct_semicolon_text(engine_pdf)
    assert output.read_bytes() == expected != engine_pdf
    record = json.loads((retained / "build.json").read_text(encoding="utf-8"))
    assert record["pdf_sha256"] == hashlib.sha256(expected).hexdigest()
    assert record["engine_pdf_sha256"] == hashlib.sha256(engine_pdf).hexdigest()
    assert record["text_layer"] == message
