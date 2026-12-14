"""Portability and data fidelity checks for the NHSJS revision displays."""
import csv
import io
from pathlib import Path
import runpy
import json
import re
import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_figure3_source_paths_are_portable():
    if not (ROOT / "docs/nhsjs-revision/tools/figure3_facts.py").is_file():
        pytest.skip("Private author-support tool is excluded from the public repository")
    module = runpy.run_path(str(ROOT / "docs/nhsjs-revision/tools/figure3_facts.py"))
    generated = module["table_text"](ROOT)
    rows = list(csv.DictReader(io.StringIO(generated)))
    assert len(rows) == 8
    assert {row["source"] for row in rows} == {
        "analysis/paired_rescoring/results/2026-10-01-v1/calls.csv.gz"
    }
    assert generated == (ROOT / "docs/nhsjs-revision/facts/figure3_scale.csv").read_text()


def test_primary_display_has_seven_contrasts_not_rounded_duplicates(tmp_path):
    module = runpy.run_path(str(ROOT / "scripts/build_nhsjs_revision_assets.py"))
    module["tables"](tmp_path)
    content = (tmp_path / "r1_methods_summary.tex").read_text(encoding="utf-8")
    assert len(module['POPULATIONS']['r1_methods_summary']['primary_contrasts']) == 7
    assert content.count(" minus ") == 4
    assert "[−11.4, −0.0115]" in content
    assert "Scaled mean" in content and "Episode median" in content
    assert 'Equal-weight IG-Q' in content
    assert 'A. Primary contrasts' in content and 'B. Point-estimate choices' in content
    assert (tmp_path/'r1_all_methods.tex').read_text(encoding="utf-8").count(' \\\\') >= 20
    assert 'Mean advantage' in (tmp_path/'r1_all_methods.tex').read_text(encoding='utf-8')
    identity=(tmp_path/'r1_identities.tex').read_text(encoding='utf-8')
    assert 'd10de3d61747' in identity and '384 × 384' in identity
    assert 'Runtime' in identity
    success=(tmp_path/'r1_success_summary.tex').read_text(encoding='utf-8')
    assert '142, encoded' in success and success.count('Not estimable')==2
    fixed=module['POPULATIONS']['r1_fixed_order_tails']
    raster=next(r for r in fixed if r['bank']=='P' and r['response']=='Q' and r['ranking']=='fixed_raster')
    assert raster['episodes']==60 and raster['positive_share']==.1
    assert raster['raw_mean']>7 and raster['episode_median']<0 and raster['scaled_mean']<0
    original=module['POPULATIONS']['r1_original_offline_summary']
    assert original['contexts']==12 and original['episodes']==6 and original['completed_arms']==72
    assert len(original['modality_target_rows'])==6
    assert 'differ from the mixed-task qualification sample above' in (tmp_path/'r1_diagnostics.tex').read_text(encoding='utf-8')
    for path in tmp_path.glob("*.tex"):
        assert b"\r" not in path.read_bytes(), "Generated hash-bound files must use portable LF bytes"
        table_source=path.read_text(encoding='utf-8')
        assert table_source.count(r'\caption*')==table_source.count(r'\noalign{\addtocounter{table}{-1}}'), 'Unnumbered longtable continuations must adjust the counter outside alignment cells'


def test_matched_numerical_display_records_actual_context_populations():
    registry = json.loads((ROOT / "paper/figures_revision/r1_lineage.json").read_text())
    assert {'analysis/revision/response_geometry_theory.py', 'analysis/revision_gpu/v1/figures.py'} <= set(registry['inputs_sha256'])
    populations = registry["populations"]["r1_numerics"]
    assert {target: populations[f"relative_residual/{target}"]["n"] for target in ("Q", "N")} == {"Q": 12, "N": 12}
    assert {target: populations[f"relative_l1/{target}"]["n"] for target in ("Q", "N")} == {"Q": 8, "N": 8}
    for key, panel in populations.items():
        if key == 'display_notes':
            continue
        assert len(panel["contexts"]) == len(set(panel["contexts"])) == panel["n"]


def test_replication_continuation_retains_saved_contrasts_and_original_twenty_cells(tmp_path):
    import hashlib
    from scripts.nhsjs_audit_displays import interval, number

    module = runpy.run_path(str(ROOT / "scripts/build_nhsjs_revision_assets.py"))
    module["tables"](tmp_path)
    content = (tmp_path / 'r1_all_methods.tex').read_bytes()
    original = content.split(b'\\end{longtable}\n', 1)[0] + b'\\end{longtable}\n'
    assert hashlib.sha256(original).hexdigest() == '118130799af04e495e9aecb885d701a7e06b922fdc8fd30e25285dc13e0c9208'
    metadata = module['POPULATIONS']['r1_replication_contrasts']
    assert metadata['episodes'] == {'S': 30, 'B1': 40}
    assert metadata['alpha'] == .05 and metadata['multiple_testing_adjustment'] is None
    expected_keys = {(bank, f'P{i}') for bank in ('S', 'B1') for i in range(1, 7)}
    actual = {(r['bank'], r['id']): r for r in metadata['rows']}
    assert len(metadata['rows']) == 12 and set(actual) == expected_keys
    with (ROOT / metadata['source']).open(encoding='utf-8', newline='') as handle:
        source = {(r['bank'], r['id']): r for r in csv.DictReader(handle)
                  if r['metric'] == 'normalized_auc' and (r['bank'], r['id']) in expected_keys}
    assert actual == source, 'Preserve every recorded value and the original method-minus-control sign'
    continuation = content[len(original):].decode('utf-8')
    for r in actual.values():
        assert r['role'] == 'replication, descriptive 95%'
        assert r['modality'] == 'vision' and r['direction'] == 'deletion'
        assert r['excluded_episodes'] == '0'
        assert (number(r['estimate']) + r' & \mbox{' + interval(r['percentile_lo'], r['percentile_hi']) + r'} & \mbox{'
                + interval(r['bca_lo'], r['bca_hi']) + '}') in continuation
    assert float(actual['S', 'P5']['percentile_hi']) < 0
    assert float(actual['S', 'P6']['percentile_hi']) < 0
    assert float(actual['B1', 'P5']['percentile_lo']) < 0 < float(actual['B1', 'P5']['percentile_hi'])
    assert float(actual['B1', 'P6']['percentile_lo']) < 0 < float(actual['B1', 'P6']['percentile_hi'])
    assert float(actual['B1', 'P4']['percentile_lo']) > 0 > float(actual['B1', 'P4']['bca_lo'])
    assert continuation.count(r'\caption*') == 1
    assert continuation.count(r'\noalign{\addtocounter{table}{-1}}') == 1
    assert r'\label{' not in continuation
    assert continuation.count('StackCube 170M (30) &') == 6
    assert continuation.count('PickCube 1B (40) &') == 6
    assert 'positive values favor the first method' in continuation
    assert 'includes it with BCa' in continuation


def test_interval_sensitivity_table_reports_registered_intervals_and_simulated_coverage(tmp_path):
    from scripts.nhsjs_audit_displays import interval, number

    module = runpy.run_path(str(ROOT / "scripts/build_nhsjs_revision_assets.py"))
    module["tables"](tmp_path)
    content = (tmp_path / 'r1_interval_sensitivity.tex').read_text(encoding='utf-8')
    assert content == (ROOT / 'paper/tables_revision/r1_interval_sensitivity.tex').read_text(encoding='utf-8')
    first, continuation = content.split('\\end{longtable}\n', 1)
    assert first.count(r'\caption{') == 1 and r'\label{tab:r1-interval-sensitivity}' in first
    assert continuation.count(r'\caption*') == 1 and r'\label{' not in continuation
    assert continuation.count(r'\noalign{\addtocounter{table}{-1}}') == 1

    def body(part):
        return [line for line in part.split('\\bottomrule\\endfoot\n', 1)[1].splitlines() if line.endswith(r'\\')]

    assert len(body(first)) == 8 and len(body(continuation)) == 46
    # A group heading covers all six columns and a coverage label the first two. Such a cell counts as its
    # text followed by empty cells, so every row still has six cells.
    heading = r'\multicolumn{6}{@{}l@{}}{'
    label = (r'\multicolumn{2}{@{}>{\raggedright\arraybackslash\hyphenpenalty10000\exhyphenpenalty10000}'
             r'p{\dimexpr 0.1415\linewidth-4.25pt+0.0981\linewidth-2.94pt+6pt\relax}}{')

    def cells(line):
        parts = line[:-len(r' \\')].split(' & ')
        for prefix, covered in ((heading, 6), (label, 2)):
            if parts[0].startswith(prefix):
                assert parts[0].endswith('}')
                parts[:1] = [parts[0][len(prefix):-1], *[''] * (covered - 1)]
        return parts

    rows = [cells(line) for line in body(first) + body(continuation)]
    assert all(len(row) == 6 for row in rows)
    assert [row[0] for row in rows if not any(row[1:])] == [
        'Replication contrasts, StackCube 170M (30)', 'Replication contrasts, PickCube 1B (40)',
        'Top-two gaps, PickCube 1B vision (40)', 'Top-two gaps, PickCube 170M language (60)',
        'Top-two gaps, PickCube 170M state (60)', 'Top-two gaps, PickCube 170M vision (60)',
        'Top-two gaps, StackCube 170M vision (30)']
    assert [sum(line.startswith(heading) for line in body(part)) for part in (first, continuation)] == [0, 7]
    assert [sum(line.startswith(label) for line in body(part)) for part in (first, continuation)] == [1, 5]
    # No heading is the last row on a page, and the first heading keeps three rows with it under the column header.
    lines = continuation.split('\\bottomrule\\endfoot\n', 1)[1].splitlines()
    assert all(lines[i + 1] == r'\nopagebreak' for i, line in enumerate(lines) if line.startswith(heading))
    assert lines[0].startswith(heading) and lines[1:6:2] == [r'\nopagebreak'] * 3
    methods = ('percentile', 'bca', 't')
    with (ROOT / 'analysis/manuscript_revision/nhsjs_r1/inputs/contrasts.csv').open(encoding='utf-8', newline='') as handle:
        source = [r for r in csv.DictReader(handle) if r['metric'] == 'normalized_auc' and r['modality'] == 'vision'
                  and r['direction'] == 'deletion' and r['bank'] in ('P', 'S', 'B1') and r['id'] in {f'P{i}' for i in range(1, 8)}]
    assert sorted((r['bank'], r['id']) for r in source) == sorted((bank, f'P{i}') for bank in ('P', 'S', 'B1') for i in range(1, 8))
    for r in source:
        cells = ' & '.join([number(r['estimate']), *[interval(r[f'{m}_lo'], r[f'{m}_hi']) for m in methods],
                            str(int(r['extreme_episodes']))]) + r' \\'
        assert sum(line.endswith(' & ' + cells) for line in body(first if r['bank'] == 'P' else continuation)) >= 1
    # The coverage rows repeat the simulation that was recorded before the outcomes were examined.
    record = json.loads((ROOT / 'analysis/revision_gpu/v1/results/coverage-realized-before-unblinding.json').read_text())['results']
    scenarios = ('normal', 'student_t3', 'lognormal_skew', 'rare_extreme_negative', 'two_point_outlier')
    coverage = [row for row in rows if row[0].startswith('Simulated coverage')]
    assert [row[0] for row in coverage] == [
        f'Simulated coverage (\\%), {episodes} episodes, {level}\\%'
        for episodes, level in ((60, '99.29'), (30, '95'), (40, '95'), (40, '98.75'), (60, '98.75'), (30, '98.75'))]
    alpha = {'99.29': .05 / 7, '95': .05, '98.75': .05 / 4}
    for row in coverage:
        episodes, level = re.fullmatch(r'Simulated coverage \(\\%\), (\d+) episodes, ([\d.]+)\\%', row[0]).groups()
        assert row[1] == row[5] == ''
        assert row[2:5] == [' / '.join(f"{100 * record[f'{s}/n{episodes}'][f'{m}/{alpha[level]:.6f}']['coverage']:.2f}"
                                       for s in scenarios) for m in methods]


def test_full_saved_zoom_counts_and_new_success_intervals_are_retained():
    registry=json.loads((ROOT/'paper/figures_revision/r1_lineage.json').read_text())
    cases=registry['populations']['r1_saved_geometry']['saved_cases']
    assert len(cases)==8 and all(r['calls']==750 for r in cases.values())
    assert all(r['outside_zoom_above']==0 for r in cases.values())
    assert cases['Q:vision:insertion']['outside_zoom_below']==74
    successes=registry['populations']['r1_saved_geometry']['success_task_rows']
    failed=next(r for r in successes if r['group']=='New 1B failure' and r['direction']=='deletion')
    assert failed['calls']==18 and failed['episodes']==9
    assert failed['ci_lo']<0<failed['ci_hi']
    assert failed['overshoot']==13 and failed['below_minus_1']==0


def test_figures_are_lossless_at_exact_placed_width():
    from PIL import Image
    for name in ('r1_design','r1_saved_geometry','r1_numerics'):
        with Image.open(ROOT/'paper/figures_revision'/f'{name}.png') as image:
            assert image.format=='PNG'
            assert image.width==1755  # 5.85 inches at 300 dpi, no post-layout shrink.


def test_original_offline_figure_preserves_every_completed_context():
    registry=json.loads((ROOT/'paper/figures_revision/r1_lineage.json').read_text())
    original=registry['populations']['r1_offline_numerics']
    assert original['completed_arms']==72 and original['contexts']==12
    assert len(original['panels'])==18
    assert all(len(ids)==12 and len(set(ids))==12 for ids in original['panels'].values())


def test_r1_asset_validation_rejects_changed_or_escaped_sources(tmp_path, monkeypatch):
    from scripts.build_paper import validate_revision_assets
    from scripts import validate_template_provenance
    import hashlib
    monkeypatch.setattr(validate_template_provenance, "validate_template_provenance", lambda root: None)
    paper = tmp_path / "paper"
    (paper / "figures_revision").mkdir(parents=True)
    (tmp_path / "scripts").mkdir()
    (paper / "paper.tex").write_text(r"\includegraphics{figures_revision/r1_design.pdf}")
    asset = paper / "data.csv"
    asset.write_text("original")
    builder = tmp_path / "scripts/build_nhsjs_revision_assets.py"
    builder.write_text("builder")
    record = {"inputs_sha256": {"paper/data.csv": hashlib.sha256(asset.read_bytes()).hexdigest()},
              "outputs_sha256": {}, "manuscript_inputs_sha256": {},
              "builder_sha256": hashlib.sha256(builder.read_bytes()).hexdigest()}
    path = paper / "figures_revision/r1_lineage.json"
    path.write_text(json.dumps(record))
    validate_revision_assets(tmp_path)
    asset.write_text("modified")
    with pytest.raises(RuntimeError, match="Stale or missing R1 inputs"):
        validate_revision_assets(tmp_path)
    record["inputs_sha256"] = {"../outside.csv": "0" * 64}
    path.write_text(json.dumps(record))
    with pytest.raises(RuntimeError, match="outside the repository"):
        validate_revision_assets(tmp_path)


def test_builder_treats_a_relative_output_folder_like_its_absolute_path(tmp_path, monkeypatch):
    module = runpy.run_path(str(ROOT / "scripts/build_nhsjs_revision_assets.py"))
    scope = module["build"].__globals__
    root = tmp_path.resolve()

    class Displays:
        def __getattr__(self, name):
            def write(out):
                if name == "tables":
                    (out / "r1_stub.tex").write_text("stub\n", encoding="utf-8")
            return write

    (root / "manifest.json").write_text('{"inputs": {}}', encoding="utf-8")
    for name, value in {"ROOT": root, "INPUTS": root, "source": lambda path: path, "digest": lambda path: "0" * 64,
                        "style": lambda: None, "numerics": lambda out: None, "audit_displays": Displays}.items():
        monkeypatch.setitem(scope, name, value)
    monkeypatch.chdir(root)
    scope["build"](Path("runs/relative/figures"), Path("runs/relative/tables"))
    scope["build"](root / "runs/absolute/figures", root / "runs/absolute/tables")
    relative = json.loads((root / "runs/relative/figures/r1_lineage.json").read_text(encoding="utf-8"))
    absolute = json.loads((root / "runs/absolute/figures/r1_lineage.json").read_text(encoding="utf-8"))
    assert list(relative["outputs_sha256"]) == ["runs/relative/tables/r1_stub.tex"]
    assert list(absolute["outputs_sha256"]) == ["runs/absolute/tables/r1_stub.tex"]
    assert {key: value for key, value in relative.items() if key != "outputs_sha256"} == {
        key: value for key, value in absolute.items() if key != "outputs_sha256"}
