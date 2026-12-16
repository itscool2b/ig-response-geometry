# Preprint version 4.1: manuscript files and research downloads

The [canonical manuscript](../paper.tex) and [bibliography](../references.bib) at the tag `preprint-v4.1` define preprint version 4.1. Its identified Word copy is in [Online](Online/). It uses full inline citations, one-inch margins and 12-point Times New Roman. The abstract has 250 words. The three main figures and two tables are accompanied by a numbered supplement.

The bibliography contains 46 references: 42 primary papers, including 30 from 2022 through 2026. The manuscript distinguishes seven preplanned method contrasts from exploratory preferences under raw means, scaled means and episode medians. New retrospective bootstrap results are kept in a separate reporting layer; frozen scientific records and protocols are preserved.

The current manuscript, supplement PDF and Online Word copy are the files of this repository at the tag `preprint-v4.1`. [downloads.json](downloads.json) lists the six hosted files with byte sizes and SHA-256 checksums. The hosted manuscript sources, research supplement and supplementary PDF are the November 2, 2026 snapshot. The two snapshot archives differ from the tag only in the files listed under [Files in which the hosted snapshot differs from the tag](#files-in-which-the-hosted-snapshot-differs-from-the-tag); the saved data, recorded results, protocols and analysis code are the same in both. Both archives include the 250-word abstract and the original AI-use disclosure. Current source and research packages can be rebuilt from the tag with the two commands under "Source and research archives" in the [build guide](../../scripts/build_paper.md). The three scientific archives retain their previously verified bytes. Earlier source snapshots and downloads remain preserved. These public URLs are separate from private reviewer access.

| Package | Contents and purpose |
| --- | --- |
| Manuscript sources, November 2, 2026 snapshot | Article, supplement, bibliography, figures and tables, with instructions for rebuilding the PDFs. |
| Research supplement, November 2, 2026 snapshot | Reporting code and manuscript sources, preserved small data, and the retrospective bootstrap report. |
| Supplementary PDF, November 2, 2026 snapshot | Verified supplementary derivations, Tables S1-S8 and Figures S1-S4, including archived replication percentile and BCa intervals. |
| Complete study data | Full archived tensors, plans, outcomes, code and results for the registered CPU analysis replay. |
| Stored four-task evidence | Preserved observations and numerical evidence underlying the separate diagnostic collection. |
| Regeneration kit | Inputs and instructions for reconstructing selected policy contexts. This is a separate workflow from CPU rescoring. |

The committed [Supplement/supplementary-material.pdf](Supplement/supplementary-material.pdf) is the current supplement. It has Tables S1-S9 and Figures S1-S4, including archived replication percentile, BCa and t intervals, and differs from the hosted snapshot PDF.

The saved curves reproduce response summaries, plots, success splits and completeness checks on a CPU. They cannot regenerate original robot executions or rankings because the original observations and diffusion noise were not saved. The matched experiment preserves those inputs. The regeneration evidence records exact reconstruction of selected contexts, not hardware independence in general.

For the complete registered analysis, extract the complete study data package into a new directory, install its exact Linux x86-64 Python 3.12 runtime lock, and run its `reproduce.py --out NEW_DIRECTORY`. Outputs must be written outside the authenticated input tree. The verifier checks episode membership, analysis plans, counts, missingness, ties, decisions and numerical equivalence. Numerical equivalence is distinct from byte identity; any differences remain explicitly reported.

The retrospective report uses 10,000 paired episode-resampling draws, seed 930011. Its winner frequencies describe stability of the recorded samples and do not estimate a probability that a true population winner changes. The [reporting guide](../../analysis/manuscript_revision/nhsjs_audit_2026_11_01/README.md) gives its reproduction command.

[MANIFEST.json](MANIFEST.json) binds the Online Word copy, the supplement PDF, this guide and the public download index. The [identified PDF](../paper.pdf) has 17 pages and the supplement PDF has 29 pages. The clean Standard and Online Word manuscripts rendered to 17 and 20 pages in LibreOffice. Microsoft Word was not used. No journal submission is being made.

## Files in which the hosted snapshot differs from the tag

The members of the two snapshot archives were compared with packages rebuilt from the source at the tag. Paths are repository paths; the source archive stores the files of `paper/` without that prefix.

- Manuscript sources: `paper/paper.tex`, `paper/supplementary_derivations.tex`, `paper/references.bib`, `paper/nhsjs.bst`.
- Generated tables: `paper/tables_revision/r1_all_methods.tex`, `paper/tables_revision/r1_calibration.tex`, `paper/tables_revision/r1_diagnostics.tex`, `paper/tables_revision/r1_estimators.tex`, `paper/tables_revision/r1_experiments.tex`, `paper/tables_revision/r1_identities.tex`, `paper/tables_revision/r1_methods_summary.tex`, `paper/tables_revision/r1_saved_summary.tex`, `paper/tables_revision/r1_stability.tex`, `paper/tables_revision/r1_success_summary.tex`, and `paper/tables_revision/r1_interval_sensitivity.tex` (Supplementary Table S9), which the snapshot does not contain.
- Generated figures and their registry: `paper/figures_revision/r1_numerics.pdf`, `paper/figures_revision/r1_numerics.png`, `paper/figures_revision/r1_saved_geometry.pdf`, `paper/figures_revision/r1_tail_geometry.pdf`, `paper/figures_revision/r1_tail_geometry.png`, `paper/figures_revision/r1_lineage.json`.
- Display and build scripts: `scripts/nhsjs_audit_displays.py`, `scripts/build_nhsjs_revision_assets.py`, `scripts/build_paper.py`, `scripts/export_online_docx.py`.
- Tests: `tests/test_nhsjs_revision_assets.py`, `tests/test_online_docx.py`, and `tests/test_pdf_text_layer.py`, which the snapshot does not contain.
- Guides and citation data: `CITATION.cff`, `docs/preprint_status.md`, `docs/cpu_reproduction.md`, `analysis/manuscript_revision/README.md`.

The member lists inside the archives, `manifest.json` and `SUPPLEMENT_MANIFEST.json`, differ with these files. Every other member has the same content. In 226 text members of the research supplement only the line endings differ: the hosted archive stores them with CRLF, and a package rebuilt from a checkout with LF line endings stores them with LF.
