"""Create a curated anonymous manuscript-source component, never a submission.

The identified canonical source remains unchanged. This component contains only
referenced manuscript assets and third-party style/license files. It does not
claim that the scientific, code-supplement or author-specific submission gates
have passed. Its identifying provenance ledger stays outside the review ZIP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_paper import validate_revision_assets
from scripts.validate_template_provenance import validate_template_bytes
from scripts.review_route import load_review_url, render_review_route, review_binding

IDENTIFIERS = ('arjun bajpai', 'arjunbajpai2009', 'itscool2b',
               'the-readout-not-the-denoiser-repo', 'ig-response-geometry')

BASE_FILES = frozenset({'references.bib', 'tmlr.sty', 'tmlr.bst', 'tmlr-LICENSE', 'tmlr-source.json'})
TABLE_FILES = frozenset('tables_revision/' + name + '.tex' for name in
                        ('baseline', 'budget', 'completeness', 'faithfulness', 'macros',
                         'oneb', 'rescore', 'sanity', 'variants', 'numerical_roster', 'numerical_diagnostics', 'paired_rescoring', 'episode_influence',
                         'revision_facts', 'paired_results', 'r1_experiments', 'r1_identities',
                         'r1_saved_summary', 'r1_methods_summary'))
TABLE_FILES |= frozenset('tables_revision/' + name + '.tex' for name in
                         ('r1_all_methods', 'r1_calibration', 'r1_diagnostics', 'r1_success_summary', 'r1_stability', 'r1_estimators',
                          'r1_interval_sensitivity'))
FIGURE_FILES = frozenset({'figures_revision/response_geometry.pdf',
                          'figures_revision/solver_endpoint.pdf',
                          *(f'figures_revision/{name}.pdf' for name in
                            ('pipeline', 'response_mechanism', 'paired_effects', 'analytic_toys', 'numerical_diagnostics',
                             'r1_design', 'r1_saved_geometry', 'r1_success_tasks', 'r1_methods', 'r1_numerics'))})
FIGURE_FILES |= frozenset({'figures_revision/r1_tail_geometry.pdf', 'figures_revision/r1_offline_numerics.pdf'})
FRAGMENT_FILES = TABLE_FILES | frozenset({'appendix_aliasing.tex'})
SUPPLEMENT_FILES = frozenset({'supplementary_derivations.tex'})
TEX_PACKAGES = frozenset({'tmlr', 'url', 'hyperref', 'inputenc', 'caption', 'graphicx',
                          'placeins', 'amsmath', 'amssymb', 'amsthm', 'booktabs',
                          'algorithm', 'algorithmic', 'microtype', 'xcolor', 'fontspec',
                          'geometry', 'natbib', 'tabularx', 'array', 'longtable'})
DATA_DIRECTIVES = ('input', 'includegraphics', 'bibliography', 'bibliographystyle',
                   'documentclass', 'usepackage')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def selected_source(text, *, anonymous):
    # No verbatim/literal-percent environment occurs in this manuscript. Refuse
    # that extension until the transformation has a corresponding parser.
    if re.search(r'\\begin\{(?:verbatim\*?|lstlisting|minted)\}', text):
        raise ValueError('Literal environments require a reviewed anonymization parser')
    # Removing a comment-only line must not introduce a blank paragraph, which
    # breaks caption arguments containing source review trace markers.
    text = re.sub(r'(?m)^[ \t]*%[^\n]*(?:\n|$)', '', text)
    text = re.sub(r'(?<!\\)%[^\n]*', '', text)
    text = re.sub(r'\\newif\\ifanonymous\s*', '', text)
    token = re.compile(r'\\ifdefined\\TMLRAnonymous\b|\\ifanonymous\b|\\else\b|\\fi\b')
    stack, active, pieces, start = [], True, [], 0
    for match in token.finditer(text):
        if active:
            pieces.append(text[start:match.start()])
        value = match.group()
        if value in (r'\ifdefined\TMLRAnonymous', r'\ifanonymous'):
            stack.append((active, False))
            active = active and anonymous
        elif value == r'\else':
            if not stack or stack[-1][1]:
                raise ValueError('Unmatched or repeated anonymous conditional else')
            parent, _ = stack[-1]
            stack[-1] = (parent, True)
            active = parent and not anonymous
        else:
            if not stack:
                raise ValueError('Unmatched anonymous conditional end')
            active = stack.pop()[0]
        start = match.end()
        # TeX control words consume following whitespace. Leaving the command's
        # empty line behind can otherwise introduce a new paragraph boundary.
        following_line_end = re.match(r'[ \t]*\r?\n', text[start:])
        if following_line_end:
            start += following_line_end.end()
    if stack:
        raise ValueError('Unclosed anonymous conditional')
    if active:
        pieces.append(text[start:])
    return re.sub(r'\\anonymous(?:true|false)\s*', '', ''.join(pieces))


def anonymous_source(text, *, review_route=None):
    text = selected_source(text, anonymous=True)
    text = render_review_route(text, review_route, anonymous=True)
    # Preserve the old reviewed TMLR syntax, and accept the article's one
    # already-anonymous declaration only after selecting anonymous branches.
    text, count = re.subn(r'\\author\{\\name [^\n]*\n\\addr [^\n]*\}',
                         lambda _: r'\author{\name Anonymous authors}', text)
    article_author = re.findall(r'\\author\{(?:Anonymous author|)\}', text)
    author_commands = re.findall(r'\\author\b', text)
    if count != 1 and not (count == 0 and len(article_author) == len(author_commands) == 1):
        raise ValueError('Expected exactly one reviewed author declaration')
    assert_anonymous(text, 'paper.tex')
    return text


def manuscript_summary(text):
    """Describe the included abstract and disclosure without copying author fields."""
    text = selected_source(text, anonymous=True)
    abstract = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', text, re.S)
    disclosure = re.search(r'\\section\*\{AI-use disclosure\}\s*(.*?)(?=\\(?:section|bibliography)|\Z)', text, re.S)
    lines = []
    if abstract:
        plain = re.sub(r'\\([%&#_{}$])', r'\1', abstract[1])
        if '\\' not in plain and not re.search(r'(?<!\\)\$', abstract[1]):
            lines.append(f'Abstract length: {len(plain.split())} words.')
    if disclosure:
        lines.append('AI-use disclosure: ' + ' '.join(disclosure[1].split()))
    return '\n'.join(lines) + ('\n' if lines else '')


def assert_anonymous(text, name):
    lowered = text.lower()
    hits = [value for value in IDENTIFIERS if value in lowered]
    if hits:
        raise ValueError('Identifying text in ' + name + ': ' + ', '.join(hits))
    if re.search(r'(?i)(?:[a-z]:[\\/](?:users|home)[\\/]|/(?:Users|home|workspace)/)', text):
        raise ValueError('Local machine path in ' + name)


def member_name(name):
    """Require the same safe spelling for source lookup, disk output and ZIP."""
    if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*', name):
        raise ValueError('Invalid normalized relative POSIX member path: ' + repr(name))
    if any(part in {'.', '..'} for part in name.split('/')):
        raise ValueError('Invalid normalized relative POSIX member path: ' + repr(name))
    return name


def directives(text, command):
    # This is deliberately bounded to the current reviewed source syntax.
    # Bare filenames, macros, stars and nested option/argument braces require
    # a parser extension rather than being silently left outside the ZIP.
    pattern = re.compile(r'\\' + command + r'\b(?:\[[^\[\]{}]*\])?\{([^{}]+)\}')
    found = list(pattern.finditer(text))
    if len(found) != len(re.findall(r'\\' + command + r'\b', text)):
        raise ValueError('Unsupported manuscript data directive: ' + command)
    return [match.group(1) for match in found]


def manuscript_dependencies(text, *, top_level, supplement=False):
    # Third-party style files are separately preserved, reviewed dependencies.
    # This check applies to the manuscript and its table fragments, which must
    # not acquire another uncurated loading route inside an otherwise safe name.
    if re.search(r'\\(?:include|includeonly|graphicspath|DeclareGraphicsExtensions|'
                 r'InputIfFileExists|IfFileExists|openin|read|readline|catcode|csname|'
                 r'directlua|write18|RequirePackage|LoadClass)\b', text):
        raise ValueError('Unsupported manuscript data-loading directive')
    found = {command: directives(text, command) for command in DATA_DIRECTIVES}
    if not top_level:
        if any(found.values()):
            raise ValueError('Nested manuscript data directives require explicit review')
        return set()
    if supplement:
        if found['bibliography'] or found['bibliographystyle']:
            raise ValueError('Unreviewed standalone supplement bibliography')
    elif found['bibliography'] != ['references'] or found['bibliographystyle'] not in (['tmlr'], ['nhsjs']):
        raise ValueError('Changed bibliography or style target requires explicit review')
    if found['documentclass'] != ['article']:
        raise ValueError('Changed document class requires explicit review')
    packages = [name for group in found['usepackage'] for name in group.split(',')]
    required = ({'fontspec', 'geometry'} if supplement else
                {'tmlr'} if found['bibliographystyle'] == ['tmlr'] else {'fontspec', 'natbib', 'geometry'})
    if not required <= set(packages) or any(name not in TEX_PACKAGES for name in packages):
        raise ValueError('Unreviewed template package or package path')
    if 'fontspec' in packages:
        if (directives(text, 'setmainfont') != ['Times New Roman']
                or len(re.findall(r'\\setmainfont\{Times New Roman\}', text)) != 1):
            raise ValueError('Unreviewed manuscript main font')
        if re.search(r'\\(?:setotherlanguage|newfontfamily|fontspec|setmathfont|setsansfont|setmonofont)\b', text):
            raise ValueError('Unreviewed manuscript font-loading directive')
    names = set() if supplement else set(BASE_FILES)
    if found['bibliographystyle'] == ['nhsjs']:
        names.add('nhsjs.bst')
    for name in found['input']:
        name = member_name(name)
        name = name if Path(name).suffix else name + '.tex'
        if name not in FRAGMENT_FILES:
            raise ValueError('Unreviewed manuscript input: ' + name)
        names.add(name)
    for name in found['includegraphics']:
        name = member_name(name)
        if name not in FIGURE_FILES:
            raise ValueError('Unreviewed manuscript figure: ' + name)
        names.add(name)
    return names


def build(root, output, *, authorized_review=False, review_url_file=None, identified=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if identified and (authorized_review or review_url_file is not None):
        raise ValueError('Identified packages cannot receive a private review route')
    review = load_review_url(review_url_file)
    if review and (not authorized_review or output.is_relative_to(root)):
        raise ValueError('A private review route requires an authorized package outside the repository')
    validate_revision_assets(root)
    if output.exists():
        raise FileExistsError('Choose a fresh package directory')
    # Apply the same exact-byte decoding as the research supplement. Universal
    # newline conversion here would give two different anonymous source files.
    source = (root / 'paper/paper.tex').read_bytes().decode('utf-8')
    transformed = (render_review_route(selected_source(source, anonymous=False), anonymous=False)
                   if identified else anonymous_source(source, review_route=review))
    files = {'paper.tex': transformed.encode('utf-8')}
    names = manuscript_dependencies(transformed, top_level=True)
    if r'\bibliographystyle{nhsjs}' in transformed:
        names.update(name for name in SUPPLEMENT_FILES if (root / 'paper' / name).is_file())
    inputs = {'paper/paper.tex': digest((root / 'paper/paper.tex').read_bytes())}
    pending = set(names)
    while pending:
        name = min(pending)
        pending.remove(name)
        if name in files:
            continue
        member_name(name)
        path = (root / 'paper' / name).resolve()
        if not path.is_relative_to(root / 'paper') or not path.is_file():
            raise ValueError('Invalid manuscript dependency: ' + name)
        data = path.read_bytes()
        if path.suffix != '.pdf':
            assert_anonymous(data.decode('utf-8'), name)
        if name in FRAGMENT_FILES:
            manuscript_dependencies(data.decode('utf-8'), top_level=False)
        if name in SUPPLEMENT_FILES:
            dependencies = manuscript_dependencies(data.decode('utf-8'), top_level=True, supplement=True)
            names.update(dependencies)
            pending.update(dependencies - set(files))
        files[name] = data
        inputs['paper/' + name] = digest(data)
    template_provenance = validate_template_bytes(files)
    files['README.txt'] = (
        ('Identified manuscript source component.\n' if identified else
         'Anonymous manuscript source component, author-authorized review copy.\n' if authorized_review else
         'Anonymous manuscript source component, working draft.\n') +
        'Build the article with Tectonic: tectonic --only-cached --untrusted --reruns 3 paper.tex.\n'
        'Requires installed Times New Roman and an already populated TeX package cache.\n'
        'The legacy TMLR source can also use pdflatex, bibtex, then two pdflatex passes.\n'
        'Exact pinned TMLR files and both upstream license notices are preserved.\n'
        'The upstream repository license is Apache-2.0; tmlr.bst retains its LPPL-1.0-or-later notice.\n'
        'See tmlr-source.json and tmlr-LICENSE; no license override is asserted.\n'
        'This contains manuscript sources, not the complete code/data supplement.\n' +
        ('This archive contains the current manuscript and supplementary source.\n'
         'Use the separate data archives for authenticated scientific replay.\n' if 'figures_revision/r1_design.pdf' in names else '') +
        ('Technical validation is recorded in the accompanying verification. This archive does not establish a journal submission or receipt.\n' if authorized_review or identified else
         'Technical validation of this exact archive is recorded in the accompanying local verification. Human submission review remains open.\n')
    ).encode()
    if authorized_review or identified:
        files['README.txt'] = (
            ('Manuscript sources for the public revision.\n' if identified else
             'Manuscript sources for anonymous review.\n') +
            'paper.tex contains the article.\n' +
            manuscript_summary(transformed) +
            ('supplementary_derivations.tex contains the supplementary material.\n' if 'supplementary_derivations.tex' in names else '') +
            'Compile with Tectonic:\n'
            '    tectonic --only-cached --untrusted --reruns 3 paper.tex\n' +
            ('    tectonic --only-cached --untrusted --reruns 3 supplementary_derivations.tex\n' if 'supplementary_derivations.tex' in names else '') +
            'Times New Roman and a populated TeX package cache are required.\n'
            'The separate research and data archives provide scientific reproduction inputs and commands.\n'
            'Template provenance and upstream notices are retained in tmlr-source.json and tmlr-LICENSE.\n'
            'The TMLR template uses Apache-2.0; tmlr.bst retains its LPPL-1.0-or-later notice.\n'
        ).encode()
    manifest = dict(kind='identified_manuscript_sources' if identified else 'anonymous_manuscript_sources', status=(
                    'public_revision' if identified else
                    'anonymous_review_copy' if authorized_review else 'working_draft_not_submission_ready'),
                    artifacts_sha256={name:digest(data) for name,data in sorted(files.items())})
    files['manifest.json'] = (json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode()
    # Validate every output member, including generated templates, before
    # creating any output. A source-path containment check alone is insufficient.
    for name in files:
        member_name(name)
    output.mkdir(parents=True, exist_ok=False)
    work = output / 'sources'
    work.mkdir()
    for name,data in files.items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    archive = output / ('manuscript-sources.zip' if identified else
                        'anonymous-manuscript-sources.zip' if authorized_review else 'anonymous-manuscript-sources-draft.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as package:
        for name,data in sorted(files.items()):
            info = zipfile.ZipInfo(name, date_time=(1980,1,1,0,0,0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            package.writestr(info,data)
    provenance = dict(canonical_inputs_sha256=inputs, template_provenance=template_provenance,
                      private_review_route=review_binding(review),
                      source_transform=('identified_branch_only_comments_removed' if identified else 'anonymous_branch_only_comments_and_author_removed'),
                      package_sha256=digest(archive.read_bytes()), files=len(files),
                      further_checks=['compile_exact_derivative','all_page_render_review','PDF_text_metadata_links_embedded_assets',
                                      'complete_anonymous_code_data_supplement','scientific_and_author_specific_submission_gates'])
    (output / 'private-provenance.json').write_text(json.dumps(provenance,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(archive=str(archive),sha256=provenance['package_sha256'],files=len(files))))
    return provenance


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--authorized-review', action='store_true', help='Use only with owner authorization for the anonymous review copy; does not imply validation or submission')
    parser.add_argument('--review-url-file', type=Path, help='Private review URL file; never included in the archive')
    parser.add_argument('--identified', action='store_true', help='Export the identified publication branch without any review route')
    args = parser.parse_args()
    build(Path(__file__).resolve().parents[1], args.out, authorized_review=args.authorized_review,
          review_url_file=args.review_url_file, identified=args.identified)
