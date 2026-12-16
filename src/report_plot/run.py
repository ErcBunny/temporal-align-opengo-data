"""Render the report figures and their HTML index from the audit outputs.

All values are read from the audit outputs: the per-dataset alignment JSON files, the
representative take and correction-search pages, and the learned L/R model bundle under
lr_model/.  Figures are written to <out>/assets/ and the page to <out>/index.html.

Usage
-----
    python src/report_plot/run.py [--audit-dir DIR] [--out DIR]

--audit-dir defaults to the repository's audit_ws directory and --out to scratch/plots
under the repository root.  Relative paths are resolved from the current directory.
"""

import argparse
import sys
from pathlib import Path

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from report_plot import common, lr, page, reference, takes

REPO_ROOT = Path(__file__).resolve().parents[2]
FIXED_INPUTS = tuple(dict.fromkeys(reference.INPUTS + takes.INPUTS + lr.INPUTS))


def missing_inputs(audit_dir):
    """The required audit inputs missing from ``audit_dir`` (empty when complete)."""
    missing = [rel for rel in FIXED_INPUTS if not (audit_dir / rel).is_file()]
    corpus = audit_dir / 'lr_model/corpus'
    if not corpus.is_dir() or not any(corpus.glob('*.csv')):
        missing.append('lr_model/corpus/*.csv')
    return missing


def main():
    parser = argparse.ArgumentParser(
        description='Generate the report figures and index.html from the audit outputs.')
    parser.add_argument('--audit-dir', type=Path, default=REPO_ROOT / 'audit_ws',
                        help='root containing each dataset audit and lr_model/ '
                             '(default: <repository>/audit_ws)')
    parser.add_argument('--out', type=Path, default=REPO_ROOT / 'scratch' / 'plots',
                        help='output directory for index.html and assets/ '
                             '(default: <repository>/scratch/plots)')
    args = parser.parse_args()

    audit_dir = args.audit_dir.resolve()
    missing = missing_inputs(audit_dir)
    if missing:
        raise SystemExit('report_plot: missing audit inputs under ' + str(audit_dir) + ':\n  '
                         + '\n  '.join(missing))

    out_dir = args.out.resolve()
    assets_dir = out_dir / 'assets'
    assets_dir.mkdir(parents=True, exist_ok=True)
    common.apply_style()
    reference.render(audit_dir, assets_dir)
    takes.render(audit_dir, assets_dir)
    lr.render(audit_dir, assets_dir)
    page.write_index(out_dir)
    print('report_plot:', out_dir / 'index.html', flush=True)


if __name__ == '__main__':
    main()