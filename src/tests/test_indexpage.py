"""Index offset anchors and their sorting/histogram data: python src/tests/test_indexpage.py."""

import html
import os
import re
import sys
import tempfile
from pathlib import Path

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

import numpy as np

from audit_core import fitting, indexpage


def text(cell):
    return html.unescape(re.sub('<[^>]+>', '', str(cell)))


def test_reanchoring_preserves_correction():
    """A different sample rate per pair, multiple segments and signed rates retain the same time map."""
    for fps in (100, 148.148, 240):
        corr = dict(fps=fps, segs=[(0, 1001), (1001, 3000)], offsets=[10., -20.],
                    rates=[1000., -2000.], centres=[2., 8.], active=[True, True])
        cells = indexpage.offset_cells(corr)
        midpoints = [(a + b - 1) / (2 * fps) for a, b in corr['segs']]
        offsets = [fitting.line_at(corr, j, c) for j, c in enumerate(midpoints)]
        assert [text(cell.fit) for cell in cells] == ['10.0', '-20.0']
        assert [text(cell) for cell in cells] == [f'{d:.1f}' for d in offsets]
        rebased = dict(corr, offsets=offsets, centres=midpoints)
        np.testing.assert_allclose(fitting.corrected_times(3000, fps, corr),
                                   fitting.corrected_times(3000, fps, rebased), atol=1e-12)


def test_inactive_anchor():
    for rate in (None, float('nan')):
        cell = indexpage.offset_cell(17., rate, 2., 100., False, 'Too little motion; rate not fitted.')
        assert text(cell) == text(cell.fit) == '17.0*'
        assert 'Too little motion' in cell and 'Too little motion' in cell.fit


def test_midpoint_excludes_fitting_padding():
    """UnderPressure's fit may extend beyond the file; report the real samples' midpoint on that grid."""
    corr = dict(fps=100., segs=[(0, 2000)], offsets=[10.], rates=[1000.], centres=[8.],
                active=[True], midpoints=[12.])
    assert text(indexpage.offset_cells(corr)[0]) == '14.0'


def test_explicit_midpoints_without_frame_grid():
    corr = dict(offsets=[10.], rates=[1000.], centres=[8.], active=[True], midpoints=[12.])
    cell, = indexpage.offset_cells(corr)
    assert text(cell) == '14.0'
    assert text(cell.fit) == '10.0'


def test_mismatched_segment_arrays_rejected():
    """An omitted segment must fail explicitly, even with assertions disabled by python -O."""
    corr = dict(fps=100., segs=[(0, 1000), (1000, 2000)], offsets=[10., 20.],
                rates=[1000., -1000.], centres=[2., 8.], active=[True, True], midpoints=[5., 15.])
    for key in ('segs', 'offsets', 'rates', 'centres', 'active', 'midpoints'):
        broken = dict(corr, **{key: corr[key][1:]})
        with np.testing.assert_raises_regex(ValueError, 'matching lengths'):
            indexpage.offset_cells(broken)


def fixture(out):
    """A sort reverses between anchors; a hatched outlier is excluded and segment rows stay together."""
    a = indexpage.offset_cell(10, 1000, 0, 20)
    b = indexpage.offset_cell(25, -1000, 0, 5)
    inactive = indexpage.offset_cell(17, None, 2, 100, False, 'Too little motion.')
    excluded = indexpage.offset_cell(900, 1000, 0, 100)
    indexpage.write_index(out, 'Offset anchors', '<h3>Offset anchors</h3>',
                          [('', ['Take']), ('L foot', ['Offset', 'Rate'])],
                          [([['A', '↳ segment 2'], [a, inactive], ['1000', '']], None),
                           ([['B'], [b], ['-1000']], None),
                           ([['C'], [excluded], ['1000']], [False, True, True])])


def test_index_views():
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        fixture(out)
        page = (out / 'index.html').read_text()
        assert 'value="midpoint" checked' in page
        assert 'data-key-fit="10.0|17.0*"' in page
        assert 'data-key-midpoint="30.0|17.0*"' in page
        assert 'data-key="30.0|17.0*"' in page
        assert 'data-offset-view="fit" hidden' in page
        assert 'n 3, min 17.00, median 20.00, max 30.00' in page
        assert 'n 3, min 10.00, median 17.00, max 25.00' in page
        assert 'data-key-fit="900.0"' in page
        assert 'class="offset-value" data-tip=' in page
        assert 'class="hist gs" data-tip="n 3, min 17.00, median 20.00, max 30.00' in page
        assert 'data-offset-midpoint=' not in page  # midpoint HTML is cached from the initial cell


def test_constant_shift_index():
    """An audit with only constant shifts (ImbalanSense) has no meaningless anchor toggle."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder)
        indexpage.write_index(out, 'Constant shift', '', [('', ['Recording', 'Shift (ms)'])],
                              [([['A'], '10'], None)])
        assert '<fieldset' not in (out / 'index.html').read_text()


if __name__ == '__main__':
    tests = (test_reanchoring_preserves_correction, test_inactive_anchor, test_midpoint_excludes_fitting_padding,
             test_explicit_midpoints_without_frame_grid, test_mismatched_segment_arrays_rejected,
             test_index_views, test_constant_shift_index)
    for test in tests:
        test()
        print(f'{test.__name__}: passed')
