"""Small learned-audit releases exercise page adapters and shared report calculations."""

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from audit_core import lr_pages, lr_refine, lr_report, lr_snapshot, pageshell
from audit_core import params as P

WIPPERMAN_PAGE_COLUMNS = ('initial_correction_ms', 'refinement_ms', 'refinement_limit_ms',
    'refinement_status', 'score_gain', 'rescue_status', 'rescue_vote_fraction', 'rescue_windows')


@pytest.fixture
def recordings(tmp_path):
    def row(take, when, correction):
        valid = np.isfinite(correction)
        fields = dict.fromkeys(lr_refine.REFINEMENT_COLUMNS, np.nan)
        fields.update(initial_correction_ms=correction, refinement_ms=50., refinement_limit_ms=200.,
                      refinement_status='weak_peak_recovered' if valid else None, score_gain=.3,
                      rescue_status='accepted' if valid else None, rescue_vote_fraction=1., rescue_windows=4)
        return dict(take='S/' + take, subject='S', condition=take, duration_s=1., timing='both ends agree',
                    start_off_ms=0., end_off_ms=0., gap_rows_l=0, gap_rows_r=0, omitted_rows=0,
                    long_gap_rows=0, model='ours', when=when, correction_ms=correction,
                    correction_rows=correction / 10, candidate='head' if valid else None,
                    p_platt=(.7 if when == 'before' else .2) if valid else np.nan,
                    p_logit=(.8 if when == 'before' else .1) if valid else np.nan, **fields)
    rows = [row('walk', 'before', 10.), row('walk', 'after', 10.), row('empty', 'before', np.nan)]
    for ds in ('gaitvibe', 'wipperman'):
        pd.DataFrame(rows).to_csv(tmp_path / f'{ds}_corrected.csv', index=False)
        np.savez(tmp_path / f'{ds}_curves.npz', take=['S/empty', 'S/walk'], span=2,
                 ours=[[np.nan] * 5, [.1, .2, .3, .8, .2]], local_half=1,
                 local_centre=[0, 1], local_ours=[[np.nan] * 3, [.3, .8, .2]])
        before = pd.DataFrame(rows)[lambda t: t.when == 'before'].copy()
        before['n_windows'] = [4, 0]
        before['shift_ms'] = 0
        before['s0'], before['sbest'], before['best_ms'] = .2, .8, 10.
        pd.concat([before, before.assign(shift_ms=100)]).to_csv(tmp_path / f'{ds}.csv', index=False)
    return tmp_path


@pytest.mark.parametrize('dataset', ['gaitvibe', 'wipperman', 'imbalansense'])
def test_session_jobs_render_scored_and_unscored_pages(recordings, dataset, monkeypatch):
    module = importlib.import_module(f'audits.{dataset}.pages')
    data = importlib.import_module(f'audits.{dataset}.data')
    cfg = importlib.import_module(f'audits.{dataset}.settings').load_config(ROOT / f'cfg/audit_{dataset}.yaml')
    columns = WIPPERMAN_PAGE_COLUMNS if dataset == 'wipperman' else lr_refine.REFINEMENT_COLUMNS
    table, curves = lr_pages.session_table(recordings, 'gaitvibe' if dataset == 'imbalansense' else dataset, columns)
    with curves:
        assert list(table['take']) == ['S/empty', 'S/walk']
        jobs = lr_pages.session_jobs(cfg, recordings, table, curves,
                                     {'S/empty': Path('empty.txt'), 'S/walk': Path('walk.txt')})
    assert jobs[0][5:7] == (None, 'S/walk') and jobs[1][5:7] == ('S/empty', None)
    assert np.isnan(jobs[0][4]['logit_after']) and jobs[0][4]['candidate'] == ''
    if dataset == 'wipperman':
        assert set(lr_refine.REFINEMENT_COLUMNS) & jobs[1][4].keys() == set(WIPPERMAN_PAGE_COLUMNS)
    if dataset == 'imbalansense':
        jobs = [(cfg, path, row['subject'], row['condition'], curve,
                 dict(row, intensity=1, ours_before=row['logit_before'], ours_after=row['logit_after']),
                 previous, following, out)
                for cfg, path, _, curve, row, previous, following, out in jobs]
    left = np.zeros((64, 6));left[:, 0] = np.arange(64.)
    right = left * 2
    def read(path, gap):
        bad = np.zeros((64, 2), bool); bad[10, 1] = True
        return left, right, bad, dict(t0_s=0., subject='S', condition=path.stem,
                                                   start_off_ms=0., end_off_ms=0.)
    monkeypatch.setattr(data, 'read', read)
    real_write = pageshell.write_figure
    captured = []
    def write(fig, *args, **kwargs):
        captured.append(fig)
        return real_write(fig, *args, **kwargs)
    monkeypatch.setattr(pageshell, 'write_figure', write)
    with P.scope({}):
        for job in jobs:
            assert module.recording_page(job) == job[3 if dataset == 'imbalansense' else 2]
    assert np.isfinite(captured[0].data[0].y[10])
    assert np.isnan(captured[0].data[1].y[10])
    # A missing correction preserves the right-foot time axis; +10 ms moves it earlier.
    np.testing.assert_allclose(captured[0].data[3].x, np.arange(64) / 100)
    np.testing.assert_allclose(captured[1].data[3].x, np.arange(64) / 100 - .01)
    missing = (recordings / 'S/empty.html').read_text()
    assert 'no correction (no window where both feet move)' in missing
    if dataset != 'imbalansense':
        assert 'not scored' in missing
    if dataset == 'wipperman':
        assert 'weak-peak fallback: 100% support in 4 windows' in (recordings / 'S/walk.html').read_text()


@pytest.mark.parametrize('dataset', ['gaitvibe', 'wipperman'])
def test_shared_reports_keep_missing_after_out_of_scored_statistics(recordings, dataset):
    cfg = dict(session=dict(span_ms=200, synced_max_ms=10, desync_min_ms=30))
    exported = '\n'.join(lr_report.exported_sections(cfg, recordings, dataset=dataset,
        label='Example', conditions=['walk', 'empty'], timing=['both ends agree'], endpoint_proxy=True))
    assert '2 sessions of 1 participants; usable (at least one window where both feet move): 1.' in exported
    assert 'Endpoint proxy only (unverified)' in exported
    corrected = '\n'.join(lr_report.corrected_sections(cfg, recordings, dataset=dataset,
        introduction=lambda counts: [f"remaining {counts['either']}", '']))
    assert 'remaining 0' in corrected
    assert '| logistic (the sweep) | 1.000 | 0.000 | 0.800 | 0.100 |' in corrected
    assert 'no correction' in corrected


def test_model_report_uses_bound_tables_instead_of_other_workspace_data(tmp_path):
    corpus, model = tmp_path / 'input', tmp_path / 'model'
    corpus.mkdir();model.mkdir()
    (corpus / 'example.csv').write_text('subject,take,length\ns1,t1,360000\ns1,t2,360000\n')
    np.savez(corpus / 'example.npz', L=[1], R=[1])
    for p in ('best.pt', 'norm.npz', 'heads.json'):(model / p).write_bytes(p.encode())
    pd.DataFrame([dict(dataset='example',subject='s1',split='train')]).to_csv(model/'split.csv',index=False)
    lr_snapshot.capture(model,corpus,['example'])
    (model/'config.yaml').write_text(yaml.safe_dump(dict(evaluation=dict(session_s=20))))
    pd.DataFrame([dict(epoch=0,val_auc=.7),dict(epoch=1,val_auc=.9)]).to_csv(model/'metrics.csv',index=False)
    rows=[dict(dataset=ds,model='ours',head=h,n=2,auroc=.9,ap=.8,brier=.1,ece=.1,
               fpr=.1,tpr=.9,balanced_acc=.9) for ds in ('all','example') for h in ('platt','logit')]
    pd.DataFrame(rows).to_csv(model/'evaluation.csv',index=False)
    pd.DataFrame([dict(model='ours',head=h,abs_shift_ms=0,flagged=0.) for h in ('platt','logit')]).to_csv(model/'rates_by_shift.csv',index=False)
    (corpus/'example.csv').write_text('subject,take,length\ns2,other,1\n')
    cfg=dict(data=dict(grid_ms=10),session=dict(synced_max_ms=10,desync_min_ms=30))
    text='\n'.join(lr_report.model_sections(cfg,model,label='Example'))
    assert '| example | 2 | 2 | 2.0 | 1 / 0 / 0 |' in text
    assert '2 epochs' in text and 'at epoch 1' in text


def test_reliability_bins_use_equal_width_intervals_and_balanced_prior():
    from report_plot import lr

    # Imbalanced dataset (40 positives vs 10 negatives) calibrated for a 50% prior:
    # inside [0.4, 0.5), balanced prevalence is (4/40)/(4/40 + 1/10) = 0.50 (raw is 0.80).
    p = np.array([0.05] * 9 + [0.45] * 5 + [0.95] * 36)
    y = np.array([0] * 9 + [0, 1, 1, 1, 1] + [1] * 36)

    xs, ys, ns, lo, hi = lr._reliability_bins(p, y, bins=10, balanced=True)
    assert len(xs) == 3
    assert ns.tolist() == [9, 5, 36]
    np.testing.assert_allclose(xs, [0.05, 0.45, 0.95], atol=1e-6)
    np.testing.assert_allclose(ys, [0.0, 0.5, 1.0], atol=1e-6)
    assert np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))
    assert np.all(lo <= ys) and np.all(ys <= hi)

    cal = lr._calibration_metrics(p, y, bins=10, balanced=True)
    np.testing.assert_allclose(cal['ece'], 0.05, atol=1e-6)
    np.testing.assert_allclose(cal['brier'], 0.0275, atol=1e-6)
