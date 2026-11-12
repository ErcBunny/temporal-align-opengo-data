"""UnderPressure result projection with its exact released clock maps."""

from audit_core import reporting
from .settings import FEET, NEWTON_REFS


def summarize(sig, met, cor):
    """Project existing foot corrections without running fitting or plotting."""
    tx, fi = sig['t_xsens'], sig['fps_insole']
    t0, t1 = sig['window']
    def foot_summary(foot):
        """The per-pair summary (for the index cells, indexpage.index_cells()) and the numbers of the alignment file."""
        s, sg, m = sig[foot], sig[foot]['seg'], met[foot]
        c = sg['corr']
        return dict(segs=c['segs'], fps=fi, midpoints=sg['midpoints'], cut_times=c['cut_times'],
                    entering_offsets=c.get('entering_offsets', c['offsets']),
                    breakpoints=sg['breakpoints'], offsets=c['offsets'],
                    centres=c['centres'], active=c['active'], rates=c['rates'], rate_widths=c['rate_widths'],
                    fit_status=c['fit_status'], fine_samples=c['fine_samples'], rate_search=c['rate_search'],
                    rate_spans=c['rate_spans'], offset_spans=c['offset_spans'], ellipses=c['ellipses'],
                    ncc=(sg['ncc']['official'], sg['ncc_corr']), rms=sg['rms'],
                    margin=sg['margin'], official_rate=s['rate_ppm'],
                    clock_rates=[s['rate_ppm'] - rate for rate in c['rates']],
                    candidates=sg['candidates'], merged=sg['merged'], misfit_removed=sg['misfit_removed'],
                    keep=sg['keep'],
                    insole_segs=sg['segs'], seg_index=sg['seg_index'], maps=sg['maps'], centres_x=sg['centres_x'],
                    sync_frames=s['sync_frames'], empty_frac=m['empty_frac'], ncc_window=m['ncc_in'],
                    ncc_extrapolated=m['ncc_out'], ncc_channels=sg['ncc_channels'], reporting=sg['reporting'],
                    decision_metrics=sg['decision_metrics'], normalization=sg.get('normalization'),
                    motion_evidence=c.get('motion_evidence', []),
                    breakpoint_locations=sg.get('breakpoint_locations', []))

    summary = {foot: foot_summary(foot) for foot in FEET}
    summary.update(Newton={r: (met['Newton'][r], cor['newton_ncc'][r]) for r in NEWTON_REFS}, window_s=(t0, t1),
                   fps_insole=fi, fps_xsens=sig['fps_xsens'], n_frames_insole=len(sig['L_Foot']['t']),
                   n_rows=sig['n_rows'], n_frames_xsens=len(tx), sync_rows=sig['sync_rows'], gaps=sig['gaps'])
    summary['reporting'] = reporting.collect(dict(feet={f: sig[f]['seg'] for f in FEET}, Newton=cor))
    summary['decision_metrics'] = reporting.collect_decisions(dict(feet={f: sig[f]['seg'] for f in FEET}, Newton=cor))
    return summary
