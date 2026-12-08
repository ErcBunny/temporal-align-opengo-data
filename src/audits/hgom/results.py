"""Fit a HGOM session and project its results before constructing any page."""

from audit_core import fitting, reporting, pipeline, params as P
from . import settings as S
from .settings import FEET, FOOT_SITE, INSOLE_FPS, SIDE
from .data import load_masters, load_session, qtm_recordings, session_files
from .fit import (channels_on_master, cluster_ncc, crop_starts, insole_forces,
                  insole_master_fit, jump_check, newton_check, physilog_sync, qtm_line)


def insole_summary(r):
    """A foot's insole clock (fit.insole_master_fit()) for the index and the alignment file: its frames' start T0
    (.go epoch s), the coarse lag and its NCC, per segment its span and centre (s from T0), insole time minus master
    time at the centre (ms, both from the master's header start) and rate (ppm), the NCC and residual RMS (as placed
    by the coarse lag, corrected), the margin, the breakpoints (s from T0, step ms); and for indexpage.index_cells()
    and alignfile.pair_json() the correction (fitting.correct()) with its offsets and their plateaus as insole minus
    master (ms)."""
    t = lambda k: k / INSOLE_FPS
    segments = [dict(start_s=t(a), end_s=t(b), centre_s=c, offset_ms=d, rate_ppm=rate, rate_span=span)
                for (a, b), c, d, rate, span in zip(r['segs'], r['centres'], r['offsets_abs_ms'], r['rates'],
                                                    r['rate_spans'])]
    return dict(T0=r['T0'], master_start=r['shown']['master_start'], lag_s=r['lag'], coarse_ncc=r['coarse_ncc'],
                coarse_margin=r['coarse_margin'], ncc=[float(v) for v in r['ncc']],
                rms=[float(v) for v in r['rms']], margin=r['margin'], segments=segments,
                breakpoints=[(float(ts), float(step)) for (ts, *_), step in
                             zip(r['breakpoints'], fitting.breakpoint_steps(r))],
                offsets=list(r['offsets_abs_ms']), rates=list(r['rates']), centres=list(r['centres']), fps=INSOLE_FPS,
                entering_offsets=[d-1000*r['lag'] for d in r.get('entering_offsets', r['offsets'])],
                cut_times=list(r['cut_times']), active=list(r['active']), segs=[(int(a), int(b)) for a, b in r['segs']],
                offset_spans=[None if p is None else (p[0] - 1000 * r['lag'], p[1] - 1000 * r['lag'], p[2])
                              for p in r['offset_spans']],
                rate_spans=list(r['rate_spans']), rate_widths=list(r['rate_widths']), ellipses=list(r['ellipses']),
                fit_status=list(r['fit_status']), fine_samples=list(r['fine_samples']),
                rate_search=[dict(s, **({'support_offsets_ms': [v - 1000 * r['lag'] for v in s['support_offsets_ms']]}
                                       if 'support_offsets_ms' in s else {})) for s in r['rate_search']],
                n_frames=len(r['tau']), reporting=r['reporting'], decision_metrics=r['decision_metrics'],
                normalization=r.get('normalization'), motion_evidence=r.get('motion_evidence', []),
                breakpoint_locations=r.get('breakpoint_locations', []))


def audit_session(session, data_dir, tz, prior=None):
    """Return the established summary and the signals required to render it."""
    master = load_masters(data_dir).get(session)
    insoles, physilogs = load_session(data_dir, session, tz)
    files = session_files(data_dir, session)
    out = dict(master=master, sync={}, qtm=None, recordings=[], insoles={foot: None for foot in FEET}, newton=None,
               reason=None)
    if master not in physilogs:
        out['reason'] = f'no recording of the master Physilog ({master})'
        return out, None
    sync = physilog_sync(physilogs, master)
    out['sync'] = {site: dict({k: v[k] for k in ('a', 'b', 'rate_ppm', 'n', 'rms_ms', 'master')},
                              file=files['bins'][site].name, start_s=physilogs[site]['start'],
                              fps=physilogs[site]['fps'], n_samples=len(physilogs[site]['acc']))
                   for site, v in sync.items()}
    master_start = physilogs[master]['start']
    skip = {entry.split(':', 1)[0].strip(): entry.split(':', 1)[-1].strip() for entry in S.QTM_SKIP}
    recordings = qtm_recordings(data_dir, session, tz)
    if session in skip:
        qtm = dict(anchors=[], recordings=[], reason=f'not done: {skip[session]}')
    else:
        on_master = channels_on_master(physilogs, sync)
        qtm = qtm_line(session, recordings, physilogs, sync, master, on_master, prior)
        if 'offset_ms' in qtm:
            qtm['crops'] = crop_starts(recordings, physilogs, on_master, master_start, qtm, master)
            crops = {c['recording']: c for c in qtm['crops']}
            for rec in recordings:
                c = crops.get(rec['name'])
                if c is not None and c['best'] is not None:
                    rec['crop'] = c['crop'] if c['crop'] is not None else c['likely']
                    rec['crop_found'] = c['crop'] is not None
            qtm['cluster_ncc'] = cluster_ncc(recordings, physilogs, on_master, master_start, qtm)
    pending = {}
    for foot, site in FOOT_SITE.items():
        if insoles and site in physilogs:
            pair = insole_master_fit(insoles[foot], physilogs[site], (sync[site]['a'], sync[site]['b']),
                                     master_start, selection_only=True)
            if pair is None:
                out['reason'] = out['reason'] or f'the {SIDE[foot]} insole does not overlap its foot Physilog'
                continue
            pending[foot] = pair
    selections = pipeline.reaccept_groups({foot: pair[0] for foot, pair in pending.items()},
                                          groups=[tuple(FEET)], window_s=P.REACCEPT_WINDOW_S)
    fits = {foot: None for foot in FEET}
    for foot, (_, build) in pending.items():
        fits[foot] = build(selections[foot])
        out['insoles'][foot] = dict(insole_summary(fits[foot]), file=files['go'].name)
    if not insoles:
        out['reason'] = 'no insole recording'
    site = S.NEWTON_SITE
    forces = insole_forces(insoles, fits) if insoles else None
    newton = (newton_check(forces, physilogs[site], (sync[site]['a'], sync[site]['b']))
              if site in physilogs else None)
    out['newton'] = None if newton is None else [float(v) for v in newton['ncc']]
    out['reporting'] = reporting.collect(dict(feet=fits, Newton=newton))
    out['decision_metrics'] = reporting.collect_decisions(dict(feet=fits, Newton=newton))
    if 'offset_ms' in qtm:
        qtm['jumps'] = jump_check(recordings, insoles, fits, master_start, qtm)
        jumps = {c['recording']: c for c in qtm['jumps']}
        for rec in recordings:
            c = jumps.get(rec['name'])
            if c is not None and rec['cropped']:
                rec['crop'] = c['crop'] if c['crop'] is not None else c['likely']
                rec['crop_found'] = c['crop'] is not None
    out['qtm'] = dict(qtm, master_start=master_start)
    status = lambda r: 'uncropped' if not r['cropped'] else None if r.get('crop') is None else \
        'found' if r['crop_found'] else 'most likely'
    out['recordings'] = [dict(name=r['name'], file=f'{session}_{r["name"]}.c3d', kind=r['kind'], start_s=r['start'],
                              frames=r['frames'], uncropped_frames=r['uncropped'],
                              crop_frame=0 if not r['cropped'] else r.get('crop'), crop=status(r))
                         for r in recordings]
    return out, dict(sync=sync, qtm=qtm, recordings=recordings, fits=fits,
                     forces=forces, newton=newton, physilogs=physilogs)


def clock_dependency_job(job):
    """Compute a current-source donor clock without fitting insoles or rendering pages."""
    from .settings import apply_settings
    session, data_dir, tz, settings = job
    apply_settings(settings)
    master = load_masters(data_dir).get(session)
    _, physilogs = load_session(data_dir, session, tz)
    if master not in physilogs or any(s.split(':', 1)[0].strip() == session for s in S.QTM_SKIP):
        return session, None
    sync = physilog_sync(physilogs, master)
    on_master = channels_on_master(physilogs, sync)
    line = qtm_line(session, qtm_recordings(data_dir, session, tz), physilogs, sync, master, on_master)
    return session, (master, line['rate_ppm']) if 'rate_ppm' in line else None
