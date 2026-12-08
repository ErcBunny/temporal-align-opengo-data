"""The audit of one WearGait-PD take: each pair's breakpoint search and correction (audit_core.fitting), its metrics
and checks."""

import numpy as np

from audit_core import fitting, pipeline, sigproc, reporting, params as P

from . import settings as S
from .settings import FEET, FPS, WALKWAY, WALKWAY_LABELS
from .signals import extract, force_series, on_mat, shank_sync, stride_period


def lag_nccs(x, y_at, shifts, min_count=2):
    """ncc0(x, y_at(s)) for each of the ``shifts``: x (frames, channels), y_at(s) (len(s), frames, channels) the
    reference at the frames shifted by each of s; over the frames where both are defined, per shift. The shifts
    go in chunks (memory: a long mat take has tens of thousands of frames)."""
    out = []
    step = max(1, 2 ** 21 // x.size)
    for k in range(0, len(shifts), step):
        y = y_at(shifts[k:k + step])
        ok = (np.isfinite(y).all(axis=2) & np.isfinite(x).all(axis=1))[..., None]
        n = ok.sum(axis=1)
        with np.errstate(invalid='ignore', divide='ignore'):
            a = np.where(ok, x - np.where(ok, x, 0).sum(axis=1, keepdims=True) / n[:, None], 0)
            b = np.where(ok, y - np.where(ok, y, 0).sum(axis=1, keepdims=True) / n[:, None], 0)
            rho = (a * b).sum(axis=(1, 2)) / np.sqrt((a * a).sum(axis=(1, 2)) * (b * b).sum(axis=(1, 2)))
            out.append(np.where(n[:, 0] >= min_count, rho, np.nan))
    return np.concatenate(out)


def walkway_fit(sensor, ref, passes, max_shift_s, *, sensor_use=None, ref_use=None):
    """The walkway's offset (ms, positive: the walkway is late) and clock rate (ppm) on the clock of ``ref``, the
    insole forces on some time base. The walkway is one device, one clock: one offset and rate for both feet.
    The walkway foot pressures (``sensor``, (n, feet), each z-scored) are the sensor side, on the frames
    ``passes`` (both feet on their passes over the mat: off them the walkway reads 0 whatever the foot does), and
    ``ref`` ((n, feet), defined throughout the insole recordings) is read at the walkway frames' corrected
    times; the NCC is multichannel. A coarse max-NCC shift within +/- ``max_shift_s`` (less than half the take's
    stride: a stride alias lies beyond it), then fitting.correct() without breakpoints over WX_RATES_PPM, and the NCC
    peak margin. Returns the correction (fitting.correct()) with ncc, margin and max_shift_s, or None with too few
    frames. Independent observation masks survive filtering and force warping;
    filled values never establish observation support or normalization samples."""
    sensor_valid = np.isfinite(sensor).all(axis=1)
    reference_valid = np.isfinite(ref).all(axis=1)
    if sensor_use is not None:
        sensor_valid &= sensor_use
    if ref_use is not None:
        reference_valid &= ref_use
    eligible = np.zeros(len(passes), bool)
    eligible[sigproc.scored(len(passes), FPS)] = True
    use = passes & eligible & sensor_valid
    ref_norm = passes & eligible & reference_valid
    minimum = max(2, int(np.ceil(S.WX_MIN_COVER_S * FPS)))
    if use.sum() < minimum or ref_norm.sum() < minimum:
        return None
    sm, ss = sensor[use].mean(axis=0), sensor[use].std(axis=0)
    rm, rs = ref[ref_norm].mean(axis=0), ref[ref_norm].std(axis=0)
    if not (np.isfinite(ss).all() and np.isfinite(rs).all() and (ss > 0).all() and (rs > 0).all()):
        return None
    sen, rf = (sensor - sm) / ss, sigproc.bridge_gaps((ref - rm) / rs)
    R = int(round(max_shift_s * FPS))
    query_valid = eligible & reference_valid
    fr = np.flatnonzero(use)

    def at_lags(shifts):
        idx = fr[None, :] - shifts[:, None]
        safe = idx.clip(0, len(rf) - 1)
        valid = (idx >= 0) & (idx < len(rf)) & query_valid[safe]
        return np.where(valid[..., None], rf[safe], np.nan)

    coarse = lag_nccs(sen[fr], at_lags, np.arange(-R, R + 1),
                      min_count=minimum)
    if not np.isfinite(coarse).any():
        return None
    s0 = int(np.nanargmax(coarse)) - R
    # Both correction stages must retain the auxiliary fit's own coverage floor.
    with P.scope(dict(P.current()) | {'CP_MIN_COMMON_S': max(P.CP_MIN_COMMON_S, S.WX_MIN_COVER_S)}):
        corr = fitting.correct(sen, rf, [], [s0 * 1000 / FPS], FPS, rates=S.WX_RATES_PPM,
                               use=use, ref_use=reference_valid)
    tau = fitting.corrected_times(len(sen), FPS, corr)
    rf_at = sigproc.at_times(rf, tau, FPS, ref_use=reference_valid)
    before = use & query_valid
    ok = use & np.isfinite(rf_at).all(axis=1) & sigproc.valid_on_grid(query_valid, np.arange(len(rf)) / FPS, tau)
    corr.update(ncc=(sigproc.ncc0(sen[before], rf[before]), sigproc.ncc0(sen[ok], rf_at[ok])),
                rms=(sigproc.rms(sen[before], rf[before]), sigproc.rms(sen[ok], rf_at[ok])),
                margin=fitting.peak_margin(sen, rf, corr, FPS, use=use,
                                           ref_use=reference_valid), sen=sen, ref=rf, ref_at=rf_at, use=use,
                sensor_use=sensor_valid, ref_use=reference_valid, decision_use=ok,
                max_shift_s=max_shift_s)
    # The walkway diagnostic retains only grid/refinement flags; results.summarize()
    # applies the full shared set to each foot.
    corr['flags'] = [f for f in fitting.quality_flags(corr)
                     if f in ('rate at grid end', 'offset at grid end', 'rate grid unresolved', 'rate refinement undefined')]
    return corr


def walkway_lags(fit, frames):
    """The walkway's own lag around a walkway fit (walkway_fit()) pass by pass over ``frames`` (bool per frame),
    a pass longer than WX_PASS_WINDOW_S cut into windows (a take that is one pass, the mat tasks, still has offsets
    either side of a step), each at least WX_PASS_MIN_S long: per piece its centre (s), the offset (ms) of maximum
    NCC within the fit's search range (+/- max_shift_s) around its line there (sub-frame, parabola) and that NCC."""
    if fit is None:
        return []
    sen, rf = fit['sen'], fit['ref']
    tau = fitting.corrected_times(len(sen), FPS, fit)
    t = np.arange(len(sen)) / FPS
    reference = sigproc.CubicReference.from_samples(rf, FPS, fit['ref_use'])
    query_valid = sigproc.decision_reference_support(rf, FPS, fit['ref_use'])
    R = int(round(fit['max_shift_s'] * FPS))
    win = int(round(S.WX_PASS_WINDOW_S * FPS))
    pieces = [(a + i * win, win if i < k // win - 1 else k - i * win) for a, k in sigproc.runs(frames)
              for i in range(max(k // win, 1))]
    out = []
    for a, k in pieces:
        fr = np.arange(a, a + k)[fit['use'][a:a + k]]
        minimum = max(2, int(np.ceil(S.WX_PASS_MIN_S * FPS)))
        if len(fr) < minimum:
            continue
        def at(s):
            query = tau[fr][None, :] - s[:, None] / FPS
            return np.where(sigproc.valid_on_grid(query_valid, t, query)[..., None], reference.at(query), np.nan)
        r = lag_nccs(sen[fr], at, np.arange(-R, R + 1), min_count=minimum)
        if not np.isfinite(r).any():
            continue
        p = int(np.nanargmax(r))
        frac = fitting.parabolic_step(r, p) if 0 < p < 2 * R and np.isfinite(r[p - 1:p + 2]).all() else 0.0
        refined = lag_nccs(sen[fr], at, np.array([p - R + frac]), min_count=minimum)[0]
        if not np.isfinite(refined):
            frac, refined = 0.0, r[p]
        line = (t[fr] - tau[fr]).mean() * 1000
        out.append((float(t[fr].mean()), float(line + (p - R + frac) * 1000 / FPS), float(refined)))
    return out


def audit(data):
    """The signals of one take and, per foot, its breakpoint search and correction, the corrected series with
    the NCC and residual RMS as released / corrected, the NCC peak margin, each channel's own NCC and the
    breakpoint search once more as corrected; the walkway and Newton checks as released / corrected (each
    foot's correction applied to its force).

    A frame counts as released (``use0``) where it is scored, insole data and error-free Xsens, and as
    corrected (``use``) where the Xsens is error-free at its corrected time. After both feet are selected,
    a rejected candidate beside the other foot's unpaired confirmed breakpoint is re-accepted
    (pipeline.reaccept_groups()); the correction and every dependent check are then recomputed."""
    sig = extract(data)
    n = data['n']
    scored = np.zeros(n, bool)
    scored[sigproc.scored(n, FPS)] = True
    res = {}
    inputs, selections = {}, {}
    for foot in FEET:
        s = sig[foot]
        ins, ref = s['fit'], s['fit_ref']
        use0 = scored & s['data'] & s['xsens_ok']
        sensor_valid = s.get('valid', s['data'])
        selections[foot] = pipeline.fit_pair(ins, ref, FPS, scored & sensor_valid,
            use=sensor_valid, ref_use=s['xsens_ok'],
            prepared_reference=s.get('prepared_reference'), motion=s.get('motion'),
            decision_valid=lambda tau, ok=s['xsens_ok']: sigproc.valid_at(ok, tau, FPS))
        inputs[foot] = (s, ins, ref, use0, sensor_valid)
    selections = pipeline.reaccept_groups(selections, groups=[tuple(FEET)],
                                          window_s=P.REACCEPT_WINDOW_S)
    for foot in FEET:
        s, ins, ref, use0, sensor_valid = inputs[foot]
        selected = selections[foot]
        _, _, tau, _, use = selected.best
        res[foot] = pipeline.pair_result(selected, ins, ref, FPS, use0, margin_use=scored & sensor_valid,
            ref_use=s['xsens_ok'], prepared_reference=s.get('prepared_reference'), normalization=s.get('normalization'))
        res[foot]['ncc_channels'] = sigproc.channel_nccs(
            {c: sigproc.bridge_gaps(s[f'{c}_lp']) for c in sigproc.FOOT_CHANNEL_NAMES},
            {c: sigproc.bridge_gaps(s[f'x{c}_lp']) for c in sigproc.FOOT_CHANNEL_NAMES},
            tau, FPS, use0, use, ref_use=s['xsens_ok'])
    force = {}
    for foot in FEET:
        raw, lp = force_series(data['feet'][foot])
        valid = data['feet'][foot].get('force_data', np.isfinite(raw)) & np.isfinite(raw)
        force[foot] = dict(raw=raw, lp=lp, raw_corrected=fitting.warp(raw, FPS, res[foot]),
                           lp_corrected=fitting.warp(lp, FPS, res[foot]), valid=valid,
                           valid_corrected=fitting.warp(valid.astype(float), FPS, res[foot]) > 1 - 1e-9)
    checks = {}
    for foot, key in WALKWAY.items():
        original = data['feet'][foot]['walkway']
        w = None if original is None else np.nan_to_num(original)
        if w is None or (w > 0).sum() < S.WALKWAY_MIN_S * FPS:
            checks[key] = None
            continue
        near = on_mat(w) & scored
        f, wl = force[foot], sigproc.lowpass(w, FPS)
        observed = np.isfinite(original)
        keep = near & observed & f['valid'] & f['valid_corrected'] & np.isfinite(f['lp']) & np.isfinite(f['lp_corrected'])
        checks[key] = dict(ncc=(sigproc.ncc0(f['lp'][keep], wl[keep]), sigproc.ncc0(f['lp_corrected'][keep], wl[keep])),
                           raw=w, lp=wl, near=near, observed=observed, cover_s=float((near & observed).sum() / FPS))
    # The walkway on the Xsens clock: one device, one offset and rate for both feet (against the corrected forces;
    # with a common offset, attribute() also needs it against the forces as released, the insoles' clock), on the
    # frames where every foot with a walkway check is on its passes. The corrected force is the insole on the Xsens
    # clock even when a quality flag later makes the reading less certain (decide_status()).
    # The search range is under half the take's stride (stride_period()), so a stride alias lies beyond it; without
    # a periodic gait, WX_MAX_SHIFT_S.
    feet = [foot for foot in FEET if checks[WALKWAY[foot]] is not None]
    wx = None
    if feet:
        stride = stride_period(sig, scored)
        shift = S.WX_MAX_SHIFT_STRIDE * stride if stride else S.WX_MAX_SHIFT_S
        both = np.logical_and.reduce([checks[WALKWAY[foot]]['near'] for foot in feet])
        sensor = np.column_stack([checks[WALKWAY[foot]]['lp'] for foot in feet])
        sensor_use = np.logical_and.reduce([checks[WALKWAY[foot]]['observed'] for foot in feet])
        fit = walkway_fit(sensor, np.column_stack([force[foot]['lp_corrected'] for foot in feet]), both, shift,
                          sensor_use=sensor_use, ref_use=np.logical_and.reduce([force[f]['valid_corrected'] for f in feet]))
        released = (walkway_fit(sensor, np.column_stack([force[foot]['lp'] for foot in feet]), both, shift,
                               sensor_use=sensor_use, ref_use=np.logical_and.reduce([force[f]['valid'] for f in feet]))
                    if common_mode(res)['offset'] is not None else None)
        wx = dict(cover_s=float(both.sum() / FPS), feet=feet, xsens=fit, stride_s=stride, max_shift_s=shift,
                  released=released, passes=walkway_lags(fit, both))
    checks['walkway_xsens'] = wx
    weight = data['weight_kg']
    total = {k: force['L_Foot'][k] + force['R_Foot'][k] for k in ('raw', 'lp', 'raw_corrected', 'lp_corrected')}
    scale = weight or float(np.nanmedian(total['lp'])) / S.G
    total = {k: v / scale for k, v in total.items()}
    u = data['lowerback']
    if u is not None and np.isfinite(u).sum() >= S.MIN_DATA_S * FPS:
        ok = np.isfinite(u)
        ref_lp = np.where(ok, S.G + sigproc.lowpass(sigproc.bridge_gaps(u), FPS), np.nan)
        keep = scored & ok & np.isfinite(total['lp']) & np.isfinite(total['lp_corrected'])
        keep &= np.logical_and.reduce([force[f]['valid'] & force[f]['valid_corrected'] for f in FEET])
        checks['lowerback'] = dict(ncc=(sigproc.ncc0(total['lp'][keep], ref_lp[keep]),
                                        sigproc.ncc0(total['lp_corrected'][keep], ref_lp[keep])),
                                   raw=S.G + u, lp=ref_lp)
    else:
        checks['lowerback'] = None
    res['force'] = dict(force, total=total, weight_known=bool(weight))
    res['checks'] = checks
    res['sync'] = {foot: shank_sync(data['feet'][foot], scored) for foot in FEET}
    from .metrics import update_report
    update_report(data, sig, res)
    return sig, res


def take_flags(data, res):
    """Flags of the whole take, only what is plainly wrong: a walkway check whose NCC drops markedly after the
    correction (the walkway disagrees with it); the Xsens recording spliced."""
    flags = []
    for key, label in WALKWAY_LABELS.items():
        c = res['checks'][key]
        if c:
            before, after = reporting.decision(c)
            if before >= S.QUALITY_WALKWAY_MIN_NCC and after < before - S.QUALITY_WALKWAY_DROP:
                flags.append(f'{label} disagrees ({before:.2f} → {after:.2f})')
    wx = res['checks'].get('walkway_xsens')
    if wx and wx['xsens']:
        flags.extend(f'walkway on Xsens: {f}' for f in wx['xsens']['flags'])
    splices = data['continuity']['splices']
    if splices:
        flags.append(f'Xsens spliced at {", ".join(f"{i / FPS:.2f}" for i in splices[:5])} s'
                     + (f' (+{len(splices) - 5})' if len(splices) > 5 else ''))
    return flags


def common_mode(res):
    """What the two feet's corrections share. The two insoles are independent clocks: a step at the same time and
    of the same size in both feet, or the same large offset, points to a cause they share (both insoles placed off
    together, or the Xsens / walkway clock off against them). Returns dict(steps=[(time s, step ms)], offset=ms or
    None): breakpoints within COMMON_MAX_DT_S whose steps differ by at most COMMON_MAX_STEP_DIFF_MS; the mean of
    the feet's longest-segment offsets when beyond COMMON_OFFSET_MS and within COMMON_MAX_LR_MS of each other."""
    L, R = res['L_Foot'], res['R_Foot']
    steps = [((tl + tr) / 2, (a + b) / 2)
             for tl, a in zip(L['cut_times'], fitting.breakpoint_steps(L))
             for tr, b in zip(R['cut_times'], fitting.breakpoint_steps(R))
             if abs(tl - tr) <= S.COMMON_MAX_DT_S and abs(a - b) <= S.COMMON_MAX_STEP_DIFF_MS]
    longest = lambda r: r['offsets'][int(np.argmax([b - a for a, b in r['segs']]))]
    oL, oR = longest(L), longest(R)
    common = (oL + oR) / 2 if abs(oL + oR) / 2 > S.COMMON_OFFSET_MS and abs(oL - oR) <= S.COMMON_MAX_LR_MS else None
    return dict(steps=steps, offset=common)


def walkway_offset(res, which='xsens'):
    """The walkway's offset (ms, at its fit's centre; walkway_fit()) on the Xsens clock (``which`` 'xsens':
    against the corrected forces) or on the insoles' as released ('released').
    An unfitted map or an offset plateau reaching the actual correction grid
    edge is undetermined; the configured lag radius does not gate attribution."""
    wx = res['checks']['walkway_xsens']
    fit = wx and wx[which]
    if (not fit or not fit['active'][0] or not np.isfinite(fit['offsets'][0])
            or fit['offset_spans'][0] is None or fit['offset_spans'][0][2]):
        return None
    return fit['offsets'][0]


INSOLES_MOVED = 'the insoles moved (the walkway follows the Xsens)'
XSENS_MOVED = 'the Xsens moved (the walkway follows the insoles)'


def attribute(res, common):
    """Which side a common-mode event (common_mode()) is on, by the walkway. A common offset: the walkway near 0
    (within WX_MAX_OFFSET_MS) on the Xsens clock (against the corrected insoles) means the insoles moved; near 0 on
    the insoles' clock as released means the Xsens (or the walkway clock) moved against both. Both fits search
    near 0 only (walkway_fit()), so neither can take a stride alias for the event; exactly one of them must be near
    0, with both determinations available (an unavailable side stays undetermined).
    A fit near 0 that is itself a stride alias puts both there: unclear, so no NCC
    margin is asked for. A common step s at t: the
    change across t of the walkway's pass-by-pass offset on the Xsens clock, near 0 (the insoles moved) or near s
    (the Xsens did). Returns a list of (event, verdict)."""
    out = []
    if common['offset'] is not None:
        x, w = walkway_offset(res), walkway_offset(res, 'released')
        near_x = x is not None and abs(x) <= S.WX_MAX_OFFSET_MS
        near_w = w is not None and abs(w) <= S.WX_MAX_OFFSET_MS
        if x is None or w is None:
            verdict = 'not attributable: walkway undetermined'
        elif near_x != near_w:
            verdict = INSOLES_MOVED if near_x else XSENS_MOVED
        else:
            verdict = 'unclear (the walkway ' + ', '.join(
                f'{v:.0f} ms on the {k} clock' for k, v in (('Xsens', x), ("insoles'", w)) if v is not None) + ')'
        out.append((f'common offset {common["offset"]:.0f} ms', verdict))
    wx = res['checks']['walkway_xsens']
    good = [(t, lag) for t, lag, r in (wx['passes'] if wx else []) if r >= S.WX_PASS_MIN_NCC]
    for ts, step in common['steps']:
        before, after = [lag for t, lag in good if t < ts], [lag for t, lag in good if t > ts]
        d = float(np.median(after) - np.median(before)) if before and after else None
        out.append((f'common step {step:.0f} ms at {ts:.1f} s',
                    'not attributable: no walkway pass on both sides' if d is None
                    else INSOLES_MOVED if abs(d) <= S.WX_MAX_OFFSET_MS
                    else XSENS_MOVED if abs(d - step) <= S.WX_MAX_OFFSET_MS
                    else f'unclear (the walkway moves {d:.0f} ms across it)'))
    return out


def decide_status(data, res):
    """The take's common-mode events and their side (attribute()); a flag only where the Xsens moved (the
    reference itself is off). Quality flags are advisory and never withhold a correction. Returns
    dict(label='corrected', common, attribution, flags)."""
    common = common_mode(res)
    attribution = attribute(res, common)
    flags = [f'{event}: {verdict}' for event, verdict in attribution if verdict == XSENS_MOVED]
    return dict(label='corrected', common=common, attribution=attribution, flags=flags)
