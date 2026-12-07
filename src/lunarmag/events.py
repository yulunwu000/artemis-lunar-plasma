"""Event overview for one low-altitude pass: field, crustal model, plasma and electron pitch-angle distributions.

    ev  = load_overview(['2013-01-14/23:56', '2013-01-15/00:08'])
    fig = plot_overview(ev, title='2013-04', save='../figures/events/2013-04_full_overview.png')
"""
import numpy as np

from .svm import R_M
from .track import load_track
from .particles import (read_esa_distribution, spin_average, pitch_angle_cube, correct_for_potential, pad_from_cube)


def load_overview(trange, probe='b', monitor='c', datatype='peef', k_cut=1.5, use_pipeline=True, no_update=False, pad=300.0, alt_cut=100.0, bg_alt_min=None):
    """Load and derive all variables for the overview figure. Returns a dict.

    trange       : [start, end] time strings
    pad          : extra context loaded before and after trange (s)
    alt_cut      : altitude (km) defining the core
    bg_alt_min   : background and post-check windows must lie above this altitude (km), defaults to alt_cut
    datatype     : 'peef' (full) or 'peeb' (burst) electron distributions
    k_cut        : photoelectron cut for the potential correction, in units of e*phi
    use_pipeline : also run analyse_pass for |dB|, |SVM| and the THC time shift
    """
    from pyspedas import get_data, set_coords, time_double, time_string
    from pyspedas.projects import themis

    th, tc = f'th{probe}', f'th{monitor}'
    core_req = trange
    trange = [time_string(time_double(trange[0]) - pad), time_string(time_double(trange[1]) + pad)]

    # electrons, one 3D distribution per spin
    dist = read_esa_distribution(trange, probe, datatype, no_update)
    t0, t1 = dist['t0'], dist['t1']
    tm = 0.5 * (t0 + t1)

    # magnetic field: DSL for pitch angles, GSE (to SSE) for direction relative to vertical
    themis.fgm(trange=trange, probe=[probe, monitor], time_clip=True, no_update=no_update, varnames=[f'{th}_fgl_dsl', f'{th}_fgl_gse', f'{th}_fgs_gse', f'{tc}_fgs_gse'])
    b_dsl = get_data(f'{th}_fgl_dsl')
    bhat = spin_average(b_dsl.times, b_dsl.y, t0, t1)
    bhat /= np.linalg.norm(bhat, axis=1, keepdims=True)
    alpha = pitch_angle_cube(dist, bhat)

    set_coords(f'{th}_fgl_gse', 'GSE')
    themis.gse2sse(f'{th}_fgl_gse', f'{th}_fgl_sse', rotation_only=True)
    b_sse = get_data(f'{th}_fgl_sse')
    bs = spin_average(b_sse.times, b_sse.y, t0, t1)
    bs /= np.linalg.norm(bs, axis=1, keepdims=True)

    # position on the spin centres (load a little wider so the spline covers every spin)
    pad_s = 120.0
    trk = load_track(probe, [time_string(tm.min() - pad_s), time_string(tm.max() + pad_s)], t_out=tm, no_update=no_update)
    rhat = trk['xyz_sse'] / np.linalg.norm(trk['xyz_sse'], axis=1, keepdims=True)
    br = np.einsum('nk,nk->n', bs, rhat) 
    rr = trk['alt'] + R_M
    connected = rr * np.sqrt(np.clip(1 - br ** 2, 0, 1)) < R_M  #straight field line hits the surface
    threshold = np.sqrt(1 - (R_M / rr) ** 2)

    # core: first and last spin below alt_cut (spin resolution from track)
    low = trk['alt'] < alt_cut
    core = (float(tm[low].min()), float(tm[low].max())) if low.any() else None

    # spacecraft potential, ion spectrogram, moments
    themis.esa(trange=trange, probe=probe, time_clip=True, no_update=no_update, varnames=[f'{th}_peer_sc_pot', f'{th}_peir_en_eflux', f'{th}_peir_density', f'{th}_peer_density'])
    pot = get_data(f'{th}_peer_sc_pot')
    phi = spin_average(pot.times, pot.y, t0, t1, interpolate=True)
    amb = correct_for_potential(dist, phi, k_cut)

    ev = dict(trange=trange, trange_core=core_req, core=core, alt_cut=alt_cut, pad=pad, probe=probe, monitor=monitor, datatype=datatype, k_cut=k_cut,
              t=tm, t0=t0, t1=t1, dist=dist, amb=amb, alpha=alpha, phi=phi, pot=pot,
              br=br, connected=connected, threshold=threshold,
              alt=trk['alt'], sza=trk['sza'], shadow=trk['shadow'],
              t_peri=float(tm[np.nanargmin(trk['alt'])]),
              b=get_data(f'{th}_fgs_gse'), c=get_data(f'{tc}_fgs_gse'),
              ion_spec=get_data(f'{th}_peir_en_eflux'),
              n_i=get_data(f'{th}_peir_density'), n_e=get_data(f'{th}_peer_density'),
              pipeline=None, tau=0.0, t_dB=None)

    # crustal-field comparison and THC time shift from the pipeline (after storing b and c because analyse_pass reloads the FGM variables over a wider window)
    if use_pipeline:
        try:
            from .pipeline import analyse_pass
            r = analyse_pass(ev['t_peri'], probe=probe, monitor=monitor, no_update=no_update, bg_alt_min=alt_cut if bg_alt_min is None else bg_alt_min)
            near = np.abs(r['t'] - ev['t_peri']) < 300
            dB = np.linalg.norm(r['dB_enr'], axis=1)
            ev.update(pipeline=r, tau=float(r['summary']['bg_shift']),
                      t_dB=float(r['t'][near][np.nanargmax(dB[near])]))
        except Exception as err:
            print(f'pipeline not run ({err}); skipping |dB|/|SVM| panel and THC shift')
    return ev


def plot_overview(ev, title='', save=None, pa_step=22.5, bands=((100, 300), (10, 50))):
    """Stacked overview figure for one pass. Returns the figure.

    bands : energy bands (eV, ambient) for the two pitch-angle panels
    """
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    from matplotlib.colors import LogNorm
    from matplotlib.gridspec import GridSpec
    from pyspedas import time_double

    ut = lambda t: mdates.date2num(pd.to_datetime(np.asarray(t, dtype=float), unit='s'))
    tm, dist, amb = ev['t'], ev['dist'], ev['amb']

    t_lo, t_hi = time_double(ev['trange'][0]), time_double(ev['trange'][1])
    visible = lambda w: w is not None and w[1] > t_lo and w[0] < t_hi #does interval overlap the plot?

    # measured electron spectrum (averaged over direction) on the first spin's energy table
    e0 = dist['energy'][0, :, 0]
    if not np.allclose(dist['energy'][:, :, 0], e0, equal_nan=True):
        print('warning: the energy table changes during this interval; spectrogram uses the first one')
    order = np.argsort(e0)
    with np.errstate(invalid='ignore'):
        espec = np.nanmean(dist['eflux'], axis=2)[:, order]

    pads = [pad_from_cube(ev['alpha'], amb['eflux'], amb['energy'], lo, hi, pa_step) for lo, hi in bands]
    shape = lambda x: x / np.nanmean(x, axis=1, keepdims=True)

    labels = ['Alt (km)', f"B TH{ev['monitor'].upper()} (nT)\nshifted {ev['tau']:+.0f} s", f"B TH{ev['probe'].upper()} (nT)",
              '|ΔB|, |SVM|\n(nT)', r'$\hat B\cdot\hat r$', 'Ion E (eV)', 'Electron E (eV)\nmeasured',
              f'Pitch angle (°)\n{bands[0][0]}–{bands[0][1]} eV', f'Pitch angle (°)\n{bands[1][0]}–{bands[1][1]} eV',
              'n (cm$^{-3}$)', r'$\phi_{sc}$ (V)']
    heights = [1, 1.2, 1.2, 1, 1, 1.5, 1.5, 1.8, 1.8, 1, 1]
    fig = plt.figure(figsize=(11, 24))
    gs = GridSpec(len(labels), 2, width_ratios=[1, 0.015], height_ratios=heights, hspace=0.08, wspace=0.02, figure=fig)
    axs = [fig.add_subplot(gs[i, 0]) for i in range(len(labels))]
    for ax in axs[1:]:
        ax.sharex(axs[0])
    cax = lambda i: fig.add_subplot(gs[i, 1])
    cols = ['tab:blue', 'tab:green', 'tab:red']

    # (0) altitude and solar zenith angle
    axs[0].plot(ut(tm), ev['alt'], 'k', lw=1)
    axs[0].set_yscale('log')
    axs[0].axhline(ev['alt_cut'], color='grey', ls='--', lw=0.8)
    ax2 = axs[0].twinx()
    ax2.plot(ut(tm), ev['sza'], 'C1', lw=1)
    ax2.set_ylabel('SZA (°)', color='C1', fontsize=8)
    axs[0].set_title(title, fontsize=12)

    # (1), (2) field upstream (shifted) and near the Moon
    for ax, f, s in ((axs[1], ev['c'], ev['tau']), (axs[2], ev['b'], 0.0)):
        if f is None:
            continue
        for i, c in enumerate('xyz'):
            ax.plot(ut(f.times + s), f.y[:, i], color=cols[i], lw=0.8, label=f'B{c} GSE')
        ax.plot(ut(f.times + s), np.linalg.norm(f.y, axis=1), 'k', lw=0.8, label='|B|')
        ax.axhline(0, color='grey', lw=0.5)
    if ev['c'] is not None:
        axs[2].plot(ut(ev['c'].times + ev['tau']), np.linalg.norm(ev['c'].y, axis=1), 'k--', lw=0.7,
                    label='|B| upstream, shifted')
    axs[1].legend(fontsize=7, ncol=2, loc='upper right', framealpha=0.8)
    axs[2].legend(fontsize=7, ncol=3, loc='upper right', framealpha=0.8)

    # (3) measured lunar perturbation against the crustal model
    r = ev['pipeline']
    if r is not None:
        axs[3].plot(ut(r['t']), np.linalg.norm(r['dB_enr'], axis=1), 'k', lw=0.8, label='|ΔB| (measured − background)')
        axs[3].plot(ut(r['t']), np.linalg.norm(r['svm_enr'], axis=1), 'C1', lw=1.2, label='|SVM| (Tsunakawa)')
        # background windows
        for w, lab in ((r['fit']['window'], 'background fit window'), (r.get('post_window'), 'post-pass check window')):
            if visible(w):
                axs[3].axvspan(*ut([w[0], w[1]]), facecolor='none', edgecolor='C0', hatch='///', lw=0, alpha=0.6, label=lab)
        axs[3].legend(fontsize=7, loc='upper right')
    else:
        axs[3].text(0.5, 0.5, 'pipeline not run', transform=axs[3].transAxes, ha='center')

    # (4) straight-line connection to the surface
    axs[4].plot(ut(tm), ev['br'], 'k.-', ms=2, lw=0.8)
    axs[4].axhline(0, color='grey', lw=0.5)
    axs[4].fill_between(ut(tm), -1, 1, where=ev['connected'], color='tab:green', alpha=0.15, step='mid', label='field line hits surface (straight line)')
    axs[4].set_ylim(-1, 1)
    axs[4].legend(fontsize=7, loc='lower left')

    # (5) ion energy spectrogram
    d = ev['ion_spec']
    if d is not None:
        E = d.v if d.v.ndim == 2 else np.tile(d.v, (len(d.times), 1))
        good = np.isfinite(E).all(axis=0) & (E[0] > 0)
        o = np.argsort(E[0, good])
        Z = np.where(d.y > 0, d.y, np.nan)[:, good][:, o]
        im = axs[5].pcolormesh(ut(d.times), E[0, good][o], Z.T, shading='nearest', cmap='jet', norm=LogNorm(1e3, 1e8))
        axs[5].set_yscale('log')
        fig.colorbar(im, cax=cax(5), label='eflux')

    # (6) electron energy spectrogram with the spacecraft potential
    im = axs[6].pcolormesh(ut(tm), e0[order], espec.T, shading='nearest', cmap='jet', norm=LogNorm())
    axs[6].plot(ut(tm), ev['phi'], 'w-', lw=1, label=r'$e\phi_{sc}$')
    axs[6].plot(ut(tm), ev['k_cut'] * ev['phi'], 'w--', lw=0.8, label=rf"{ev['k_cut']}$e\phi_{{sc}}$ (cut)")
    axs[6].set_yscale('log'); axs[6].set_ylim(5, 2e3)
    axs[6].legend(fontsize=7, loc='upper right')
    fig.colorbar(im, cax=cax(6), label='eflux')

    # (7), (8) pitch-angle distributions, corrected for spacecraft potential
    for i, (mids, x), (lo, hi) in zip((7, 8), pads, bands):
        im = axs[i].pcolormesh(ut(tm), mids, shape(x).T, shading='nearest', cmap='RdBu_r', norm=LogNorm(0.5, 2))
        axs[i].set_ylim(0, 180); axs[i].set_yticks([0, 45, 90, 135, 180])
        axs[i].text(0.005, 0.96, f'electrons {lo}–{hi} eV, spacecraft potential corrected',
                    transform=axs[i].transAxes, fontsize=8, va='top', bbox=dict(fc='w', alpha=0.7, lw=0))
        fig.colorbar(im, cax=cax(i), label='ratio')

    # (9) densities
    for d, c, lab in ((ev['n_i'], 'k', 'ions'), (ev['n_e'], 'C3', 'electrons')):
        if d is not None:
            axs[9].plot(ut(d.times), d.y, color=c, lw=0.8, label=lab)
    axs[9].legend(fontsize=7, loc='upper right')

    # (10) spacecraft potential, as stored
    if ev['pot'] is not None:
        axs[10].plot(ut(ev['pot'].times), ev['pot'].y, 'k.-', ms=2, lw=0.8)

    # decoration
    lo, hi = ut([time_double(ev['trange'][0]), time_double(ev['trange'][1])])
    core = ut(list(ev['core'])) if ev['core'] is not None else None
    line_panels = (0, 1, 2, 3, 4, 9, 10)               # grey context shading only where it can't distort a colour map
    for i, (ax, lab) in enumerate(zip(axs, labels)):
        ax.set_ylabel(lab, fontsize=8)
        ax.set_axisbelow(False)
        ax.grid(axis='x', which='major', color='grey', alpha=0.5, lw=0.5)
        ax.axvline(ut([ev['t_peri']])[0], color='k', ls='--', lw=0.8)
        if ev['t_dB'] is not None:
            ax.axvline(ut([ev['t_dB']])[0], color='m', ls=':', lw=1.2)
        if core is not None:
            for x in core:
                ax.axvline(x, color='0.35', ls='-.', lw=0.9)
            if i in line_panels:
                ax.axvspan(lo, core[0], color='0.85', alpha=0.5, lw=0, zorder=0)
                ax.axvspan(core[1], hi, color='0.85', alpha=0.5, lw=0, zorder=0)
    if core is not None:
        for x0, x1 in ((lo, core[0]), (core[1], hi)):
            axs[0].text(0.5 * (x0 + x1), 0.95, f"> {ev['alt_cut']:.0f} km", transform=axs[0].get_xaxis_transform(),
                        ha='center', va='top', fontsize=7, color='0.3')
    for ax in axs[:-1]:
        ax.tick_params(labelbottom=False)

    axs[-1].set_xlim(ut([t_lo, t_hi]))
    axs[-1].xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 2)))
    axs[-1].xaxis.set_minor_locator(mdates.MinuteLocator())
    axs[-1].xaxis.set_major_formatter(mdates.DateFormatter('%H%M'))
    axs[-1].set_xlabel(f"UT, {pd.to_datetime(t_lo, unit='s'):%Y %b %d}")

    if save:
        import os
        os.makedirs(os.path.dirname(save) or '.', exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches='tight')
    return fig