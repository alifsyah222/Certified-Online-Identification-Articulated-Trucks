#!/usr/bin/env python3
"""Main experiments of the paper (Sections 2 and 4.1 to 4.5).

    E0  model facts quoted in Section 2 (unstable docking mode, slip angles, tire linearity)
    E1  Tier 1 audit per maneuver (Table 3, Figs. 1 to 3 left)
    E2  Tier 2 audit per maneuver (Table 4, Fig. 3 right)
    E3  sharpness of the a-priori step-size certificate (Section 4.2)
    E4  load switch and friction switch, certified detection, Tier 2 under the switch (Section 4.3, Fig. 4)
    E5  input design on the straight transit (Table 5, Fig. 5)
    E6  Monte Carlo over 30 seeds per maneuver (Table 6)

Usage: python run_main.py [E0 E1 ...]   (default: all). Writes results/results_main_<E>.json, the figures and results/log_run_main.txt.
Seeds: 1 and 101 per maneuver, 3 and 103 for the switch records, 200 to 229 and 300 to 329 for the Monte Carlo.
"""
import hashlib, json, os, sys
import numpy as np
import truck_sim as T
import audit_truck as A
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

dt = 0.02; Tend = 60.0
KINDS = ('straight', 'turn90', 'serpentine', 'docking')
CACHE = os.environ.get("TRUCK_CACHE", ".simcache")


def sim(kind, seed, **kw):
    """truck_sim.simulate with an on-disk cache (records are deterministic in their arguments)."""
    os.makedirs(CACHE, exist_ok=True)
    key = hashlib.md5(json.dumps([kind, seed, sorted(kw.items())], default=str).encode()).hexdigest()
    f = os.path.join(CACHE, key + ".npy")
    if os.path.exists(f):
        return np.load(f)
    Lg = T.simulate(kind, Tend, dt, seed, **kw)
    np.save(f, Lg)
    return Lg


def rec(kind, seed, **kw):
    Lg = sim(kind, seed, **kw)
    X, Y, Yt, sc = A.regressors(Lg)
    return Lg, X, Y, Yt, sc


def lat_acc(Lg):
    return float(np.abs(Lg[:, T.COLS['U']]*Lg[:, T.COLS['r_true']]).max())


def tier2_run(X, Y, seed=0, **kw):
    nrm = float(np.sqrt((X**2).sum(1).max()))
    Xn = X/nrm
    return A.ekf_narx(Xn, Y, seed=seed, **kw), Xn, nrm


def fresh_audit(X, Y):
    """Tier 1 certificate (7) for an identifier started on this segment from theta = 0, P = P0 I:
    sum e^2/S <= V(-1) + sum v^2/R with V(-1) = |Theta*|^2/P0 (the first sample is included on both sides)."""
    ref, *_ = np.linalg.lstsq(X, Y, rcond=None); E, S, TH, PH = A.rls_mo(X, Y); V = Y - X@ref
    innov = (E**2/S).sum(0); rhs = (ref**2).sum(0)/A.P0 + (V**2).sum(0)/A.R_T1
    return dict(Theta_ref=ref, innov=innov, rhs=rhs, Theta_final=TH[-1], E=E, vbar_rms=np.sqrt((V**2).mean(0)), vbar_max=np.abs(V).max(0))


OUT = {}
which = (sys.argv[1:] or ['E0', 'E1', 'E2', 'E3', 'E4', 'E5', 'E6']) if __name__ == '__main__' else []   # importable helpers
if which:
    A.tee_log('run_main')

# ================================================================== E0: model facts (Section 2)
if 'E0' in which:
    print("=== E0: model facts ===")
    tr = T.Truck(loaded=True)
    def f4(x4, U):
        x = np.zeros(7); x[:4] = x4
        return tr.deriv(x, 0.0, U)[0][:4]
    Jm = np.zeros((4, 4)); h = 1e-6
    for i in range(4):
        e = np.zeros(4); e[i] = h
        Jm[:, i] = (f4(e, -1.5) - f4(-e, -1.5))/(2*h)
    ev = np.linalg.eigvals(Jm); lam = float(ev.real.max())
    E0 = dict(unstable_eig=lam, doubling_time=float(np.log(2)/lam), eigs=[complex(z) for z in ev],
              rk4_step_ms=1000*dt/10)
    Lt = sim('turn90', 1, loaded=True); Ld = sim('docking', 1, loaded=True); Ls = sim('serpentine', 1, loaded=True)
    E0['turn_lat_acc'] = lat_acc(Lt)
    E0['docking_max_gamma_deg'] = float(np.rad2deg(np.abs(Ld[:, T.COLS['gamma_true']]).max()))
    E0['serp_max_trailer_slip_deg'] = float(np.rad2deg(np.abs(Ls[:, T.COLS['a2']]).max()))
    # departure of the magic formula from its linear part at that slip, trailer axle, wet apron
    a = np.deg2rad(E0['serp_max_trailer_slip_deg']); p = tr.p
    for mu in (0.8, 0.5):
        E0['mf_departure_mu%.1f' % mu] = float(1 - T.pacejka(a, p['C2'], p['Fz2'], mu)/(p['C2']*a))
    E0['gyro_rms'] = 0.004/np.sqrt(3); E0['hitch_rms_deg'] = 0.3/np.sqrt(3)
    print(json.dumps(E0, default=str, indent=1))
    OUT['E0'] = E0

# ================================================================== E1: Tier 1 per maneuver (Table 3)
if 'E1' in which:
    print("\n=== E1: Tier 1 audit per maneuver (Table 3) ===")
    E1 = {}; recs = {}
    for kind in KINDS:
        Lg, X, Y, Yt, sc = rec(kind, 1, loaded=True); Lv = sim(kind, 101, loaded=True)
        pe = A.pe_profile(X); t1 = A.tier1_audit(X, Y, Yt)
        row = dict(max_phi2=pe['max_phi2'], mu_min=pe['mu_min'], mu_med=pe['mu_med'], alpha_star=pe['alpha_star'],
                   innov=t1['innov'].tolist(), rhs=t1['rhs'].tolist(), frac=(t1['innov']/t1['rhs']).tolist(),
                   identity_residual=t1['identity_residual'], vbar_rms=t1['vbar_rms'].tolist(), vbar_max=t1['vbar_max'].tolist(),
                   VN=t1['VN'].tolist(), omega_N=t1['omega_N'].tolist(),
                   fit=A.freerun_arx(t1['Theta_final'], Lv, sc), fit1s=A.kstep_arx(t1['Theta_final'], Lv, sc),
                   lat_acc=lat_acc(Lg), max_gamma_deg=float(np.rad2deg(np.abs(Lg[:, T.COLS['gamma_true']]).max())))
        E1[kind] = row; recs[kind] = (Lg, X, Y, t1, pe)
        print("%-10s max|phi|^2=%.2f mu=%.1e/%.1e r1 %.3f/%.3f g %.3f/%.3f vrms %.4f/%.4f vmax %.3f/%.3f omN %.2f/%.2f fit %.1f/%.1f 1s %.1f/%.1f idres %.1e"
              % (kind, row['max_phi2'], row['mu_min'], row['mu_med'], row['innov'][0], row['rhs'][0], row['innov'][1], row['rhs'][1],
                 *row['vbar_rms'], *row['vbar_max'], *row['omega_N'], *row['fit'], *row['fit1s'], row['identity_residual']))
    OUT['E1'] = E1
    # Fig. 1: the four maneuvers
    fig, ax = plt.subplots(2, 4, figsize=(12.0, 4.6))
    for j, kind in enumerate(KINDS):
        Lg = recs[kind][0]
        ax[0, j].plot(Lg[:, T.COLS['X']], Lg[:, T.COLS['Y']], 'k', lw=1); ax[0, j].set_title(kind, fontsize=9)
        ax[0, j].set_xlabel('X (m)'); ax[0, j].axis('equal')
        t = Lg[:, 0]
        ax[1, j].plot(t, np.rad2deg(Lg[:, T.COLS['delta']]), lw=0.8, label=r'$\delta$ (deg)')
        ax[1, j].plot(t, np.rad2deg(Lg[:, T.COLS['r']]), lw=0.8, label=r'$r$ meas (deg/s)')
        ax[1, j].plot(t, np.rad2deg(Lg[:, T.COLS['gamma']]), lw=0.8, label=r'$\gamma$ meas (deg)')
        ax[1, j].set_xlabel('t (s)'); ax[1, j].legend(fontsize=6, loc='upper right')
    ax[0, 0].set_ylabel('Y (m)')
    fig.tight_layout(); fig.savefig(A.out('fig_scenarios.png'), dpi=160); plt.close(fig)
    # Fig. 2: sliding window excitation
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    for kind, c in zip(KINDS, ('gray', 'C0', 'C2', 'C3')):
        mus = recs[kind][4]['mu_slide']
        ax.semilogy(np.arange(len(mus))*10*dt, np.maximum(mus, 1e-12), color=c, lw=1, label=kind)
    ax.set_xlabel('window start (s)'); ax.set_ylabel(r'$\mu_L$ (sliding, $L=200$ = 4 s)')
    ax.set_title('Measured excitation level by yard maneuver', fontsize=9); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(A.out('fig_pe.png'), dpi=160); plt.close(fig)

# ================================================================== E2: Tier 2 per maneuver (Table 4)
if 'E2' in which:
    print("\n=== E2: Tier 2 audit per maneuver (Table 4) ===")
    E2 = {}
    for kind in KINDS:
        Lg, X, Y, Yt, sc = rec(kind, 1, loaded=True); Lv = sim(kind, 101, loaded=True)
        t1 = A.tier1_audit(X, Y, Yt); run, Xn, nrm = tier2_run(X, Y); n = len(X)
        t2 = A.tier2_audit(run, Xn, t1['vbar_max'], seg=(n//2, None))
        row = dict(pmax=t2['pmax'], pmin=t2['pmin'], pinned=t2['dirs_above'], muJ=t2['muJ'], omega_bar=t2['omega_bar'],
                   M=t2['M'], r_bar=t2['r_bar'], d_bar=t2['d_bar'], Omega=t2['Omega'], innov=t2['innov'], rhs=t2['rhs'],
                   self_consistent=t2['self_consistent'], sharpen=t2['sharpen'], fit=A.freerun_narx(run['w'][-1], Lv, sc, nrm))
        E2[kind] = row
        print("%-10s pmax/pmin %.2f/%.1e pinned %d muJ %.1e om %.3f M %.2f rbar %.3f dbar %.3f Om %.2g innov/rhs %.2f/%.2f sharp %.3f fit %.1f/%.1f"
              % (kind, row['pmax'], row['pmin'], row['pinned'], row['muJ'], row['omega_bar'], row['M'], row['r_bar'], row['d_bar'],
                 row['Omega'], row['innov'], row['rhs'], row['sharpen'], *row['fit']))
        if kind == 'serpentine':
            serp = (run, A.tier1_audit(X, Y, Yt))
    OUT['E2'] = E2
    # Fig. 3: Tier 1 innovation certificate and Tier 2 covariance extremes, serpentine
    run, t1 = serp; t = np.arange(len(t1['E']))*dt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for i, (lab, c) in enumerate((('yaw rate', 'C0'), ('hitch angle', 'C2'))):
        ax[0].plot(t, t1['innov_curve'][:, i], color=c, lw=1.2, label=lab + r': $\sum e^2/S$')
        ax[0].plot(t, t1['rhs_curve'][:, i], '--', color=c, lw=1, label=lab + ': certified bound')
    ax[0].set_xlabel('t (s)'); ax[0].legend(fontsize=6); ax[0].set_title('Tier 1 innovation certificate (serpentine)', fontsize=8)
    ax[1].semilogy(t, run['pmax'], 'C3', lw=1, label=r'$\lambda_{\max}(P(k))$')
    ax[1].semilogy(t, run['pmin'], 'C3:', lw=1, label=r'$\lambda_{\min}(P(k))$')
    ax[1].set_xlabel('t (s)'); ax[1].legend(fontsize=6); ax[1].set_title('Tier 2 covariance spectrum (serpentine)', fontsize=8)
    fig.tight_layout(); fig.savefig(A.out('fig_innov.png'), dpi=160); plt.close(fig)

# ================================================================== E3: step-size sharpness (Section 4.2)
if 'E3' in which:
    print("\n=== E3: sharpness of the a-priori step-size certificate ===")
    Lg, X, Y, Yt, sc = rec('serpentine', 1, loaded=True)
    astar = 2/float((X**2).sum(1).max()); alphas = np.round(np.arange(0.01, 0.31, 0.01), 2)

    def diverges(alpha, Th0, passes=3):
        Th = Th0.copy()
        for _ in range(passes):
            for k in range(len(X)):
                e = Y[k] - X[k]@Th; Th = Th + alpha*np.outer(X[k], e)
                if not np.isfinite(Th).all() or np.abs(Th).max() > 1e6:
                    return True
        return False
    onset = []
    for s in range(30):
        Th0 = np.random.default_rng(s).uniform(-1, 1, (6, 2))
        first = next((a for a in alphas if diverges(a, Th0)), None); onset.append(first)
    on = np.array([np.nan if o is None else o for o in onset])
    E3 = dict(alpha_star=astar, max_phi2=float((X**2).sum(1).max()), onset=on.tolist(),
              all_converge_upto=float(on.min() - 0.01), ratio_min=float(on.min()/astar), ratio_max=float(on.max()/astar))
    print(json.dumps(E3, indent=1))
    OUT['E3'] = E3

# ================================================================== E4: load and friction switch (Section 4.3)
if 'E4' in which:
    print("\n=== E4: load switch and friction switch ===")
    E4 = {}; Lw = 50
    for case, kw, vkw in (('load', dict(load_switch_t=30.0), dict(loaded=False)), ('friction', dict(mu_switch_t=30.0), dict(loaded=True, mu=0.5))):
        Lg, X, Y, Yt, sc = rec('serpentine', 3, loaded=True, **kw); Lv = sim('serpentine', 103, **vkw); ks = int(30/dt) - 2
        whole = A.tier1_audit(X, Y, Yt); pre = A.tier1_audit(X, Y, Yt, seg=(0, ks))
        post = fresh_audit(X[ks:], Y[ks:])                       # identifier restarted at the switch (Corollary 2)
        Vpost = Y[ks:] - X[ks:]@pre['Theta_ref']
        kd = A.detect(X, Y, pre['Theta_ref'], pre['vbar_max'], ks, Lw=Lw)
        r = dict(whole_innov=whole['innov'].tolist(), whole_rhs=whole['rhs'].tolist(),
                 whole_vmax_over_pre=(whole['vbar_max']/pre['vbar_max']).tolist(),
                 ref_jump=float(np.linalg.norm(post['Theta_ref'] - pre['Theta_ref'])),
                 pre_innov=pre['innov'].tolist(), pre_rhs=pre['rhs'].tolist(), post_innov=post['innov'].tolist(), post_rhs=post['rhs'].tolist(),
                 vbar_pre=pre['vbar_max'].tolist(), pre_ref_resid_post_max=np.abs(Vpost).max(0).tolist(),
                 pre_ref_resid_post_rms=np.sqrt((Vpost**2).mean(0)).tolist(),
                 delay=None if kd is None else (kd - ks)*dt,
                 fit_pre_ref=A.freerun_arx(pre['Theta_ref'], Lv, sc), fit_post_ref=A.freerun_arx(post['Theta_ref'], Lv, sc),
                 max_trailer_slip_deg=float(np.rad2deg(np.abs(Lg[ks:, T.COLS['a2']]).max())))
        E4[case] = r
        print(case, json.dumps(r))
        if case == 'load':
            cs = np.cumsum((Y - X@pre['Theta_ref'])**2, axis=0); win = (cs[Lw:] - cs[:-Lw])
            tw = (np.arange(len(win)) + Lw + 2)*dt
            fig, ax = plt.subplots(figsize=(6.2, 3.0))
            for i, (lab, c, s) in enumerate((('yaw rate', 'C0', r'r'), ('hitch angle', 'C2', r'\gamma'))):
                ax.semilogy(tw, win[:, i], color=c, lw=1, label=lab + ': window residual energy of declared reference')
                ax.axhline(Lw*pre['vbar_max'][i]**2, color=c, ls=':', lw=1, label=r'declared bound $L\,\bar v_{%s}^2/R$' % s)
            ax.axvline(30.0, color='k', ls='--', lw=1, label='load switch (32 t to 6 t trailer)')
            if kd is not None:
                ax.axvline((kd + 2)*dt, color='C3', ls='-.', lw=1.2, label='certified alarm (%.2f s delay)' % r['delay'])
            ax.set_xlim(10, 50); ax.set_xlabel('t (s)'); ax.set_ylabel('window energy (1 s)')
            ax.set_title('Certified detection of the load switch (serpentine)', fontsize=9); ax.legend(fontsize=6, loc='lower left')
            fig.tight_layout(); fig.savefig(A.out('fig_detect.png'), dpi=160); plt.close(fig)
            # Tier 2 across the load switch with the piecewise reference of Corollary 2: check inequality (10) at every step
            run, Xn, nrm = tier2_run(X, Y); w = run['w']; P = run['P_hist']; E = run['E']; S = run['S']; n = len(X)
            ref = [w[ks - 1], w[-1]]; refk = lambda k: ref[0] if k < ks else ref[1]
            d = np.array([E[k] - A.fwd(w[k-1], Xn[k])[1]@(refk(k-1) - w[k-1]) for k in range(1, n)])
            dn = np.linalg.norm(d, axis=1); db = [float(dn[:ks].max()), float(dn[ks:].max())]
            pmax = float(run['pmax'].max()); rho = pmax/(pmax + A.Q_T2)
            V = np.array([(refk(k) - w[k])@np.linalg.solve(P[k], refk(k) - w[k]) for k in range(n)])
            slack = []
            for k in range(1, n):
                beta = (db[0] if k <= ks else db[1])**2/A.R_T2
                ei = float(E[k]@np.linalg.solve(S[k], E[k])); jump = np.linalg.norm(refk(k) - refk(k-1))
                c = jump/np.sqrt(run['pmin'][k])
                slack.append(np.sqrt(max(rho*V[k-1] - ei + beta, 0.0)) + c - np.sqrt(V[k]))
            slack = np.array(slack)
            E4['tier2_switch'] = dict(steps=len(slack), holds=bool((slack >= -1e-9).all()), min_slack=float(slack.min()),
                                      argmin_t=float((int(np.argmin(slack)) + 1 + 2)*dt), jump=float(np.linalg.norm(ref[1] - ref[0])),
                                      V_before=float(V[ks - 1]), V_at=float(V[ks]), triangle=float((np.linalg.norm(ref[1] - ref[0])/np.sqrt(run['pmin'][ks]))**2),
                                      dbar=db)
            print("tier2 across switch:", json.dumps(E4['tier2_switch']))
    OUT['E4'] = E4

# ================================================================== E5: input design (Table 5)
if 'E5' in which:
    print("\n=== E5: input design on the straight transit ===")
    E5 = []
    for A_deg in (0.0, 0.25, 0.5, 1.0, 2.0):
        kw = dict(loaded=True) if A_deg == 0 else dict(loaded=True, dither=dict(amp=float(np.deg2rad(A_deg)), hold=8))
        Lg, X, Y, Yt, sc = rec('straight', 1, **kw); Lv = sim('straight', 101, **kw)
        pe = A.pe_profile(X); t1 = A.tier1_audit(X, Y, Yt)
        row = dict(A=A_deg, mu_min=pe['mu_min'], mu_med=pe['mu_med'], omega_N=t1['omega_N'].tolist(),
                   fit=A.freerun_arx(t1['Theta_final'], Lv, sc), lat_acc=lat_acc(Lg))
        E5.append(row)
        print("A=%.2f mu=%.1e/%.1e omN %.3f/%.3f fit %.1f/%.1f lat %.3f" % (A_deg, row['mu_min'], row['mu_med'], *row['omega_N'], *row['fit'], row['lat_acc']))
    OUT['E5'] = E5
    fig, ax = plt.subplots(figsize=(6.2, 3.0)); ax2 = ax.twinx(); Aa = [r['A'] for r in E5]
    ax.semilogy(Aa, [max(r['mu_min'], 1e-12) for r in E5], 'o-', color='C0', label=r'$\mu_L$ (min)')
    ax.semilogy(Aa, [max(r['mu_med'], 1e-12) for r in E5], 's--', color='C0', label=r'$\tilde\mu_L$ (median)')
    ax2.plot(Aa, [r['fit'][0] for r in E5], '^-', color='C3', label='free-run fit, yaw rate (%)')
    ax2.plot(Aa, [r['lat_acc'] for r in E5], 'v:', color='C2', label=r'max lateral acc. (m/s$^2$)')
    ax.set_xlabel('steering dither amplitude (deg)'); ax.set_ylabel('excitation level'); ax2.set_ylabel('fit (%) / lateral acc.')
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels(); ax.legend(h1 + h2, l1 + l2, fontsize=7, loc='center right')
    ax.set_title('Input design on the straight transit', fontsize=9); fig.tight_layout(); fig.savefig(A.out('fig_design.png'), dpi=160); plt.close(fig)

# ================================================================== E6: Monte Carlo (Table 6)
def mc_one(args):
    kind, j = args
    Lg, X, Y, Yt, sc = rec(kind, 200 + j, loaded=True); Lv = sim(kind, 300 + j, loaded=True)
    pe = A.pe_profile(X); t1 = A.tier1_audit(X, Y, Yt)
    run, Xn, nrm = tier2_run(X, Y, seed=j); n = len(X)
    t2 = A.tier2_audit(run, Xn, t1['vbar_max'], seg=(n//2, None))
    return dict(kind=kind, j=j, mu=pe['mu_min'], frac=(t1['innov']/t1['rhs']).tolist(),
                fit=A.freerun_arx(t1['Theta_final'], Lv, sc), fit1s=A.kstep_arx(t1['Theta_final'], Lv, sc),
                t2_ratio=t2['innov']/t2['rhs'], pinned=t2['dirs_above'], self_consistent=t2['self_consistent'])


if 'E6' in which:
    print("\n=== E6: Monte Carlo, 30 seeds per maneuver ===")
    from multiprocessing import Pool
    with Pool(int(os.environ.get("NPROC", "2"))) as pool:
        rows = pool.map(mc_one, [(k, j) for k in KINDS for j in range(30)], chunksize=1)
    E6 = {}
    for kind in KINDS:
        R = [r for r in rows if r['kind'] == kind]; f = lambda key: np.array([r[key] for r in R])
        fr = f('fit'); f1 = f('fit1s'); fr_ = np.where(np.isfinite(fr), fr, -1e9); fc = f('frac')
        E6[kind] = dict(mu=[float(f('mu').min()), float(f('mu').max())], frac_r=[float(fc[:, 0].min()), float(fc[:, 0].max())],
                        frac_g=[float(fc[:, 1].min()), float(fc[:, 1].max())],
                        fit_r=[float(fr_[:, 0].min()), float(np.median(fr_[:, 0])), float(fr_[:, 0].max())],
                        fit_g=[float(fr_[:, 1].min()), float(np.median(fr_[:, 1])), float(fr_[:, 1].max())],
                        fit1s_min=[float(f1[:, 0].min()), float(f1[:, 1].min())],
                        t2_ratio=[float(f('t2_ratio').min()), float(f('t2_ratio').max())],
                        pinned=[int(f('pinned').min()), int(f('pinned').max())], self_consistent=int(f('self_consistent').sum()))
        print(kind, json.dumps(E6[kind]))
    OUT['E6'] = E6

if which:
    json.dump(OUT, open(A.out("results_main_%s.json" % "_".join(which)), "w"), indent=1, default=str)
    print("done", which)
