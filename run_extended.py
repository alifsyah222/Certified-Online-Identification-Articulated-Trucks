#!/usr/bin/env python3
"""Extended experiments (Sections 4.3 to 4.8).

    R1  certified detection and baselines under the load switch, 30 seeds (Table 7)
    R2  realistic crane visit: stop, swap at standstill, restart (Section 4.3)
    R3  friction switch in the saturated tire regime (Section 4.3)
    R4  statistical companion detector (Section 4.5)
    R5  robustness: nominal, CAN delay and actuator lag, Gaussian noise, cheap hitch sensor (Table 8)
    R6  scaling and fits against the measured outputs (Section 4.6)
    R7  slow drift of the tire stiffness (Section 4.7)
    R8  Tier 2 sensitivity and certified model selection (Table 9, Section 4.8)

Usage: python run_extended.py [R1 R2 ...]   (default: all). Writes results/results_extended_<R>.json and results/log_run_extended.txt.
Seeds: 600 to 629 (load switch), 630 to 659 (no switch), 660 to 689 (docking), 700 to 729 (empty-trailer
validation), 3 and 103 for the single switch records, 400 to 409 and 500 to 509 for robustness, 800 to 809
for the statistical detector, 1, 101 and 2 for the sensitivity study.
"""
import json, os, sys
import numpy as np
import truck_sim as T
import audit_truck as A
from run_main import sim, rec, lat_acc, tier2_run, fresh_audit, dt

KS = int(30/dt) - 2          # regressor index of t = 30 s
OUT = {}
which = (sys.argv[1:] or ['R1', 'R2', 'R3', 'R4', 'R5', 'R6', 'R7', 'R8']) if __name__ == '__main__' else []   # worker processes (spawn on Windows/macOS) only import the helpers
if which:
    A.tee_log('run_extended')
mmm = lambda a: [float(np.min(a)), float(np.median(a)), float(np.max(a))]


def pool_map(f, args):
    from multiprocessing import Pool
    with Pool(int(os.environ.get("NPROC", "2"))) as p:
        return p.map(f, args, chunksize=1)


def restart(X, Y, th0, k0):
    E, Th, Ph = A.rls_mo_from(X[k0:], Y[k0:], th0, A.P0)
    return E, Th, float(np.linalg.eigvalsh(Ph[-1])[-1])


# ================================================================== R1: detection and baselines (Table 7)
def r1_one(j):
    out = {}
    Lg, X, Y, Yt, sc = rec('serpentine', 600 + j, loaded=True, load_switch_t=30.0); Lv = sim('serpentine', 700 + j, loaded=False)
    pre = A.tier1_audit(X, Y, Yt, seg=(0, KS))
    out['delay'] = {Lw: A.detect(X, Y, pre['Theta_ref'], pre['vbar_max'], KS, Lw=Lw) for Lw in (25, 50, 100)}
    out['delay'] = {Lw: (None if k is None else (k - KS)*dt) for Lw, k in out['delay'].items()}
    Lg0, X0, Y0, Yt0, _ = rec('serpentine', 630 + j, loaded=True)
    pre0 = A.tier1_audit(X0, Y0, Yt0, seg=(0, KS))
    out['false'] = {Lw: A.detect(X0, Y0, pre0['Theta_ref'], pre0['vbar_max'], KS, Lw=Lw) is not None for Lw in (25, 50, 100)}
    Lgd, Xd, Yd, Ytd, _ = rec('docking', 660 + j, loaded=True, load_switch_t=30.0)
    pred = A.tier1_audit(Xd, Yd, Ytd, seg=(0, KS))
    out['dock'] = A.detect(Xd, Yd, pred['Theta_ref'], pred['vbar_max'], KS, Lw=50) is not None
    for lam in (1.0, 0.995, 0.98):
        E, S, TH, PH = A.rls_mo(X, Y, lam=lam)
        out['rls%g' % lam] = dict(fit=A.freerun_arx(TH[-1], Lv, sc), lmax=float(np.linalg.eigvalsh(PH[-1])[-1]))
        if lam == 1.0:
            TH1 = TH
    ka = A.detect(X, Y, pre['Theta_ref'], pre['vbar_max'], KS, Lw=50)
    for lab, th0 in (('cold', np.zeros((6, 2))), ('warm', TH1[ka - 1])):
        E, Th, lmax = restart(X, Y, th0, ka)
        out[lab] = dict(fit=A.freerun_arx(Th, Lv, sc), lmax=lmax, mse=float((E**2).mean()))
    return out


if 'R1' in which:
    print("=== R1: certified detection and baselines, 30 seeds ===")
    rows = pool_map(r1_one, range(30)); R1 = {}
    for Lw in (25, 50, 100):
        d = [r['delay'][Lw] for r in rows]
        R1['Ld%d' % Lw] = dict(detected=sum(x is not None for x in d), delay=mmm([x for x in d if x is not None]),
                               false_alarms=sum(r['false'][Lw] for r in rows))
    R1['docking'] = dict(detected=sum(r['dock'] for r in rows))
    for lab in ('rls1', 'rls0.995', 'rls0.98', 'cold', 'warm'):
        F = np.array([r[lab]['fit'] for r in rows]); F = np.where(np.isfinite(F), F, -1e9)
        R1[lab] = dict(fit_r=mmm(F[:, 0]), fit_g=mmm(F[:, 1]), lmax_med=float(np.median([r[lab]['lmax'] for r in rows])))
    R1['travel_m_Ld50'] = [6.0*x for x in R1['Ld50']['delay']]
    print(json.dumps(R1, indent=1))
    # warm versus cold post-switch one-step MSE on the seed-3 load-switch record
    Lg, X, Y, Yt, sc = rec('serpentine', 3, loaded=True, load_switch_t=30.0)
    pre = A.tier1_audit(X, Y, Yt, seg=(0, KS)); ka = A.detect(X, Y, pre['Theta_ref'], pre['vbar_max'], KS, Lw=50)
    E, S, TH, PH = A.rls_mo(X, Y)
    R1['seed3_mse'] = dict(cold=restart(X, Y, np.zeros((6, 2)), ka)[0].__pow__(2).mean(), warm=restart(X, Y, TH[ka - 1], ka)[0].__pow__(2).mean())
    print("seed 3 post-switch one-step MSE:", R1['seed3_mse'])
    OUT['R1'] = R1

# ================================================================== R2: stop, swap, restart
if 'R2' in which:
    print("\n=== R2: realistic crane visit (stop, swap at standstill, restart) ===")
    Lg, X, Y, Yt, sc = rec('swap', 3, loaded=True); Lv = sim('serpentine', 103, loaded=False)
    a, b = int(28/dt) - 2, int(35/dt) - 2
    pre = fresh_audit(X[:a], Y[:a]); post = fresh_audit(X[b:], Y[b:])
    E, S, TH, PH = A.rls_mo(X, Y)                          # identifier continued across the stop, no restart
    Ew, Thw, _ = restart(X, Y, pre['Theta_final'], b)       # warm: keep Theta_pre, reset P at the pull-away
    kd = A.detect(X, Y, pre['Theta_ref'], pre['vbar_max'], b, Lw=50)
    R2 = dict(pre=dict(innov=pre['innov'].tolist(), rhs=pre['rhs'].tolist()), post=dict(innov=post['innov'].tolist(), rhs=post['rhs'].tolist()),
              frac_min=float(min((pre['innov']/pre['rhs']).min(), (post['innov']/post['rhs']).min())),
              ref_jump=float(np.linalg.norm(post['Theta_ref'] - pre['Theta_ref'])),
              fit_continue=A.freerun_arx(TH[-1], Lv, sc), fit_cold=A.freerun_arx(post['Theta_final'], Lv, sc),
              fit_warm=A.freerun_arx(Thw, Lv, sc), mse_warm=float((Ew**2).mean()), mse_cold=float((post['E']**2).mean()),
              detect_after_pullaway=None if kd is None else (kd - b)*dt)
    print(json.dumps(R2, indent=1)); OUT['R2'] = R2

# ================================================================== R3: friction switch, saturated tire regime
if 'R3' in which:
    print("\n=== R3: friction switch on the fast serpentine ===")
    Lg, X, Y, Yt, sc = rec('serp_fast', 3, loaded=True, mu_switch_t=30.0)
    L0, X0, Y0, Yt0, _ = rec('serp_fast', 3, loaded=True)
    pre = A.tier1_audit(X, Y, Yt, seg=(0, KS)); post = A.tier1_audit(X, Y, Yt, seg=(KS, None))
    V = Y[KS:] - X[KS:]@pre['Theta_ref']
    pre0 = A.tier1_audit(X0, Y0, Yt0, seg=(0, KS)); V0 = Y0[KS:] - X0[KS:]@pre0['Theta_ref']
    kd = A.detect(X, Y, pre['Theta_ref'], pre['vbar_max'], KS, Lw=50)
    slip = float(np.abs(Lg[:, T.COLS['a2']]).max()); p = T.Truck(loaded=True).p
    R3 = dict(lat_acc=lat_acc(Lg), max_trailer_slip_deg=float(np.rad2deg(slip)),
              tire_deficit={str(mu): float(1 - T.pacejka(slip, p['C2'], p['Fz2'], mu)/(p['C2']*slip)) for mu in (0.8, 0.5)},
              seg_rms=[pre['vbar_rms'].tolist(), post['vbar_rms'].tolist()], vbar_pre=pre['vbar_max'].tolist(),
              pre_ref_wet_rms=np.sqrt((V**2).mean(0)).tolist(), pre_ref_wet_max=np.abs(V).max(0).tolist(),
              pre_ref_noswitch_rms=np.sqrt((V0**2).mean(0)).tolist(), certified_fires=kd is not None)
    R3['rms_rise_pct'] = 100*(R3['pre_ref_wet_rms'][0]/R3['pre_ref_noswitch_rms'][0] - 1)
    print(json.dumps(R3, indent=1)); OUT['R3'] = R3

# ================================================================== R4: statistical companion detector
def stat_delay(X, Y, pre, kappa, Lw=50):
    V = (Y - X@pre['Theta_ref'])**2; cs = np.cumsum(V, axis=0); win = cs[Lw:] - cs[:-Lw]
    idx = np.where((win > kappa*Lw*pre['vbar_rms']**2).any(1))[0] + Lw; idx = idx[idx > KS]
    return None if len(idx) == 0 else (int(idx[0]) - KS)*dt


def r4_one(args):
    case, j = args
    kind, kw = dict(load=('serpentine', dict(load_switch_t=30.0)), fric_fast=('serp_fast', dict(mu_switch_t=30.0)),
                    fric_slow=('serpentine', dict(mu_switch_t=30.0)), none_slow=('serpentine', {}), none_fast=('serp_fast', {}))[case]
    Lg, X, Y, Yt, sc = rec(kind, 800 + j, loaded=True, **kw); pre = A.tier1_audit(X, Y, Yt, seg=(0, KS))
    kc = A.detect(X, Y, pre['Theta_ref'], pre['vbar_max'], KS, Lw=50)
    return dict(case=case, cert=None if kc is None else (kc - KS)*dt, k2=stat_delay(X, Y, pre, 2.0), k3=stat_delay(X, Y, pre, 3.0))


if 'R4' in which:
    print("\n=== R4: statistical detector, 10 seeds per case ===")
    cases = ('load', 'fric_fast', 'fric_slow', 'none_slow', 'none_fast')
    rows = pool_map(r4_one, [(c, j) for c in cases for j in range(10)]); R4 = {}
    for c in cases:
        R = [r for r in rows if r['case'] == c]; R4[c] = {}
        for key in ('cert', 'k2', 'k3'):
            d = [r[key] for r in R if r[key] is not None]
            R4[c][key] = dict(fired=len(d), median=float(np.median(d)) if d else None)
    print(json.dumps(R4, indent=1)); OUT['R4'] = R4

# ================================================================== R5: robustness (Table 8)
CASES5 = {'nominal': {}, 'delay1_act50': dict(steer_delay=1, act_tau=0.05), 'delay2': dict(steer_delay=2),
          'gaussian': dict(noise='gaussian'), 'hitch1.5': dict(hitch_noise=float(np.deg2rad(1.5)))}


def r5_one(args):
    name, s = args; kw = CASES5[name]
    Lg, X, Y, Yt, sc = rec('serpentine', 400 + s, loaded=True, **kw); Lv = sim('serpentine', 500 + s, loaded=True, **kw)
    t1 = A.tier1_audit(X, Y, Yt); n = len(X)
    h1, *_ = np.linalg.lstsq(X[:n//2], Y[:n//2], rcond=None); Vh = Y - X@h1
    exceed = int((np.abs(Vh[n//2:]) > np.abs(Vh[:n//2]).max(0)).any(1).sum())
    return dict(name=name, frac=(t1['innov']/t1['rhs']).tolist(), vrms=t1['vbar_rms'].tolist(), vmax=t1['vbar_max'].tolist(),
                mu=A.pe_profile(X)['mu_min'], fit=A.freerun_arx(t1['Theta_final'], Lv, sc), fit1s=A.kstep_arx(t1['Theta_final'], Lv, sc),
                exceed_second_half=exceed)


if 'R5' in which:
    print("\n=== R5: robustness on the serpentine, 10 seeds ===")
    rows = pool_map(r5_one, [(c, s) for c in CASES5 for s in range(10)]); R5 = {}
    for c in CASES5:
        R = [r for r in rows if r['name'] == c]; med = lambda k: np.median(np.array([r[k] for r in R]), 0).tolist()
        R5[c] = dict(frac=med('frac'), vrms=med('vrms'), vmax=med('vmax'), mu=float(np.median([r['mu'] for r in R])),
                     fit=med('fit'), fit1s=med('fit1s'), exceed_second_half=[r['exceed_second_half'] for r in R])
        print(c, json.dumps(R5[c]))
    OUT['R5'] = R5

# ================================================================== R6: scaling and measured-output fits
if 'R6' in which:
    print("\n=== R6: unscaled regressor and fits against the measured outputs ===")
    D = np.array([10, 10, 10, 10, 2, 2.]); Dy = np.array([10, 2.]); R6 = dict(unscaled={}, measured={})
    for kind in ('straight', 'turn90', 'serpentine', 'docking'):
        Lg, X, Y, Yt, sc = rec(kind, 1, loaded=True); Lv = sim(kind, 101, loaded=True)
        Xu, Yu, Ytu = X/D, Y/Dy, Yt/Dy; pe = A.pe_profile(Xu); tu = A.tier1_audit(Xu, Yu, Ytu); ts = A.tier1_audit(X, Y, Yt)
        R6['unscaled'][kind] = dict(mu=pe['mu_min'], alpha_star=pe['alpha_star'], fit_unscaled=A.freerun_arx(tu['Theta_final'], Lv, (1, 1, 1)),
                                    fit_scaled=A.freerun_arx(ts['Theta_final'], Lv, sc))
        R6['measured'][kind] = A.fit_vs_measured(ts['Theta_final'], Lv, sc)
    print(json.dumps(R6, indent=1)); OUT['R6'] = R6

# ================================================================== R7: slow drift
if 'R7' in which:
    print("\n=== R7: slow drift of the cornering stiffness (-10 % over 60 s) ===")
    Lg, X, Y, Yt, sc = rec('serpentine', 1, loaded=True, stiff_ramp=-0.1); n = len(X); Wn = int(10/dt)
    G = np.einsum('ki,kj->kij', X, X); B = np.einsum('ki,kj->kij', X, Y); cG = np.cumsum(G, 0); cB = np.cumsum(B, 0)
    th = [np.linalg.solve(cG[s + Wn - 1] - (cG[s - 1] if s else 0), cB[s + Wn - 1] - (cB[s - 1] if s else 0)) for s in range(n - Wn + 1)]
    dbar = float(max(np.linalg.norm(th[s] - th[s - 1]) for s in range(1, len(th))))
    h1 = fresh_audit(X[:n//2], Y[:n//2]); h2 = fresh_audit(X[n//2:], Y[n//2:])       # re-declared per half (Corollary 2)
    kd = A.detect(X, Y, h1['Theta_ref'], h1['vbar_max'], n//2, Lw=50)
    run, Xn, nrm = tier2_run(X, Y); seg = slice(n//2, None)
    pmax, pmin = float(run['pmax'][seg].max()), float(run['pmin'][seg].min()); rho = pmax/(pmax + A.Q_T2)
    R7 = dict(delta_bar=dbar, half1=[h1['innov'][0], h1['rhs'][0]], half2=[h2['innov'][0], h2['rhs'][0]],
              vbar_max=[float(h1['vbar_max'][0]), float(h2['vbar_max'][0])], fires=kd is not None,
              tier2_drift_term=float(dbar/np.sqrt(pmin)/(1 - rho)), inv_1_minus_rho=float(1/(1 - rho)))
    print(json.dumps(R7, indent=1, default=float)); OUT['R7'] = R7

# ================================================================== R8: Tier 2 sensitivity (Table 9)
SET8 = [('p0=0.1', 5, 0.1, 1e-6, False), ('p0=1 (default)', 5, 1.0, 1e-6, False), ('p0=10', 5, 10.0, 1e-6, False),
        ('q=1e-7', 5, 1.0, 1e-7, False), ('q=1e-5', 5, 1.0, 1e-5, False), ('H=2', 2, 1.0, 1e-6, False),
        ('pre p0=0.01', 5, 0.01, 1e-6, True), ('pre p0=0.1', 5, 0.1, 1e-6, True), ('pre H=2 p0=0.01', 2, 0.01, 1e-6, True),
        ('pre H=2 p0=1e-3 q=1e-8', 2, 1e-3, 1e-8, True), ('H=10 p0=1', 10, 1.0, 1e-6, False)]


def r8_one(cfg):
    label, Hh, p0, q, pre = cfg
    A.H = Hh; A.O = Hh*A.NX + A.NY*Hh
    Lg, X, Y, Yt, sc = rec('serpentine', 1, loaded=True); Lv = sim('serpentine', 101, loaded=True)
    t1 = A.tier1_audit(X, Y, Yt); nrm = float(np.sqrt((X**2).sum(1).max())); Xn = X/nrm; n = len(X)
    w0 = A.pretrain_narx(Xn[:500], Y[:500]) if pre else None
    run = A.ekf_narx(Xn, Y, q=q, w0=w0, p0=p0)
    t2 = A.tier2_audit(run, Xn, t1['vbar_max'], seg=(n//2, None), q=q); spec = A.jac_gram_spectrum(run, Xn, (n//2, None))
    vbar = float(np.linalg.norm(t1['vbar_max']))
    return dict(label=label, O=A.O, omega_bar=t2['omega_bar'], Omega=t2['Omega'], pinned=t2['dirs_above'], excited=spec['n_above'],
                ratio=t2['innov']/t2['rhs'], fit=A.freerun_narx(run['w'][-1], Lv, sc, nrm), fit1s=A.kstep_narx(run['w'][-1], Lv, sc, nrm),
                floor=float(2*np.sqrt((n - n//2)*p0/A.R_T2)*vbar), vbar=vbar, N=n - n//2, muJ=t2['muJ'])


if 'R8' in which:
    print("\n=== R8: Tier 2 sensitivity on the serpentine ===")
    rows = pool_map(r8_one, SET8)
    for r in rows:
        print("%-24s om %.3f Om %.3g pinned %d/%d excited %d ratio %.3f fit %.1f/%.1f 1s %.1f/%.1f floor %.3f muJ %.1e"
              % (r['label'], r['omega_bar'], r['Omega'], r['pinned'], r['O'], r['excited'], r['ratio'], *r['fit'], *r['fit1s'], r['floor'], r['muJ']))
    R8 = dict(rows=rows)
    # nonlinear regime: ARX versus pretrained NARX on the fast serpentine
    A.H = 5; A.O = 40
    Lg, X, Y, Yt, sc = rec('serp_fast', 1, loaded=True); Lv = sim('serp_fast', 101, loaded=True); n = len(X)
    t1 = A.tier1_audit(X, Y, Yt); nrm = float(np.sqrt((X**2).sum(1).max())); Xn = X/nrm
    run = A.ekf_narx(Xn, Y, w0=A.pretrain_narx(Xn[:500], Y[:500]), p0=0.01)
    R8['fast'] = dict(arx_rms=t1['vbar_rms'].tolist(), narx_rms=np.sqrt((run['E'][n//2:]**2).mean(0)).tolist(),
                      fit_arx=A.freerun_arx(t1['Theta_final'], Lv, sc), fit_narx=A.freerun_narx(run['w'][-1], Lv, sc, nrm), lat_acc=lat_acc(Lg))
    print("fast serpentine:", json.dumps(R8['fast'])); OUT['R8'] = R8

if which:
    json.dump(OUT, open(A.out("results_extended_%s.json" % "_".join(which)), "w"), indent=1, default=float)
    print("done", which)
