#!/usr/bin/env python3
"""Vehicle-dynamics, nonlinear-tier and control experiments E15 to E18 (Table 8, Fig. 6, Sections 4.1, 4.5, 4.8).
Writes results/results_vehicle_ml_<E>.json, results/fig_spectrum.png and results/log_run_vehicle_ml.txt."""
import numpy as np, json, sys
import truck_sim as T, audit_truck as A
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
dt = 0.02; Tend = 60.0; OUT = {}
def rec(kind, seed, **kw):
    Lg = T.simulate(kind, Tend, dt, seed, **kw); X, Y, Yt, sc = A.regressors(Lg); return Lg, X, Y, Yt, sc
def t1_summary(X, Y, Yt, Lv, sc):
    t1 = A.tier1_audit(X, Y, Yt); pe = A.pe_profile(X)
    return dict(frac=(t1['innov']/t1['rhs']).tolist(), vbar_rms=t1['vbar_rms'].tolist(), vbar_max=t1['vbar_max'].tolist(), mu=pe['mu_min'],
                fit=A.freerun_arx(t1['Theta_final'], Lv, sc), fit1s=A.kstep_arx(t1['Theta_final'], Lv, sc)), t1
which = sys.argv[1:] or ['E15', 'E16', 'E17', 'E18']
A.tee_log('run_vehicle_ml')

# ================================================================== E15: vehicle dynamics: per-wheel load transfer, relaxation length, ARX order
if 'E15' in which:
    print("=== E15: per-wheel load transfer + roll, tire relaxation length, ARX order ===")
    E15 = {}
    cases = {'nominal': {}, 'wheel_lt': dict(wheel_lt=True), 'relax0.6': dict(relax=0.6), 'relax1.0': dict(relax=1.0), 'relax0.6+wheel_lt': dict(relax=0.6, wheel_lt=True)}
    for kind in ('serpentine', 'serp_fast'):
        for name, kw in cases.items():
            rows = []
            for s in range(5):
                Lg, X, Y, Yt, sc = rec(kind, 400+s, loaded=True, **kw); Lv = T.simulate(kind, Tend, dt, 500+s, loaded=True, **kw)
                summ, t1 = t1_summary(X, Y, Yt, Lv, sc)
                # third-order ARX (one more lag of each signal) for the relaxation cases
                d, r, g = Lg[:, 1]*10, Lg[:, 3]*10, Lg[:, 4]*2
                X3 = np.array([[d[k], d[k-1], d[k-2], r[k-1], r[k-2], r[k-3], g[k-1], g[k-2], g[k-3]] for k in range(3, len(d))]); Y3 = np.column_stack([r[3:], g[3:]])
                ref3, *_ = np.linalg.lstsq(X3, Y3, rcond=None); V3 = Y3 - X3@ref3
                rows.append([*summ['frac'], *summ['vbar_rms'], *summ['vbar_max'], *summ['fit'], *summ['fit1s'], *np.sqrt((V3**2).mean(0)), float(np.abs(Lg[:, 5]*Lg[:, 2]).max())])
            m = np.median(np.array(rows), 0)
            E15["%s/%s" % (kind, name)] = dict(frac=m[:2].tolist(), vbar_rms=m[2:4].tolist(), vbar_max=m[4:6].tolist(), fit=m[6:8].tolist(), fit1s=m[8:10].tolist(), vbar_rms_arx3=m[10:12].tolist(), max_lat=float(m[12]))
            print("%-10s %-18s frac=(%.3f,%.3f) vrms=(%.4f,%.4f) vmax=(%.3f,%.3f) fit=(%.1f,%.1f) 1s=(%.1f,%.1f) arx3 vrms=(%.4f,%.4f) lat=%.2f" % (kind, name, *m))
    OUT['E15'] = E15

# ================================================================== E16: nonlinear tier: subspace radii, diagonal R, separate pretraining record, spectrum, H=10
if 'E16' in which:
    print("\n=== E16: subspace certificate, R = measured noise variance, pretraining on a separate record, Gram spectrum ===")
    Lg, X, Y, Yt, sc = rec('serpentine', 1, loaded=True); Lv = T.simulate('serpentine', Tend, dt, 101, loaded=True)
    Lp, Xp, Yp, _, _ = rec('serpentine', 2, loaded=True)                   # separate pretraining record
    t1 = A.tier1_audit(X, Y, Yt); nrm = float(np.sqrt((X**2).sum(1).max())); Xn = X/nrm; Xpn = Xp/nrm; n = len(X)
    noise_var = np.array([(0.004*10)**2/3 + (0.001*10)**2/3, (np.deg2rad(0.3)*2)**2/3])   # scaled gyro (+bias) and hitch noise variances
    print("measured noise variance (scaled):", noise_var)
    E16 = []
    def run_case(label, H, p0, q, R, pre_sep, seed=0):
        A.H = H; A.O = H*A.NX + A.NY*H
        w0 = A.pretrain_narx(Xpn[:500] if pre_sep else Xn[:500], Yp[:500] if pre_sep else Y[:500], seed=seed)
        run = A.ekf_narx_R(Xn, Y, R, q=q, w0=w0, p0=p0) if np.ndim(R) else A.ekf_narx(Xn, Y, R=R, q=q, w0=w0, p0=p0)
        t2 = A.tier2_audit(run, Xn, t1['vbar_max'], seg=(n//2, None), R=(float(np.mean(R)) if np.ndim(R) else R), q=q)
        dbar_vec = t1['vbar_max'] + t2['r_bar']                                     # per-output d-bar
        sub = A.subspace_radii(run, Xn, (n//2, None), dbar_vec if np.ndim(R) else float(np.linalg.norm(dbar_vec)), Rdiag=(R if np.ndim(R) else None))
        spec = A.jac_gram_spectrum(run, Xn, (n//2, None))
        res = run['E'][n//2:]; rms = np.sqrt((res**2).mean(0))
        row = dict(label=label, H=H, p0=p0, q=q, R=(list(R) if np.ndim(R) else R), pretrain_separate=pre_sep, Omega=t2['Omega'], omega_bar=sub['omega_bar'], Vbar=sub['Vbar'], Va=sub['Va'],
                   radii=dict(m1=sub['radii'][0], m8=sub['radii'][7], m16=sub['radii'][15], m24=sub['radii'][min(23, A.O-1)], all=sub['radii'][-1]), proj=sub['proj'],
                   excited=spec['n_above'], eig_min=spec['eig_min'], innov_ratio=t2['innov']/t2['rhs'], res_rms=rms.tolist(),
                   fit=A.freerun_narx(run['w'][-1], Lv, sc, nrm), fit1s=A.kstep_narx(run['w'][-1], Lv, sc, nrm), pinned=t2['dirs_above'])
        print("%-26s H=%d p0=%g q=%.0e R=%s sep=%s | Om=%.3g om=%.4f Vbar=%.3g radii m1/8/16/24/all=%.4f/%.4f/%.4f/%.4f/%.3g proj=%s excited=%d ratio=%.3f rms=(%.4f,%.4f) fit=(%.1f,%.1f) 1s=(%.1f,%.1f)"
              % (label, H, p0, q, 'diag' if np.ndim(R) else R, pre_sep, row['Omega'], row['omega_bar'], row['Vbar'], *[row['radii'][k] for k in ('m1', 'm8', 'm16', 'm24', 'all')], np.round(row['proj'], 4).tolist(), row['excited'], row['innov_ratio'], *rms, *row['fit'], *row['fit1s']))
        E16.append(row); return run
    run_default = run_case('pretrained R=1', 5, 0.01, 1e-6, 1.0, False)
    run_sep = run_case('pretrained R=1, separate', 5, 0.01, 1e-6, 1.0, True)
    run_diag = run_case('pretrained R=noise var', 5, 0.01, 1e-6, noise_var, True)
    run_case('pretrained R=noise var, q=1e-8', 5, 0.01, 1e-8, noise_var, True)
    run_case('pretrained H=10, R=noise var', 10, 0.01, 1e-6, noise_var, True)
    run_case('random init H=10, R=1', 10, 1.0, 1e-6, 1.0, False)
    A.H = 5; A.O = 40
    # full spectrum plot: default (random init, R=1) vs pretrained (R = noise var)
    run_rand = A.ekf_narx(Xn, Y)
    sp_r = A.jac_gram_spectrum(run_rand, Xn, (n//2, None)); sp_p = A.jac_gram_spectrum(run_diag, Xn, (n//2, None))
    fig, ax = plt.subplots(figsize=(5.0, 2.8))
    ax.semilogy(range(1, 41), sorted(sp_r['eig_min'], reverse=True), 'o-', ms=3, label='random init, $R=1$')
    ax.semilogy(range(1, 41), sorted(sp_p['eig_min'], reverse=True), 's-', ms=3, label='pretrained, $R=$ noise variance')
    ax.axhline(1e-6, color='k', ls=':', lw=1, label='threshold $10^{-6}$'); ax.set_xlabel('eigenvalue index'); ax.set_ylabel('min over 4-s windows')
    ax.set_title('Jacobian window-Gram spectrum (serpentine, $t\\geq30$ s)', fontsize=9); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(A.out('fig_spectrum.png'), dpi=160)
    OUT['E16'] = dict(rows=E16, noise_var=noise_var.tolist(), spectrum_random=sp_r['eig_min'], spectrum_pretrained=sp_p['eig_min'])

# ================================================================== E17: control: closed-loop docking gains, reparametrized regressor
if 'E17' in which:
    print("\n=== E17: closed-loop transfer (docking gains) and reparametrized regressor ===")
    Lg, X, Y, Yt, sc = rec('docking', 1, loaded=True); t1 = A.tier1_audit(X, Y, Yt)
    E17 = dict(docking={})
    for gains in ((4.0, -1.0), (3.0, -0.7), (6.0, -1.5), (2.5, -0.5)):
        Lv = T.simulate('docking', Tend, dt, 101, loaded=True, dock_gains=gains)
        fr = A.freerun_arx(t1['Theta_final'], Lv, sc); k1 = A.kstep_arx(t1['Theta_final'], Lv, sc)
        # one-step residual of the identified model on the new-gain record vs the declared bound
        Xv, Yv, _, _ = A.regressors(Lv); Vv = Yv - Xv@t1['Theta_ref']
        E17['docking'][str(gains)] = dict(fit=fr, fit1s=k1, res_rms=np.sqrt((Vv**2).mean(0)).tolist(), res_max=np.abs(Vv).max(0).tolist(), declared=t1['vbar_max'].tolist())
        print("gains", gains, json.dumps(E17['docking'][str(gains)]))
    # reparametrized regressor on the serpentine
    Lg, X, Y, Yt, sc = rec('serpentine', 1, loaded=True); Lv = T.simulate('serpentine', Tend, dt, 101, loaded=True)
    Xi, _, _, _ = A.regressors_inc(Lg)
    E17['regressor'] = {}
    for name, XX in (('levels', X), ('levels+increments', Xi)):
        pe = A.pe_profile(XX); t1 = A.tier1_audit(XX, Y, Yt); N = len(XX); G = XX.T@XX/N; ev = np.linalg.eigvalsh(G)
        PN = np.linalg.inv(np.eye(6)/A.P0 + XX.T@XX); V0 = float(t1['Theta_ref'][:, 0]@t1['Theta_ref'][:, 0]/A.P0)
        out = {}
        for lab, vb in (('max', t1['vbar_max'][0]), ('rms', t1['vbar_rms'][0])):
            Vb = V0 + N*vb**2; glob = float(np.sqrt(Vb/(1/A.P0 + N*pe['mu_min']))); evP = np.linalg.eigvalsh(PN)
            out[lab] = dict(global_radius=glob, best_dir=float(np.sqrt(evP[0]*Vb)), worst_dir=float(np.sqrt(evP[-1]*Vb)), per_dir=np.sqrt(evP*Vb).tolist())
        E17['regressor'][name] = dict(cond=float(ev[-1]/ev[0]), mu=pe['mu_min'], alpha=pe['alpha_star'], radii=out, omega_N=t1['omega_N'].tolist(), frac=(t1['innov']/t1['rhs']).tolist())
        if name.startswith('levels (') : fit = A.freerun_arx(t1['Theta_final'], Lv, sc)
        else:
            Dm = np.array([[1, 0, 0, 0, 0, 0], [1, -1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 1, -1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, -1]], float); Sc = np.diag([1, 10, 1, 10, 1, 10.])
            fit = A.freerun_arx(Dm.T@Sc@t1['Theta_final'], Lv, sc)            # map back to level parameters
        E17['regressor'][name]['fit'] = fit
        print(name, "cond=%.2e mu=%.2e alpha*=%.3f | max: global %.3g best %.4f worst %.3g | rms: global %.3g best %.4f worst %.3g | omega_N=%s fit=%s" % (
            E17['regressor'][name]['cond'], pe['mu_min'], pe['alpha_star'], out['max']['global_radius'], out['max']['best_dir'], out['max']['worst_dir'], out['rms']['global_radius'], out['rms']['best_dir'], out['rms']['worst_dir'], np.round(t1['omega_N'], 3).tolist(), np.round(fit, 1).tolist()))
        print("   per-direction radii (max):", np.round(out['max']['per_dir'], 3).tolist())
    OUT['E17'] = E17

# ================================================================== E18: operations: declared-class model vs certified identification; single-output audit
if 'E18' in which:
    print("\n=== E18: fixed model per declared load class vs certified identification; no-hitch-sensor audit ===")
    E18 = {}
    # class models: from separate empty and loaded serpentine records
    Le, Xe, Ye, Yte, sc = rec('serpentine', 11, loaded=False); Ll, Xl, Yl, Ytl, _ = rec('serpentine', 12, loaded=True)
    th_empty = A.tier1_audit(Xe, Ye, Yte)['Theta_final']; th_loaded = A.tier1_audit(Xl, Yl, Ytl)['Theta_final']
    Lg, X, Y, Yt, _ = rec('serpentine', 3, loaded=True, load_switch_t=30.0); ks = int(30/dt)-2
    Lv = T.simulate('serpentine', Tend, dt, 103, loaded=False)
    E, Thr, Ph = A.rls_mo_from(X[ks:], Y[ks:], th_loaded, A.P0)           # warm restart from the declared (loaded) class model
    E18['class_vs_certified'] = dict(fit_empty_class=A.freerun_arx(th_empty, Lv, sc), fit_loaded_class_on_empty=A.freerun_arx(th_loaded, Lv, sc), fit_restart=A.freerun_arx(Thr, Lv, sc),
                                     wrong_declaration_detect=None)
    # wrong declaration: the TOS says loaded but the trailer is empty -> detector with the loaded declaration on the post segment
    tl = A.tier1_audit(Xl, Yl, Ytl); kd = A.detect(X, Y, tl['Theta_ref'], tl['vbar_max'], ks)
    E18['class_vs_certified']['wrong_declaration_detect'] = (kd-ks)*dt if kd is not None else None
    print(json.dumps(E18['class_vs_certified']))
    # single-output audit (no hitch sensor), per maneuver
    E18['single_output'] = {}
    for kind in ('serpentine', 'turn90', 'docking'):
        Lg = T.simulate(kind, Tend, dt, 1, loaded=True); Lv = T.simulate(kind, Tend, dt, 101, loaded=True)
        Xs, Ys, Yts, sc = A.regressors_single(Lg); pe = A.pe_profile(Xs)
        E1, S1, TH, PH = A.rls_mo(Xs, Ys, R=np.array([1.0])); ref, *_ = np.linalg.lstsq(Xs, Ys, rcond=None); V = Ys - Xs@ref
        innov = float((E1**2/S1).sum()); rhs = float(ref[:, 0]@ref[:, 0]/A.P0 + (V**2).sum())
        # free-run of the yaw-only model on the validation record
        d = Lv[:, 1]*10; rt = Lv[:, 5]*10; r = np.zeros(len(d)); r[:2] = rt[:2]
        for k in range(2, len(d)): r[k] = np.array([d[k], d[k-1], r[k-1], r[k-2]])@TH[-1][:, 0]
        fit = float(100*(1-np.linalg.norm(rt[2:]-r[2:])/np.linalg.norm(rt[2:]-rt[2:].mean())))
        E18['single_output'][kind] = dict(frac=innov/rhs, vbar_rms=float(np.sqrt((V**2).mean())), vbar_max=float(np.abs(V).max()), mu=pe['mu_min'], fit=fit)
        print(kind, json.dumps(E18['single_output'][kind]))
    OUT['E18'] = E18

json.dump(OUT, open(A.out("results_vehicle_ml_%s.json" % "_".join(which)), "w"), indent=1, default=float)
print("done", which)
