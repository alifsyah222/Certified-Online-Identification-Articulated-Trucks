#!/usr/bin/env python3
"""Directional radii with the measured per-step decomposition residual d(k) (pretrained NARX, serpentine)."""
import numpy as np, json, truck_sim as T, audit_truck as A
A.tee_log('run_residual')
dt = 0.02; Tend = 60.0
Lg = T.simulate('serpentine', Tend, dt, 1, loaded=True); X, Y, Yt, sc = A.regressors(Lg)
Lp = T.simulate('serpentine', Tend, dt, 2, loaded=True); Xp, Yp, _, _ = A.regressors(Lp)
t1 = A.tier1_audit(X, Y, Yt); nrm = float(np.sqrt((X**2).sum(1).max())); Xn = X/nrm; Xpn = Xp/nrm; n = len(X); a = n//2
w0 = A.pretrain_narx(Xpn[:500], Yp[:500]); run = A.ekf_narx(Xn, Y, w0=w0, p0=0.01)
w = run['w']; wf = w[-1]; om = wf - w                     # omega(k) against the retrospective reference
E = run['E']; S = run['S']; P = run['P_hist']
d = np.array([E[k] - A.fwd(w[k-1], Xn[k])[1]@om[k-1] for k in range(1, n)])   # measured d(k) = e - J omega(k-1), k>=1
dmax_meas = float(np.linalg.norm(d[a-1:], axis=1).max()); drms = float(np.sqrt((np.linalg.norm(d[a-1:], axis=1)**2).mean()))
t2 = A.tier2_audit(run, Xn, t1['vbar_max'], seg=(a, None)); dbar_decl = t2['d_bar']
Va = float(om[a]@np.linalg.solve(P[a], om[a])); innov = float(sum(e@np.linalg.solve(s, e) for e, s in zip(E[a:], S[a:])))
N = n - a; out = {}
for lab, db in (('declared (vbar+rbar)', dbar_decl), ('measured max |d|', dmax_meas), ('measured rms |d|', drms)):
    Vb = Va + N*db**2 - innov; ev, U = np.linalg.eigh(run['P']); rad = np.sqrt(np.maximum(ev, 0)*max(Vb, 0))
    proj = [float(np.max(np.linalg.norm(om[a:]@U[:, :m], axis=1))) for m in (1, 8, 16)]
    out[lab] = dict(dbar=db, Vbar=float(Vb), radii=[float(rad[0]), float(rad[7]), float(rad[15])], proj=proj, factor=[float(rad[0]/proj[0]), float(rad[7]/proj[1]), float(rad[15]/proj[2])])
    print("%-22s dbar=%.4f Vbar=%.3g radii m1/8/16=%.4f/%.4f/%.4f proj=%.4f/%.4f/%.4f factor=%.1f/%.1f/%.1f" % (lab, db, Vb, *out[lab]['radii'], *proj, *out[lab]['factor']))
# exact V(tau) mid-segment (identity-level): Cauchy-Schwarz factor alone
tau = a + N//2; Vt = float(om[tau]@np.linalg.solve(P[tau], om[tau])); ev, U = np.linalg.eigh(P[tau])
rad = np.sqrt(np.maximum(ev, 0)*Vt); pr = [abs(float(U[:, 0]@om[tau])), float(np.linalg.norm(U[:, :8].T@om[tau]))]
out['exact_mid'] = dict(V=Vt, radii=[float(rad[0]), float(rad[7])], proj=pr, factor=[float(rad[0]/max(pr[0], 1e-12)), float(rad[7]/pr[1])])
print("exact V(tau) mid-segment: V=%.3g radii m1/8=%.4f/%.4f proj=%.4f/%.4f factor=%.1f/%.1f" % (Vt, *out['exact_mid']['radii'], *pr, *out['exact_mid']['factor']))
json.dump(out, open(A.out('results_residual.json'), 'w'), indent=1)
