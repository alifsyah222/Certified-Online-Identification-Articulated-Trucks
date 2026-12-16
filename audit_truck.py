#!/usr/bin/env python3
"""
Two-tier data-driven Lyapunov audit (multi-output, drift-aware) applied to the
articulated terminal truck. Outputs: tractor yaw rate r and hitch angle gamma.
Input: front steer angle delta. Regressor (shared by both outputs):
    phi(k) = [delta(k), delta(k-1), r(k-1), r(k-2), gamma(k-1), gamma(k-2)]
Tier 1: multi-output RLS on Theta in R^{6x2} with shared covariance P, Q = 0.
Tier 2: NARX-FNN (H = 5, two outputs) trained by weight-space EKF.
"""
import numpy as np, json, sys
import truck_sim as T

dt = 0.02; L = 200; P0 = 50.0; W0 = 0.05; H = 5; NX = 6; NY = 2; O = H*NX + NY*H
R_T1 = np.array([1.0, 1.0]); R_T2 = 1.0; Q_T2 = 1e-6; P0_T2 = 1.0

# ------------------------------------------------------------------ data
def regressors(Lg):
    d, r, g = Lg[:, T.COLS['delta']], Lg[:, T.COLS['r']], Lg[:, T.COLS['gamma']]
    # scale to comparable magnitudes (rad -> deg/10 keeps everything O(1))
    sd, sr, sg = 10.0, 10.0, 2.0
    d, r, g = d*sd, r*sr, g*sg
    X = np.array([[d[k], d[k-1], r[k-1], r[k-2], g[k-1], g[k-2]] for k in range(2, len(d))])
    Y = np.column_stack([r[2:], g[2:]])
    Ytrue = np.column_stack([Lg[2:, T.COLS['r_true']]*sr, Lg[2:, T.COLS['gamma_true']]*sg])
    return X, Y, Ytrue, (sd, sr, sg)

def pe_profile(X, Lw=L):
    mu = np.array([np.linalg.eigvalsh(X[s:s+Lw].T@X[s:s+Lw]/Lw)[0] for s in range(0, len(X)-Lw+1, Lw)])
    mus = np.array([np.linalg.eigvalsh(X[s:s+Lw].T@X[s:s+Lw]/Lw)[0] for s in range(0, len(X)-Lw+1, 10)])
    lam = np.linalg.eigvalsh(X.T@X/len(X))
    return dict(mu_min=float(mu.min()), mu_med=float(np.median(mu)), mu_win=mu, mu_slide=mus,
                lam_min=float(lam[0]), lam_max=float(lam[-1]), max_phi2=float((X**2).sum(1).max()),
                alpha_star=float(2/(X**2).sum(1).max()))

# ------------------------------------------------------------------ Tier 1: multi-output RLS (shared P)
def rls_mo(X, Y, R=R_T1, th0=None, lam=1.0):
    n, ny = X.shape[1], Y.shape[1]
    Th = np.zeros((n, ny)) if th0 is None else th0.copy(); P = P0*np.eye(n)
    E, S, THh, Ph = [], [], [], []
    for k in range(len(X)):
        phi = X[k]; e = Y[k] - phi@Th
        pPp = phi@P@phi
        Sk = pPp + R                              # per-output innovation variance (shared P, R_i)
        # shared-P update uses the output with the common gain: with R_1 = R_2 the update is identical
        K = P@phi/Sk[0]
        Th = Th + np.outer(K, e); P = P - np.outer(K, phi@P)
        if lam < 1: P = P/lam
        E.append(e); S.append(Sk); THh.append(Th.copy()); Ph.append(P.copy())
    return np.array(E), np.array(S), THh, Ph

def tier1_audit(X, Y, Ytrue, seg=(0, None), ref=None, R=R_T1):
    """Audit on a segment [a,b). ref: declared reference Theta* (default: LS on segment)."""
    a, b = seg; Xs, Ys = X[a:b], Y[a:b]
    E, S, THfull, Phfull = rls_mo(X, Y, R)
    E, S, THh, Ph = E[a:b], S[a:b], THfull[a:b], Phfull[a:b]
    if ref is None: ref, *_ = np.linalg.lstsq(Xs, Ys, rcond=None)
    V = Ys - Xs@ref                                            # residual of the declared reference
    th_prev = [THh[0]*0 + (THh[0] if a == 0 else THh[0])] + THh[:-1]
    # exact identity check (per output, shared P): V_i(k) = V_i(k-1) + v_i^2/R_i - e_i^2/S_i
    Pinv = [np.linalg.inv(P) for P in Ph]
    Vk = np.array([[(ref[:, i]-TH[:, i])@Pi@(ref[:, i]-TH[:, i]) for i in range(NY)] for TH, Pi in zip(THh, Pinv)])
    Vprev = np.vstack([Vk[:1], Vk[:-1]])
    resid = np.abs(Vk[1:] - (Vprev[1:] + V[1:]**2/R - E[1:]**2/S[1:])).max()
    # certificate (7) over the samples a..b-1: V at the instant BEFORE the segment, i.e. theta(-1) = 0, P(-1) = P0 I
    # for a = 0, or the identifier state at a-1 otherwise; the first sample then enters both sides
    if a == 0:
        Vstart = (ref**2).sum(0)/P0
    else:
        Th0, Pa = THfull[a-1], np.linalg.inv(Phfull[a-1])
        Vstart = np.array([(ref[:, i]-Th0[:, i])@Pa@(ref[:, i]-Th0[:, i]) for i in range(NY)])
    innov = (E**2/S).sum(0); rhs = Vstart + (V**2).sum(0)/R; vbar_rms = np.sqrt((V**2).mean(0)); vbar_max = np.abs(V).max(0)
    rhs_max = Vstart + len(V)*vbar_max**2/R
    omegaN = np.linalg.norm(ref - THh[-1], axis=0)
    return dict(Theta_ref=ref, innov=innov, rhs=rhs, rhs_max=rhs_max, identity_residual=float(resid),
                vbar_rms=vbar_rms, vbar_max=vbar_max, V0=Vk[0], VN=Vk[-1], omega_N=omegaN,
                MSE=(E**2).mean(0), innov_curve=np.cumsum(E**2/S, axis=0), rhs_curve=Vstart[None, :]+np.cumsum(V**2, axis=0)/R,
                E=E, S=S, Theta_final=THh[-1], Theta_hist=THh, pmin=float(np.linalg.eigvalsh(Ph[-1])[0]))

def freerun_arx(Th, Lg, scales, true=True):
    """Free-run simulation of the ARX model driven by measured steering, compared with TRUE states."""
    sd, sr, sg = scales; d = Lg[:, T.COLS['delta']]*sd
    rt, gt = Lg[:, T.COLS['r_true']]*sr, Lg[:, T.COLS['gamma_true']]*sg
    r = np.zeros(len(d)); g = np.zeros(len(d)); r[:2], g[:2] = rt[:2], gt[:2]
    for k in range(2, len(d)):
        phi = np.array([d[k], d[k-1], r[k-1], r[k-2], g[k-1], g[k-2]]); y = phi@Th; r[k], g[k] = y
        if not np.isfinite(y).all() or np.abs(y).max() > 1e4: return (-np.inf, -np.inf)
    fit = lambda y, yh: 100*(1-np.linalg.norm(y[2:]-yh[2:])/np.linalg.norm(y[2:]-y[2:].mean()))
    return (float(fit(rt, r)), float(fit(gt, g)))

def kstep_arx(Th, Lg, scales, Hs=50):
    """Multi-step (Hs samples = 1 s) prediction fit vs TRUE states, re-initialised from measurements every Hs samples."""
    sd, sr, sg = scales; d = Lg[:, T.COLS['delta']]*sd
    rm, gm = Lg[:, T.COLS['r']]*sr, Lg[:, T.COLS['gamma']]*sg
    rt, gt = Lg[:, T.COLS['r_true']]*sr, Lg[:, T.COLS['gamma_true']]*sg
    r = rm.copy(); g = gm.copy()
    for k in range(2, len(d)):
        if (k % Hs) < 2: r[k], g[k] = rm[k], gm[k]; continue
        phi = np.array([d[k], d[k-1], r[k-1], r[k-2], g[k-1], g[k-2]]); r[k], g[k] = phi@Th
    fit = lambda y, yh: 100*(1-np.linalg.norm(y[2:]-yh[2:])/np.linalg.norm(y[2:]-y[2:].mean()))
    return (float(fit(rt, r)), float(fit(gt, g)))

# ------------------------------------------------------------------ Tier 2: NARX-FNN EKF (weight space)
def fwd(w, x):
    Wh = w[:H*NX].reshape(H, NX); Wo = w[H*NX:].reshape(NY, H); a = Wh@x; z = np.tanh(a); y = Wo@z
    # Jacobian dy_i/dw : rows per output
    J = np.zeros((NY, O))
    for i in range(NY):
        J[i, :H*NX] = ((Wo[i]*(1-z**2))[:, None]*x[None, :]).ravel()
        J[i, H*NX + i*H: H*NX + (i+1)*H] = z
    return y, J, z

def ekf_narx(X, Y, R=R_T2, q=Q_T2, w0=None, p0=None, seed=0):
    p0 = P0_T2 if p0 is None else p0
    w = np.random.default_rng(seed).uniform(-0.5, 0.5, O) if w0 is None else w0.copy(); P = p0*np.eye(O)
    E, Sd, Wh, Ph, pmx, pmn, cmax, supJ2 = [], [], [], [], [], [], 0.0, 0.0
    for k in range(len(X)):
        x = X[k]; y, J, z = fwd(w, x); e = Y[k]-y
        P = P + q*np.eye(O); S = J@P@J.T + R*np.eye(NY); K = P@J.T@np.linalg.inv(S)
        w = w + K@e; P = P - K@J@P; P = 0.5*(P+P.T)
        ev = np.linalg.eigvalsh(P); pmx.append(ev[-1]); pmn.append(ev[0])
        cmax = max(cmax, float(np.abs(w[H*NX:]).max())); supJ2 = max(supJ2, float(np.linalg.norm(J, 2)**2))
        E.append(e); Sd.append(S); Wh.append(w.copy()); Ph.append(P.copy())
    return dict(P_hist=Ph, E=np.array(E), S=np.array(Sd), w=np.array(Wh), pmax=np.array(pmx), pmin=np.array(pmn), cbar=cmax, supJ2=supJ2, P=P, p0=p0)

def curvature(cbar, X, om):
    xn = np.sqrt((X**2).sum(1)); M = float((xn + (4/(3*np.sqrt(3)))*cbar*xn**2).max()); return M, 0.5*M*om**2

def tier2_audit(run, X, vbar, seg=(0, None), R=R_T2, q=Q_T2):
    a, b = seg; w = run['w'][a:b]; E = run['E'][a:b]; S = run['S'][a:b]
    wf = w[-1]; om_bar = float(np.max(np.linalg.norm(w - wf, axis=1)))
    pmax = float(run['pmax'][a:b].max()); pmin = float(run['pmin'][a:b].min())
    M, rb = curvature(run['cbar'] + om_bar, X[a:b], om_bar); d = float(np.linalg.norm(vbar)) + rb
    rho = pmax/(pmax+q); Omega = float(np.sqrt(pmax*d**2/(R*(1-rho))))
    innov = float(sum(e@np.linalg.solve(s, e) for e, s in zip(E, S)))
    # exact V at segment start for the retrospective reference wf, and the innovation certificate on the segment
    Pa = run['P_hist'][a] if 'P_hist' in run else None
    Va = float((wf-w[0])@np.linalg.solve(Pa, wf-w[0])) if Pa is not None else float(om_bar**2/run['p0'])
    rhs = Va + len(E)*d**2/R
    # Jacobian window-PE level (L=200) and pinned directions of the final covariance
    Js = [fwd(w[k-a], X[a:b][k-a])[1] for k in range(a, a+len(w))]
    muJ = float(min(np.linalg.eigvalsh(sum(J.T@J for J in Js[s0:s0+200])/200)[0] for s0 in range(0, len(Js)-200+1, 200))) if len(Js) >= 200 else float('nan')
    ev = np.linalg.eigvalsh(run['P']); pinned = int((ev > 0.5*run['p0']).sum())
    return dict(omega_bar=om_bar, pmax=pmax, pmin=pmin, M=M, r_bar=float(rb), d_bar=d, Omega=Omega,
                self_consistent=bool(Omega <= om_bar), innov=innov, rhs=float(rhs), Va=Va,
                dirs_above=pinned, muJ=muJ, sharpen=float(np.sqrt(ev[0]/ev[-1])), MSE=(E**2).mean(0), supJ2=run['supJ2'])

def freerun_narx(w, Lg, scales, nrm=1.0):
    sd, sr, sg = scales; d = Lg[:, T.COLS['delta']]*sd
    rt, gt = Lg[:, T.COLS['r_true']]*sr, Lg[:, T.COLS['gamma_true']]*sg
    r = np.zeros(len(d)); g = np.zeros(len(d)); r[:2], g[:2] = rt[:2], gt[:2]
    for k in range(2, len(d)):
        y, _, _ = fwd(w, np.array([d[k], d[k-1], r[k-1], r[k-2], g[k-1], g[k-2]])/nrm); r[k], g[k] = y
        if not np.isfinite(y).all() or np.abs(y).max() > 1e4: return (-np.inf, -np.inf)
    fit = lambda y, yh: 100*(1-np.linalg.norm(y[2:]-yh[2:])/np.linalg.norm(y[2:]-y[2:].mean()))
    return (float(fit(rt, r)), float(fit(gt, g)))

# ------------------------------------------------------------------ change detection (certified CUSUM)
def detect(X, Y, ref, vbar, k0, Lw=50, R=R_T1):
    """Certified change detection (Corollary 2): first instant after k0 at which the residual energy of the
    DECLARED reference over a window of Lw samples exceeds Lw*vbar^2/R, which is impossible under the declaration."""
    V = (Y - X@ref)**2/R; cs = np.cumsum(V, axis=0); win = cs[Lw:] - cs[:-Lw]
    viol = (win > Lw*vbar**2/R).any(1); idx = np.where(viol)[0] + Lw; idx = idx[idx > k0]
    return int(idx[0]) if len(idx) else None

# ------------------------------------------------------------------ segment-wise audit, detection and RLS variants
def fit_vs_measured(Th, Lg, scales):
    """Free-run fit against the MEASURED outputs (what the audit can compute on the vehicle)."""
    sd, sr, sg = scales; d = Lg[:, T.COLS['delta']]*sd
    rm, gm = Lg[:, T.COLS['r']]*sr, Lg[:, T.COLS['gamma']]*sg
    r = np.zeros(len(d)); g = np.zeros(len(d)); r[:2], g[:2] = rm[:2], gm[:2]
    for k in range(2, len(d)):
        y = np.array([d[k], d[k-1], r[k-1], r[k-2], g[k-1], g[k-2]])@Th; r[k], g[k] = y
        if not np.isfinite(y).all() or np.abs(y).max() > 1e4: return (-np.inf, -np.inf)
    fit = lambda y, yh: 100*(1-np.linalg.norm(y[2:]-yh[2:])/np.linalg.norm(y[2:]-y[2:].mean()))
    return (float(fit(rm, r)), float(fit(gm, g)))

def kstep_narx(w, Lg, scales, nrm, Hs=50):
    sd, sr, sg = scales; d = Lg[:, T.COLS['delta']]*sd
    rm, gm = Lg[:, T.COLS['r']]*sr, Lg[:, T.COLS['gamma']]*sg
    rt, gt = Lg[:, T.COLS['r_true']]*sr, Lg[:, T.COLS['gamma_true']]*sg
    r = rm.copy(); g = gm.copy()
    for k in range(2, len(d)):
        if (k % Hs) < 2: r[k], g[k] = rm[k], gm[k]; continue
        y, _, _ = fwd(w, np.array([d[k], d[k-1], r[k-1], r[k-2], g[k-1], g[k-2]])/nrm); r[k], g[k] = y
    fit = lambda y, yh: 100*(1-np.linalg.norm(y[2:]-yh[2:])/np.linalg.norm(y[2:]-y[2:].mean()))
    return (float(fit(rt, r)), float(fit(gt, g)))

def pretrain_narx(X, Y, seed=0, iters=200):
    """Batch Levenberg-Marquardt (scipy) one-step fit of the NARX weights on a short record."""
    from scipy.optimize import least_squares
    w0 = np.random.default_rng(seed).uniform(-0.5, 0.5, O)
    def res(w):
        Wh = w[:H*NX].reshape(H, NX); Wo = w[H*NX:].reshape(NY, H)
        return (Y - np.tanh(X@Wh.T)@Wo.T).ravel()
    sol = least_squares(res, w0, method='lm', max_nfev=iters*O)
    return sol.x

def jac_gram_spectrum(run, X, seg, Lw=200):
    """Eigenvalue spectrum of the window Gram matrix of the Jacobians (all windows of the segment): min, median, max over windows of each eigenvalue."""
    a, b = seg; w = run['w']; n = len(X) if b is None else b
    specs = []
    for s0 in range(a, n-Lw+1, Lw):
        G = sum(fwd(w[k], X[k])[1].T@fwd(w[k], X[k])[1] for k in range(s0, s0+Lw))/Lw
        specs.append(np.linalg.eigvalsh(G))
    specs = np.array(specs)
    return dict(eig_min=specs.min(0).tolist(), eig_med=np.median(specs, 0).tolist(), n_above=int((specs.min(0) > 1e-6).sum()))

def rls_mo_from(X, Y, th0, p0, R=R_T1):
    """RLS restarted from a given parameter with covariance p0*I (warm restart)."""
    n, ny = X.shape[1], Y.shape[1]; Th = th0.copy(); P = p0*np.eye(n); E, Ph = [], []
    for k in range(len(X)):
        phi = X[k]; e = Y[k] - phi@Th; Sk = phi@P@phi + R[0]; K = P@phi/Sk
        Th = Th + np.outer(K, e); P = P - np.outer(K, phi@P); E.append(e); Ph.append(P.copy())
    return np.array(E), Th, Ph

# ------------------------------------------------------------------ directional radii, Jacobian spectrum and pretraining
def ekf_narx_R(X, Y, Rdiag, q=Q_T2, w0=None, p0=None, seed=0):
    """EKF with a diagonal measurement covariance R = diag(Rdiag) (Lemma A1, general R)."""
    p0 = P0_T2 if p0 is None else p0; Rm = np.diag(Rdiag)
    w = np.random.default_rng(seed).uniform(-0.5, 0.5, O) if w0 is None else w0.copy(); P = p0*np.eye(O)
    E, Sd, Wh, Ph, pmx, pmn, cmax, supJ2 = [], [], [], [], [], [], 0.0, 0.0
    for k in range(len(X)):
        x = X[k]; y, J, z = fwd(w, x); e = Y[k]-y
        P = P + q*np.eye(O); S = J@P@J.T + Rm; K = P@J.T@np.linalg.inv(S)
        w = w + K@e; P = P - K@J@P; P = 0.5*(P+P.T)
        ev = np.linalg.eigvalsh(P); pmx.append(ev[-1]); pmn.append(ev[0])
        cmax = max(cmax, float(np.abs(w[H*NX:]).max())); supJ2 = max(supJ2, float(np.linalg.norm(J, 2)**2))
        E.append(e); Sd.append(S); Wh.append(w.copy()); Ph.append(P.copy())
    return dict(P_hist=Ph, E=np.array(E), S=np.array(Sd), w=np.array(Wh), pmax=np.array(pmx), pmin=np.array(pmn), cbar=cmax, supJ2=supJ2, P=P, p0=p0, Rdiag=np.array(Rdiag))

def subspace_radii(run, X, seg, dbar, Rdiag=None):
    """Proposition 1 on the audit segment with retrospective reference w(N): V-bar from the innovation,
    radii sqrt(lambda_m * Vbar) for m = 1..n_w, and the window-Gram spectrum of the Jacobians."""
    a, b = seg; w = run['w'][a:b]; E = run['E'][a:b]; S = run['S'][a:b]; wf = w[-1]
    Va = float((wf-w[0])@np.linalg.solve(run['P_hist'][a], wf-w[0]))
    Rm = np.diag(Rdiag) if Rdiag is not None else np.eye(NY)
    beta = float(dbar@np.linalg.solve(Rm, dbar)) if np.ndim(dbar) else float(dbar**2)
    innov = float(sum(e@np.linalg.solve(s, e) for e, s in zip(E, S)))
    Vbar = Va + len(E)*beta - innov
    ev = np.linalg.eigvalsh(run['P'])
    radii = np.sqrt(np.maximum(ev, 0)*max(Vbar, 0.0))
    om = np.linalg.norm(w - wf, axis=1).max()
    # actual projected error of the running weights on the m best-excited directions (for comparison)
    U = np.linalg.eigh(run['P'])[1]
    proj = [float(np.max(np.linalg.norm((w - wf)@U[:, :m], axis=1))) for m in (1, 8, 16, 24, O)]
    return dict(Va=Va, Vbar=float(Vbar), innov=innov, radii=radii.tolist(), omega_bar=float(om), proj=proj, eig=ev.tolist())

def regressors_inc(Lg):
    """Reparametrized regressor: levels and increments, separately scaled (increments x10)."""
    X, Y, Yt, sc = regressors(Lg)
    Dm = np.array([[1, 0, 0, 0, 0, 0], [1, -1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 1, -1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, -1]], float)
    Xi = X@Dm.T; Xi[:, [1, 3, 5]] *= 10.0
    return Xi, Y, Yt, sc

def regressors_single(Lg):
    """Single-output (no hitch sensor) yaw model: phi = [delta(k), delta(k-1), r(k-1), r(k-2)]."""
    X, Y, Yt, sc = regressors(Lg)
    return X[:, :4], Y[:, :1], Yt[:, :1], sc


# ---------------------------------------------------------------- output folder and log
import os as _os, sys as _sys
RESULTS = _os.environ.get("TRUCK_RESULTS", "results")


def out(name):
    """Path of an output file in the results folder (created on first use)."""
    _os.makedirs(RESULTS, exist_ok=True)
    return _os.path.join(RESULTS, name)


class _Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, s):
        for st in self.streams: st.write(s); st.flush()
    def flush(self):
        for st in self.streams: st.flush()


def tee_log(script):
    """Copy everything printed by the main process to results/log_<script>.txt."""
    _sys.stdout = _Tee(_sys.__stdout__, open(out("log_%s.txt" % script), "w", encoding="utf-8"))
