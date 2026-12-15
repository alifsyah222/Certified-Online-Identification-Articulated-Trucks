#!/usr/bin/env python3
"""
Tractor-semitrailer single-track (bicycle) model with Pacejka tires and a
rigid fifth-wheel hitch, plus a low-cost sensor suite. Standard formulation
(UMTRI / Fancher style 3-DOF articulated model), nonlinear in the tires.

States: v1 (tractor lateral velocity, m/s), r1 (tractor yaw rate, rad/s),
        r2 (trailer yaw rate, rad/s), gamma (hitch/articulation angle, rad),
        plus global pose (X1, Y1, psi1) for plotting.
Input : delta (front steer angle, rad); U (longitudinal speed, m/s, signed).
"""
import numpy as np

# ---------------------------------------------------------------- parameters
# Typical European 4x2 tractor + 3-axle semitrailer (yard-tractor class values)
PAR = dict(
    m1=7000.0,   I1=25000.0,  a1=1.4, b1=2.2, h1=1.9,      # tractor; hitch 1.9 m behind CG (0.3 m ahead of rear axle)
    l2=6.0,      c2=5.0,                                   # hitch->trailer CG, trailer CG->axle group
    m2_empty=6000.0,  I2_empty=70000.0,
    m2_full=32000.0,  I2_full=380000.0,
    C1f=220e3, C1r=480e3, C2=720e3,                        # cornering stiffness per axle group at mu=1 (N/rad)
    g=9.81,
)

def pacejka(alpha, Ca, Fz, mu):
    """Lateral tire force, magic-formula shape; Ca = cornering stiffness at mu=1."""
    D = mu*Fz; C = 1.3; B = Ca/(C*D) if D > 0 else 0.0
    return D*np.sin(C*np.arctan(B*alpha))

class Truck:
    def __init__(self, loaded=False, mu=0.8, par=PAR, load_transfer=0.0, wheel_lt=False, relax=0.0):
        self.p = dict(par); self.set_load(loaded); self.mu = mu
        self.lt = load_transfer      # legacy crude coefficient (kept for comparison); 0 = off
        self.wheel_lt = wheel_lt     # per-wheel quasi-static load transfer with load-sensitive C_alpha(Fz) and roll stiffness
        self.relax = relax           # tire relaxation length (m); 0 = ideal (algebraic) tire
        self.cscale = 1.0            # cornering-stiffness scale (tire temperature drift experiments)
    def axle_stiffness(self, C0, Fz0, ay, hT):
        """Per-wheel Pacejka load sensitivity C(Fz) = a1 sin(2 atan(Fz/a2)) with a2 = Fz0/2 (per wheel) so that
        the unloaded axle has stiffness C0; quasi-static roll load transfer dFz/Fz = (h/T) ay/g * (1 + roll gain)."""
        x = min(hT*abs(ay)/self.p['g']*1.15, 0.95)        # 15 percent extra from body roll on the suspension
        f = lambda u: 2*u/(1+u*u)                         # sin(2 atan u), equals 1 at u = 1 (nominal wheel load)
        return C0*0.5*(f(1+x) + f(1-x))
    def set_load(self, loaded):
        p = self.p
        p['m2'] = p['m2_full'] if loaded else p['m2_empty']
        p['I2'] = p['I2_full'] if loaded else p['I2_empty']
        # static axle loads (approximate split)
        L1 = p['a1']+p['b1']
        Fz_trailer_axle = p['m2']*p['g']*p['l2']/(p['l2']+p['c2'])
        Fz_hitch = p['m2']*p['g']*p['c2']/(p['l2']+p['c2'])
        Fz1f = p['m1']*p['g']*p['b1']/L1 - Fz_hitch*(p['h1']-p['b1'])/L1
        Fz1r = p['m1']*p['g']*p['a1']/L1 + Fz_hitch*(p['a1']+p['h1'])/L1
        p['Fz1f'], p['Fz1r'], p['Fz2'] = Fz1f, Fz1r, Fz_trailer_axle
        self.loaded = loaded
    def deriv(self, x, delta, U):
        p, mu = self.p, self.mu
        v1, r1, r2, g = x[:4]
        cg, sg = np.cos(g), np.sin(g)
        vH = v1 - p['h1']*r1                                  # hitch lateral velocity, tractor frame
        v2 = U*sg + vH*cg - p['l2']*r2                        # trailer CG lateral velocity, trailer frame
        U2 = U*cg - vH*sg                                     # trailer longitudinal velocity
        # slip angles from wheel-frame velocities; valid for forward and reverse motion
        vxf, vyf = U*np.cos(delta) + (v1 + p['a1']*r1)*np.sin(delta), -U*np.sin(delta) + (v1 + p['a1']*r1)*np.cos(delta)
        a1f = -np.arctan(vyf/max(abs(vxf), 0.3))
        a1r = -np.arctan((v1 - p['b1']*r1)/max(abs(U), 0.3))
        a2 = -np.arctan((v2 - p['c2']*r2)/max(abs(U2), 0.3))
        # load-sensitive tires under quasi-static lateral load transfer: an axle whose left/right loads
        # differ by the fraction lt*a_y/g loses cornering stiffness by about (lt*a_y/g)^2 (Pacejka, Ch. 1)
        ay1 = abs(U*r1); ay2 = abs(U2*r2); g0 = p['g']
        k1 = max(1.0 - (self.lt*ay1/g0)**2, 0.5); k2 = max(1.0 - (self.lt*ay2/g0)**2, 0.5)
        cs = self.cscale
        if self.wheel_lt:
            C1f = self.axle_stiffness(p['C1f'], p['Fz1f'], ay1, 0.6); C1r = self.axle_stiffness(p['C1r'], p['Fz1r'], ay1, 0.6)
            C2 = self.axle_stiffness(p['C2'], p['Fz2'], ay2, 1.0 if self.loaded else 0.7)
        else:
            C1f, C1r, C2 = k1*p['C1f'], k1*p['C1r'], k2*p['C2']
        F1f = pacejka(a1f, cs*C1f, p['Fz1f'], mu)*np.cos(delta)
        F1r = pacejka(a1r, cs*C1r, p['Fz1r'], mu)
        F2 = pacejka(a2, cs*C2, p['Fz2'], mu)
        dF = np.zeros(3)
        if self.relax > 0:                                  # first-order relaxation: dF/dt = (|U|/sigma)(F_ss - F)
            Fss = np.array([F1f, F1r, F2]); Fst = x[7:10]
            dF = max(abs(U), 0.3)/self.relax*(Fss - Fst); F1f, F1r, F2 = Fst
        # unknowns: v1', r1', r2', Fh (lateral hitch force ON the tractor; -Fh on the trailer)
        # tractor:    m1 (v1' + U r1) = F1f + F1r + Fh ;  I1 r1' = a1 F1f - b1 F1r - h1 Fh
        # trailer:    m2 (v2' + U2 r2) = F2 - Fh ;        I2 r2' = -c2 F2 - l2 Fh
        # constraint: v2' = (v1' - h1 r1') cos g - l2 r2' + [U cos g - vH sin g] (r1 - r2)
        dgm = r1 - r2
        A = np.zeros((4, 4)); b = np.zeros(4)
        A[0] = [p['m1'], 0, 0, -1];               b[0] = F1f + F1r - p['m1']*U*r1
        A[1] = [0, p['I1'], 0, p['h1']];           b[1] = p['a1']*F1f - p['b1']*F1r
        A[2] = [p['m2']*cg, -p['m2']*p['h1']*cg, -p['m2']*p['l2'], 1]
        b[2] = F2 - p['m2']*(U*cg - vH*sg)*dgm - p['m2']*U2*r2
        A[3] = [0, 0, p['I2'], p['l2']];           b[3] = -p['c2']*F2
        sol = np.linalg.solve(A, b)
        dv1, dr1, dr2, Fh = sol
        dg = r1 - r2
        X, Y, psi = x[4:7]
        dX = U*np.cos(psi) - v1*np.sin(psi); dY = U*np.sin(psi) + v1*np.cos(psi)
        out = np.array([dv1, dr1, dr2, dg, dX, dY, r1])
        if self.relax > 0: out = np.r_[out, dF]
        return out, dict(a1f=a1f, a1r=a1r, a2=a2, F1f=F1f, F1r=F1r, F2=F2, Fh=Fh)
    def step(self, x, delta, U, dt, n_sub=10):
        h = dt/n_sub
        for _ in range(n_sub):
            x, aux = self._rk4(x, delta, U, h)
        return x, aux
    def _rk4(self, x, delta, U, dt):
        k1, aux = self.deriv(x, delta, U)
        k2, _ = self.deriv(x + 0.5*dt*k1, delta, U)
        k3, _ = self.deriv(x + 0.5*dt*k2, delta, U)
        k4, _ = self.deriv(x + dt*k3, delta, U)
        return x + dt*(k1 + 2*k2 + 2*k3 + k4)/6, aux

# ---------------------------------------------------------------- sensors (low-cost, standard)
class Sensors:
    """MEMS IMU yaw-rate gyro (bounded noise + small bias), CAN steering angle
    (quantized), hitch-angle potentiometer (bounded noise), wheel-speed (CAN)."""
    def __init__(self, rng, gyro_noise=0.004, gyro_bias=0.001, steer_q=np.deg2rad(0.1),
                 hitch_noise=np.deg2rad(0.3), speed_noise=0.05, dist='uniform'):
        self.rng = rng; self.gn, self.gb, self.sq, self.hn, self.vn = gyro_noise, gyro_bias, steer_q, hitch_noise, speed_noise
        self.bias = rng.uniform(-gyro_bias, gyro_bias); self.dist = dist
    def noise(self, a):
        # uniform on [-a,a] (bounded) or Gaussian with the same variance (unbounded)
        return self.rng.uniform(-a, a) if self.dist == 'uniform' else self.rng.normal(0.0, a/np.sqrt(3.0))
    def measure(self, x, delta, U):
        r_meas = x[1] + self.bias + self.noise(self.gn)
        g_meas = x[3] + self.noise(self.hn)
        d_meas = np.round(delta/self.sq)*self.sq
        U_meas = U + self.noise(self.vn)
        return r_meas, g_meas, d_meas, U_meas

# ---------------------------------------------------------------- maneuvers (yard scenarios)
def steer_profile(kind, t, rng, U_nom=8.0):
    """Returns (delta_cmd_open_loop, U). Closed-loop corrections are added by the driver model."""
    if kind == 'straight':        # inter-block transit, lane keeping only
        return 0.0, U_nom
    if kind == 'turn90':          # 90-degree turn into a crane lane at t in [8,16] s
        if 8.0 <= t < 16.0: return np.deg2rad(12.0)*np.sin(np.pi*(t-8.0)/8.0), U_nom*0.6
        return 0.0, U_nom*0.6
    if kind == 'serpentine':      # weaving between container blocks
        return np.deg2rad(8.0)*np.sin(2*np.pi*t/12.0), U_nom*0.75
    if kind == 'serp_fast':       # faster, wider weave: tire forces leave the linear range on a wet apron
        return np.deg2rad(10.0)*np.sin(2*np.pi*t/12.0), 9.0
    if kind == 'docking':         # reverse docking at low speed; stabilised by hitch feedback (see driver)
        return 0.0, -1.5
    if kind == 'swap':            # serpentine, stop at 30 s, trailer swap at standstill, restart at 33 s
        if 28.0 <= t < 30.0: return 0.0, 6.0*(30.0-t)/2.0               # brake to standstill
        if 30.0 <= t < 33.0: return 0.0, 0.0                              # standstill, trailer swap at 31.5 s
        if 33.0 <= t < 35.0: return 0.0, 6.0*(t-33.0)/2.0                 # pull away
        return np.deg2rad(8.0)*np.sin(2*np.pi*t/12.0), 6.0
    raise ValueError(kind)

def driver_correction(kind, x, t, rng, gamma_ref=0.0, gains=(4.0, -1.0)):
    """Simple autonomous-driver feedback: lane keeping on yaw rate for forward,
    hitch-angle stabiliser for reversing (jackknife prevention)."""
    v1, r1, r2, g = x[:4]
    if kind == 'docking':
        g_ref = np.deg2rad(25.0)*np.sin(2*np.pi*t/30.0)        # commanded articulation path into the bay
        return gains[0]*(g - g_ref) + gains[1]*(r1 - r2)
    if kind == 'straight':
        return -0.15*r1 + np.deg2rad(0.4)*np.sin(2*np.pi*t/40.0)   # lane keeping + slow road-crown correction
    return 0.0

def simulate(kind, T, dt, seed, loaded=False, mu=0.8, load_switch_t=None, mu_switch_t=None, dither=None,
             steer_delay=0, act_tau=0.0, stiff_ramp=0.0, noise='uniform', hitch_noise=np.deg2rad(0.3), load_transfer=0.0,
             wheel_lt=False, relax=0.0, dock_gains=(4.0, -1.0)):
    """dither: None or dict(amp=rad, hold=samples) PRBS added to steering (input design).
    steer_delay: samples of CAN latency between the measured and the applied steering angle.
    act_tau: first-order steering actuator time constant (s), 0 = ideal.
    stiff_ramp: relative change of all cornering stiffnesses over the record (slow drift, e.g. -0.1).
    noise: 'uniform' (bounded) or 'gaussian' (same variance, unbounded).  load_transfer: see Truck."""
    rng = np.random.default_rng(seed); truck = Truck(loaded, mu, load_transfer=load_transfer, wheel_lt=wheel_lt, relax=relax)
    sens = Sensors(rng, hitch_noise=hitch_noise, dist=noise)
    N = int(T/dt); x = np.zeros(10 if relax > 0 else 7); log = []
    prbs_val, prbs_cnt = 0.0, 0; dq = [0.0]*(steer_delay+1); d_act = 0.0
    for k in range(N):
        t = k*dt
        if load_switch_t is not None and abs(t - load_switch_t) < dt/2: truck.set_load(not truck.loaded)
        if kind == 'swap' and abs(t - 31.5) < dt/2: truck.set_load(not truck.loaded)
        if mu_switch_t is not None and abs(t - mu_switch_t) < dt/2: truck.mu = 0.5 if truck.mu > 0.6 else 0.8
        truck.cscale = 1.0 + stiff_ramp*t/T
        d_ol, U = steer_profile(kind, t, rng)
        d = d_ol + driver_correction(kind, x, t, rng, gains=dock_gains)
        if dither is not None:
            if prbs_cnt == 0: prbs_val = dither['amp']*rng.choice([-1, 1]); prbs_cnt = dither['hold']
            d += prbs_val; prbs_cnt -= 1
        d = np.clip(d, -np.deg2rad(35), np.deg2rad(35))
        r_m, g_m, d_m, U_m = sens.measure(x, d, U)          # the CAN reports the commanded angle now ...
        dq.append(d); d_cmd = dq.pop(0)                      # ... the rack applies it steer_delay samples later
        d_act = d_cmd if act_tau <= 0 else d_act + dt/act_tau*(d_cmd - d_act)
        x, aux = truck.step(x, d_act, U, dt)
        log.append([t, d_m, U_m, r_m, g_m, x[1], x[3], x[0], x[4], x[5], x[6], truck.p['m2'], truck.mu, aux['a2']])
    return np.array(log)   # cols: t, delta_meas, U_meas, r_meas, gamma_meas, r_true, gamma_true, v1, X, Y, psi, m2, mu, alpha_trailer

COLS = dict(t=0, delta=1, U=2, r=3, gamma=4, r_true=5, gamma_true=6, v1=7, X=8, Y=9, psi=10, m2=11, mu=12, a2=13)

if __name__ == "__main__":
    dt = 0.02
    for kind in ('straight', 'turn90', 'serpentine', 'docking'):
        L = simulate(kind, 60.0, dt, 1, loaded=True)
        print("%-10s max|r|=%.3f rad/s  max|gamma|=%.1f deg  max|a2|=%.2f deg  final pos (%.0f,%.0f)" %
              (kind, np.abs(L[:, 5]).max(), np.rad2deg(np.abs(L[:, 6]).max()), np.rad2deg(np.abs(L[:, 13]).max()), L[-1, 8], L[-1, 9]))
