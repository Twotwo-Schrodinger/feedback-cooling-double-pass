# -*- coding: utf-8 -*-
# -*- coding: utf-8 -*-
"""
paper_code.py -- every figure of the paper, one file, written in the order of the calculation.

Delayed double-pass measurement for feedback cooling of a two-mode BEC.
Scheme A: one probe pulse per period, velocity from two consecutive measurement results.
Scheme B: the same pulse passes the atoms twice (delay line); one measurement result gives the velocity.

The file is laid out like the maths:
    0. parameters
    1. the simulation (truncated Wigner):  initial state -> equations of motion ->
       observables -> time loop (evolve, light pulse, feedback)
    2. the linear model of one period and the Kalman + LQR controller
    3. the exact quantum solution for small N (quantum trajectories in the Dicke basis)
    4. one block per figure or table
Set FIGURE at the bottom and press F5 in Spyder.  Every figure is also saved as a PNG in the working folder.
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import expm, solve_discrete_are, solve_discrete_lyapunov
from scipy.optimize import curve_fit

# ===========================================================================
# 0. Parameters that never change
# ===========================================================================
N = 100.0               # number of atoms
chi = 0.01              # on-site interaction
kappa = 0.09            # tunnelling rate
Nb = 1e7                # mean photon number of one probe pulse
beta0 = np.sqrt(Nb)     # probe amplitude;  lb = lam*beta0 is the probe strength
n_sub = 10              # integration steps inside one feedback period
colour = {'A': 'tab:blue', 'B': 'tab:red'}

# ===========================================================================
# 1. The simulation
#    H = chi/2 (n1^2 + n2^2) + kappa (a1^+ a2 + h.c.) + u Jz          (Eqs. 1-3)
#    one pulse:  a1 -> a1 exp(-i lam n_b/2),  a2 -> a2 exp(+i lam n_b/2)   (kick, Eq. 5)
#                b  -> b  exp(-i lam Jz)                                   (reading)
# ===========================================================================
def run(scheme, lb, T, kfb, n_periods, n_traj=1000, seed=0, start='hot',
        eta=1.0, eps_rin=0.0, r_squeeze=0.0, delta_frac=1.0,
        controller='friction', wproc=10.0, t_switch=30.0, N=N, chi=chi, kappa=kappa, gain_tau=None,
        return_end=False, return_phase=False, stop_index=None, t_free=0.0, n_groups=None,
        kicks=True, shot_noise=True, r_u=1e-3):
    """
    Returns t (readout times) and rec[k] = (Jx, Jy, Jz, energy, cond_frac, var_Jz, <Jy^2+Jz^2>)
    averaged over period k.
      eta        detection efficiency (adds readout noise, not back-action)
      eps_rin    classical amplitude noise of the probe per pulse: beta0 -> beta0 (1 + eps_rin*zeta),
                 common to both passes; the relative intensity noise is twice that
      r_squeeze  squeezing of the probe: phase quadrature e^-r, amplitude e^+r
      delta_frac scheme B only: delay between the two passes, as a fraction of T.  The torque is
                 u = -kfb*reading/delta, so kfb multiplies the velocity whatever the delay.
      controller 'friction' or 'kalman' (friction until t_switch, then Kalman + LQR)
      gain_tau   friction gain decaying in time, kfb*exp(-t/gain_tau) (None: constant gain)
      return_end also return f_end[k]: the condensate fraction the atoms would keep if the run were stopped
                 at the end of period k.  Scheme B: no new pulse is sent, the pulse in flight returns and
                 undoes its kick.  Scheme A: the next pulse is not sent; the last kick stays on the atoms.
      return_phase  also return f_phase[k, i], the condensate fraction at every moment i of period k, and
                 phase_t[i], the time of that moment after the start of the period.  The moments are the
                 integration steps plus the instant at the pulse: for scheme A just after the kick, for
                 scheme B just after the second pass has undone the kick (before a new pulse arrives).
      stop_index with return_phase: stop the machine at moment stop_index of the last period (no more light,
                 no more torque; a pulse still in the delay line is blocked, so its kick stays) and let the
                 atoms evolve freely for t_free.  Then also returns t_free_grid and f_free, the condensate
                 fraction during the free evolution (f_free[0] is the value at the stopping moment).
      n_groups   for the statistical error: split the trajectories into n_groups groups (trajectories
                 0..n-1, n..2n-1, ...) and compute the condensate fraction of each group on its own.
                 Then one more item is returned at the end, a dict with
                   'record'[k, g]    period average of f for group g (like rec[k, 4])
                   'phase'[k, i, g]  f at moment i of period k (like f_phase)
                   'free'[j, g]      f during the free evolution after a stop (like f_free)
      kicks      False: the pulses do not kick the atoms (no measurement back-action)
      shot_noise False: the measurement result carries no shot noise, the controller is given sin(lam Jz)/lam
                 (no feedback back-action).  Used by table_noise_budget; the random numbers are drawn all the same.
      r_u        Kalman controller only: penalty on the torque in the cost that the control gain K minimises
    """
    # Common random numbers.  All random numbers come from this one generator, always in the same order:
    # the initial atoms, then for every pulse three numbers per trajectory for the light and one for the
    # detector.  They are drawn even when that noise is switched off (eps_rin = 0, eta = 1).  So the same
    # seed gives the same atoms and the same light pulses whatever the scheme, the controller or the
    # parameters, and two runs with the same seed differ only through the physics.
    rng = np.random.default_rng(seed)
    lam = lb/beta0
    # integration steps per period.  Scheme B with a delay shorter than T needs the second pass to fall
    # exactly on a step, so the number of steps is raised to the first multiple of n_sub for which
    # delta_frac*steps is a whole number (T/4 -> 20 steps, T/2 and T/10 -> 10 steps).
    steps = n_sub
    if scheme == 'B' and delta_frac < 1.0:
        while abs(delta_frac*steps - round(delta_frac*steps)) > 1e-9 and steps < 100*n_sub:
            steps += n_sub
    dt = T/steps
    e_r = np.exp(r_squeeze)
    extra_readout = np.sqrt(1/eta - 1)/(2*lb)            # finite efficiency, in units of Jz

    # 1a. initial state: coherent spin state + half a quantum of vacuum noise per mode,
    #     on the shell |a1|^2 + |a2|^2 = N + 1  (Weyl symbol of the atom number)
    if start == 'hot':
        theta = np.arccos(rng.uniform(-1, 1, n_traj))
        phi = rng.uniform(0, 2*np.pi, n_traj)
    else:
        theta = np.full(n_traj, np.pi/2)
        phi = np.full(n_traj, 0.0 if start == '+x' else np.pi)
    a1 = np.sqrt(N)*np.cos(theta/2) + 0.5*(rng.standard_normal(n_traj) + 1j*rng.standard_normal(n_traj))
    a2 = np.sqrt(N)*np.sin(theta/2)*np.exp(1j*phi) + 0.5*(rng.standard_normal(n_traj) + 1j*rng.standard_normal(n_traj))
    norm = np.sqrt((N + 1)/(abs(a1)**2 + abs(a2)**2))
    a1 = a1*norm
    a2 = a2*norm

    # 1b. equations of motion, i da/dt = dH_W/da*, with n -> |a|^2 - 1/2 (Weyl), RK4
    def da_dt(a1, a2, u):
        d1 = -1j*(chi*(abs(a1)**2 - 0.5) + u/2)*a1 - 1j*kappa*a2
        d2 = -1j*(chi*(abs(a2)**2 - 0.5) - u/2)*a2 - 1j*kappa*a1
        return d1, d2

    def rk4_step(a1, a2, u):
        k1_1, k1_2 = da_dt(a1, a2, u)
        k2_1, k2_2 = da_dt(a1 + 0.5*dt*k1_1, a2 + 0.5*dt*k1_2, u)
        k3_1, k3_2 = da_dt(a1 + 0.5*dt*k2_1, a2 + 0.5*dt*k2_2, u)
        k4_1, k4_2 = da_dt(a1 + dt*k3_1, a2 + dt*k3_2, u)
        a1_new = a1 + dt/6*(k1_1 + 2*k2_1 + 2*k3_1 + k4_1)
        a2_new = a2 + dt/6*(k1_2 + 2*k2_2 + 2*k3_2 + k4_2)
        return a1_new, a2_new

    # 1c. observables (Weyl symbols, averaged over trajectories)
    def observables(a1, a2):
        n1 = abs(a1)**2
        n2 = abs(a2)**2
        coh = np.conj(a1)*a2                               # a1^+ a2
        Jz_each = 0.5*(n1 - n2)
        Jx = np.mean(coh.real)
        Jy = np.mean(coh.imag)
        Jz = np.mean(Jz_each)
        energy = np.mean(chi/2*(n1**2 - n1 + n2**2 - n2) + 2*kappa*coh.real)
        rho11, rho22, rho12 = np.mean(n1) - 0.5, np.mean(n2) - 0.5, np.mean(coh)
        # largest eigenvalue of the 2 x 2 one-body density matrix (Penrose-Onsager), in closed form
        cond_frac = (0.5*(rho11 + rho22) + np.sqrt(0.25*(rho11 - rho22)**2 + abs(rho12)**2))/N
        var_Jz = np.mean(Jz_each**2) - 0.125 - Jz**2
        transverse = np.mean(Jz_each**2 + coh.imag**2) - 0.25
        return np.array([Jx, Jy, Jz, energy, cond_frac, var_Jz, transverse])

    # the same condensate fraction, but for each group of trajectories separately (one value per group)
    if n_groups is not None and n_traj % n_groups != 0:
        raise ValueError('n_traj must be a multiple of n_groups')

    def cond_frac_groups(a1, a2):
        g1 = a1.reshape(n_groups, -1)                      # row g = the trajectories of group g
        g2 = a2.reshape(n_groups, -1)
        rho11 = np.mean(abs(g1)**2, axis=1) - 0.5
        rho22 = np.mean(abs(g2)**2, axis=1) - 0.5
        rho12 = np.mean(np.conj(g1)*g2, axis=1)
        return (0.5*(rho11 + rho22) + np.sqrt(0.25*(rho11 - rho22)**2 + abs(rho12)**2))/N

    # 1d. the light pulse, as three small steps
    def new_pulse():
        classical = 1 + eps_rin*rng.standard_normal(n_traj)                     # intensity noise
        quantum = 0.5*(e_r*rng.standard_normal(n_traj) + 1j*rng.standard_normal(n_traj)/e_r)
        return beta0*classical + quantum

    def kick_of(b):
        if not kicks:
            return np.zeros(n_traj)
        return 0.5*lam*(abs(b)**2 - 0.5 - Nb)             # rotation angle about z, each mode

    def carrier(b):
        # the amplitude that carries the measurement result out: the pulse itself, or its mean amplitude when
        # the shot noise is switched off
        return b if shot_noise else np.full(n_traj, beta0 + 0j)

    def read(b_out):
        return -2*b_out.imag/(2*lam*beta0) + extra_readout*rng.standard_normal(n_traj)

    # 1e. the controller (only used when controller == 'kalman')
    if controller == 'kalman':
        K, Kf, F, G, H, _ = design_controller(scheme, lb, T, wproc, r_u, N=N, chi=chi, kappa=kappa, eps_rin=eps_rin)
        z_pred = np.zeros((F.shape[0], n_traj))

    # 1f. time loop
    record = np.zeros((n_periods, 7))
    u = 0.0
    reading_previous = 0.0
    b_stored = None
    kick_stored = 0.0
    n_delay = max(1, round(delta_frac*steps))              # scheme B: steps between the two passes

    kfb0 = kfb
    f_end = np.zeros(n_periods)
    f_phase = np.zeros((n_periods, steps + 1))
    if scheme == 'B' and delta_frac < 1.0:
        phase_t = np.concatenate([np.arange(1, n_delay + 1), [n_delay], np.arange(n_delay + 1, steps + 1)])*dt
        step_cols = list(range(n_delay)) + list(range(n_delay + 1, steps + 1))   # columns of f_phase that are
    else:                                                                        # integration steps (not the
        phase_t = np.concatenate([np.arange(1, steps + 1), [steps]])*dt          # instant at the pulse)
        step_cols = list(range(steps))
    stop_state = []
    if n_groups is not None:
        record_g = np.zeros((n_periods, n_groups))
        f_phase_g = np.zeros((n_periods, steps + 1, n_groups))

    def note(k, i, f, a1, a2):
        # f at moment i of period k; keep a copy of the atoms if this is where the machine is stopped
        f_phase[k, i] = f
        if n_groups is not None:
            f_phase_g[k, i] = cond_frac_groups(a1, a2)
        if stop_index is not None and k == n_periods - 1 and i == stop_index:
            stop_state.append((a1.copy(), a2.copy()))

    for k in range(n_periods):
        obs_sum = np.zeros(7)
        reading = None
        if gain_tau is not None:
            kfb = kfb0*np.exp(-k*T/gain_tau)               # gain decaying in time

        if scheme == 'A' or delta_frac >= 1.0:
            # evolve the whole period under u
            for j in range(steps):
                a1, a2 = rk4_step(a1, a2, u)
                o = observables(a1, a2)
                obs_sum += o
                note(k, j, o[4], a1, a2)
            Jz_now = 0.5*(abs(a1)**2 - abs(a2)**2)

            if scheme == 'A':
                f_end[k] = f_phase[k, steps - 1]
                b = new_pulse()
                kick = kick_of(b)
                a1 = a1*np.exp(-1j*kick); a2 = a2*np.exp(+1j*kick)
                note(k, steps, observables(a1, a2)[4], a1, a2)          # just after the kick
                reading = read(carrier(b)*np.exp(-1j*lam*Jz_now))   # = Jz + noise
                if k > 0:
                    u = kfb*(reading - reading_previous)/T
                reading_previous = reading
            else:
                # overlapping pairs: old pulse comes back (sign reversed), new pulse goes in
                if b_stored is not None:
                    a1 = a1*np.exp(+1j*kick_stored); a2 = a2*np.exp(-1j*kick_stored)
                    reading = read(b_stored*np.exp(+1j*lam*Jz_now))  # = Jz_in - Jz_out + noise
                    u = -kfb*reading/T
                f_end[k] = observables(a1, a2)[4]                       # kick of the returning pulse undone
                note(k, steps, f_end[k], a1, a2)
                b = new_pulse()
                kick_stored = kick_of(b)
                b_stored = carrier(b)*np.exp(-1j*lam*Jz_now)
                a1 = a1*np.exp(-1j*kick_stored); a2 = a2*np.exp(+1j*kick_stored)
        else:
            # scheme B with a delay shorter than the period: pulse in, evolve delta,
            # pulse out and read, evolve the rest of the period under the new u
            Jz_now = 0.5*(abs(a1)**2 - abs(a2)**2)
            b = new_pulse()
            kick_stored = kick_of(b)
            b_stored = carrier(b)*np.exp(-1j*lam*Jz_now)
            a1 = a1*np.exp(-1j*kick_stored); a2 = a2*np.exp(+1j*kick_stored)
            for j in range(n_delay):
                a1, a2 = rk4_step(a1, a2, u)
                o = observables(a1, a2)
                obs_sum += o
                note(k, j, o[4], a1, a2)
            Jz_now = 0.5*(abs(a1)**2 - abs(a2)**2)
            a1 = a1*np.exp(+1j*kick_stored); a2 = a2*np.exp(-1j*kick_stored)
            note(k, n_delay, observables(a1, a2)[4], a1, a2)            # just after the second pass
            reading = read(b_stored*np.exp(+1j*lam*Jz_now))
            u = -kfb*reading/(n_delay*dt)           # reading/delta is the velocity (= reading/T when delta = T)
            for j in range(steps - n_delay):
                a1, a2 = rk4_step(a1, a2, u)
                o = observables(a1, a2)
                obs_sum += o
                note(k, n_delay + 1 + j, o[4], a1, a2)
            f_end[k] = f_phase[k, steps]

        record[k] = obs_sum/steps
        if n_groups is not None:
            record_g[k] = f_phase_g[k, step_cols].mean(axis=0)    # the same period average, group by group

        # Kalman: correct with the new reading, choose u, predict the next period
        if controller == 'kalman' and reading is not None:
            innovation = reading - (H @ z_pred)[0]
            z_hat = z_pred + Kf @ innovation[None, :]
            u_kalman = -(K @ z_hat)[0]
            if (k + 1)*T >= t_switch:
                u = u_kalman
            z_pred = F @ z_hat + G @ np.broadcast_to(u, (1, n_traj))

    t = np.arange(1, n_periods + 1)*T
    groups = None
    if n_groups is not None:
        groups = {'record': record_g, 'phase': f_phase_g}
    if return_phase and stop_index is not None:
        # the machine is stopped: no light, no torque, the atoms evolve under H alone
        a1, a2 = stop_state[0]
        n_free = int(round(t_free/dt))
        f_free = np.zeros(n_free + 1)
        f_free[0] = observables(a1, a2)[4]
        if n_groups is not None:
            groups['free'] = np.zeros((n_free + 1, n_groups))
            groups['free'][0] = cond_frac_groups(a1, a2)
        for j in range(n_free):
            a1, a2 = rk4_step(a1, a2, 0.0)
            f_free[j + 1] = observables(a1, a2)[4]
            if n_groups is not None:
                groups['free'][j + 1] = cond_frac_groups(a1, a2)
        out = (t, record, f_phase, phase_t, np.arange(n_free + 1)*dt, f_free)
    elif return_phase:
        out = (t, record, f_phase, phase_t)
    elif return_end:
        out = (t, record, f_end)
    else:
        out = (t, record)
    if n_groups is not None:
        out = out + (groups,)
    return out


def show_now():
    """Draw the figure now and carry on with the next job.  plt.show() alone either waits until the
    window is closed, or (with block=False) leaves an empty window until the whole script has finished."""
    plt.show(block=False)
    plt.pause(0.1)


def peak_profile(scheme, lb, T, kfb, t_max=40.0, t_avg=25.0, **kw):
    """The steady-state cycle: f at every moment of the period, averaged over the periods with t > t_avg.
    In the steady state every period repeats the same cycle and successive peaks differ only by noise, so
    this average is the height of the peak, not an average over the cycle.  Returns (profile, phase_t)."""
    t, rec, f_phase, phase_t = run(scheme, lb, T, kfb, max(2, round(t_max/T)), return_phase=True, **kw)
    rows = f_phase[t > t_avg]
    if not np.all(np.isfinite(rows)):
        return np.full(f_phase.shape[1], np.nan), phase_t
    return rows.mean(0), phase_t


def peak_fraction(scheme, lb, T, kfb, t_max=40.0, t_avg=25.0, **kw):
    """Height of the highest point of the steady-state cycle, and where it is (index, time after the start
    of the period).  This is the condensate fraction kept if the light and the feedback are stopped there."""
    profile, phase_t = peak_profile(scheme, lb, T, kfb, t_max, t_avg, **kw)
    if not np.any(np.isfinite(profile)):
        return np.nan, -1, np.nan
    i = int(np.nanargmax(profile))
    return profile[i], i, phase_t[i]


def steady_state_fraction(scheme, lb, T, kfb, t_max=30.0, t_avg=20.0, **kw):
    """Run to t_max and average the condensate fraction over t > t_avg."""
    t, rec = run(scheme, lb, T, kfb, max(2, round(t_max/T)), **kw)
    return rec[t > t_avg, 4].mean()


# ---------------------------------------------------------------------------
# Statistical error from groups of trajectories
# f is not the average of something each trajectory has: it is the largest eigenvalue of the one-body density
# matrix, and that matrix is an average over all trajectories.  So there is no spread of f over trajectories
# to take.  Instead the trajectories are split into N_g groups (run(..., n_groups=N_g)) and f is computed for
# every group.  The groups are independent, and each value is an average over many trajectories, so by the
# central limit theorem the N_g values scatter like a Gaussian with some standard deviation s.  The mean of
# N_g of them, and f of all the trajectories together, then have the statistical error s/sqrt(N_g)  (Eq. 16).
# ---------------------------------------------------------------------------
def group_error(values):
    """Standard error of the mean of N_g independent group values: sample standard deviation / sqrt(N_g)."""
    values = np.asarray(values, float)
    return values.std(ddof=1)/np.sqrt(len(values))


def steady_state_groups(scheme, lb, T, kfb, t_max=30.0, t_avg=20.0, n_traj=4000, seeds=(11, 12, 13),
                        n_groups=10, **kw):
    """steady_state_fraction with its statistical error.  Each seed is one run of n_traj trajectories, split
    into n_groups groups.  Returns (f, error, group values): f is the mean over the seeds of f from all the
    trajectories of that seed (the number quoted in the paper), the group values are len(seeds)*n_groups."""
    f_seed, f_groups = [], []
    for seed in seeds:
        t, rec, groups = run(scheme, lb, T, kfb, max(2, round(t_max/T)), n_traj=n_traj, seed=seed,
                             n_groups=n_groups, **kw)
        late = t > t_avg
        f_seed.append(rec[late, 4].mean())
        f_groups.append(groups['record'][late].mean(axis=0))
    f_groups = np.concatenate(f_groups)
    return np.mean(f_seed), group_error(f_groups), f_groups


# ===========================================================================
# 2. Linear model of one period and the Kalman + LQR controller
#    around the -x pole:  x = Jz, p = Jy,
#    dx/dt = 2 kappa p,   dp/dt = -(2 kappa + chi N) x - (N/2) u          (Sec. IV G, Appendix A)
# ===========================================================================
def linear_model(scheme, lb, T, N=N, chi=chi, kappa=kappa, eps_rin=0.0):
    a = 2*kappa
    b = 2*kappa + chi*N
    big = np.zeros((3, 3)); big[0, 1] = a; big[1, 0] = -b; big[1, 2] = -N/2
    M = expm(big*T)                                # exact one-period map, u constant
    F2 = M[:2, :2]
    G2 = M[:2, 2:3]
    readout_var = 1/(2*lb)**2                      # shot noise of one reading
    kick_var = (N/2*lb)**2*(1 + 4*eps_rin**2*Nb)   # random kick on p: shot noise + classical intensity noise
    Q = np.diag([chi + 2*kappa/N, 2*kappa/N])      # energy above the ground state
    if scheme == 'A':                              # state (x, p), reads x
        return F2, G2, np.diag([0.0, kick_var]), np.array([[1.0, 0.0]]), readout_var, Q
    # scheme B: state (x, p, x_in, k).  pulse in -> evolve -> pulse out (undo k)
    A_in = np.eye(4); A_in[2] = [1, 0, 0, 0]; A_in[3] = 0
    W_in = np.zeros((4, 4)); W_in[np.ix_([1, 3], [1, 3])] = kick_var
    A_ev = np.eye(4); A_ev[:2, :2] = F2
    B_ev = np.zeros((4, 1)); B_ev[:2] = G2
    A_out = np.eye(4); A_out[1, 3] = -1
    Q4 = np.zeros((4, 4)); Q4[:2, :2] = Q
    return A_ev @ A_in @ A_out, B_ev, A_ev @ W_in @ A_ev.T, np.array([[-1.0, 0.0, 1.0, 0.0]]), readout_var, A_out.T @ Q4 @ A_out


def design_controller(scheme, lb, T, wproc=0.0, r_u=1e-3, heating=0.0, N=N, chi=chi, kappa=kappa, eps_rin=0.0):
    """Kalman gain Kf, LQR gain K, and the closed-loop steady-state energy of the linear model.
    With eps_rin > 0 the filter is told the true kick variance.  In scheme B the same kick sits on p and on
    the pending kick k and is undone at the second pass, so the model cancels the classical part too."""
    F, G, W, H, R, Q = linear_model(scheme, lb, T, N, chi, kappa, eps_rin)
    n = F.shape[0]
    W = W.copy()
    W[:2, :2] += wproc*np.eye(2)                                     # fictitious process noise
    W[:2, :2] += 0.5*heating*T*np.linalg.inv(np.diag([chi + 2*kappa/N, 2*kappa/N]))   # Tr(Q W_h) = h T
    R = np.array([[R]])
    P = solve_discrete_are(F, G, Q + 1e-12*np.eye(n), [[r_u]])      # LQR Riccati
    K = np.linalg.solve(G.T @ P @ G + r_u, G.T @ P @ F)
    S = solve_discrete_are(F.T, H.T, W + 1e-12*np.eye(n), R)        # Kalman Riccati
    Kf = S @ H.T @ np.linalg.inv(H @ S @ H.T + R)
    L = F @ Kf                                                       # closed loop: state and error
    A_cl = np.block([[F - G @ K, G @ K], [np.zeros((n, n)), F - L @ H]])
    X = solve_discrete_lyapunov(A_cl, np.block([[W, W], [W, W + L @ R @ L.T]]))
    return K, Kf, F, G, H, float(np.trace(Q @ X[:n, :n]))


# ===========================================================================
# 3. Exact quantum solution for small N: quantum trajectories in the Dicke basis
#    |m>, m = -j..j, n1 = j+m, n2 = j-m.  One trajectory = one pure state |psi>
#    updated with the Kraus operator of the sampled reading y,
#        K_A(y) = G_y(Jz),      K_B(y) = sum G_y(m-m') <m'|U|m> |m'><m|,
#        G_y(s) = (2 pi)^-1/4 exp[-(y - 2 beta0 sin(lam s))^2/4]             (Eqs. 6-8)
#    Averaging many trajectories gives the unconditional state; feedback (friction
#    or Kalman) acts trajectory by trajectory through the reading history.
# ===========================================================================
def quantum_trajectories(scheme, lb, T, kfb, n_periods, n_traj=400, seed=0, N_small=30,
                         controller='friction', wproc=10.0, t_switch=8.0, n_sub_exact=8, delta_frac=1.0,
                         return_phase=False, gain_tau=None):
    # gain_tau: friction gain decaying in time, kfb*exp(-t/gain_tau), as in run().
    # return_phase: also return f_phase[k, i] at every sub-step of period k plus the instant just after the
    # pulse (scheme A: after the measurement; scheme B: after the second pass), and phase_t[i].
    # delta_frac < 1 (scheme B, friction only): second pass after delta = delta_frac*T, which must be a
    # whole number of the n_sub_exact sub-steps; the torque -kfb*reading/delta then acts for the rest of the period.
    rng = np.random.default_rng(seed)
    lam = lb/beta0
    j = N_small/2
    m = np.arange(N_small + 1) - j
    n1 = np.arange(N_small + 1.0); n2 = N_small - n1
    d = N_small + 1
    J_minus = np.diag(np.sqrt(j*(j + 1) - m[:-1]*(m[:-1] + 1)), -1)
    J_plus = J_minus.T
    Jz_mat = np.diag(m)
    H_mat = chi/2*np.diag(n1**2 + n2**2) + kappa*(J_plus + J_minus)
    # the reading y can reach 2 beta0 sin(lam (m - m')).  With a short delay m' stays within a few steps of m,
    # so the grid only has to cover |m - m'| <= 12.
    m_span = 12 if (scheme == 'B' and delta_frac < 1.0) else N_small
    y_max = max(25.0, 2*beta0*abs(np.sin(lam*m_span)) + 10)
    y_grid = np.linspace(-y_max, y_max, int(2*y_max/0.3) + 1); dy = y_grid[1] - y_grid[0]
    dts = T/n_sub_exact

    def G(s):                                                        # Kraus amplitudes on the y grid
        return (2*np.pi)**-0.25*np.exp(-(y_grid.reshape((-1,) + (1,)*np.ndim(s)) - 2*beta0*np.sin(lam*s)[None])**2/4)
    G_A = G(m)                                                       # (ny, d):     G_y(m)
    # scheme B: G_y(m - m') depends on m and m' only through D = m - m', so K_B(y) psi = sum_D G_y(D) W[n + D, n]
    # is one matrix product (ny, 2N+1) @ (2N+1, d) instead of a sum over an (ny, d, d) array
    D = np.arange(-N_small, N_small + 1)
    G_D = G(D.astype(float))                                         # (ny, 2N+1):  G_y(D)
    rows = np.arange(d)[None, :] + D[:, None]                        # m = n + D
    inside = (rows >= 0) & (rows < d)
    rows = np.clip(rows, 0, d - 1)
    cols = np.broadcast_to(np.arange(d)[None, :], rows.shape)

    def K_B_psi(W):                                                  # W[m, n] = <n|U|m> psi_m
        return G_D @ np.where(inside, W[rows, cols], 0.0)
    S = np.exp(-beta0**2*(1 - np.cos(lam*(m[:, None] - m[None, :]))))   # light overlap while entangled

    def U_of(u):
        w, V = np.linalg.eigh(H_mat + u*Jz_mat)
        return (V*np.exp(-1j*w*dts)) @ V.conj().T

    def observables(rho):                                            # energy, n1, <a1+a2>, n2, <m>, <m^2>
        pop = np.real(np.diag(rho))                                  # tr(rho A) = sum(rho * A^T), no matrix product
        return np.array([np.real(np.sum(rho*H_mat.T)), pop @ n1, np.sum(rho*J_plus), pop @ n2, pop @ m, pop @ m**2])

    if controller == 'kalman':
        K, Kf, F, Gm, Hm, _ = design_controller(scheme, lb, T, wproc, N=N_small)

    sums = np.zeros((n_periods*n_sub_exact, 6), complex)
    sums_pulse = np.zeros((n_periods, 6), complex)                   # just after the pulse of period k
    for traj in range(n_traj):
        psi = np.zeros(d, complex); psi[rng.integers(d)] = 1.0       # maximally mixed = random |m>
        u = 0.0; reading_previous = 0.0
        z_pred = np.zeros(F.shape[0]) if controller == 'kalman' else None
        for k in range(n_periods):
            gain = kfb if gain_tau is None else kfb*np.exp(-k*T/gain_tau)
            U = U_of(u)
            if scheme == 'A':
                for s in range(n_sub_exact):
                    psi = U @ psi
                    sums[k*n_sub_exact + s] += observables(np.outer(psi, psi.conj()))
                amp = G_A*psi[None, :]                               # (ny, d) = K_A(y) psi
            elif delta_frac < 1.0:
                n_delay = int(round(delta_frac*n_sub_exact))
                rho0 = np.outer(psi, psi.conj())*S
                U_acc = np.eye(d, dtype=complex)
                for s in range(n_delay):
                    U_acc = U @ U_acc
                    sums[k*n_sub_exact + s] += observables(U_acc @ rho0 @ U_acc.conj().T)
                W = U_acc.T*psi[:, None]
                amp = K_B_psi(W)
                prob = np.sum(abs(amp)**2, axis=1)*dy
                iy = rng.choice(len(y_grid), p=prob/prob.sum())
                psi = amp[iy]/np.linalg.norm(amp[iy])
                sums_pulse[k] += observables(np.outer(psi, psi.conj()))
                u = -gain*(y_grid[iy]/(2*lam*beta0))/(n_delay*dts)
                U = U_of(u)
                for s in range(n_delay, n_sub_exact):
                    psi = U @ psi
                    sums[k*n_sub_exact + s] += observables(np.outer(psi, psi.conj()))
                continue
            else:
                # the pulse made its first pass at the start of the period: the atoms are now
                # entangled with it.  Reduced atomic state while entangled: U (psi psi^+ o S) U^+.
                rho0 = np.outer(psi, psi.conj())*S
                U_acc = np.eye(d, dtype=complex)
                for s in range(n_sub_exact):
                    U_acc = U @ U_acc
                    sums[k*n_sub_exact + s] += observables(U_acc @ rho0 @ U_acc.conj().T)
                W = U_acc.T*psi[:, None]                             # W[m, n] = <n|U|m> psi_m
                amp = K_B_psi(W)                                     # (ny, d) = K_B(y) psi
            # sample the reading y from P(y) = |K(y) psi|^2 dy and apply K(y)
            prob = np.sum(abs(amp)**2, axis=1)*dy
            iy = rng.choice(len(y_grid), p=prob/prob.sum())
            psi = amp[iy]/np.linalg.norm(amp[iy])
            sums_pulse[k] += observables(np.outer(psi, psi.conj()))
            reading = y_grid[iy]/(2*lam*beta0)                       # in units of Jz
            if scheme == 'A':
                if k > 0:
                    u = gain*(reading - reading_previous)/T
                reading_previous = reading
            else:
                u = -gain*reading/T
            if controller == 'kalman':
                z_hat = z_pred + Kf[:, 0]*(reading - (Hm @ z_pred)[0])
                if (k + 1)*T >= t_switch:
                    u = -(K @ z_hat)[0]
                z_pred = F @ z_hat + Gm[:, 0]*u
    avg = sums/n_traj
    t = np.arange(1, n_periods*n_sub_exact + 1)*dts
    energy = avg[:, 0].real
    cond_frac = np.array([np.linalg.eigvalsh([[a[1].real, a[2]], [np.conj(a[2]), a[3].real]]).max()/N_small for a in avg])
    var_Jz = (avg[:, 5] - avg[:, 4]**2).real
    if return_phase:
        avg_p = sums_pulse/n_traj
        cf_pulse = np.array([np.linalg.eigvalsh([[a[1].real, a[2]], [np.conj(a[2]), a[3].real]]).max()/N_small for a in avg_p])
        cf_steps = cond_frac.reshape(n_periods, n_sub_exact)
        if scheme == 'B' and delta_frac < 1.0:
            n_delay = int(round(delta_frac*n_sub_exact))
            f_phase = np.hstack([cf_steps[:, :n_delay], cf_pulse[:, None], cf_steps[:, n_delay:]])
            phase_t = np.concatenate([np.arange(1, n_delay + 1), [n_delay], np.arange(n_delay + 1, n_sub_exact + 1)])*dts
        else:
            f_phase = np.hstack([cf_steps, cf_pulse[:, None]])
            phase_t = np.concatenate([np.arange(1, n_sub_exact + 1), [n_sub_exact]])*dts
        return t, energy, cond_frac, var_Jz, f_phase, phase_t
    return t, energy, cond_frac, var_Jz


# ===========================================================================
# 4. Figures
# ===========================================================================
def fig_traces():
    """Fig. 3: spin components, energy, condensate fraction versus time."""
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    for scheme in ['A', 'B']:
        t, rec = run(scheme, 0.25, 0.4, 0.1, 100)
        late = t > 0.7*t[-1]
        print(f"scheme {scheme}: steady f_frac = {rec[late, 4].mean():.4f}   <H> = {rec[late, 3].mean():.3f}")
        ax[0].plot(t, rec[:, 0], colour[scheme], label=f'{scheme} $J_x$')
        ax[0].plot(t, rec[:, 1], colour[scheme], ls='--', label=f'{scheme} $J_y$')
        ax[0].plot(t, rec[:, 2], colour[scheme], ls=':', label=f'{scheme} $J_z$')
        ax[1].plot(t, rec[:, 3], colour[scheme], label=f'scheme {scheme}')
        ax[2].plot(t, rec[:, 4], colour[scheme], label=f'scheme {scheme}')
    ax[0].set_title('spin components'); ax[1].set_title(r'energy $\langle H\rangle$')
    ax[2].set_title('condensate fraction'); ax[2].set_ylim(0.5, 1)
    for a in ax:
        a.set_xlabel('t'); a.grid(alpha=0.3); a.legend(fontsize=8)
    plt.tight_layout(); plt.savefig('traces.png', dpi=150); show_now()


def fig_exact():
    """Fig. 2 and Table II: exact quantum trajectories (N = 30) against TWA, with friction and with the Kalman controller."""
    lb, T, kfb, t_max, t_switch, wproc = 0.19, 0.8, 0.1, 32.0, 14.0, 10.0
    n_periods = round(t_max/T)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6))
    for row, scheme in enumerate(['A', 'B']):
        for ctrl, ls, lab in [('friction', '-', 'friction'), ('kalman', '--', 'Kalman')]:
            t_ex, E_ex, f_ex, V_ex = quantum_trajectories(scheme, lb, T, kfb, n_periods, 400, 0, 30, ctrl, wproc, t_switch)
            t_tw, rec = run(scheme, lb, T, kfb, n_periods, 5000, 0, controller=ctrl, wproc=wproc, t_switch=t_switch, N=30.0)
            late_ex = t_ex > 24; late_tw = t_tw > 24
            print(f"scheme {scheme} {ctrl:8s} (t > 24):  exact f = {f_ex[late_ex].mean():.3f}  TWA f = {rec[late_tw, 4].mean():.3f}"
                  f"   exact VarJz = {V_ex[late_ex].mean():.1f}  TWA VarJz = {rec[late_tw, 5].mean():.1f}")
            for col, (ex, tw, title) in enumerate([(E_ex, rec[:, 3], 'energy'), (f_ex, rec[:, 4], 'condensate fraction'), (V_ex, rec[:, 5], r'Var $J_z$')]):
                ax = axs[row, col]
                ax.plot(t_ex, ex, 'k', ls=ls, lw=1.3, label=f'exact, {lab}')
                ax.plot(t_tw, tw, colour[scheme], ls=ls, lw=1, label=f'TWA, {lab}')
                if row == 0: ax.set_title(title)
                ax.set_xlabel('t'); ax.grid(alpha=0.3)
                if col == 0: ax.set_ylabel(f'scheme {scheme}')
        axs[row, 1].axvline(t_switch, color='gray', lw=0.8, ls=':'); axs[row, 1].legend(fontsize=7)
    fig.suptitle('N = 30: exact quantum trajectories vs TWA, friction feedback and Kalman controller (switched on at t = 14)')
    fig.tight_layout(); fig.savefig('exact_vs_twa.png', dpi=150); show_now()


def table_twa_validity():
    """Table IV: exact (N = 30) against TWA as the probe gets stronger, friction feedback, T = 0.4,
       up to where one pulse resolves single atoms (dJz = 1/(2 lb) < 1).  Both f and Var Jz are those of
       the unconditional state (the average over trajectories)."""
    T, kfb, t_max = 0.4, 0.1, 32.0
    n_periods = round(t_max/T)
    print("scheme   lb   dJz   f exact  f TWA   VarJz exact  VarJz TWA   (N = 30, friction, t > 24)")
    rows = []
    for scheme in ['A', 'B']:
        for lb in [0.19, 0.38, 0.76, 1.08]:
            # step 1: exact quantum trajectories in the Dicke basis
            t_ex, E_ex, f_ex, V_ex = quantum_trajectories(scheme, lb, T, kfb, n_periods, 300, 0, 30, 'friction')
            # step 2: TWA with the same N
            t_tw, rec = run(scheme, lb, T, kfb, n_periods, 4000, 0, N=30.0)
            # step 3: steady-state averages
            late_ex = t_ex > 24; late_tw = t_tw > 24
            row = (scheme, lb, 1/(2*lb), f_ex[late_ex].mean(), rec[late_tw, 4].mean(), V_ex[late_ex].mean(), rec[late_tw, 5].mean())
            rows.append(row)
            print("%s      %4.2f  %4.2f   %.3f    %.3f     %5.1f        %5.1f" % row, flush=True)
    np.savetxt('twa_validity.txt', [r[1:] for r in rows], fmt='%.3f',
               header='lb dJz f_exact f_TWA VarJz_exact VarJz_TWA  (rows: A x4 then B x4)')


LB = np.array([0.06, 0.09, 0.14, 0.19, 0.27, 0.38, 0.54, 0.76, 1.08])
TT = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 1.6])

def fig_heatmap_and_law(kfb=0.1):
    """Fig. 4: heat maps on the (lb, T) grid.  Fig. 5: f_A, f_B, B-A per T with the scaling law, Eq. (17)."""
    f_A = np.zeros((len(TT), len(LB))); f_B = np.zeros((len(TT), len(LB)))
    for i, T in enumerate(TT):
        for jj, lb in enumerate(LB):
            f_A[i, jj] = steady_state_fraction('A', lb, T, kfb)
            f_B[i, jj] = steady_state_fraction('B', lb, T, kfb)
            print(f"T = {T:4.1f}  lb = {lb:5.2f}   A = {f_A[i, jj]:.3f}   B = {f_B[i, jj]:.3f}")
    np.savez('heatmap.npz', LB=LB, TT=TT, A=f_A, B=f_B)
    lb_cross = np.sqrt(kfb/2)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for a, (M, title, cmap, vmin, vmax) in zip(ax, [(f_A, 'scheme A', 'viridis', 0.5, 1), (f_B, 'scheme B', 'viridis', 0.5, 1),
                                                   (f_B - f_A, 'B $-$ A  (blue: B better)', 'RdBu', -0.3, 0.3)]):
        im = a.imshow(M, origin='lower', aspect='auto', cmap=cmap, vmin=vmin, vmax=vmax); plt.colorbar(im, ax=a)
        for i in range(len(TT)):
            for jj in range(len(LB)):
                a.text(jj, i, f"{M[i, jj]:.2f}", ha='center', va='center', fontsize=7)
        a.set_xticks(range(len(LB))); a.set_xticklabels(LB); a.set_yticks(range(len(TT))); a.set_yticklabels(TT)
        a.set_xlabel(r'$\lambda\beta_0$'); a.set_ylabel('period $T$'); a.set_title(title)
    ax[2].axvline(np.interp(lb_cross, LB, range(len(LB))), color='k', ls='--', label=r'$\lambda\beta_0=\sqrt{k_{fb}/2}$'); ax[2].legend(fontsize=8)
    plt.tight_layout(); plt.savefig('heatmap.png', dpi=150); show_now()

    # the scaling law, Eq. (17), fitted to the cells with T <= 0.8:
    #     dF = a (sqrt(R) - 1)/(sqrt(R) + 1) (1 - T/T*),   R = Gamma_A/Gamma_B = 4 lb^4/kfb^2.
    # Only a and T* are fitted.
    keep = TT <= 0.8
    D = f_B - f_A
    def law(X, a, T_star):
        root_R = 2*X[:, 0]**2/kfb
        return a*(root_R - 1)/(root_R + 1)*(1 - X[:, 1]/T_star)
    X = np.array([(lb, T) for T in TT[keep] for lb in LB]); Y = D[keep].ravel()
    p_fit, _ = curve_fit(law, X, Y, p0=[0.35, 0.85])
    print("scaling law, Eq. (17): a = %.3f  T* = %.3f   rms = %.3f" % (*p_fit, np.sqrt(np.mean((law(X, *p_fit) - Y)**2))))
    # check of the form of the first factor: the same fit with the slope b and the crossover c left free,
    #     dF = a tanh(b ln(lb/c)) (1 - T/T*).   Eq. (17) is the case b = 1, c = sqrt(kfb/2).
    def free_law(X, a, b, c, T_star):
        return a*np.tanh(b*np.log(X[:, 0]/c))*(1 - X[:, 1]/T_star)
    p_free, _ = curve_fit(free_law, X, Y, p0=[0.35, 1.0, 0.22, 0.85])
    print("free fit: a = %.3f  b = %.3f  c = %.3f  T* = %.3f   rms = %.3f   (analytic crossover %.3f)"
          % (*p_free, np.sqrt(np.mean((free_law(X, *p_free) - Y)**2)), lb_cross))
    cols = plt.cm.viridis(np.linspace(0, 0.9, keep.sum())); lb_fine = np.logspace(np.log10(LB[0]), np.log10(LB[-1]), 100)
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))
    for col, T, fa, fb, dd in zip(cols, TT[keep], f_A[keep], f_B[keep], D[keep]):
        ax[0].plot(LB, fa, 'o-', color=col, ms=4, lw=1, label=f'T = {T}')
        ax[1].plot(LB, fb, 'o-', color=col, ms=4, lw=1, label=f'T = {T}')
        ax[2].plot(LB, dd, 'o', color=col, ms=4, label=f'T = {T}')
        ax[2].plot(lb_fine, law(np.c_[lb_fine, np.full_like(lb_fine, T)], *p_fit), '-', color=col, lw=1)
    ax[0].set_title('scheme A'); ax[0].set_ylabel(r'steady-state $f_{\rm frac}$'); ax[1].set_title('scheme B')
    ax[2].set_title('B $-$ A, lines: Eq. (17)'); ax[2].set_ylabel(r'$\Delta f_{\rm frac}$'); ax[2].axhline(0, color='k', lw=0.5)
    for a in ax:
        a.axvline(lb_cross, color='k', ls='--', lw=0.8); a.set_xscale('log'); a.set_xlabel(r'$\lambda\beta_0$'); a.grid(alpha=0.3); a.legend(fontsize=7, ncol=2)
    ax[0].set_ylim(0.5, 1); ax[1].set_ylim(0.5, 1)
    plt.tight_layout(); plt.savefig('scaling_law_fit.png', dpi=150); show_now()


def fig_mechanism():
    """Fig. 6: chi = kappa = 0, atoms at +x, probe and feedback on: <Jx> records the accumulated random
    rotation (Table I).  Scheme A: kicks plus a bounded feedback part.  Scheme B: feedback part only."""
    T, kfb, t_max = 0.2, 0.1, 20.0
    t_fine = np.linspace(0, t_max, 200)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for lb, col in [(0.09, 'tab:blue'), (0.19, 'tab:green'), (0.38, 'tab:red')]:
        dJz = 1/(2*lb)
        for scheme, ls in [('B', '-'), ('A', '--')]:
            t, rec = run(scheme, lb, T, kfb, round(t_max/T), 5000, start='+x', chi=0.0, kappa=0.0)
            ax.plot(t, rec[:, 0]/(N/2), ls, color=col, lw=1, label=f'{scheme}, $\\lambda\\beta_0$ = {lb}')
        ax.plot(t_fine, np.exp(-kfb**2*dJz**2)*np.exp(-lb**2*t_fine/(2*T)), ':', color=col, lw=0.8)   # A: bounded x kick walk
        ax.plot(t_fine, np.exp(-kfb**2*dJz**2*t_fine/(2*T)), ':', color=col, lw=0.8)                    # B: feedback-noise walk
    ax.set_xlabel('t'); ax.set_ylabel(r'$\langle J_x\rangle/(N/2)$'); ax.set_ylim(0, 1.05); ax.legend(fontsize=7)
    ax.set_title(r'noise only ($\chi=\kappa=0$), CSS at +x: dephasing', fontsize=10)
    fig.tight_layout(); fig.savefig('mechanism_test.png', dpi=150); show_now()


def fig_heatmap3d():
    """Fig. 7: f_frac on a (lb, T, kfb) grid."""
    points = np.array([(lb, T, kfb) for lb in [0.1, 0.14, 0.19, 0.27, 0.38, 0.54] for T in [0.2, 0.3, 0.4, 0.6, 0.8] for kfb in [0.03, 0.06, 0.1, 0.17, 0.3]])
    f = {s: np.array([steady_state_fraction(s, *p) for p in points]) for s in ['A', 'B']}
    np.savez('heatmap3d.npz', points=points, **f)
    fig = plt.figure(figsize=(14, 6))
    for i, scheme in enumerate(['A', 'B']):
        ax = fig.add_subplot(1, 2, i + 1, projection='3d')
        sc = ax.scatter(*np.log10(points).T, c=f[scheme], cmap='viridis', vmin=0.8, vmax=0.97, s=60)
        best = f[scheme].argmax(); ax.scatter(*np.log10(points[best]), s=250, facecolors='none', edgecolors='r', lw=2)
        ax.set(xlabel=r'$\log_{10}\lambda\beta_0$', ylabel=r'$\log_{10}T$', zlabel=r'$\log_{10}k_{fb}$')
        ax.set_title(f"scheme {scheme}: best {f[scheme][best]:.3f} at lb = {points[best,0]}, T = {points[best,1]}, kfb = {points[best,2]}", fontsize=9)
        plt.colorbar(sc, ax=ax, shrink=0.6)
    plt.tight_layout(); plt.savefig('heatmap3d.png', dpi=150); show_now()


def ascent(objective, x0, n_iter=15, h=0.1, lr=0.12, beta1=0.8, beta2=0.95, tag=''):
    """Gradient ascent on a noisy objective: log-parameters, common random numbers (inside the
    objective), central differences, Adam updates, step limited to e^0.25 per parameter."""
    x = np.log(np.array(x0, float)); m = np.zeros(len(x)); v = np.zeros(len(x)); path = []
    for it in range(1, n_iter + 1):
        f0 = objective(*np.exp(x)); path.append([*np.exp(x), f0])
        g = np.zeros(len(x))
        for i in range(len(x)):
            e = np.zeros(len(x)); e[i] = h
            g[i] = (objective(*np.exp(x + e)) - objective(*np.exp(x - e)))/(2*h)
        m = beta1*m + (1 - beta1)*g; v = beta2*v + (1 - beta2)*g**2
        x = x + np.clip(lr*(m/(1 - beta1**it))/(np.sqrt(v/(1 - beta2**it)) + 1e-8), -0.25, 0.25)
        print(f"[{tag}] it {it:2d}  f = {f0:.4f}   " + "  ".join(f"{p:.3f}" for p in np.exp(x)), flush=True)
    return np.array(path)


def fig_optimise():
    """Fig. 8: gradient ascent over (lb, T, kfb) with friction feedback, two starts per scheme."""
    starts = {'A': [(0.19, 0.40, 0.10), (0.30, 0.25, 0.20)], 'B': [(0.27, 0.40, 0.10), (0.50, 0.25, 0.05)]}
    fig = plt.figure(figsize=(14, 6))
    for i, scheme in enumerate(['A', 'B']):
        ax = fig.add_subplot(1, 2, i + 1, projection='3d')
        for x0, ls in zip(starts[scheme], ['-', '--']):
            path = ascent(lambda lb, T, kfb: steady_state_fraction(scheme, lb, T, kfb), x0, n_iter=20, tag=scheme)
            best = path[path[:, 3].argmax()]
            # the best point again with 3 x 4000 fresh trajectories (seeds 11, 12, 13); +- is the group error
            f_best, err, _ = steady_state_groups(scheme, *best[:3], n_groups=20)
            print(f"==> {scheme} from {x0}: lb = {best[0]:.3f}, T = {best[1]:.3f}, kfb = {best[2]:.3f};  f = {f_best:.4f} +- {err:.4f}\n")
            L = np.log10(path[:, :3]); sc = ax.scatter(*L.T, c=path[:, 3], cmap='viridis', vmin=0.9, vmax=0.965, s=40)
            ax.plot(*L.T, colour[scheme], ls=ls, lw=1); ax.scatter(*L[0], marker='s', c='k', s=50); ax.scatter(*np.log10(best[:3]), marker='*', c='r', s=200)
        ax.set(xlabel=r'$\log_{10}\lambda\beta_0$', ylabel=r'$\log_{10}T$', zlabel=r'$\log_{10}k_{fb}$')
        ax.set_title(f'scheme {scheme}: gradient-ascent paths (square = start, star = best)', fontsize=9); plt.colorbar(sc, ax=ax, shrink=0.6, label='$f_{frac}$')
    plt.tight_layout(); plt.savefig('optimise.png', dpi=150); show_now()


def fig_kalman_optimise():
    """Fig. 15 (Appendix A): gradient ascent over (lb, T, kfb, wproc, t_switch) with the Kalman controller on."""
    t_max = 120.0
    def objective_for(scheme):
        def objective(lb, T, kfb, wproc, t_switch):
            t, rec = run(scheme, lb, T, kfb, round(t_max/T), 1000, 11, controller='kalman', wproc=wproc, t_switch=t_switch)
            return rec[t > 0.75*t_max, 4].mean()
        return objective
    starts = {'A': [(0.08, 1.0, 0.10, 10.0, 30.0), (0.15, 0.6, 0.10, 3.0, 20.0)],
              'B': [(0.12, 0.8, 0.10, 1.0, 30.0), (0.20, 0.5, 0.10, 3.0, 20.0)]}
    names = [r'$\lambda\beta_0$', '$T$', '$k_{fb}$', '$w_{proc}$', '$t_{sw}$']
    fig, ax = plt.subplots(1, 6, figsize=(17, 3.4))
    for scheme in ['A', 'B']:
        for x0, ls in zip(starts[scheme], ['-', '--']):
            path = ascent(objective_for(scheme), x0, tag=scheme)
            best = path[path[:, -1].argmax()]
            # the best point again with 2 x 2000 fresh trajectories (seeds 21, 22); +- is the group error
            confirm, group_values = [], []
            for s in (21, 22):
                t, rec, groups = run(scheme, *best[:3], round(200.0/best[1]), 2000, s, controller='kalman', wproc=best[3],
                                     t_switch=best[4], n_groups=20)
                confirm.append(rec[t > 150, 4].mean())
                group_values.append(groups['record'][t > 150].mean(axis=0))
            print(f"==> {scheme} from {x0}: " + "  ".join(f"{p:.3f}" for p in best[:5])
                  + f";  confirmed f = {np.mean(confirm):.4f} +- {group_error(np.concatenate(group_values)):.4f}\n")
            it = np.arange(1, len(path) + 1)
            ax[0].plot(it, path[:, -1], colour[scheme], ls=ls, label=f'{scheme} from {x0[:2]}')
            for i in range(5):
                ax[i + 1].semilogy(it, path[:, i], colour[scheme], ls=ls)
    ax[0].set_title(r'$f_{\rm frac}$ (1000 traj.)'); ax[0].legend(fontsize=7)
    for i in range(5): ax[i + 1].set_title(names[i])
    for a in ax: a.set_xlabel('iteration'); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig('kalman_optimise.png', dpi=150); show_now()


def fig_lqg_floors(T=0.4):
    """Fig. 10: Kalman + LQR floors of the linearised model versus an isotropic heating rate."""
    lb_list = np.logspace(np.log10(0.03), np.log10(3), 60); h_list = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
    floor = {'A': [], 'B': []}
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for h in h_list:
        for scheme in ['A', 'B']:
            E = np.array([design_controller(scheme, lb, T, 0.0, 1e-9, h)[5] for lb in lb_list])
            floor[scheme].append(E.min())
            if h == 0.1: ax[0].loglog(lb_list, E, colour[scheme], label=f'scheme {scheme}')
    for scheme in ['A', 'B']:
        slope = np.polyfit(np.log(h_list), np.log(floor[scheme]), 1)[0]
        ax[1].loglog(h_list, floor[scheme], 'o-', color=colour[scheme], label=f'{scheme} floor (slope {slope:.2f})')
        print(f"scheme {scheme}: floors {np.round(floor[scheme], 3)}   slope {slope:.2f}")
    print("A/B ratio:", np.round(np.array(floor['A'])/np.array(floor['B']), 2))
    ax[0].set(xlabel=r'$\lambda\beta_0$', ylabel=r'optimal steady-state $\Delta E$', title='h = 0.1')
    ax[1].set(xlabel='heating rate h', ylabel=r'floor: min over $\lambda\beta_0$')
    for a in ax: a.grid(alpha=0.3, which='both'); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig('lqg_floors.png', dpi=150); show_now()


def fig_kalman():
    """Fig. 11 and Table VII: Kalman + LQR inside TWA at the friction optima and at the filter optima of Table VIII."""
    t_max = 200.0
    cases = {'A friction opt': ('A', 0.18, 0.48, 0.096, 10, 30.0), 'A filter opt': ('A', 0.092, 1.55, 0.085, 6.1, 28.0),
             'B friction opt': ('B', 0.24, 0.46, 0.10, 1, 30.0), 'B filter opt': ('B', 0.112, 0.67, 0.133, 0.52, 52.0)}
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for name, (scheme, lb, T, kfb, wproc, t_switch) in cases.items():
        for ctrl, ls in [('friction', '--'), ('kalman', '-')]:
            t, rec = run(scheme, lb, T, kfb, round(t_max/T), 2000, 11, controller=ctrl, wproc=wproc, t_switch=t_switch)
            late = t > 0.75*t_max
            print(f"{name:15s} {ctrl:8s}: f = {rec[late, 4].mean():.4f}   <Jy^2+Jz^2> = {rec[late, 6].mean():.0f}   (N/2 = {N/2:.0f})")
            thick = 'filter' in name
            ax.plot(t, rec[:, 4], colour[scheme], ls=ls, lw=2 if thick else 1, alpha=1 if thick else 0.5, label=f'{name}, {ctrl} ({rec[late, 4].mean():.4f})')
    ax.set(xlim=(0, t_max), ylim=(0.9, 1), xlabel='t', ylabel=r'$f_{\rm frac}$'); ax.set_title('Kalman+LQR moves the optimum to weak light', fontsize=10)
    ax.grid(alpha=0.3); ax.legend(fontsize=6.5, loc='lower right', ncol=2)
    fig.tight_layout(); fig.savefig('kalman_optimum_shift.png', dpi=150); show_now()


def fig_squeezed():
    """Fig. 14: scheme B with a squeezed probe; the steady state depends only on lb e^r."""
    T, kfb = 0.41, 0.095; r_list = [-0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for lb, col in [(0.24, 'tab:red'), (0.10, 'tab:blue'), (0.165, 'tab:green')]:
        f = [steady_state_fraction('B', lb, T, kfb, r_squeeze=r) for r in r_list]
        print(f"lb = {lb}: " + "  ".join(f"r = {r:+.1f}: {v:.4f}" for r, v in zip(r_list, f)))
        ax.semilogx(lb*np.exp(r_list), f, 'o-', color=col, label=rf'B, $\lambda\beta_0$ = {lb}, r scanned')
    ax.set_xlabel(r'$\lambda\beta_0\,e^{r}$'); ax.set_ylabel(r'steady-state $f_{\rm frac}$'); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.set_title(r'squeezing enters only through $\lambda\beta_0 e^{r}$', fontsize=10)
    fig.tight_layout(); fig.savefig('squeezed_scan.png', dpi=150); show_now()


def fig_robustness():
    """Fig. 12: the difference B - A along the row T = 0.4 when the idealisations are relaxed:
    (a) detection efficiency eta, (b) atom number N, (c) delay delta of scheme B, (d) classical
    intensity noise of the probe.  Dashed vertical lines: the predicted crossovers."""
    T, kfb = 0.4, 0.1
    lb_cross = np.sqrt(kfb/2)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.5))

    # (a) finite detection efficiency: readout noise /eta, back-action unchanged -> crossover x eta^-1/4
    a = ax[0, 0]
    for eta, col in [(1.0, 'k'), (0.5, 'tab:orange'), (0.25, 'tab:purple')]:
        D = [steady_state_fraction('B', lb, T, kfb, eta=eta) - steady_state_fraction('A', lb, T, kfb, eta=eta) for lb in LB]
        a.plot(LB, D, 'o-', color=col, label=rf'$\eta$ = {eta}'); a.axvline(lb_cross*eta**-0.25, color=col, ls='--', lw=0.8)
        print(f"eta = {eta}: B-A = {np.round(D, 3)}")
    a.set_title('(a) detection efficiency'); a.set_ylabel(r'$f_B - f_A$')

    # (b) atom number: crossover formula contains no N
    a = ax[0, 1]
    for N_val, col in [(50.0, 'tab:green'), (100.0, 'k'), (200.0, 'tab:brown')]:
        fA = [steady_state_fraction('A', lb, T, kfb, N=N_val) for lb in LB]; fB = [steady_state_fraction('B', lb, T, kfb, N=N_val) for lb in LB]
        a.plot(LB, np.array(fB) - np.array(fA), 'o-', color=col, label=f'N = {N_val:.0f}  (best A {max(fA):.3f}, B {max(fB):.3f})')
        print(f"N = {N_val}: best A = {max(fA):.4f}  best B = {max(fB):.4f}   1-f: A {1-max(fA):.4f}  B {1-max(fB):.4f}")
        print(f"N = {N_val}: B-A = {np.round(np.array(fB) - np.array(fA), 3)}")
    a.axvline(lb_cross, color='k', ls='--', lw=0.8); a.set_title('(b) atom number')

    # (c) delay of the double pass: shorter delay = cleaner undo but a noisier velocity
    a = ax[1, 0]
    fA = np.array([steady_state_fraction('A', lb, T, kfb) for lb in LB])
    for frac, col in [(1.0, 'k'), (0.5, 'tab:cyan'), (0.25, 'tab:olive')]:
        fB = np.array([steady_state_fraction('B', lb, T, kfb, delta_frac=frac) for lb in LB])
        a.plot(LB, fB - fA, 'o-', color=col, label=rf'$\delta$ = {frac} T' + (' (overlapping pairs)' if frac == 1 else ''))
        print(f"delta/T = {frac}: best B = {fB.max():.4f}")
    a.axvline(lb_cross, color='k', ls='--', lw=0.8); a.set_title('(c) delay of scheme B'); a.set_ylabel(r'$f_B - f_A$')

    # (d) classical intensity noise: Var(n_b) = beta0^2 (1 + 4 eps^2 beta0^2); A's kicks grow, B undoes the common part
    a = ax[1, 1]
    for eps, col in [(0.0, 'k'), (3e-4, 'tab:pink'), (1e-3, 'tab:red')]:
        D = [steady_state_fraction('B', lb, T, kfb, eps_rin=eps) - steady_state_fraction('A', lb, T, kfb, eps_rin=eps) for lb in LB]
        a.plot(LB, D, 'o-', color=col, label=rf'$\epsilon$ = {eps:g}  (classical/shot = {4*eps**2*Nb:.1f})')
        a.axvline(lb_cross/(1 + 4*eps**2*Nb)**0.25, color=col, ls='--', lw=0.8)
        print(f"eps = {eps}: B-A = {np.round(D, 3)}")
    a.set_title('(d) classical intensity noise of the probe')

    for a in ax.ravel():
        a.set_xscale('log'); a.set_xlabel(r'$\lambda\beta_0$'); a.axhline(0, color='k', lw=0.5); a.grid(alpha=0.3); a.legend(fontsize=7)
    fig.suptitle(f'B $-$ A along T = {T}, $k_{{fb}}$ = {kfb}; dashed lines: predicted crossovers', fontsize=10)
    fig.tight_layout(); fig.savefig('robustness.png', dpi=150); show_now()


def animation():
    """bloch.gif (not in the paper): a hot cloud being cooled, both schemes."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    frames = {}
    for scheme in ['A', 'B']:
        rng = np.random.default_rng(0); lb, T, kfb, n_traj = 0.25, 0.4, 0.1, 1000; lam = lb/beta0; dt = T/n_sub
        theta = np.arccos(rng.uniform(-1, 1, n_traj)); phi = rng.uniform(0, 2*np.pi, n_traj)
        a1 = np.sqrt(N)*np.cos(theta/2) + 0.5*(rng.standard_normal(n_traj) + 1j*rng.standard_normal(n_traj))
        a2 = np.sqrt(N)*np.sin(theta/2)*np.exp(1j*phi) + 0.5*(rng.standard_normal(n_traj) + 1j*rng.standard_normal(n_traj))
        norm = np.sqrt((N + 1)/(abs(a1)**2 + abs(a2)**2)); a1 *= norm; a2 *= norm
        def step(a1, a2, u):
            f = lambda a1, a2: (-1j*(chi*(abs(a1)**2 - 0.5) + u/2)*a1 - 1j*kappa*a2, -1j*(chi*(abs(a2)**2 - 0.5) - u/2)*a2 - 1j*kappa*a1)
            k1 = f(a1, a2); k2 = f(a1 + 0.5*dt*k1[0], a2 + 0.5*dt*k1[1]); k3 = f(a1 + 0.5*dt*k2[0], a2 + 0.5*dt*k2[1]); k4 = f(a1 + dt*k3[0], a2 + dt*k3[1])
            return a1 + dt/6*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0]), a2 + dt/6*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        out = []; u = 0.0; prev = 0.0; b_stored = None; kick_stored = 0.0
        for k in range(100):
            for j in range(n_sub): a1, a2 = step(a1, a2, u)
            coh = np.conj(a1)*a2; Jz_now = 0.5*(abs(a1)**2 - abs(a2)**2); out.append(np.array([coh.real, coh.imag, Jz_now]))
            b = beta0 + 0.5*(rng.standard_normal(n_traj) + 1j*rng.standard_normal(n_traj)); kick = 0.5*lam*(abs(b)**2 - 0.5 - Nb)
            if scheme == 'A':
                a1 = a1*np.exp(-1j*kick); a2 = a2*np.exp(1j*kick); reading = -2*(b*np.exp(-1j*lam*Jz_now)).imag/(2*lam*beta0)
                if k > 0: u = kfb*(reading - prev)/T
                prev = reading
            else:
                if b_stored is not None:
                    reading = -2*(b_stored*np.exp(1j*lam*Jz_now)).imag/(2*lam*beta0); a1 = a1*np.exp(1j*kick_stored); a2 = a2*np.exp(-1j*kick_stored); u = -kfb*reading/T
                b_stored = b*np.exp(-1j*lam*Jz_now); kick_stored = kick; a1 = a1*np.exp(-1j*kick_stored); a2 = a2*np.exp(1j*kick_stored)
        frames[scheme] = out
    R = N/2; fig = plt.figure(figsize=(6, 6)); ax = fig.add_subplot(projection='3d')
    uu, vv = np.mgrid[0:2*np.pi:40j, 0:np.pi:20j]
    ax.plot_wireframe(R*np.cos(uu)*np.sin(vv), R*np.sin(uu)*np.sin(vv), R*np.cos(vv), color='gray', lw=0.3, alpha=0.4)
    dots = {s: ax.scatter(*frames[s][0][:, :300], s=4, c=colour[s], label=f'scheme {s}') for s in ['A', 'B']}
    ax.set(xlim=(-R, R), ylim=(-R, R), zlim=(-R, R), xlabel='$J_x$', ylabel='$J_y$', zlabel='$J_z$'); ax.legend(loc='upper left')
    def update(k):
        for s in ['A', 'B']: dots[s]._offsets3d = tuple(frames[s][k][:, :300])
        ax.set_title(f't = {(k + 1)*0.4:.1f}')
    ani = FuncAnimation(fig, update, frames=100, interval=80); ani.save('bloch.gif', writer=PillowWriter(fps=12)); show_now()
    return ani


def table_common_random_numbers(lb=0.19, T=0.4, kfb=0.1, step=0.1, n_seeds=32):
    """Appendix A: how much do common random numbers help?  Take two runs, repeat the pair with n_seeds seeds, and
    compare the spread of the difference f2 - f1 (same seed for both) with sqrt(var f1 + var f2), which is
    what two independent seeds would give.  Pairs: scheme A against scheme B at the same parameters, and
    for each scheme a step of -10% / +10% in lb, in T and in kfb (the finite differences of the optimiser)."""
    # step 1: the pairs (name, first run, second run); a run is (scheme, lb, T, kfb)
    down, up = np.exp(-step), np.exp(+step)
    pairs = [('A against B', ('A', lb, T, kfb), ('B', lb, T, kfb))]
    for scheme in ['A', 'B']:
        pairs.append((f'{scheme}: step in lb', (scheme, lb*down, T, kfb), (scheme, lb*up, T, kfb)))
        pairs.append((f'{scheme}: step in T', (scheme, lb, T*down, kfb), (scheme, lb, T*up, kfb)))
        pairs.append((f'{scheme}: step in kfb', (scheme, lb, T, kfb*down), (scheme, lb, T, kfb*up)))
    # step 2: every pair with every seed
    lines = ['pair                 spread of f   difference, same seed   difference, independent seeds   correlation']
    print(lines[0])
    for name, first, second in pairs:
        f1 = np.array([steady_state_fraction(*first, seed=seed) for seed in range(n_seeds)])
        f2 = np.array([steady_state_fraction(*second, seed=seed) for seed in range(n_seeds)])
        same = np.std(f2 - f1, ddof=1)
        independent = np.sqrt(np.var(f1, ddof=1) + np.var(f2, ddof=1))
        correlation = np.corrcoef(f1, f2)[0, 1]
        lines.append(f'{name:20s} {np.std(f1, ddof=1):.4f}        {same:.4f}                  {independent:.4f}                          {correlation:5.2f}')
        print(lines[-1], flush=True)
    # step 3: save
    open('common_random_numbers.txt', 'w').write('\n'.join(lines) + '\n')


def table_switch_time():
    """Sec. IV G: is the friction stage before t_switch needed?  The four cases of fig_kalman, each with the
    Kalman + LQR torque used from the start (t_switch = 0) and with the switch time of the paper.
    Does the torque penalty r_u matter?  The same four cases with r_u from 1e-5 to 1e-1.
    Then, for the parameters of Fig. 2, why scheme A jumps at the switch and scheme B does not:
    the closed-loop eigenvalues of the LQR (one is ~0: that direction is removed in one period),
    the position variance in the filter's own covariance, and the spread of the cloud at the switch."""
    t_max = 200.0
    cases = {'A friction opt': ('A', 0.18, 0.48, 0.096, 10, 30.0), 'A filter opt': ('A', 0.092, 1.55, 0.085, 6.1, 28.0),
             'B friction opt': ('B', 0.24, 0.46, 0.10, 1, 30.0), 'B filter opt': ('B', 0.112, 0.67, 0.133, 0.52, 52.0)}
    lines = ['case             t_switch   f at t = 40   f at t = 80   f for t > 150']
    print(lines[0])
    for name, (scheme, lb, T, kfb, wproc, t_switch) in cases.items():
        for t_sw in [0.0, t_switch]:
            t, rec = run(scheme, lb, T, kfb, round(t_max/T), 2000, 11, controller='kalman', wproc=wproc, t_switch=t_sw)
            f = rec[:, 4]
            lines.append(f'{name:15s}  {t_sw:5.0f}      {f[abs(t - 40).argmin()]:.3f}         {f[abs(t - 80).argmin()]:.3f}         {f[t > 150].mean():.4f}')
            print(lines[-1], flush=True)
    lines.append('torque penalty r_u = 1e-5, 1e-4, 1e-3, 1e-2, 1e-1:  f for t > 150')
    print(lines[-1])
    for name, (scheme, lb, T, kfb, wproc, t_switch) in cases.items():
        f = []
        for r_u in [1e-5, 1e-4, 1e-3, 1e-2, 1e-1]:
            t, rec = run(scheme, lb, T, kfb, round(t_max/T), 2000, 11, controller='kalman', wproc=wproc, t_switch=t_switch, r_u=r_u)
            f.append(rec[t > 150, 4].mean())
        lines.append(f'{name:15s}  ' + '  '.join(f'{v:.4f}' for v in f))
        print(lines[-1], flush=True)
    lines.append('Fig. 2 parameters (N = 30, lb = 0.19, T = 0.8, wproc = 10):')
    print(lines[-1])
    for scheme in ['A', 'B']:
        F, G, W, H, R, Q = linear_model(scheme, 0.19, 0.8, N=30.0)
        K, Kf = design_controller(scheme, 0.19, 0.8, 10.0, N=30.0)[:2]
        W = W.copy(); W[:2, :2] += 10.0*np.eye(2)
        S = solve_discrete_are(F.T, H.T, W + 1e-12*np.eye(len(F)), [[R]])      # filter covariance before the reading
        S_after = S - Kf @ H @ S                                               # ... and after it
        eig = np.sort(abs(np.linalg.eigvals(F - G @ K)))[::-1][:2]
        # the spread of the cloud itself at the switch, from the TWA run of Fig. 2 (Kalman controller, t_switch = 14)
        t, rec = run(scheme, 0.19, 0.8, 0.1, 40, 5000, 0, controller='kalman', wproc=10.0, t_switch=14.0, N=30.0)
        var_cloud = np.interp(14.0, t, rec[:, 5])
        lines.append(f'scheme {scheme}: closed-loop |eigenvalues| = {eig[0]:.3f}, {eig[1]:.3f};   position variance of the filter = {S_after[0, 0]:.1f}'
                     f';   Var Jz of the cloud at t = 14 = {var_cloud:.0f}')
        print(lines[-1])
    open('switch_time.txt', 'w').write('\n'.join(lines) + '\n')


def fig_kalman_rin(n_traj=1000, t_max=150.0):
    """Fig. 13: classical intensity noise with the Kalman + LQR controller.
    For each noise level each scheme gets its own best (lb, T) on a grid; kfb, wproc and t_switch are those
    of its filter optimum (Table VIII), and the filter is told the true kick variance.
    (a) The friction crossover lb = sqrt(kfb/2) (1 + c)^-1/4 against c = 4 eps^2 Nb, the ratio of classical
        to shot noise in the photon number.  With friction, B is better above the line.
    (b) With the filter: f against lb at each scheme's best period, for each noise level.
    (c) With the filter: the best value over the grid against c."""
    settings = {'A': (0.085, 6.1, 28.0), 'B': (0.133, 0.52, 52.0)}      # kfb, wproc, t_switch
    T_grid = [0.4, 0.67, 1.0, 1.55]
    LB_k = np.array([0.03, 0.05, 0.07, 0.1, 0.14, 0.2])
    EPS = [0.0, 3e-4, 1e-3]
    c_of = lambda eps: 4*eps**2*Nb
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2))

    c = np.geomspace(1e-2, 1e3, 200)
    ax[0].loglog(c, np.sqrt(0.1/2)*(1 + c)**-0.25, 'k')
    ax[0].set(xlabel=r'classical / shot noise, $4\epsilon^2 N_b$', ylabel=r'crossover $\lambda\beta_0$ (friction, $k_{fb}$ = 0.1)')
    ax[0].text(0.05, 0.08, 'friction: B better above the line', transform=ax[0].transAxes, fontsize=8)
    ax[0].set_title('(a) friction feedback', fontsize=10); ax[0].grid(alpha=0.3, which='both')

    best = {'A': [], 'B': []}
    lines = [f'grid: T = {T_grid}, lb = {[float(v) for v in LB_k]};  {n_traj} trajectories, average over t > {0.75*t_max:.0f}']
    print(lines[0])
    for eps, ls in zip(EPS, ['-', '--', ':']):
        for scheme in 'AB':
            kfb, wproc, t_sw = settings[scheme]
            table = np.zeros((len(T_grid), len(LB_k)))
            for iT, T in enumerate(T_grid):
                for il, lb in enumerate(LB_k):
                    t, rec = run(scheme, lb, T, kfb, round(t_max/T), n_traj, 11, eps_rin=eps,
                                 controller='kalman', wproc=wproc, t_switch=t_sw)
                    table[iT, il] = rec[t > 0.75*t_max, 4].mean()
                lines.append(f'eps = {eps:<7g} {scheme}  T = {T:<5} ' + ' '.join(f'{v:.4f}' for v in table[iT]))
                print(lines[-1], flush=True)
            iT, il = np.unravel_index(table.argmax(), table.shape)
            best[scheme].append((table.max(), T_grid[iT], LB_k[il]))
            ax[1].semilogx(LB_k, table[iT], color=colour[scheme], ls=ls, marker='o', ms=3,
                           label=f'{scheme}, c = {c_of(eps):.2g}, T = {T_grid[iT]}')
    ax[1].set(xlabel=r'$\lambda\beta_0$', ylabel=r'steady-state $f_{\rm frac}$ (Kalman+LQR)', ylim=(0.85, 1.0))
    ax[1].set_xticks(LB_k); ax[1].set_xticklabels([f'{v:g}' for v in LB_k]); ax[1].minorticks_off()
    ax[1].set_title('(b) filter, each scheme at its best period', fontsize=10); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=6.5)

    cs = [max(c_of(e), 0.1) for e in EPS]
    for scheme in 'AB':
        ax[2].semilogx(cs, [b[0] for b in best[scheme]], 'o-', color=colour[scheme], label=f'scheme {scheme}')
    ax[2].set_xticks(cs); ax[2].set_xticklabels(['0'] + [f'{c_of(e):.2g}' for e in EPS[1:]])
    ax[2].set(xlabel=r'$4\epsilon^2 N_b$', ylabel=r'best $f_{\rm frac}$ on the grid')
    ax[2].set_title('(c) filter, best value', fontsize=10); ax[2].grid(alpha=0.3); ax[2].legend(fontsize=8)
    for k, e in enumerate(EPS):
        (fa, Ta, la), (fb, Tb, lb_) = best['A'][k], best['B'][k]
        lines.append(f'eps = {e:g} (c = {c_of(e):.3g}): best A = {fa:.4f} (T = {Ta}, lb = {la}), '
                     f'best B = {fb:.4f} (T = {Tb}, lb = {lb_}), B - A = {fb - fa:+.4f}')
        print(lines[-1])
    open('kalman_rin.txt', 'w').write('\n'.join(lines) + '\n')
    fig.tight_layout(); fig.savefig('kalman_rin.png', dpi=150); show_now()


def table_exact_n100(n_traj=300, seeds_optima=(3, 4, 5, 6)):
    """Table III: exact quantum trajectories at the atom number of the paper, N = 100 (Dicke basis, 101 states),
    against TWA, with friction feedback: both friction optima and one point on each side of the crossover.
    The two optima differ by less than the statistical error of one exact run, so they are run with four seeds;
    +- is then the scatter of the seeds divided by sqrt(number of seeds).  The other points use one seed."""
    points = [('A', 0.18, 0.48, 0.096), ('B', 0.24, 0.46, 0.10),
              ('A', 0.12, 0.4, 0.1), ('B', 0.12, 0.4, 0.1), ('A', 0.5, 0.4, 0.1), ('B', 0.5, 0.4, 0.1)]
    lines = ['scheme   lb     T     kfb    f exact (t = 20-30)   f TWA (t = 20-30)']
    print(lines[0])
    for k, (scheme, lb, T, kfb) in enumerate(points):
        n_per = round(30.0/T)
        seeds = seeds_optima if k < 2 else seeds_optima[:1]
        f_seeds = []
        for seed in seeds:
            t, energy, cf, var = quantum_trajectories(scheme, lb, T, kfb, n_per, n_traj=n_traj, seed=seed, N_small=100,
                                                      n_sub_exact=4)
            f_seeds.append(cf[t > 20].mean())
        f_twa = steady_state_fraction(scheme, lb, T, kfb)
        if len(seeds) > 1:
            exact = (f'{np.mean(f_seeds):.4f} +- {np.std(f_seeds, ddof=1)/np.sqrt(len(seeds)):.4f}'
                     f'  (seeds {", ".join(str(q) for q in seeds)}: ' + ' '.join(f'{f:.4f}' for f in f_seeds) + ')')
        else:
            exact = f'{f_seeds[0]:.4f}'
        lines.append(f'{scheme}        {lb:<5}  {T:<4}  {kfb:<5}  {exact}   TWA {f_twa:.4f}')
        print(lines[-1], flush=True)
    open('exact_n100.txt', 'w').write('\n'.join(lines) + '\n')


def table_exact_scatter():
    """Captions of Tables II and IV.
    How large is the statistical error of the exact numbers for N = 30?  The exact quantum trajectories are
    repeated with several seeds and the scatter over the seeds (sample standard deviation) is printed: for the
    parameters of Fig. 2 and Table II (400 trajectories, seeds 0-3) and for five rows of Table IV
    (300 trajectories, seeds 0-4).  Friction feedback, kfb = 0.1, steady state t > 24."""
    lines = []
    def scatter(label, scheme, lb, T, n_periods, n_traj, seeds):
        fs, Vs = [], []
        for seed in seeds:
            t, E, f, V = quantum_trajectories(scheme, lb, T, 0.1, n_periods, n_traj, seed, 30, 'friction')
            fs.append(f[t > 24].mean()); Vs.append(V[t > 24].mean())
        lines.append(f'{label}  f = ' + ' '.join(f'{x:.3f}' for x in fs) + f'  (scatter {np.std(fs, ddof=1):.4f});   VarJz = '
                     + ' '.join(f'{x:.1f}' for x in Vs) + f'  (scatter {np.std(Vs, ddof=1):.1f}, {100*np.std(Vs, ddof=1)/np.mean(Vs):.0f}%)')
        print(lines[-1], flush=True)
    for scheme in 'AB':
        scatter(f'Fig. 2,   {scheme}, lb = 0.19, T = 0.8, 400 trajectories:', scheme, 0.19, 0.8, 40, 400, range(4))
    for scheme, lb in [('A', 0.19), ('A', 0.38), ('A', 1.08), ('B', 0.38), ('B', 1.08)]:
        scatter(f'Table IV, {scheme}, lb = {lb:<4}, T = 0.4, 300 trajectories:', scheme, lb, 0.4, 80, 300, range(5))
    open('exact_scatter.txt', 'w').write('\n'.join(lines) + '\n')


def table_n_scaling():
    """Table IX: atom number.  Each scheme at its friction optimum (found at N = 100) for N = 100, 300, 1000:
    with every other parameter fixed; with only the gain scaled, kfb*100/N (keeps the loop gain N kappa kfb T);
    with only the interaction scaled, chi*100/N (keeps Lambda = chi N / 2 kappa); and with both scaled."""
    opt = {'A': (0.18, 0.48, 0.096), 'B': (0.24, 0.46, 0.10)}
    lines = ['N      scheme   fixed    kfb scaled   chi scaled   both scaled   Lambda (fixed)   loop gain (fixed)']
    print(lines[0])
    for N_val in [100.0, 300.0, 1000.0]:
        for scheme, (lb, T, kfb) in opt.items():
            s = 100.0/N_val
            f = [steady_state_fraction(scheme, lb, T, kfb, N=N_val),
                 steady_state_fraction(scheme, lb, T, kfb*s, N=N_val),
                 steady_state_fraction(scheme, lb, T, kfb, N=N_val, chi=chi*s),
                 steady_state_fraction(scheme, lb, T, kfb*s, N=N_val, chi=chi*s)]
            lines.append(f'{N_val:<6.0f} {scheme}        ' + '    '.join(f'{v:.4f}' for v in f) +
                         f'       {chi*N_val/(2*kappa):5.1f}            {N_val*kappa*kfb*T:.2f}')
            print(lines[-1], flush=True)
    open('n_scaling.txt', 'w').write('\n'.join(lines) + '\n')


def table_noise_budget(T=0.4, kfb=0.1, n_groups=20):
    """Table V: which noise limits each scheme?  The row T = 0.4, kfb = 0.1 of the scan with the two noises of
    the pulse switched off one at a time: the shot noise in the measurement result (which the controller turns
    into a wrong torque: feedback back-action), or the kick on the atoms (measurement back-action).
    In brackets: statistical error of the last digit, from groups of trajectories."""
    def f_with_error(scheme, lb, **kw):
        t, rec, groups = run(scheme, lb, T, kfb, round(30.0/T), n_groups=n_groups, **kw)
        late = t > 20
        return rec[late, 4].mean(), group_error(groups['record'][late].mean(axis=0))
    lines = [f'T = {T}, kfb = {kfb}, 1000 trajectories, average over t = 20-30; (n) = statistical error of the last digit',
             'scheme  lb     both noises   no shot noise   no kicks']
    print('\n'.join(lines))
    for scheme in 'AB':
        for lb in [0.06, 0.09, 0.14, 0.19, 0.27, 0.38, 0.54, 1.08]:
            cells = [f_with_error(scheme, lb), f_with_error(scheme, lb, shot_noise=False), f_with_error(scheme, lb, kicks=False)]
            lines.append(f'{scheme}       {lb:<5}  ' + '     '.join(f'{f:.4f}({round(1e4*e):.0f})' for f, e in cells))
            print(lines[-1], flush=True)
    open('noise_budget.txt', 'w').write('\n'.join(lines) + '\n')


def table_statistical_errors(n_groups=20):
    """Sec. III B and the errors in brackets.
    Statistical errors of the main numbers, from groups of trajectories (see group_error).  Every number is
    recomputed with the trajectories and seeds used in the paper, so the central values are the published ones and
    each now gets an error.  A difference between two runs is taken group by group: with the same seed, group g holds
    the same trajectory numbers in both runs (common random numbers), so the difference has its own, smaller error.
    Parts 1 and 2 check the method against the scatter of independent runs (different seeds)."""
    lines = [f'statistical errors: every run split into {n_groups} groups of trajectories; '
             f'error = (standard deviation of the group values)/sqrt(number of groups)']

    def say(s=''):
        lines.append(s)
        print(s, flush=True)

    # 1. does the group error agree with the scatter between independent seeds?  (the point of Appendix A)
    #    and does it depend on the number of groups?  (averaged over the 32 runs; a single estimate from G groups
    #    is itself uncertain by about 1/sqrt(2(G-1)), 16% for G = 20)
    say()
    say('1. check at lb = 0.19, T = 0.4, kfb = 0.1, 1000 trajectories, t = 20-30, 32 independent seeds (0..31)')
    for G in [10, 20, 50]:
        f, err, groups = {'A': [], 'B': []}, {'A': [], 'B': []}, {'A': [], 'B': []}
        for scheme in 'AB':
            for seed in range(32):
                fs, e, gv = steady_state_groups(scheme, 0.19, 0.4, 0.1, n_traj=1000, seeds=(seed,), n_groups=G)
                f[scheme].append(fs)
                err[scheme].append(e)
                groups[scheme].append(gv)
        diff = np.array(f['B']) - np.array(f['A'])
        diff_err = [group_error(gb - ga) for ga, gb in zip(groups['A'], groups['B'])]
        # f of a small group is a nonlinear function of averages and comes out slightly high (bias ~ 1/group size)
        bias = np.mean([gv.mean() for gv in groups['A']]) - np.mean(f['A'])
        if G == 10:
            say(f'   scatter of f over the 32 seeds:   A {np.std(f["A"], ddof=1):.4f}   B {np.std(f["B"], ddof=1):.4f}   '
                f'B - A (same seed) {np.std(diff, ddof=1):.4f}')
        say(f'   group error of one run, G = {G:2d}: A {np.mean(err["A"]):.4f}   B {np.mean(err["B"]):.4f}   '
            f'B - A {np.mean(diff_err):.4f}   (mean over the 32 runs; A ranges from {np.min(err["A"]):.4f} to '
            f'{np.max(err["A"]):.4f});  mean of the group values minus f of all trajectories (A) {bias:+.5f}')

    # 2. the same check near f = 1: scheme B, decaying gain, stopped at the best moment (Table VI), 8 seeds
    say()
    say('2. check near f = 1: B, delta = T, decaying gain, f at the stop (Table VI), 4000 trajectories, seeds 21..28')
    f_stop, err = [], []
    for seed in range(21, 29):
        r = stop_and_hold('B', 0.2, 0.4, 0.1, 10, 100.0, 50.0, n_groups=n_groups, gain_tau=50.0, n_traj=4000, seed=seed)
        f_stop.append(r[0])
        err.append(group_error(r[5]))
    say(f'   scatter of f over the 8 seeds {np.std(f_stop, ddof=1):.4f};   group error of one run {np.mean(err):.4f} '
        f'(from {np.min(err):.4f} to {np.max(err):.4f})')

    # 3. friction optima (Sec. IV E, Table VIII): 4000 trajectories x seeds 11, 12, 13, t = 20-30
    say()
    say('3. friction optima: 4000 trajectories x seeds 11, 12, 13, average over t = 20-30')
    opt = {'A': (0.18, 0.48, 0.096), 'B': (0.24, 0.46, 0.10)}
    res = {}
    for scheme in 'AB':
        res[scheme] = steady_state_groups(scheme, *opt[scheme], n_groups=n_groups)
        say(f'   {scheme} at (lb, T, kfb) = {opt[scheme]}: f = {res[scheme][0]:.4f} +- {res[scheme][1]:.4f}')
    say(f'   A - B = {res["A"][0] - res["B"][0]:+.4f} +- {group_error(res["A"][2] - res["B"][2]):.4f}')

    # 4. Kalman + LQR (Table VII): 2000 trajectories, seed 11, t = 150-200
    say()
    say('4. Table VII: 2000 trajectories, seed 11, average over t = 150-200')
    cases = {'A friction opt': ('A', 0.18, 0.48, 0.096, 10, 30.0), 'A filter opt': ('A', 0.092, 1.55, 0.085, 6.1, 28.0),
             'B friction opt': ('B', 0.24, 0.46, 0.10, 1, 30.0), 'B filter opt': ('B', 0.112, 0.67, 0.133, 0.52, 52.0)}
    kal = {}
    for name, (scheme, lb, T, kfb, wproc, t_switch) in cases.items():
        for ctrl in ['friction', 'kalman']:
            kal[(name, ctrl)] = steady_state_groups(scheme, lb, T, kfb, t_max=200.0, t_avg=150.0, n_traj=2000,
                                                    seeds=(11,), n_groups=n_groups, controller=ctrl, wproc=wproc,
                                                    t_switch=t_switch)
            say(f'   {name:15s} {ctrl:8s}: f = {kal[(name, ctrl)][0]:.4f} +- {kal[(name, ctrl)][1]:.4f}')
    fa, fb = kal[('A filter opt', 'kalman')], kal[('B filter opt', 'kalman')]
    say(f'   filter optima with the filter: A - B = {fa[0] - fb[0]:+.4f} +- {group_error(fa[2] - fb[2]):.4f}')
    say('   the same filter optima as confirmed for Table VIII: 2000 trajectories x seeds 21, 22, t = 150-200')
    for name in ['A filter opt', 'B filter opt']:
        scheme, lb, T, kfb, wproc, t_switch = cases[name]
        f, e, _ = steady_state_groups(scheme, lb, T, kfb, t_max=200.0, t_avg=150.0, n_traj=2000, seeds=(21, 22),
                                      n_groups=n_groups, controller='kalman', wproc=wproc, t_switch=t_switch)
        say(f'   {name:15s} kalman  : f = {f:.4f} +- {e:.4f}')

    # 5. stopping at the best moment within t = 100 (Table VI): 4000 trajectories x seeds 21, 22, 23
    say()
    say('5. Table VI: f at the stop and its mean over the 50 time units after it; 4000 trajectories x seeds 21, 22, 23')
    rows = [('A', 1.0, None, 0.112, 0.7, 0.046, 5), ('A', 1.0, 50.0, 0.0717, 0.6, 0.115, 5),          # moment 5: 0.6 T
            ('B', 1.0, None, 0.4491, 0.2, 0.04, 10), ('B', 1.0, 50.0, 0.2, 0.4, 0.1, 10),            # 10: after 2nd pass
            ('B', 0.75, None, 0.506, 0.2, 0.046, 20), ('B', 0.75, 50.0, 0.2834, 0.4, 0.115, 20),     # 20: end of period
            ('B', 0.5, None, 0.5687, 0.25, 0.04, 10), ('B', 0.5, 50.0, 0.401, 0.4, 0.115, 10)]       # 10: end of period
    stop = {}
    for scheme, frac, tau, lb, T, kfb, i in rows:
        f_stop, held, g_stop, g_held = [], [], [], []
        for seed in (21, 22, 23):
            r = stop_and_hold(scheme, lb, T, kfb, i, 100.0, 50.0, n_groups=n_groups, delta_frac=frac, gain_tau=tau,
                              n_traj=4000, seed=seed)
            f_stop.append(r[0])
            held.append(r[4].mean())
            g_stop.append(r[5])
            g_held.append(r[6])
        g_stop, g_held = np.concatenate(g_stop), np.concatenate(g_held)
        key = (scheme, frac, 'constant' if tau is None else 'decaying')
        stop[key] = (np.mean(f_stop), group_error(g_stop), g_stop)
        say(f'   {scheme} delta/T = {frac:<4} {key[2]:9s}: f(stop) = {np.mean(f_stop):.4f} +- {group_error(g_stop):.4f}'
            f'   mean after = {np.mean(held):.4f} +- {group_error(g_held):.4f}')
    for mode in ['constant', 'decaying']:
        for a, b in [(('B', 1.0, mode), ('A', 1.0, mode)), (('B', 0.75, mode), ('B', 1.0, mode)),
                     (('B', 0.5, mode), ('B', 1.0, mode))]:
            d = stop[a][0] - stop[b][0]
            say(f'   {mode:9s}: {a[0]} (delta/T = {a[1]}) minus {b[0]} (delta/T = {b[1]}) = {d:+.4f} '
                f'+- {group_error(stop[a][2] - stop[b][2]):.4f}')

    # 6. intensity noise with the filter (Sec. IV I): best grid points, 1000 trajectories, seed 11, t > 112.5
    say()
    say('6. intensity noise with the filter: best grid points, 1000 trajectories, seed 11, average over t > 112.5')
    settings = {'A': (0.085, 6.1, 28.0), 'B': (0.133, 0.52, 52.0)}                    # kfb, wproc, t_switch
    best = {0.0: {'A': (1.55, 0.07), 'B': (1.0, 0.1)}, 3e-4: {'A': (1.55, 0.05), 'B': (0.67, 0.1)},
            1e-3: {'A': (1.55, 0.03), 'B': (0.67, 0.07)}}                              # (T, lb) from kalman_rin.txt
    for eps, points in best.items():
        got = {}
        for scheme in 'AB':
            T, lb = points[scheme]
            kfb, wproc, t_sw = settings[scheme]
            got[scheme] = steady_state_groups(scheme, lb, T, kfb, t_max=150.0, t_avg=112.5, n_traj=1000, seeds=(11,),
                                              n_groups=n_groups, eps_rin=eps, controller='kalman', wproc=wproc,
                                              t_switch=t_sw)
        say(f'   eps = {eps:<6g}: A = {got["A"][0]:.4f} +- {got["A"][1]:.4f}   B = {got["B"][0]:.4f} +- {got["B"][1]:.4f}'
            f'   B - A = {got["B"][0] - got["A"][0]:+.4f} +- {group_error(got["B"][2] - got["A"][2]):.4f}')

    # 7. a typical point of the scans (heat map): T = 0.4, kfb = 0.1, 1000 trajectories, seed 0, t = 20-30
    say()
    say('7. typical scan points: T = 0.4, kfb = 0.1, 1000 trajectories, seed 0, average over t = 20-30')
    for lb in [0.06, 0.14, 0.27, 0.54]:
        a = steady_state_groups('A', lb, 0.4, 0.1, n_traj=1000, seeds=(0,), n_groups=n_groups)
        b = steady_state_groups('B', lb, 0.4, 0.1, n_traj=1000, seeds=(0,), n_groups=n_groups)
        say(f'   lb = {lb:<5}: A = {a[0]:.4f} +- {a[1]:.4f}   B = {b[0]:.4f} +- {b[1]:.4f}'
            f'   B - A = {b[0] - a[0]:+.4f} +- {group_error(b[2] - a[2]):.4f}')
    open('statistical_errors.txt', 'w').write('\n'.join(lines) + '\n')


def _delay_row(args):
    """One row of the delay scan: f against lb for one scheme, delay, period and gain."""
    scheme, frac, T, kfb, LB_d, t_max, t_avg = args
    return [steady_state_fraction(scheme, lb, T, kfb, t_max=t_max, t_avg=t_avg, delta_frac=frac) for lb in LB_d]


def delay_scan(fine=True, workers=2, t_max=40.0, t_avg=25.0):
    """Sec. IV H, delay: scheme B with a delay shorter than the period, friction feedback.  For each delay delta/T the
    steady state is computed on a grid of (lb, T, kfb); the torque is -kfb*reading/delta, so kfb is the
    same velocity gain for every delay.  Scheme A on the same grid for comparison.  The best point of each
    case is then re-run with 4000 trajectories and three seeds.
      fine=False  the quick grid (6 x 3 x 9 points, about 10 min)
      fine=True   the fine grid (10 x 6 x 14 points, 8 delays, about 1-2 h with 2 workers)
      workers     number of processes (set to the number of cores of the computer)"""
    if fine:
        FRACS = [1.0, 0.75, 0.5, 0.4, 0.25, 0.2, 0.1, 0.05]
        LB_d = list(np.round(np.geomspace(0.1, 2.0, 14), 3))
        T_d = [0.2, 0.3, 0.4, 0.6, 0.8, 1.2]
        K_d = [0.005, 0.01, 0.02, 0.035, 0.05, 0.07, 0.1, 0.14, 0.2, 0.3]
    else:
        FRACS = [1.0, 0.5, 0.25, 0.1, 0.05]
        LB_d = [0.12, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0]
        T_d = [0.2, 0.4, 0.8]
        K_d = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2]
    cases = [('A', 1.0)] + [('B', f) for f in FRACS]
    jobs = [(scheme, frac, T, kfb, LB_d, t_max, t_avg) for scheme, frac in cases for T in T_d for kfb in K_d]
    print(f'{len(jobs)} rows of {len(LB_d)} points (runs that blow up give NaN and are skipped)', flush=True)
    rows = _pool_map(_delay_row, jobs, 4, 'delay_row', workers)

    lines = [f'grid: lb = {[float(v) for v in LB_d]}, T = {T_d}, kfb = {K_d}; 1000 trajectories, '
             f'average over t = {t_avg:g}-{t_max:g}']
    tables, best = {}, {}
    n = 0
    for scheme, frac in cases:
        table = np.zeros((len(T_d), len(K_d), len(LB_d)))
        for iT, T in enumerate(T_d):
            for ik, kfb in enumerate(K_d):
                table[iT, ik] = rows[n]; n += 1
                lines.append(f'{scheme} delta/T = {frac:<5} T = {T:<4} kfb = {kfb:<6} ' + ' '.join(f'{v:.4f}' for v in table[iT, ik]))
        tables[(scheme, frac)] = table
        iT, ik, il = np.unravel_index(np.nanargmax(table), table.shape)
        best[(scheme, frac)] = (T_d[iT], K_d[ik], LB_d[il], iT, ik)
    # confirm each best point with 4000 trajectories and three seeds
    lines.append('')
    lines.append('best point of each case, re-run with 4000 trajectories and seeds 1, 2, 3:')
    confirmed = {}
    for scheme, frac in cases:
        T, kfb, lb, iT, ik = best[(scheme, frac)]
        f = [steady_state_fraction(scheme, lb, T, kfb, t_max=t_max, t_avg=t_avg, delta_frac=frac,
                                   n_traj=4000, seed=s) for s in (1, 2, 3)]
        confirmed[(scheme, frac)] = (np.mean(f), np.std(f, ddof=1))
        lines.append(f'{scheme} delta/T = {frac:<5}: f = {np.mean(f):.4f} +- {np.std(f, ddof=1):.4f}   '
                     f'(grid value {np.nanmax(tables[(scheme, frac)]):.4f}) at T = {T}, kfb = {kfb}, lb = {lb}')
        print(lines[-1], flush=True)
    open('delay_scan.txt', 'w').write('\n'.join(lines) + '\n')

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    reds = plt.get_cmap('autumn')(np.linspace(0.0, 0.85, len(FRACS)))
    for scheme, frac in cases:
        T, kfb, lb, iT, ik = best[(scheme, frac)]
        f = tables[(scheme, frac)][iT, ik]
        if scheme == 'A':
            ax[0].semilogx(LB_d, f, 'k--', marker='s', ms=3, label=f'A (T = {T}, $k_{{fb}}$ = {kfb})')
        else:
            ax[0].semilogx(LB_d, f, 'o-', ms=3, color=reds[FRACS.index(frac)],
                           label=f'B, $\\delta/T$ = {frac} (T = {T}, $k_{{fb}}$ = {kfb})')
    ax[0].set(xlabel=r'$\lambda\beta_0$', ylabel=r'steady-state $f_{\rm frac}$', ylim=(0.6, 1.0))
    ax[0].axvspan(0.5, max(LB_d), color='0.9', zorder=0)
    ax[0].text(0.52, 0.61, r'TWA unreliable ($\Delta J_z<1$)', fontsize=7)
    ax[0].set_title('(a) best (T, $k_{fb}$) for each delay', fontsize=10); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=6)
    m = [confirmed[('B', f)][0] for f in FRACS]; e = [confirmed[('B', f)][1] for f in FRACS]
    ax[1].errorbar(FRACS, m, yerr=e, fmt='o-', color=colour['B'], capsize=3, label='scheme B')
    fa, ea = confirmed[('A', 1.0)]
    ax[1].axhspan(fa - ea, fa + ea, color='0.85'); ax[1].axhline(fa, color='k', ls='--', label='scheme A')
    ax[1].set_xscale('log')
    ax[1].set(xlabel=r'delay $\delta/T$', ylabel=r'best $f_{\rm frac}$ (4000 trajectories, 3 seeds)')
    ax[1].set_title('(b) best value against the delay', fontsize=10); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig('delay_scan.png', dpi=150); show_now()


def _peak_row(args):
    """One row of the peak scan: the peak of the steady-state cycle against lb."""
    scheme, frac, T, kfb, LB_p, t_max, t_avg = args
    return [peak_fraction(scheme, lb, T, kfb, t_max=t_max, t_avg=t_avg, delta_frac=frac)[:2] for lb in LB_p]


def peak_scan(workers=2, t_max=90.0, t_avg=50.0, t_confirm=150.0, t_avg_confirm=80.0):
    """Sec. IV F, first search.
    Friction feedback, judged by the PEAK of the steady-state cycle: the condensate fraction kept if light
    and feedback are stopped at the best moment of the period (scheme B: just after the second pass has undone
    the kick).  Scheme A, and scheme B for several delays delta/T, each on a grid of (lb, T, kfb).
    The best point of each case is confirmed with 4000 trajectories and seeds 1, 2, 3, run to t_confirm and read
    at the same moment of the cycle (no new maximum is taken, so the confirmed value is not biased upward)."""
    FRACS = [1.0, 0.75, 0.5, 0.4, 0.25, 0.2, 0.1]
    LB_p = [float(v) for v in np.round(np.geomspace(0.08, 1.6, 14), 3)]
    T_p = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8]
    K_p = [0.02, 0.035, 0.05, 0.07, 0.1, 0.14, 0.2, 0.3]
    cases = [('A', 1.0)] + [('B', f) for f in FRACS]
    jobs = [(scheme, frac, T, kfb, LB_p, t_max, t_avg) for scheme, frac in cases for T in T_p for kfb in K_p]
    print(f'{len(jobs)} rows of {len(LB_p)} points', flush=True)
    rows = _pool_map(_peak_row, jobs, 4, 'peak_row', workers)

    lines = [f'peak of the steady-state cycle; grid lb = {LB_p}, T = {T_p}, kfb = {K_p};',
             f'1000 trajectories, peaks averaged over t = {t_avg:g}-{t_max:g}']
    tables, where, best = {}, {}, {}
    n = 0
    for scheme, frac in cases:
        table = np.full((len(T_p), len(K_p), len(LB_p)), np.nan)
        moment = np.zeros(table.shape, int)
        for iT, T in enumerate(T_p):
            for ik, kfb in enumerate(K_p):
                for il, (fp, i) in enumerate(rows[n]):
                    table[iT, ik, il], moment[iT, ik, il] = fp, i
                n += 1
                lines.append(f'{scheme} delta/T = {frac:<5} T = {T:<4} kfb = {kfb:<6} ' + ' '.join(f'{v:.4f}' for v in table[iT, ik]))
        tables[(scheme, frac)] = table
        iT, ik, il = np.unravel_index(np.nanargmax(table), table.shape)
        best[(scheme, frac)] = (T_p[iT], K_p[ik], LB_p[il], int(moment[iT, ik, il]), iT, ik)

    lines += ['', f'best point of each case, confirmed with 4000 trajectories, seeds 1, 2, 3, peaks averaged over t = {t_avg_confirm:g}-{t_confirm:g}:']
    confirmed = {}
    for scheme, frac in cases:
        T, kfb, lb, i, iT, ik = best[(scheme, frac)]
        vals = []
        for seed in (1, 2, 3):
            profile, phase_t = peak_profile(scheme, lb, T, kfb, t_confirm, t_avg_confirm, delta_frac=frac,
                                            n_traj=4000, seed=seed)
            vals.append(profile[i])
        confirmed[(scheme, frac)] = (np.mean(vals), np.std(vals, ddof=1), phase_t[i]/T)
        lines.append(f'{scheme} delta/T = {frac:<5}: peak f = {np.mean(vals):.4f} +- {np.std(vals, ddof=1):.4f} '
                     f'(grid {np.nanmax(tables[(scheme, frac)]):.4f}) at T = {T}, kfb = {kfb}, lb = {lb}, '
                     f'moment {phase_t[i]/T:.2f} T after the start of the period')
        print(lines[-1], flush=True)
    open('peak_scan.txt', 'w').write('\n'.join(lines) + '\n')

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    reds = plt.get_cmap('autumn')(np.linspace(0.0, 0.85, len(FRACS)))
    for scheme, frac in cases:
        T, kfb, lb, i, iT, ik = best[(scheme, frac)]
        f = tables[(scheme, frac)][iT, ik]
        if scheme == 'A':
            ax[0].semilogx(LB_p, f, 'k--', marker='s', ms=3, label=f'A (T = {T}, $k_{{fb}}$ = {kfb})')
        else:
            ax[0].semilogx(LB_p, f, 'o-', ms=3, color=reds[FRACS.index(frac)],
                           label=f'B, $\\delta/T$ = {frac} (T = {T}, $k_{{fb}}$ = {kfb})')
    ax[0].set(xlabel=r'$\lambda\beta_0$', ylabel=r'peak $f_{\rm frac}$ of the cycle', ylim=(0.85, 1.0))
    ax[0].axvspan(0.5, max(LB_p), color='0.9', zorder=0)
    ax[0].text(0.52, 0.855, r'TWA unreliable ($\Delta J_z<1$)', fontsize=7)
    ax[0].set_title('(a) best (T, $k_{fb}$) for each case', fontsize=10); ax[0].grid(alpha=0.3); ax[0].legend(fontsize=6)
    m = [confirmed[('B', f)][0] for f in FRACS]; e = [confirmed[('B', f)][1] for f in FRACS]
    ax[1].errorbar(FRACS, m, yerr=e, fmt='o-', color=colour['B'], capsize=3, label='scheme B')
    fa, ea, _ = confirmed[('A', 1.0)]
    ax[1].axhspan(fa - ea, fa + ea, color='0.85'); ax[1].axhline(fa, color='k', ls='--', label='scheme A')
    ax[1].set_xscale('log')
    ax[1].set(xlabel=r'delay $\delta/T$', ylabel=r'peak $f_{\rm frac}$ (4000 trajectories, 3 seeds)')
    ax[1].set_title('(b) best peak against the delay', fontsize=10); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=8)
    # the cycle at the best point of scheme A and of the best scheme-B case
    bestB = max(FRACS, key=lambda f: confirmed[('B', f)][0])
    for scheme, frac, ls, c in [('A', 1.0, '--', 'k'), ('B', bestB, '-', colour['B'])]:
        T, kfb, lb, i, iT, ik = best[(scheme, frac)]
        profile, phase_t = peak_profile(scheme, lb, T, kfb, t_confirm, t_avg_confirm, delta_frac=frac, n_traj=4000, seed=1)
        ax[2].plot(phase_t/T, profile, ls=ls, marker='.', color=c,
                   label=f'{scheme}' + ('' if scheme == 'A' else f', $\\delta/T$ = {frac}'))
        ax[2].plot(phase_t[i]/T, profile[i], 'o', mfc='none', ms=10, color='k' if scheme == 'A' else colour['B'])
    ax[2].set(xlabel='moment in the period / T', ylabel=r'$f_{\rm frac}$ (steady state)')
    ax[2].set_title('(c) one period of the steady state; circle = peak', fontsize=10); ax[2].grid(alpha=0.3); ax[2].legend(fontsize=8)
    fig.tight_layout(); fig.savefig('peak_scan.png', dpi=150); show_now()


def _refine_point(args):
    """One long run: the peak height averaged over t_avg-t_max, and its drift (last window - previous window)."""
    scheme, frac, lb, T, kfb, t_max, t_avg = args
    t, rec, f_phase, phase_t = run(scheme, lb, T, kfb, round(t_max/T), 1000, 1, delta_frac=frac, return_phase=True)
    late = f_phase[t > t_avg]
    if not np.all(np.isfinite(late)):
        return np.nan, -1, np.nan
    i = int(np.argmax(late.mean(0)))
    earlier = f_phase[(t > 0.6*t_avg) & (t <= t_avg), i].mean()
    return late[:, i].mean(), i, late[:, i].mean() - earlier


def peak_refine(workers=2, t_max=500.0, t_avg=300.0):
    """Sec. IV F, second stage of the peak search (the values after t = 500).
    The grid of peak_scan stops at t = 90, where points with a small gain
    are still cooling, so it is biased towards large gains.  Here each case gets a local grid around its grid
    optimum, with smaller gains included, and every run goes to t_max = 500 (peaks averaged over t = 300-500).
    'drift' is the change of the peak height between t = 180-300 and t = 300-500; |drift| < 0.001 means converged.
    The best point of each case is confirmed with 4000 trajectories and seeds 1, 2, 3 (same moment of the cycle)."""
    centres = {('A', 1.0): (0.127, 0.6), ('B', 1.0): (0.506, 0.2), ('B', 0.75): (0.401, 0.3), ('B', 0.5): (0.506, 0.3)}
    T_near = {0.2: [0.1, 0.2, 0.3], 0.3: [0.2, 0.3, 0.4], 0.6: [0.4, 0.6, 0.8]}
    K_r = [0.015, 0.02, 0.025, 0.035, 0.05, 0.07]
    jobs = []
    for (scheme, frac), (lb0, T0) in centres.items():
        for lb in [round(lb0*0.8, 3), lb0, round(lb0*1.25, 3)]:
            for T in T_near[T0]:
                for kfb in K_r:
                    jobs.append((scheme, frac, lb, T, kfb, t_max, t_avg))
    print(f'{len(jobs)} long runs', flush=True)
    res = _pool_map(_refine_point, jobs, 2, 'refine_point', workers)
    lines = [f'local grids, runs to t = {t_max:g}, peaks averaged over t = {t_avg:g}-{t_max:g}; drift = change since t = {0.6*t_avg:g}-{t_avg:g}']
    for job, (f, i, drift) in zip(jobs, res):
        lines.append(f'{job[0]} delta/T = {job[1]:<5} lb = {job[2]:<6} T = {job[3]:<4} kfb = {job[4]:<6} peak = {f:.4f}  drift = {drift:+.4f}')
    lines += ['', 'best point of each case (4000 trajectories, seeds 1, 2, 3, read at the same moment):']
    summary = {}
    for (scheme, frac) in centres:
        rows = [(f, i, d, job) for job, (f, i, d) in zip(jobs, res) if job[0] == scheme and job[1] == frac and np.isfinite(f)]
        f, i, d, job = max(rows, key=lambda r: r[0])
        _, _, lb, T, kfb, _, _ = job
        vals = []
        for seed in (1, 2, 3):
            profile, phase_t = peak_profile(scheme, lb, T, kfb, t_max, t_avg, delta_frac=frac, n_traj=4000, seed=seed)
            vals.append(profile[i])
        edge = ' (gain at the edge of the grid)' if kfb == min(K_r) else ''
        summary[(scheme, frac)] = (np.mean(vals), np.std(vals, ddof=1), lb, T, kfb, phase_t[i]/T, d)
        lines.append(f'{scheme} delta/T = {frac:<5}: peak f = {np.mean(vals):.4f} +- {np.std(vals, ddof=1):.4f} at lb = {lb}, T = {T}, '
                     f'kfb = {kfb}, moment {phase_t[i]/T:.2f} T; drift {d:+.4f}{edge}')
        print(lines[-1], flush=True)
    open('peak_refine.txt', 'w').write('\n'.join(lines) + '\n')
    return summary


def exact_peak_check(cases, t_max=60.0, t_avg=40.0, n_traj=200, n_sub_exact=4):
    """TWA against exact quantum trajectories (N = 100, Dicke basis) for the PEAK of the cycle, like for like:
    same parameters, same time window t_avg-t_max (not necessarily the converged steady state), read at the
    moment of the cycle where TWA has its peak.  cases: list of (scheme, delta_frac, lb, T, kfb)."""
    lines = [f'peak of the cycle, averaged over t = {t_avg:g}-{t_max:g}; exact: {n_traj} quantum trajectories, TWA: 4000 trajectories']
    for scheme, frac, lb, T, kfb in cases:
        prof_twa, phase_t = peak_profile(scheme, lb, T, kfb, t_max, t_avg, delta_frac=frac, n_traj=4000, seed=1)
        i = int(np.nanargmax(prof_twa))
        out = quantum_trajectories(scheme, lb, T, kfb, round(t_max/T), n_traj=n_traj, seed=3, N_small=100,
                                   n_sub_exact=n_sub_exact, delta_frac=frac, return_phase=True)
        f_phase, phase_e = out[4], out[5]
        t_per = np.arange(1, f_phase.shape[0] + 1)*T
        prof_ex = f_phase[t_per > t_avg].mean(0)
        # the same moment in the exact cycle: the pulse instant if TWA peaks there, otherwise the nearest sub-step
        pulse_twa = (len(phase_t) - 1) if not (scheme == 'B' and frac < 1.0) else int(round(frac*(len(phase_t) - 1)))
        pulse_ex = (len(phase_e) - 1) if not (scheme == 'B' and frac < 1.0) else int(round(frac*n_sub_exact))
        if i == pulse_twa:
            i_e = pulse_ex
        else:
            others = [k for k in range(len(phase_e)) if k != pulse_ex]
            i_e = min(others, key=lambda k: abs(phase_e[k] - phase_t[i]))
        lines.append(f'{scheme} delta/T = {frac:<5} lb = {lb} T = {T} kfb = {kfb}:  TWA peak {prof_twa[i]:.4f}   '
                     f'exact at the same moment {prof_ex[i_e]:.4f}   exact own peak {np.nanmax(prof_ex):.4f}')
        print(lines[-1], flush=True)
    open('exact_peak_check.txt', 'w').write('\n'.join(lines) + '\n')


# ---------------------------------------------------------------------------
# Highest peak within a cooling-time budget
# Without a time limit there is no best point: a smaller gain injects less feedback noise and ends higher,
# but cools more slowly.  So the question is: starting hot, cooling for at most t_end, and stopping the
# machine at the best moment, how high can f get, and with which parameters?
# ---------------------------------------------------------------------------
def budget_profile(scheme, lb, T, kfb, t_end=100.0, window=4.0, **kw):
    """Cool from the hot start; the machine may be stopped at any moment t_stop = k*T + phase_t[i] <= t_end.
    Returns
      profile[i]  f at moment i of the period, averaged over the periods with t_end - window < t_stop <= t_end
                  (a few periods, to beat the noise; f is still rising slightly, so this is a little low)
      last[i]     f at moment i in the last period that reaches it by t_end
      t_last[i]   that stopping time
      phase_t     the moments (time after the start of the period)"""
    n_periods = int(np.ceil(t_end/T - 1e-9))
    t, rec, f_phase, phase_t = run(scheme, lb, T, kfb, n_periods, return_phase=True, **kw)
    t_stop = np.arange(n_periods)[:, None]*T + phase_t[None, :]
    ok = t_stop <= t_end + 1e-9
    near = ok & (t_stop > t_end - window)
    profile = np.where(near, f_phase, 0.0).sum(0)/near.sum(0)
    k_last = ok.sum(0) - 1                     # ok is True for k = 0 .. k_last, so this is the last period
    cols = np.arange(len(phase_t))
    if not np.all(np.isfinite(f_phase[ok])):
        profile[:] = np.nan
    return profile, f_phase[k_last, cols], t_stop[k_last, cols], phase_t


def stop_and_hold(scheme, lb, T, kfb, i, t_end=100.0, t_free=50.0, n_groups=None, **kw):
    """Cool, stop the machine at moment i of the last period that reaches it by t_end, then let the atoms
    evolve freely for t_free.  Returns f at the stop, the stopping time, and (t, f) along the whole run.
    With n_groups, also returns f at the stop and the mean of f after it for each group of trajectories."""
    n_periods = int(np.ceil(t_end/T - 1e-9))
    phase_t = run(scheme, lb, T, kfb, 1, return_phase=True, **dict(kw, n_traj=2))[3]
    n_stop = int(np.floor((t_end - phase_t[i])/T + 1e-9)) + 1
    n_stop = min(n_stop, n_periods)
    out = run(scheme, lb, T, kfb, n_stop, return_phase=True, stop_index=i, t_free=t_free, n_groups=n_groups, **kw)
    t, rec, f_phase, phase_t, t_free_grid, f_free = out[:6]
    t_stop = (n_stop - 1)*T + phase_t[i]
    t_curve = np.concatenate([np.arange(n_stop)*T + phase_t[i], t_stop + t_free_grid[1:]])
    f_curve = np.concatenate([f_phase[:, i], f_free[1:]])
    if n_groups is not None:
        groups = out[6]
        return f_phase[-1, i], t_stop, t_curve, f_curve, f_free, groups['phase'][-1, i], groups['free'].mean(axis=0)
    return f_phase[-1, i], t_stop, t_curve, f_curve, f_free


def _budget_row(args):
    """One row of the budget grid: the best moment of the final cycle against lb (seed 1, 1000 trajectories)."""
    scheme, frac, tau, T, kfb, LB, t_end, window = args
    out = []
    for lb in LB:
        profile = budget_profile(scheme, lb, T, kfb, t_end, window, delta_frac=frac, gain_tau=tau, seed=1)[0]
        if np.any(np.isfinite(profile)):
            i = int(np.nanargmax(profile))
            out.append((profile[i], i))
        else:
            out.append((np.nan, -1))
    return out


def _budget_point(args):
    """One point of the local grid (seed 2, 2000 trajectories): best moment and the final-window peak."""
    scheme, frac, tau, lb, T, kfb, t_end, window = args
    profile = budget_profile(scheme, lb, T, kfb, t_end, window, delta_frac=frac, gain_tau=tau, n_traj=2000, seed=2)[0]
    if not np.any(np.isfinite(profile)):
        return np.nan, -1
    i = int(np.nanargmax(profile))
    return profile[i], i


def _budget_confirm(args):
    """f at the stopping moment (last period by t_end), 4000 trajectories, one seed."""
    scheme, frac, tau, lb, T, kfb, i, t_end, window, seed = args
    _, last, t_last, phase_t = budget_profile(scheme, lb, T, kfb, t_end, window, delta_frac=frac, gain_tau=tau,
                                              n_traj=4000, seed=seed)
    return last[i], t_last[i], phase_t[i]


def _budget_report(args):
    """The final number: stop at moment i, 4000 trajectories, one fresh seed, then 50 time units of free evolution.
    The trajectories are split into 20 groups for the statistical error."""
    scheme, frac, tau, lb, T, kfb, i, t_end, seed = args
    return stop_and_hold(scheme, lb, T, kfb, i, t_end, 50.0, n_groups=20, delta_frac=frac, gain_tau=tau,
                         n_traj=4000, seed=seed)


def _pool_map(fn, jobs, chunk, tag, workers):
    """Map fn over jobs with `workers` processes (in order), printing progress every 50 results."""
    # If the worker processes cannot start (this can happen when the file is run with F5 inside
    # Spyder's console on Windows or macOS), the same jobs are run one after another instead.
    # The seeds are fixed per job, so the numbers are the same either way; only slower.
    out = []
    if workers > 1:
        try:
            from concurrent.futures import ProcessPoolExecutor
            with ProcessPoolExecutor(workers) as pool:
                for r in pool.map(fn, jobs, chunksize=chunk):
                    out.append(r)
                    if len(out) % 50 == 0:
                        print(f'  {tag}: {len(out)}/{len(jobs)}', flush=True)
            return out
        except Exception as err:
            print(f'  {tag}: parallel run failed ({type(err).__name__}), running in one process', flush=True)
            out = []
    for job in jobs:
        out.append(fn(job))
        if len(out) % 50 == 0:
            print(f'  {tag}: {len(out)}/{len(jobs)}', flush=True)
    return out


def peak_budget(t_end=100.0, window=4.0, workers=2):
    """Fig. 9 and Table VI.
    Highest condensate fraction reachable from the hot start within the cooling time t_end, stopping the machine
    at the best moment of the period.  Scheme A, and scheme B with delta/T = 1, 0.75, 0.5; friction feedback with a
    constant gain, or with the gain kfb*exp(-2t/t_end) that decays in time (tau = t_end/2).
      stage 1  grid of (lb, T, kfb), 1000 trajectories, seed 1, peak of the final cycle averaged over the last
               `window` time units
      stage 2  local grid around the stage-1 optimum (lb x 1.12^(-1,0,1), T +- half a grid step,
               kfb x 1.15^(-1,0,1)), 2000 trajectories, seed 2
      stage 3  the three best stage-2 points, 4000 trajectories, seeds 11, 12, 13: f at the stopping moment
               itself (last period by t_end), at the moment fixed in stage 2 (no new maximum is taken)
      stage 4  the winner with fresh seeds 21, 22, 23 (4000 trajectories each); this is the number reported.
               Each run then continues for 50 time units with the light and the feedback off, to see what f does
               after the stop (it oscillates with half the Josephson period; see budget_final)."""
    tau = t_end/2
    modes = [('constant', None), ('decaying', tau)]
    cases = [('A', 1.0), ('B', 1.0), ('B', 0.75), ('B', 0.5)]
    LB = {'A': [0.05, 0.064, 0.08, 0.1, 0.127, 0.16, 0.2],
          'B': [0.1, 0.127, 0.16, 0.2, 0.253, 0.319, 0.401, 0.506, 0.637, 0.8]}
    TT = {('A', 1.0): [0.3, 0.4, 0.6, 0.8, 1.0, 1.3], ('B', 1.0): [0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0],
          ('B', 0.75): [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0], ('B', 0.5): [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0]}
    KK = {'constant': [0.02, 0.03, 0.04, 0.05, 0.07, 0.1], 'decaying': [0.05, 0.07, 0.1, 0.14, 0.2, 0.28, 0.4]}

    # stage 1
    jobs = [(scheme, frac, g_tau, T, kfb, LB[scheme], t_end, window)
            for scheme, frac in cases for mode, g_tau in modes for T in TT[(scheme, frac)] for kfb in KK[mode]]
    print(f'stage 1: {len(jobs)} rows of {len(LB["A"])} or {len(LB["B"])} points', flush=True)
    rows = _pool_map(_budget_row, jobs, 2, 'stage 1 rows', workers)
    lines = [f'cooling budget t_end = {t_end:g} from the hot start; peak of the final cycle (stop at the best moment).',
             f'decaying gain: kfb*exp(-t/{tau:g}).  Stage 1: 1000 trajectories, seed 1, peaks averaged over the last {window:g} time units.',
             f'lb grid: A {LB["A"]}, B {LB["B"]}', '']
    stage1 = {}
    n = 0
    for scheme, frac in cases:
        for mode, g_tau in modes:
            table = np.full((len(TT[(scheme, frac)]), len(KK[mode]), len(LB[scheme])), np.nan)
            moment = np.zeros(table.shape, int)
            for iT, T in enumerate(TT[(scheme, frac)]):
                for ik, kfb in enumerate(KK[mode]):
                    for il, (fp, i) in enumerate(rows[n]):
                        table[iT, ik, il], moment[iT, ik, il] = fp, i
                    n += 1
                    lines.append(f'{scheme} delta/T = {frac:<5}{mode:<9} T = {T:<5} kfb = {kfb:<5} ' + ' '.join(f'{v:.4f}' for v in table[iT, ik]))
            iT, ik, il = np.unravel_index(np.nanargmax(table), table.shape)
            edge = [name for name, j, size in [('T', iT, table.shape[0]), ('kfb', ik, table.shape[1]), ('lb', il, table.shape[2])]
                    if j in (0, size - 1)]
            stage1[(scheme, frac, mode)] = (LB[scheme][il], TT[(scheme, frac)][iT], KK[mode][ik], iT, edge)
    lines.append('')
    for key, (lb, T, kfb, iT, edge) in stage1.items():
        lines.append(f'stage-1 optimum {key[0]} delta/T = {key[1]:<5}{key[2]:<9}: lb = {lb}, T = {T}, kfb = {kfb}'
                     + (f'   (at the edge of the grid in {", ".join(edge)})' if edge else ''))
        print(lines[-1], flush=True)
    open('peak_budget.txt', 'w').write('\n'.join(lines) + '\n')          # stage 1 so far; rewritten at the end

    # stage 2
    jobs2, owner = [], []
    for (scheme, frac, mode), (lb0, T0, k0, iT, edge) in stage1.items():
        g_tau = dict(modes)[mode]
        Ts = TT[(scheme, frac)]
        step_lo = (Ts[iT] - Ts[iT - 1])/2 if iT > 0 else Ts[0]/2
        step_hi = (Ts[iT + 1] - Ts[iT])/2 if iT < len(Ts) - 1 else step_lo
        for lb in [lb0/1.12, lb0, lb0*1.12]:
            for T in [T0 - step_lo, T0, T0 + step_hi]:
                for kfb in [k0/1.15, k0, k0*1.15]:
                    jobs2.append((scheme, frac, g_tau, round(lb, 4), round(T, 4), round(kfb, 4), t_end, window))
                    owner.append((scheme, frac, mode))
    print(f'stage 2: {len(jobs2)} points', flush=True)
    res2 = _pool_map(_budget_point, jobs2, 1, 'stage 2 points', workers)
    lines += ['', 'stage 2: local grids, 2000 trajectories, seed 2']
    for job, (f, i) in zip(jobs2, res2):
        lines.append(f'{job[0]} delta/T = {job[1]:<5} tau = {str(job[2]):<5} lb = {job[3]:<7} T = {job[4]:<6} kfb = {job[5]:<7} peak = {f:.4f}  moment {i}')

    # stage 3
    keys = list(stage1)
    top = {}
    jobs3, owner3 = [], []
    for key in keys:
        cand = sorted([(f, i, job) for job, (f, i), o in zip(jobs2, res2, owner) if o == key and np.isfinite(f)],
                      key=lambda r: -r[0])[:3]
        top[key] = cand
        for f, i, job in cand:
            scheme, frac, g_tau, lb, T, kfb = job[:6]
            for seed in (11, 12, 13):
                jobs3.append((scheme, frac, g_tau, lb, T, kfb, i, t_end, window, seed))
                owner3.append((key, job[3:6], i))
    print(f'stage 3: {len(jobs3)} confirmation runs', flush=True)
    res3 = _pool_map(_budget_confirm, jobs3, 1, 'stage 3 runs', workers)
    lines += ['', 'stage 3: three best stage-2 points, f at the stopping moment, 4000 trajectories, seeds 11, 12, 13']
    winner = {}
    for key in keys:
        best = None
        for f2, i, job in top[key]:
            vals = [r[0] for r, o in zip(res3, owner3) if o == (key, job[3:6], i)]
            t_stop = [r[1] for r, o in zip(res3, owner3) if o == (key, job[3:6], i)][0]
            lines.append(f'{key[0]} delta/T = {key[1]:<5}{key[2]:<9} lb = {job[3]:<7} T = {job[4]:<6} kfb = {job[5]:<7} '
                         f'f(stop) = {np.mean(vals):.4f} +- {np.std(vals, ddof=1):.4f}  (stage 2: {f2:.4f}), t_stop = {t_stop:.2f}')
            if best is None or np.mean(vals) > best[0]:
                best = (np.mean(vals), i, job)
        winner[key] = best

    # stage 4 and the figure
    summary, lines4 = budget_final({key: (winner[key][1], winner[key][2][:6]) for key in keys}, t_end, workers)
    lines += lines4
    open('peak_budget.txt', 'w').write('\n'.join(lines) + '\n')
    budget_figure(summary, t_end)
    return summary


def budget_final(winners, t_end=100.0, workers=2):
    """Stage 4 of peak_budget: the final numbers.  winners: key -> (moment i, (scheme, frac, gain_tau, lb, T, kfb)).
    Each point is run with fresh seeds 21, 22, 23 (4000 trajectories each), stopped at moment i of the last period
    that reaches it by t_end, and followed for 50 time units with the light and the feedback off.
    Returns (summary, lines)."""
    keys = list(winners)
    jobs4, owner4 = [], []
    for key in keys:
        i, (scheme, frac, g_tau, lb, T, kfb) = winners[key]
        for seed in (21, 22, 23):
            jobs4.append((scheme, frac, g_tau, lb, T, kfb, i, t_end, seed))
            owner4.append(key)
    print(f'stage 4: {len(jobs4)} final runs', flush=True)
    res4 = _pool_map(_budget_report, jobs4, 1, 'stage 4 runs', workers)
    omega_J = 2*kappa*np.sqrt(1 + chi*N/(2*kappa))
    breathing = np.pi/omega_J                  # after the stop f oscillates with half the Josephson period
    lines = ['', f'stage 4: the best point of each case with fresh seeds 21, 22, 23 (4000 trajectories each).',
             'f(stop) = condensate fraction at the stopping moment.  After the stop (light and feedback off) f is not',
             f'constant: it oscillates with period pi/omega_J = {breathing:.2f}.  "after" gives its mean over the next 50',
             'time units [min, max], and its highest value within the first oscillation and when that comes.',
             '+- : statistical error of the mean of the three seeds; for f(stop) and the mean after the stop from 60 groups',
             'of 200 trajectories (group_error), for the highest value from the scatter of the three seeds divided by sqrt(3).']
    summary = {}
    for key in keys:
        i, (scheme, frac, g_tau, lb, T, kfb) = winners[key]
        outs = [r for r, o in zip(res4, owner4) if o == key]
        f_stop = [r[0] for r in outs]
        t_stop = outs[0][1]
        phase = run(scheme, lb, T, kfb, 1, n_traj=2, delta_frac=frac, return_phase=True)[3][i]
        free = np.array([r[4] for r in outs])                         # f after the stop, one row per seed
        t_free = outs[0][2][-free.shape[1]:] - t_stop
        t_free[0] = 0.0
        first = t_free <= breathing + 1e-9
        best_after = free[:, first].max(1)
        dt_best = t_free[np.argmax(free.mean(0)[first])]
        gain_stop = kfb if g_tau is None else kfb*np.exp(-(t_stop - phase)/g_tau)    # gain of the last period
        g_stop = np.concatenate([r[5] for r in outs])            # f at the stop, 20 groups per seed
        g_held = np.concatenate([r[6] for r in outs])            # mean of f after the stop, 20 groups per seed
        summary[key] = dict(f=np.mean(f_stop), err=group_error(g_stop), lb=lb, T=T, kfb=kfb, i=i, phase=phase/T,
                            t_stop=t_stop, held=free.mean(), held_err=group_error(g_held), lo=free.min(), hi=free.max(),
                            gain_stop=gain_stop, best_after=best_after.mean(),
                            best_after_err=np.std(best_after, ddof=1)/np.sqrt(len(best_after)), dt_best=dt_best,
                            curve=(outs[0][2], np.mean([r[3] for r in outs], axis=0)))
        s = summary[key]
        lines.append(f'{scheme} delta/T = {frac:<5}{key[2]:<9}: f = {s["f"]:.4f} +- {s["err"]:.4f} at lb = {lb}, T = {T}, '
                     f'kfb = {kfb}' + ('' if g_tau is None else f' (gain {gain_stop:.4f} at the stop)')
                     + f'; stop {s["phase"]:.2f} T into the period, t_stop = {t_stop:.2f}; '
                     f'after: mean {s["held"]:.4f} +- {s["held_err"]:.4f} [{s["lo"]:.4f}, {s["hi"]:.4f}], highest '
                     f'{s["best_after"]:.4f} +- {s["best_after_err"]:.4f} at {dt_best:.1f} after the stop')
        print(lines[-1], flush=True)
    return summary, lines


def budget_figure(summary, t_end=100.0):
    """(a) cooling and what happens after the stop, best points of A and B (delta = T); (b) the end, zoomed;
    (c) best f against the delay: at the stop (filled) and averaged over the 50 time units after it (open)."""
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.3))
    for scheme, frac in [('A', 1.0), ('B', 1.0)]:
        for mode, ls in [('constant', '--'), ('decaying', '-')]:
            s = summary[(scheme, frac, mode)]
            tc, fc = s['curve']
            for a in ax[:2]:
                a.plot(tc, fc, ls, color=colour[scheme], lw=1, label=f'{scheme}, {mode} gain')
                a.plot(s['t_stop'], s['f'], 'o', mfc='none', color=colour[scheme], ms=7)
    for a in ax[:2]:
        a.axvline(t_end, color='0.5', lw=0.8, ls=':')
        a.set(xlabel='t', ylabel=r'$f_{\rm frac}$ at the chosen moment of each period')
        a.grid(alpha=0.3)
    ax[0].set_title(f'(a) cooling to t = {t_end:g}, then light and feedback off', fontsize=10)
    ax[0].legend(fontsize=7)
    low = min(summary[(s, 1.0, m)]['f'] for s in 'AB' for m in ('constant', 'decaying'))
    ax[1].set_xlim(0.7*t_end, t_end + 50); ax[1].set_ylim(np.floor((low - 0.01)*100)/100, 1.0)
    ax[1].set_title('(b) the end, zoomed; circle = stopping point', fontsize=10)
    fracs = [1.0, 0.75, 0.5]
    for mode, ls, mk in [('constant', '--', 's'), ('decaying', '-', 'o')]:
        m = [summary[('B', f, mode)]['f'] for f in fracs]
        e = [summary[('B', f, mode)]['err'] for f in fracs]
        ax[2].errorbar(fracs, m, yerr=e, fmt=mk + ls, color=colour['B'], capsize=3, label=f'B, {mode} gain')
        ax[2].plot(fracs, [summary[('B', f, mode)]['held'] for f in fracs], mk, mfc='none', color=colour['B'], alpha=0.6)
        ax[2].axhline(summary[('A', 1.0, mode)]['f'], color=colour['A'], ls=ls, label=f'A, {mode} gain')
        ax[2].axhline(summary[('A', 1.0, mode)]['held'], color=colour['A'], ls=ls, lw=0.6, alpha=0.6)
    ax[2].set(xlabel=r'delay $\delta/T$', ylabel=r'best $f_{\rm frac}$')
    ax[2].set_title(f'(c) within t = {t_end:g}: at the stop (filled), mean after it (open, thin)', fontsize=10)
    low, high = ax[2].get_ylim()                         # room for the legend below the lowest line
    ax[2].set_ylim(low - 0.16*(high - low), high)
    ax[2].grid(alpha=0.3); ax[2].legend(fontsize=7, loc='lower right', ncol=2)
    fig.tight_layout(); fig.savefig('peak_budget.png', dpi=150); show_now()


def exact_budget_check(cases, t_end=100.0, window=4.0, n_traj=200, out='exact_budget_check.txt'):
    """Sec. IV F, exact check.
    TWA against exact quantum trajectories (N = 100, Dicke basis) at the best points of peak_budget, like for
    like: same parameters and gain, f at the same moment of the period, averaged over the same final window.
    The error bar of the exact value is the scatter of an estimate from the same number of trajectories (TWA, 8 seeds).
    cases: list of (scheme, delta_frac, gain_tau, lb, T, kfb)."""
    lines = [f'cooling budget t = {t_end:g}; f at the best TWA moment, averaged over the last {window:g} time units; '
             f'exact: {n_traj} quantum trajectories (+- = scatter of a {n_traj}-trajectory estimate), TWA: 4000 trajectories']
    for scheme, frac, tau, lb, T, kfb in cases:
        prof, _, _, phase_t = budget_profile(scheme, lb, T, kfb, t_end, window, delta_frac=frac, gain_tau=tau,
                                             n_traj=4000, seed=31)
        i = int(np.nanargmax(prof))
        n_sub_exact = 10 if scheme == 'A' else 2        # the exact evolution is exact for any n_sub_exact;
        n_periods = int(np.ceil(t_end/T - 1e-9))        # it only sets how often f is recorded
        exact = quantum_trajectories(scheme, lb, T, kfb, n_periods, n_traj=n_traj, seed=3, N_small=100,
                                     n_sub_exact=n_sub_exact, delta_frac=frac, return_phase=True, gain_tau=tau)
        f_e, phase_e = exact[4], exact[5]
        # how much an estimate from only n_traj trajectories scatters (TWA, 8 seeds): the error bar of the exact value
        spread = np.std([budget_profile(scheme, lb, T, kfb, t_end, window, delta_frac=frac, gain_tau=tau,
                                        n_traj=n_traj, seed=100 + s)[0][i] for s in range(8)], ddof=1)
        t_stop = np.arange(n_periods)[:, None]*T + phase_e[None, :]
        near = (t_stop <= t_end + 1e-9) & (t_stop > t_end - window)
        prof_e = np.where(near, f_e, 0.0).sum(0)/near.sum(0)
        pulse_twa = (len(phase_t) - 1) if not (scheme == 'B' and frac < 1.0) else int(round(frac*(len(phase_t) - 1)))
        pulse_ex = (len(phase_e) - 1) if not (scheme == 'B' and frac < 1.0) else int(round(frac*n_sub_exact))
        if i == pulse_twa:
            i_e = pulse_ex
        else:
            others = [k for k in range(len(phase_e)) if k != pulse_ex]
            i_e = min(others, key=lambda k: abs(phase_e[k] - phase_t[i]))
        lines.append(f'{scheme} delta/T = {frac:<5} tau = {str(tau):<5} lb = {lb} T = {T} kfb = {kfb}:  TWA {prof[i]:.4f}   '
                     f'exact at the same moment {prof_e[i_e]:.4f} +- {spread:.4f}   exact own best moment {np.nanmax(prof_e):.4f}')
        print(lines[-1], flush=True)
    open(out, 'w').write('\n'.join(lines) + '\n')


# ===========================================================================
# 5. Run
# ===========================================================================
FIGURE = 'all'   # one of the keys below, or 'all' (several hours)
jobs = {'traces': fig_traces, 'exact': fig_exact, 'twa_validity': table_twa_validity, 'heatmap': fig_heatmap_and_law, 'mechanism': fig_mechanism,
        'heatmap3d': fig_heatmap3d, 'optimise': fig_optimise, 'lqg': fig_lqg_floors, 'kalman': fig_kalman,
        'squeezed': fig_squeezed, 'robustness': fig_robustness, 'kalman_optimise': fig_kalman_optimise, 'animation': animation,
        'random_numbers': table_common_random_numbers, 'switch_time': table_switch_time,
        'kalman_rin': fig_kalman_rin, 'exact_n100': table_exact_n100, 'n_scaling': table_n_scaling,
        'delay_scan': delay_scan, 'peak_scan': peak_scan, 'peak_refine': peak_refine, 'peak_budget': peak_budget,
        'errors': table_statistical_errors, 'noise_budget': table_noise_budget, 'exact_scatter': table_exact_scatter}
if __name__ == '__main__':
    import sys
    chosen = sys.argv[1:] or ([FIGURE] if FIGURE != 'all' else list(jobs))
    for name in chosen:
        print(f"\n===== {name} =====", flush=True)
        kept = jobs[name]()
    plt.show()          # keep the windows open at the end (does nothing in Spyder's Plots pane)