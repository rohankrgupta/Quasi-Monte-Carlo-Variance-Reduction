"""BPS + ROS on CartPole (continuous states): ROS tracking a BPS target network, scored by importance sampling.

The tabular ROS of bps_ros.py counts actions per state. With a policy network, ROS ([2], as in the ROS repository and
phase2_5_qmc/core/cartpole.py) instead moves the behavior's parameters after every step,
    theta_b = theta_q - lr * (mean over all past steps of grad_theta log q(a | s), taken at theta_q),
which lowers the probability of actions taken more often than q would take them. With q = pi_e this is ROS-MC.

Estimates at each checkpoint n (from the first n episodes): MC; OIS and PDIS with q's probabilities (B) and with the
probabilities actions were actually drawn with (A); the mean episode length. A is unbiased for any lr (each action's
probability is fixed before it is drawn); B treats the data as if drawn from q. Random numbers are those of
phase2_5_qmc/core/cartpole.py, so lr = 0 reproduces its iid rows and q = pi_e its ros rows.
"""
import numpy as np
from numba import njit, prange

from phase1_reproduction.core.rng import SLOT_ACTION, stream_key, uniform
from phase2_5_qmc.core.cartpole import GAMMA, H, HORIZON, N_PARAMS, _act, _add_grad_logp, _forward, _log_p, _reset, \
    _seeds, _step

ESTIMATORS = ("MC", "OIS_B", "OIS_A", "PDIS_B", "PDIS_A", "length")


@njit(parallel=True, cache=True)
def _kernel(th_e, th_q, cont, mu, inv_sd, noise, lr, checkpoints, seeds, key, est):
    n_max = checkpoints[-1]
    for i in prange(seeds.shape[0]):
        seed = seeds[i]
        s, x0, h1, h2, dh1, dx0 = np.empty(4), np.empty(4), np.empty(H), np.empty(H), np.empty(H), np.empty(4)
        grad = np.zeros(N_PARAMS)               # sum over past steps of grad log q(a|s), taken at theta_q
        th_b = th_q.copy()
        steps, ck = 0, 0
        tot = np.zeros(6)                       # sums of MC, OIS_B, OIS_A, PDIS_B, PDIS_A, length
        for j in range(n_max):
            _reset(s, key, seed, j)
            g, disc, wb, wa, pb, pa, t = 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0
            for t in range(HORIZON):
                b0, b1 = _forward(th_b, mu, inv_sd, s, x0, h1, h2)
                a = _act(b0, b1, uniform(key, seed, j, t, SLOT_ACTION), cont)
                lb = _log_p(b0, b1, a, cont)
                q0, q1 = _forward(th_q, mu, inv_sd, s, x0, h1, h2)
                lq = _log_p(q0, q1, a, cont)
                if lr > 0.0:
                    _add_grad_logp(th_q, mu, inv_sd, s, a, cont, x0, h1, h2, q0, q1, 1.0, grad, dh1, dx0)
                e0, e1 = _forward(th_e, mu, inv_sd, s, x0, h1, h2)
                le = _log_p(e0, e1, a, cont)
                steps += 1
                if lr > 0.0:
                    f = lr / steps
                    for p in range(N_PARAMS):
                        th_b[p] = th_q[p] - f * grad[p]
                done = _step(s, a, cont, noise, key, seed, j, t)
                wb += le - lq
                wa += le - lb
                g += disc
                pb += disc * np.exp(wb)
                pa += disc * np.exp(wa)
                disc *= GAMMA
                if done:
                    break
            tot[0] += g
            tot[1] += g * np.exp(wb)
            tot[2] += g * np.exp(wa)
            tot[3] += pb
            tot[4] += pa
            tot[5] += t + 1
            if ck < checkpoints.shape[0] and j + 1 == checkpoints[ck]:
                for e in range(6):
                    est[e, i, ck] = tot[e] / (j + 1)
                ck += 1


def run(pi_e, theta_q, lr, checkpoints, n_seeds, stream, noise=0.0):
    """Per-seed estimates at each checkpoint from ROS tracking theta_q (None = pi_e) with rate lr (0 = i.i.d.).
    Returns {name: array (n_seeds, len(checkpoints))} for the names in ESTIMATORS."""
    checkpoints = np.asarray(checkpoints, np.int64)
    th_q = pi_e.theta if theta_q is None else np.asarray(theta_q, float)
    est = np.zeros((len(ESTIMATORS), n_seeds, len(checkpoints)))
    _kernel(pi_e.theta, th_q, pi_e.continuous, pi_e.mu, pi_e.inv_sd, float(noise), float(lr), checkpoints,
            _seeds(n_seeds), stream_key(stream), est)
    return dict(zip(ESTIMATORS, est))
