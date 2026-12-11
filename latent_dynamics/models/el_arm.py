"""Analytic Euler-Lagrange model of the planar PRR arm (assets/prr_arm.xml).

    M(q) q'' + C(q, q') q' + D q' = B u + tau_limit(q, q'),      q = (d, theta1, theta2)

The Lagrangian is kinetic energy only (motion is in the horizontal plane). M and the Coriolis vector
are derived symbolically with SymPy and compiled to NumPy; masses, lengths, inertias, damping and
actuator gains are read from the MJCF, so this is the "known parameters" physics model.

``tau_limit`` is optional: a spring-damper that acts only while a bounded joint is past its range,
with stiffness and damping taken from MuJoCo's default joint-limit reference (time constant 0.02 s,
critically damped). It approximates, but does not reproduce, MuJoCo's soft constraint solver.
"""
import mujoco
import numpy as np
import sympy as sp
from scipy.spatial.transform import Rotation


def _zz_inertia(model, body):
    """Moment of inertia about the world z axis through the body's centre of mass."""
    w, x, y, z = model.body_iquat[body]
    R = Rotation.from_quat([x, y, z, w]).as_matrix()
    return float((R @ np.diag(model.body_inertia[body]) @ R.T)[2, 2])


class ELArm:
    def __init__(self, xml_path, limits=True):
        m = mujoco.MjModel.from_xml_path(xml_path)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        car, l1, l2 = bid("carriage"), bid("link1"), bid("link2")
        for b in (l1, l2):  # the derivation assumes each link's centre of mass lies on its own x axis
            assert abs(m.body_ipos[b][1]) < 1e-9
        self.params = dict(m0=m.body_mass[car], m1=m.body_mass[l1], m2=m.body_mass[l2],
                           c1=m.body_ipos[l1][0], c2=m.body_ipos[l2][0], l1=m.body_pos[l2][0],
                           I1=_zz_inertia(m, l1), I2=_zz_inertia(m, l2))
        self.D = m.dof_damping.copy()
        self.B = m.actuator_gear[:, 0].copy()
        self.ctrl_range = m.actuator_ctrlrange.copy()
        self.lo = np.where(m.jnt_limited.astype(bool), m.jnt_range[:, 0], -np.inf)
        self.hi = np.where(m.jnt_limited.astype(bool), m.jnt_range[:, 1], np.inf)
        self.limits = bool(limits)
        tc, dmax = float(m.jnt_solref[0, 0]), float(m.jnt_solimp[0, 1])
        self.k_lim, self.b_lim, self.d_lim = 1.0 / (dmax * tc) ** 2, 2.0 / (dmax * tc), dmax
        self.sim_dt = float(m.opt.timestep)
        self._derive()

    def _derive(self):
        d, t1, t2, dd, w1, w2 = sp.symbols("d t1 t2 dd w1 w2")
        P = {k: sp.Float(float(v)) for k, v in self.params.items()}
        q, v = sp.Matrix([d, t1, t2]), sp.Matrix([dd, w1, w2])
        p1 = sp.Matrix([d + P["c1"] * sp.cos(t1), P["c1"] * sp.sin(t1)])
        p2 = sp.Matrix([d + P["l1"] * sp.cos(t1) + P["c2"] * sp.cos(t1 + t2),
                        P["l1"] * sp.sin(t1) + P["c2"] * sp.sin(t1 + t2)])
        v1, v2 = p1.jacobian(q) * v, p2.jacobian(q) * v
        T = (P["m0"] * dd ** 2 + P["m1"] * v1.dot(v1) + P["I1"] * w1 ** 2
             + P["m2"] * v2.dot(v2) + P["I2"] * (w1 + w2) ** 2) / 2
        M = sp.simplify(sp.hessian(T, v))
        Mdot = sum((M.diff(q[i]) * v[i] for i in range(3)), sp.zeros(3, 3))
        c = sp.simplify(Mdot * v - sp.Matrix([T.diff(qi) for qi in q]))      # Coriolis / centrifugal vector
        self._M = sp.lambdify((t1, t2), list(M), "numpy")              # 9 entries, row-major
        self._c = sp.lambdify((t1, t2, w1, w2), list(c), "numpy")       # 3 entries

    # ------------------------------------------------------------------ dynamics (batched over leading dims)
    def mass_matrix(self, q):
        t1, t2 = q[..., 1], q[..., 2]
        e = [np.broadcast_to(x, t1.shape) for x in self._M(t1, t2)]
        return np.stack(e, -1).reshape(*t1.shape, 3, 3)

    def coriolis(self, q, v):
        t1 = q[..., 1]
        return np.stack([np.broadcast_to(x, t1.shape) for x in self._c(t1, q[..., 2], v[..., 1], v[..., 2])], -1)

    def accel(self, q, v, u):
        M = self.mass_matrix(q)
        tau = self.B * np.clip(u, self.ctrl_range[:, 0], self.ctrl_range[:, 1]) - self.coriolis(q, v) - self.D * v
        if self.limits:
            r = np.where(q < self.lo, q - self.lo, 0.0) + np.where(q > self.hi, q - self.hi, 0.0)
            diag = np.diagonal(M, axis1=-2, axis2=-1)
            tau = tau + np.where(r != 0.0, diag * self.d_lim * (-self.k_lim * r - self.b_lim * v), 0.0)
        return np.linalg.solve(M, tau[..., None])[..., 0]

    def step_mujoco_scheme(self, q, v, u, dt):
        """One control interval with MuJoCo's own scheme: semi-implicit Euler at the simulator time step,
        joint damping treated implicitly. Smooth dynamics only (the limit term is not included)."""
        h = self.sim_dt
        for _ in range(int(round(dt / h))):
            M = self.mass_matrix(q)
            tau = self.B * np.clip(u, self.ctrl_range[:, 0], self.ctrl_range[:, 1]) - self.coriolis(q, v) - self.D * v
            v = v + h * np.linalg.solve(M + h * np.diag(self.D), tau[..., None])[..., 0]
            q = q + h * v
        return q, v

    def step(self, q, v, u, dt, n_sub=20):
        """RK4 over one control interval ``dt`` with the action held constant."""
        if n_sub == "mujoco":
            return self.step_mujoco_scheme(q, v, u, dt)
        h = dt / n_sub
        for _ in range(n_sub):
            k1q, k1v = v, self.accel(q, v, u)
            k2q, k2v = v + h / 2 * k1v, self.accel(q + h / 2 * k1q, v + h / 2 * k1v, u)
            k3q, k3v = v + h / 2 * k2v, self.accel(q + h / 2 * k2q, v + h / 2 * k2v, u)
            k4q, k4v = v + h * k3v, self.accel(q + h * k3q, v + h * k3v, u)
            q = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
            v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        return q, v

    def rollout(self, q0, v0, actions, dt, n_sub=20):
        """q0, v0: (B, 3); actions: (B, H, 3). Returns q (B, H, 3) and v (B, H, 3) after each control step."""
        q, v, qs, vs = np.asarray(q0, np.float64), np.asarray(v0, np.float64), [], []
        for h in range(actions.shape[1]):
            q, v = self.step(q, v, np.asarray(actions[:, h], np.float64), dt, n_sub)
            qs.append(q)
            vs.append(v)
        return np.stack(qs, 1), np.stack(vs, 1)

    def tip(self, q):
        """Tip position (..., 2) in the plane; the tip sits at the end of link 2 (0.16 m)."""
        l1, l2 = self.params["l1"], 0.16
        return np.stack([q[..., 0] + l1 * np.cos(q[..., 1]) + l2 * np.cos(q[..., 1] + q[..., 2]),
                         l1 * np.sin(q[..., 1]) + l2 * np.sin(q[..., 1] + q[..., 2])], -1)
