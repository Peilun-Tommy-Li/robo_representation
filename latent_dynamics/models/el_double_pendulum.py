"""Analytic Euler-Lagrange model of the double pendulum (DOUBLE_PENDULUM_XML in sim/envs.py).

    M(q) q'' + c(q, q') + g(q) + D q' = B u,      q = (theta1, theta2), torque on theta1 only

Angles are measured from the downward vertical; theta2 is relative to link 1. M, c and g are derived with
SymPy from L = T - V; masses, lengths, inertias, damping and the actuator gain are read from the MJCF.
Integrated with RK4 at the simulator time step, which is the scheme the simulator itself uses here.
"""
import mujoco
import numpy as np
import sympy as sp
from scipy.spatial.transform import Rotation


def _yy_inertia(model, body):
    w, x, y, z = model.body_iquat[body]
    R = Rotation.from_quat([x, y, z, w]).as_matrix()
    return float((R @ np.diag(model.body_inertia[body]) @ R.T)[1, 1])


class ELDoublePendulum:
    def __init__(self, xml_string):
        m = mujoco.MjModel.from_xml_string(xml_string)
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        b1, b2 = bid("link1"), bid("link2")
        self.params = dict(m1=m.body_mass[b1], m2=m.body_mass[b2], c1=-m.body_ipos[b1][2], c2=-m.body_ipos[b2][2],
                           l1=-m.body_pos[b2][2], I1=_yy_inertia(m, b1), I2=_yy_inertia(m, b2),
                           g=-m.opt.gravity[2])
        self.D = m.dof_damping.copy()
        self.B = np.array([m.actuator_gear[0, 0], 0.0])
        self.ctrl_range = m.actuator_ctrlrange[0].copy()
        self.sim_dt = float(m.opt.timestep)
        self._derive()

    def _derive(self):
        t1, t2, w1, w2 = sp.symbols("t1 t2 w1 w2")
        P = {k: sp.Float(float(v)) for k, v in self.params.items()}
        q, v = sp.Matrix([t1, t2]), sp.Matrix([w1, w2])
        # MuJoCo hinge about +y: a point at distance r down the link sits at (x, z) = (-r sin, -r cos)
        p1 = sp.Matrix([-P["c1"] * sp.sin(t1), -P["c1"] * sp.cos(t1)])
        p2 = sp.Matrix([-P["l1"] * sp.sin(t1) - P["c2"] * sp.sin(t1 + t2),
                        -P["l1"] * sp.cos(t1) - P["c2"] * sp.cos(t1 + t2)])
        v1, v2 = p1.jacobian(q) * v, p2.jacobian(q) * v
        T = (P["m1"] * v1.dot(v1) + P["I1"] * w1 ** 2 + P["m2"] * v2.dot(v2) + P["I2"] * (w1 + w2) ** 2) / 2
        V = P["g"] * (P["m1"] * p1[1] + P["m2"] * p2[1])
        M = sp.simplify(sp.hessian(T, v))
        Mdot = sum((M.diff(q[i]) * v[i] for i in range(2)), sp.zeros(2, 2))
        c = sp.simplify(Mdot * v - sp.Matrix([T.diff(qi) for qi in q]))
        g = sp.simplify(sp.Matrix([V.diff(qi) for qi in q]))
        self.sym = dict(M=M, c=c, g=g)
        self._M = sp.lambdify((t1, t2), list(M), "numpy")
        self._c = sp.lambdify((t1, t2, w1, w2), list(c), "numpy")
        self._g = sp.lambdify((t1, t2), list(g), "numpy")

    def accel(self, q, v, u):
        t1, t2 = q[..., 0], q[..., 1]
        bc = lambda xs: np.stack([np.broadcast_to(x, t1.shape) for x in xs], -1)
        M = bc(self._M(t1, t2)).reshape(*t1.shape, 2, 2)
        tau = (self.B * np.clip(u, *self.ctrl_range) - bc(self._c(t1, t2, v[..., 0], v[..., 1]))
               - bc(self._g(t1, t2)) - self.D * v)
        return np.linalg.solve(M, tau[..., None])[..., 0]

    def step(self, q, v, u, dt):
        h = self.sim_dt
        for _ in range(int(round(dt / h))):
            k1q, k1v = v, self.accel(q, v, u)
            k2q, k2v = v + h / 2 * k1v, self.accel(q + h / 2 * k1q, v + h / 2 * k1v, u)
            k3q, k3v = v + h / 2 * k2v, self.accel(q + h / 2 * k2q, v + h / 2 * k2v, u)
            k4q, k4v = v + h * k3v, self.accel(q + h * k3q, v + h * k3v, u)
            q = q + h / 6 * (k1q + 2 * k2q + 2 * k3q + k4q)
            v = v + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
        return q, v

    def rollout(self, q0, v0, actions, dt):
        """q0, v0: (B, 2); actions: (B, H, 1). Returns q, v (B, H, 2) after each control step."""
        q, v, qs, vs = np.asarray(q0, np.float64), np.asarray(v0, np.float64), [], []
        for h in range(actions.shape[1]):
            q, v = self.step(q, v, np.asarray(actions[:, h], np.float64), dt)
            qs.append(q); vs.append(v)
        return np.stack(qs, 1), np.stack(vs, 1)
