import numpy as np
from scipy.optimize import brentq



def inner_tangent_angles(c1, a1, b1, c2, a2, b2, samples=2000):
    c1, c2 = np.asarray(c1, float), np.asarray(c2, float)
    A1i = np.diag([a1*a1, b1*b1])   # inverse of A
    A2i = np.diag([a2*a2, b2*b2])

    def r(Ai, n):
        return np.sqrt(n @ Ai @ n)

    def f(theta, s1, s2):
        n = np.array([np.cos(theta), np.sin(theta)])
        return (n @ c1 + s1 * r(A1i, n)) - (n @ c2 + s2 * r(A2i, n))

    roots = []
    ts = np.linspace(0, 2*np.pi, samples + 1)

    for s1, s2 in [(1, -1), (-1, 1)]:   # opposite signs = inner tangents
        vals = [f(t, s1, s2) for t in ts]
        for i in range(samples):
            if abs(vals[i]) < 1e-12 or vals[i] * vals[i+1] < 0:
                a, b = ts[i], ts[i+1]
                try:
                    root = a if abs(vals[i]) < 1e-12 else brentq(lambda t: f(t, s1, s2), a, b)
                    roots.append(root)
                except ValueError:
                    pass

    # normal angle -> tangent line angle with x-axis, modulo pi
    angles = sorted(set(round((t + np.pi/2) % np.pi, 12) for t in roots))
    angles = np.array(angles)*180/np.pi
    return angles