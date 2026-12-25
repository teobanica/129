"""Section 6 current and Section 7 scales. Run with the other scripts present.
The polynomial check uses integers. The trap example uses NumPy and SciPy,
the nominal frequencies in expansion.py and an illustrative density in SI.
"""
from itertools import product
import numpy as np
from expansion import FREQ, model, coeff
from packet import hbar, a0, mass, d, pi, speeds
from trap import matrix, indices


def growth():
    # r,z are physical coordinates, s=A*r^2, t=B*z^2.
    # For -7*(6A+5B)/lambda_2 times the velocity the components
    # are (r*p,z*q). Check curl and div(f v) as polynomial identities.
    # After clearing the common denominator, the degree is <=2 separately
    # in each of A,B,s,t. The grid is a certificate, not a random test.
    for A, B, s, t in product((1, 2, 3), (1, 2, 3), (0, 1, 2), (0, 1, 2)):
        f = 1 - s - t
        p = (7*A + 4*B)*(1-s) - 11*A*t
        q = (4*A + 7*B)*(1-t) - 11*B*s
        ps, pt = -(7*A + 4*B), -11*A
        qs, qt = -11*B, -(4*A + 7*B)
        assert B*pt == A*qs
        div = f*(2*p + 2*s*ps + q + 2*t*qt) - 2*(s*p + t*q)
        assert div == (6*A + 5*B)*(7*f*f - 4*f)
    print("Axisymmetric two-body current: exact polynomial identities passed.")


def regime():
    e = d/90
    h = 1e20
    a = 90*a0
    g = 4*pi*hbar**2*a/mass
    w = 2*pi*np.array(FREQ)
    r, _ = model([0., 1.], e, raw=True)
    R = r*1e-3*np.sqrt(g*h/mass)
    N = 8*pi*h*R.prod()/15
    K, F = coeff(R)
    mu = g*h*(1-e+3*e*F)
    # Independent formula in equilibrium: mu N = U + 2W, where U=3W/2.
    np.testing.assert_allclose(K.sum(), 3*F, rtol=2e-12)
    np.testing.assert_allclose(mu, mass*((w*R)**2).sum()/6, rtol=2e-11, atol=0.)
    xi = hbar/np.sqrt(2*mass*mu)
    xi0 = hbar/np.sqrt(2*mass*g*h)
    xi_i = hbar/(np.sqrt(2)*mass*speeds[[1, 1, 0]]*1e-3)
    print("N, F, mu_TF/(gh):", N, F, mu/(g*h))
    print("R in um:", R*1e6)
    print("contact: gh/(hbar omega), xi_* in um:", g*h/(hbar*w), xi0*1e6)
    print("dipolar: mu_TF/(hbar omega), xi_TF in um:", mu/(hbar*w), xi*1e6)
    print("R/xi_TF, xi_i in um, R/xi_i:", R/xi, xi_i*1e6, R/xi_i)
    # First-order change at angle 1.35 on x for a unit central rate swap.
    al = (R.min()/R)**2
    M = np.array(matrix(*al), dtype=float)
    P = np.linalg.solve(M[:19, :19], -M[:19, 19:]/105)
    G = M[19, :19]@P
    H = -6*al[0]*P[indices[(3, 0, 0)]]
    om = speeds[1]*1e-3/R[0]
    theta = 1.35
    s, c = np.sin(theta), np.cos(theta)
    W = np.array([1., 4/7, 8/21])
    J = (-theta*s*W/5 + c*s**2*G/2 + c*s**4*H/4)/om
    print("Fractional shift, position shift (nm):", J[2]-J[1], (J[2]-J[1])*R[0]*1e9)
    print("Distance of final acoustic point to edge (um):", R[0]*(1-s)*1e6)
    # Section 8 test: at least three wavelengths and at least half the
    # acoustic launch acceleration. With this fixed trap, R/xi_i ~ N^(2/5).
    required = 6*pi/np.sqrt(2*(2**(2/3)-1))
    print("Necessary R/xi_i, N in this trap:", required, N*(required*xi_i/R)**2.5)
    assert 2902.5 < N < 2903.5
    assert np.array_equal(R/xi_i >= required, [True, False, False])


if __name__ == "__main__":
    growth()
    regime()
