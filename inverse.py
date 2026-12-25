"""Numerical check of the shape theorem. Run python3 inverse.py.

The forward data are equilibria of expansion.py. The independent inverse
uses adaptive integration of Jx, Jy and L and a scalar bracketed root.
All data here are synthetic. Frequency and length units are arbitrary but
must agree with the desired units of the speed.
"""
import numpy as np
from scipy.integrate import quad_vec
from scipy.optimize import brentq
from functools import lru_cache


def invert(omega, Rx, Rz):
    """Return Ry, c_perp, c_parallel for positive equilibrium data."""
    if min(*omega,Rx,Rz) <= 0:
        raise ValueError('Require positive inputs.')
    r = (Rz/Rx)**2
    A,B = omega[0]**2,omega[1]**2
    D = omega[2]**2*r-A
    if D <= 0:
        raise ValueError('Positive dipolar coupling requires D > 0.')

    @lru_cache(None)
    def terms(t):
        # Integrate Jx, Jy, L. Change variables by s = m(w^-2 - 1).
        m = min(1.,t,r)
        def integrand(w):
            s = m*(w**-2-1)
            x,y,z = s+1,s+t,s+r
            return (2*m/w**3)/(z*np.sqrt(x*y*z))*np.array([s/x,s/y,1/y])
        (jx,jy,L),err = quad_vec(integrand,0.,1.,epsabs=1.e-13,epsrel=1.e-11)
        H = 2*jx+jy
        return B*t-A-D*(jx-jy)/H,B-D*L/H,H

    # For every t > 0, (Jx - Jy)/(2 Jx + Jy) < 1/2.
    upper = (A + .5*D)/B
    if terms(upper)[1] <= 0:
        raise ValueError('No positive solution in the admissible interval.')
    if A == B:
        t = 1.
    else:
        lower = upper
        for _ in range(64):
            lower *= .5
            F,gap,_ = terms(lower)
            if gap <= 0:
                lower = brentq(lambda y:terms(y)[1],lower,upper,xtol=1.e-15)
                break
            if F <= 0:
                break
        if terms(lower)[0] > 0:
            raise ValueError('No sign change found in the admissible interval.')
        t = brentq(lambda y:terms(y)[0],lower,upper,xtol=1.e-15)
    _,gap,H = terms(t)
    v = Rx**2*D/(np.sqrt(t*r)*H)
    u = .5*Rx**2*t*gap
    if u <= 0 or v <= 0:
        raise ValueError('Require u, v > 0.')
    return np.array([Rx*np.sqrt(t),np.sqrt(u),np.sqrt(u+v)])


def main():
    from expansion import model
    errors = []
    # Test both choices of the hidden transverse axis and a circular section.
    triples = [(23.,137.,197.),(40.,41.,300.),(70.,210.,8.)]
    for freq in triples + [(y,x,z) for x,y,z in triples] + [(60.,60.,30.)]:
        for e in (.001,.243,.45,.8):
            radii,_ = model([.1],e,freq=freq,order=96,raw=True)
            x,y,z = radii
            out = invert(2*np.pi*np.array(freq)/1000,x,z)
            expected = np.array([y,np.sqrt(1-e),np.sqrt(1+2*e)])
            err = np.abs(out/expected-1)
            errors.append(err)
            print(freq,e,'recovered Ry and speeds',out,'max relative error',err.max())
    print('Maximum relative errors for Ry, c_perp and c_parallel:',np.max(errors,axis=0))
    assert len(errors) == 28 and np.max(errors) < 1.e-10


if __name__ == '__main__':
    main()
