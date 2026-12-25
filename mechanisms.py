"""Reproduce the waiting-time comparison in 'Can one hear an intermediate molecule?'.

Use python3 mechanisms.py with NumPy and SciPy. Times are dimensionless.
All examples are synthetic. The tests of the Thomas-Fermi sign and of the
small-formation-rate limit illustrate the proofs for particular parameter choices.
"""
from itertools import product
from math import exp, log, sqrt
import numpy as np
from scipy.integrate import quad, solve_ivp


def waits(r, rate):
    """Integrate dt/dx for a fractional rate -h'/h = rate(h), h0 = 1."""
    w = log(r)
    return np.array([quad(lambda x: 1/rate(exp(-x)), i*w, (i+1)*w,
                          epsabs=1e-12, epsrel=1e-12)[0] for i in range(3)])


def exact(r, model):
    """Closed forms after the substitution z=1/h."""
    z = r**np.arange(4, dtype=float)
    if model == "mixture":
        return np.diff(2*(z-np.log1p(z)))
    return np.diff(z*z/4+z/2)


def contrast(d):
    a,b,c = d
    return b*b-a*c


def tolerance(d):
    """Independent absolute errors at four crossings, including the first."""
    a,b,c = d
    return abs(contrast(d))/(2*(a+2*b+c))


def errors(d):
    """Verify sharpness at the alternating corner of the time error box."""
    delta = tolerance(d)
    s = np.sign(contrast(d))
    assert np.min(d) > 2*delta  # for the illustrative table
    for fraction in (0.99,1.,1.01):
        worst = min(s*contrast(d+fraction*delta*np.diff(pattern))
                    for pattern in product((-1,1), repeat=4))
        expected = (1-fraction)*abs(contrast(d))
        assert abs(worst-expected)<1e-11


def table():
    print("r    model        waits                            D2^2/(D1 D3)  delta*")
    for r in (1.5,2.0):
        for model,rate in [("mixture",lambda h: h*(1+h)/2),
                           ("sequential",lambda h: 2*h*h/(1+h))]:
            d = waits(r,rate)
            a,b,c = d
            np.testing.assert_allclose(d,exact(r,model),rtol=1e-12)
            if model=="mixture":
                assert contrast(d)>0
            else:
                assert contrast(d)<0
                assert abs(c-(r+r*r)*b+r**3*a)<1e-12
            errors(d)
            print(f"{r:3.1f}  {model:10s} {a:9.6f} {b:9.6f} {c:9.6f} "
                  f"  {b*b/(a*c):10.7f}   {tolerance(d):10.7f}")


def trap_checks():
    # Fractional peak rate = (3/2h) integral_0^1 L(hs) sqrt(1-s) ds.
    # Integrate after s=1-u^2 to smooth the endpoint.
    def averaged(loss):
        return lambda h: 3/h*quad(lambda u: u*u*loss(h*(1-u*u)),0,1,
                                   epsabs=1e-14, epsrel=1e-12)[0]
    for r in (1.5,2.):
        seq = waits(r,averaged(lambda n: 2*n**3/(1+n)))
        mix = waits(r,averaged(lambda n: (n*n+n**3)/2))
        assert contrast(seq)<0<contrast(mix)
        for j in (1,2,3):
            d = waits(r,averaged(lambda n:n**j))
            np.testing.assert_allclose(d[1:]/d[:-1], r**(j-1),rtol=1e-11)
        print(f"Trap, r={r:g}, squared middle wait / outer product:",
              *(b*b/(a*c) for a,b,c in (mix,seq)))


def full_model():
    # Slow time tau=eps*t, k=2/3, gamma=kappa=1, n0=1, m0=0.
    # This gives A=2, B=1 as in the table. Use n+2m for the total.
    def crossing(target, total):
        def event(tau,y):
            return y[0]+2*total*y[1]-target
        event.direction = -1
        return event
    events = [crossing(2.**(-j), total) for total in (0,1) for j in (1,2,3)]
    ideal = np.cumsum(exact(2.,"sequential"))
    print("eps     max crossing errors (free, total) in slow time     error / eps")
    for eps in (0.04,0.02,0.01,0.005):
        def rhs(tau,y):
            n,m = y
            form = (2./3)*n*n
            return [-2*form+(2-n)*m/eps, form-(1+n)*m/eps]
        sol = solve_ivp(rhs,(0.,22.),(1.,0.),method="Radau",events=events,
                        atol=2e-13,rtol=1e-10)
        assert sol.success and all(len(t)==1 for t in sol.t_events)
        times = np.array(sol.t_events).reshape(2,3)
        worst = np.max(abs(times-ideal),axis=1)
        print(f"{eps:5.3f}  {worst[0]:.9f}  {worst[1]:.9f}                 "
              f"{worst[0]/eps:.6f}  {worst[1]/eps:.6f}")


if __name__=="__main__":
    table()
    trap_checks()
    full_model()
