"""Section 9. Fixed or bounded one-body rate and the late free-rate windows.

Run with Python 3 and NumPy, next to tm_decay.py and tm_decay.csv.
All input is digitized and times are in seconds. The fitted populations are in
thousands. Equality of lower and upper errors is checked at each window.
"""
from itertools import combinations
import numpy as np
from tm_decay import measurements, triple, pure, log_chord


def fit(t, y, b, p):
    """Certify the least maximum log error when the lowest added power is p."""
    s = t-t[0]
    tau = -np.expm1(-p*b*s)/(p*b)
    z = np.exp(b*s)*y
    gap, idx = triple(tau, z, p)
    # Construct the affine curve for Z^(-p) from just the outer two readings.
    i, j, k = idx
    assert gap > 0
    ends = np.exp(-p*(np.log(z[[i, k]])+gap))
    c = (ends[1]-ends[0])/(p*(tau[k]-tau[i]))
    intercept = ends[0]-p*c*tau[i]
    assert c > 0 and intercept > 0
    y0 = intercept**(-1/p)
    q = c*y0**p/b
    # Evaluate in the original coordinates and check every residual.
    logY = np.log(y0)-b*s-np.log1p(q*(-np.expm1(-p*b*s)))/p
    residuals = logY-np.log(y)
    assert abs(max(abs(residuals))-gap) < 1e-12
    np.testing.assert_allclose(residuals[idx], [gap, -gap, gap], atol=1e-12)
    return gap, c, idx, y0, q


def free_rate(t, y, p):
    """The two-parameter fractional rate b+c Y^p, with b also free.

    We locate a candidate by balancing transformed triple gaps. The lower
    bound then uses just four residuals against the entire three-rate family.
    Thus root finding is not itself the proof of global optimality.
    """
    s = t-t[0]
    i,j,k = np.array(list(combinations(range(len(t)),3))).T

    def balance(b):
        z = np.exp(b*s)*y
        a = -np.expm1(-p*b*s)/(p*b)
        gaps = (np.log(z[j])-log_chord(a[j],a[i],a[k],z[i],z[k],p))/2
        return np.min(gaps)+np.max(gaps)

    lo, hi = 1e-6,1.
    assert balance(lo)>0>balance(hi)
    for _ in range(52):
        mid = (lo+hi)/2
        if balance(mid)>0:
            lo=mid
        else:
            hi=mid
    b = (lo+hi)/2
    _,c,_,y0,_ = fit(t,y,b,p)
    # Recalculate in original coordinates, including the times outside the
    # supporting quadruple. The extremes need only bracket the printed result.
    inv = (y0**(-p)+c/b)*np.exp(p*b*s)-c/b
    err = -np.log(inv)/p-np.log(y)
    active = np.sort(np.argsort(-abs(err))[:4])
    signs = np.array([1,-1,1,-1])*(1 if p==.4 else -1)
    assert np.all(signs*err[active]>0)
    lower = np.min(abs(err[active]))
    upper = np.max(abs(err))
    assert upper-lower<1e-12
    print(f"  free rate, p={p:.1f} b={b:.12f}, c={c:.12f}, Y0={y0:.12f}")
    print(f"  lower={lower:.12f}, upper={upper:.12f}, supports", t[active])
    print("  signed residuals",err[active])


def main():
    T, N = measurements()
    b = 1/6.4
    p = 2/5
    print("cut  p     error         coefficient   initial Y    supporting times")
    for cut in (1., 1.5, 2., 2.5, 3.):
        t, y = T[T>=cut], N[T>=cut]
        two, three = (fit(t, y, b, a) for a in (p, 2*p))
        for a,(e,c,idx,y0,q) in zip((p, 2*p), (two, three)):
            print(f"{cut:3.1f}  {a:.1f}   {e:.9f}   {c:.9f}   {y0:9.6f}    {t[idx]}")
        if cut >= 2.:
            free_rate(t,y,.4 if cut==2. else .8)
        if cut != 1.5:
            continue
        free, e0 = pure(t,y,0.)
        e3 = pure(t,y,2*p)[1]
        exp_rate = (free(t[0])-free(t[-1]))/(t[-1]-t[0])
        print("  reference comparison",exp_rate,exp_rate/b,e3/e0,three[0]/two[0])
        # Both curves attain the upper error at exactly the first and last times.
        for idx in (two[2],three[2]):
            assert idx[0]==0 and idx[2]==len(t)-1
        u,v = two[4],three[4]
        zstar = u*(1+v)/(v*(1+u))
        elapsed = -np.log(zstar)/(p*b)
        assert 0<elapsed<t[-1]-t[0] and 0<u<v
        s = np.array([0., elapsed, t[-1]-t[0]])
        z = np.exp(-p*b*s)
        v2 = np.exp(-b*s/5)*(1+u*(1-z))**(-0.5)
        v3 = np.exp(-b*s/5)*(1+v*(1-z*z))**(-0.25)
        g = np.log(v2/v3)
        assert abs(g[0])<1e-13 and abs(g[-1])<1e-13 and g[1]>0
        print("  u, v",u,v)
        print("  ages",s+t[0],"relative speeds",v2,v3)
        print("  log separation",g,"critical error",np.ptp(g)/4)


if __name__=="__main__":
    main()
