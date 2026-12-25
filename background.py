"""Loss tests with a background. Time in seconds, density h in initial units.
Only synthetic examples are used. The triple fit allows negative coefficients
but enforces positivity of the polynomial throughout the observation window.
"""
from functools import lru_cache
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import quad

@lru_cache(None)
def rule(order):
    z,w = np.polynomial.legendre.leggauss(order)
    return (z+1)/2,w/2

def waits(rate,levels,n=80):
    z,w=rule(n)
    l=np.log(levels[:-1]/levels[1:])
    h=levels[:-1,None]*np.exp(-l[:,None]*z)
    return l*((1/rate(h))@w)

def fit(d,levels,n=48):
    """Damped Newton for three times, using the same basis as in the text."""
    z,w=rule(n)
    l=np.log(levels[:-1]/levels[1:])
    h=levels[:-1,None]*np.exp(-l[:,None]*z)
    basis=np.stack([np.ones_like(h),h,h*h],axis=2)
    a=np.array([l.sum()/sum(d),0.,0.])
    def vals(b):
        return basis@b
    def norm(v):
        return np.linalg.norm((l*((1/v)@w)-d)/d)
    def minimum(b):
        x=[levels[-1],levels[0]]
        if b[2]>0:
            x.append(np.clip(-b[1]/(2*b[2]),*x))
        return min(b[0]+y*(b[1]+b[2]*y) for y in x)
    for _ in range(100):
        v=vals(a)
        r=norm(v)
        if r<2e-13: return a
        J=-np.einsum('ij,ijk->ik',l[:,None]*w/v**2,basis)
        step=np.linalg.solve(J,d-l*((1/v)@w))
        scale=1.
        while True:
            b=a+step*scale
            if minimum(b)>0 and norm(vals(b))<r:break
            scale*=.5
            if scale<1e-14:raise RuntimeError('No acceptable Newton step')
        a=b
    raise RuntimeError('Iteration limit')

def synthetic(G,m,z,trap=False):
    if not trap:
        return lambda h:G+m*(1+z)*h**2/(1+z*h)
    u,w=rule(64)
    s=1-u**2
    weights=2*w*u**2*s**3
    def W(h): return np.sum(weights/(1+z*np.asarray(h)[...,None]*s),axis=-1)
    return lambda h:G+m*h**2*W(h)/W(1.)

def test(d,levels,n=48):
    a=fit(d[:3],levels[:4],n)
    b=fit(d[1:],levels[1:],n)
    return a,b,b[0]-a[0]

def margin(d,levels,known):
    # Alternating changes of the elapsed times, with the first timestamp
    # allowed to vary. Find the first loss of a strict sign.
    sign=np.array([-1.,1.,-1.,1.])
    def f(delta):
        a,b,v=test(d+sign*(2*delta),levels)
        return known-a[0] if known is not None else v
    return brentq(f,0,min(d)*.05)

if __name__=='__main__':
    G=1/6.4
    for trap in (False,True):
        for r in (1.2,1.5,2.):
            levels=r**(-np.arange(5,dtype=float))
            law=synthetic(G,.3,.5,trap)
            d=waits(law,levels)
            a,b,v=test(d,levels)
            diff=1-d[0]*d[2]/d[1]**2
            m3=margin(d,levels,G)
            m4=margin(d,levels,None)
            print('trap',trap,'r',r,'d:',d)
            print('naive, early, late, difference, margins (ms)',diff,a[0],b[0],v,1000*m3,1000*m4)
            print('surrogate',a)
            assert 0<a[0]<b[0]<G and min(a)>0 and min(b)>0
            aa,bb,vv=test(d,levels,96)
            np.testing.assert_allclose(np.r_[aa,bb,vv],np.r_[a,b,v],atol=2e-11,rtol=2e-10)
            through=waits(lambda h:a[0]+h*(a[1]+a[2]*h),levels)
            np.testing.assert_allclose(through[:3],d[:3],rtol=2e-12)
            print('predicted fourth',through[3])
            assert through[3]>d[3]
            assert max(abs(test(through,levels)[2]),abs(test(through,levels)[0][0]-a[0]))<1e-11
            assert np.allclose(d,[quad(lambda x:1/law(np.exp(-x)),j*np.log(r),
                       (j+1)*np.log(r),epsabs=1e-12)[0] for j in range(4)],rtol=1e-11)

    # Search for a reversal of the uncorrected rule as m/G increases.
    # This is a numerical minimum on a grid with local refinement.
    from scipy.optimize import minimize_scalar
    def raw(M,z):
        d=waits(synthetic(1.,M,z),np.array([1.,.5,.25,.125]))
        return 1-d[0]*d[2]/d[1]**2
    def crossing(logz):
        z=np.exp(logz)
        return brentq(lambda M:raw(M,z),1.,1.e7)
    grid=np.linspace(-5,7,121)
    x=np.array([crossing(t) for t in grid])
    i=x.argmin()
    ans=minimize_scalar(crossing,bounds=grid[[i-1,i+1]],method="bounded")
    print("r=2 numerical crossing minimum m/G, z:",ans.fun,np.exp(ans.x))
    assert 28<ans.fun<31 and abs(raw(ans.fun,np.exp(ans.x)))<1.e-10
    # The numerical crossing is illustrative. The universal 7 bound is analytic.

    # Sliding windows for the two panels of Section 11.
    levels = 1.5**(-np.arange(10,dtype=float))
    for g in (0.,G):
        d=waits(synthetic(g,.3,.5),levels)
        raw_stat=1-d[:-2]*d[2:]/d[1:-1]**2
        diff=np.array([fit(d[i:i+3],levels[i:i+4])[0]-g for i in range(len(d)-2)])
        assert np.all(np.diff(diff)>0) and max(diff)<0
        assert np.all(-diff<.45*.5*levels[:-3]*levels[1:-2]*levels[2:-1])
        print("Sliding triples, Gamma",g)
        for v in (raw_stat,diff):
            print(" ".join(f"({i+1},{x:.8f})" for i,x in enumerate(v)))
    # Use only the observed range of counts, not measured crossing times.
    from tm_decay import measurements
    T,N=measurements()
    ratio=N[T>=1.5][0]/N[-1]
    r=ratio**.1
    levels=r**(-np.arange(5,dtype=float))
    g=2*G/5
    d=waits(synthetic(g,.3,.5,True),levels)
    print("Count ratio, r, central background and synthetic waits:",ratio,r,g,d)
    print("Margins in microseconds (known, unknown):",
          1e6*margin(d,levels,g), 1e6*margin(d,levels,None))
