"""Finite-wavelength rays in a slowly decaying trap, and two-age design.
Run python3 probes.py with NumPy and SciPy in the supplied code directory.
Length and time for rays are in micrometers and ms, for ages time is in s.
Rays use a synthetic central density and initial total loss rate.
"""
import numpy as np
from scipy.integrate import solve_ivp
from packet import alpha, speeds, d
from expansion import model
from trap import matrix, indices, u
import tm_decay

R,_ = model(np.array([0.,1.]),d/90,raw=True)
R = R*speeds[1]/np.sqrt(1-d/90)
c = speeds[[1,1,0]]
a = (R.min()/R)**2
M = np.array(matrix(*a),dtype=float)
P = np.linalg.solve(M[:19,:19],-M[:19,19:]/105)
G = M[19:,:19]@P
H = -np.array([6*ai*P[indices[tuple(3*k for k in e)]] for ai,e in zip(a,u)])
w = np.array([1.,4/7,8/21])

def flight(i,k0,fraction,rate,tol):
    # fraction of the initial GLOBAL fractional decay from two-body loss
    lam = rate*np.array([0.,fraction,1-fraction])/w/1000
    def rhs(t,state):
        b,x,k = state
        l = lam*np.array([1.,b*b,b**4])
        db = -(w@l)/5
        z = (x/(b*R[i]))**2
        g,h = G[i]@l,H[i]@l
        velocity = x*(db+(1-z)*(g+h*z))
        grad = db+g+3*(h-g)*z-5*h*z*z
        C = c[i]**2*(b*b-(x/R[i])**2)
        Cx = -2*c[i]**2*x/R[i]**2
        s = (alpha*k)**2
        W = np.sqrt(C+s)
        return np.array([db*b, velocity+(C+2*s)/W,-k*(grad+Cx/(2*W))])
    def half(t,state):
        return state[1]-R[i]/2
    half.terminal=True
    v = [1.,0.,k0]
    # Check formula for launch acceleration by complex differentiation.
    dy = rhs(0.,v)
    observed = rhs(0.,np.array(v)+1j*1e-20*dy)[1].imag/1e-20
    predicted = c[i]**4/(c[i]**2+(alpha*k0)**2)**1.5*((G[i]-2*w/5)@lam)
    np.testing.assert_allclose(observed,predicted,rtol=1e-11,atol=1e-16)
    s = solve_ivp(rhs,[0.,20.],v,events=half,rtol=tol,atol=tol/100.,method='DOP853',
                  max_step=R[i]/c[i]/24)
    assert s.success and len(s.t_events[0]) == 1
    return s.t_events[0][0]

def rays(tol):
    out=[]
    for i in [0,2]:
        for k in [0,2,4,8]:
            t = flight(i,k,0,0,tol)
            a1 = flight(i,k,0,0.5,tol)
            a2 = flight(i,k,0.5,0.5,tol)
            if not k:
                np.testing.assert_allclose(t,R[i]*np.pi/(6*c[i]),rtol=1e-10)
            out.append((i,k,k*R[i]/(2*np.pi),(1+(alpha*k/c[i])**2)**-1.5,
                        t,a1,(a2-a1)*1e6))
    return np.array(out)

if __name__ == '__main__':
    values = rays(2e-10)
    fine = rays(1e-12)
    print("R in micrometers", R, "c in mm/s",c)
    print("i k wavelengths weight frozen_ms pure_ms difference_ns")
    for row in fine: print("%d %d %.4f %.5f %.6f %.6f %+.6f"%tuple(row))
    print("Convergence of differences in ns",abs(values[:,-1]-fine[:,-1]).max())
    np.testing.assert_allclose(values[:,-1],fine[:,-1],atol=1e-4,rtol=1e-7)
    T,N = tm_decay.measurements()
    t,n = T[T>=1.5], N[T>=1.5]
    first,last = t[0],t[-1]
    co=[]
    for p in (0.,.8):
        f,_=tm_decay.pure(t,n,p)
        z = f(first)-f(last)
        co.append((np.expm1(p*z) if p else z)/(last-first))
    a,b=co
    peak = first+5/(4*a)-1/b
    def gap(times):
        age = np.array(times)-first
        return np.log1p(b*age)/4-a*age/5
    print("first, last, a, b, optimal", first,last,a,b,peak)
    print("ages, logarithmic gaps, tolerances in log units")
    for times in [[first,last],[first,peak],[first,t[abs(t-peak).argmin()]]]:
        g=gap(times)
        print(times,g,np.ptp(g)/4)
    for x in [peak,last]:
        print("time and normalized speeds",x,np.exp(-a*(x-first)/5),(1+b*(x-first))**(-.25))
    assert 0<gap(last)<gap(peak)
    assert gap(t).max() < gap(peak)
