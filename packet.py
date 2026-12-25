"""Finite-wavelength experiment for the thulium manuscript. No input files.

Run python3 packet.py with NumPy and SciPy. Units are micrometers and
milliseconds, with frequencies in radians per millisecond. The assumed
density, packet and loss rates are synthetic; no measured signals are used.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np
from scipy.constants import hbar, physical_constants, mu_0, pi, atomic_mass
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
from scipy.special import roots_legendre


mass = 168.934 * atomic_mass
a0 = physical_constants["Bohr radius"][0]
mag = 4 * physical_constants["Bohr magneton"][0]
d = mu_0 * mag**2 * mass / (12 * pi * hbar**2 * a0)
alpha = hbar / (2 * mass) * 1e9
speeds = 1e3*np.sqrt(4*pi*hbar**2*1e20*a0/mass**2*np.array([90+2*d,90-d]))
kstar, w = 2., 1.5
T = 6.

def response(k,c,rate,mix,times,rtol=2e-12):
    # r=n/n0, mix is the initial fractional contribution of two-body loss.
    # rhs uses h=L/n, ell=L', b=ell*h-L*L''.
    k = np.atleast_1d(k)
    F0 = np.ones(k.size)
    omega = k * np.sqrt(c*c+(alpha*k)**2)
    ell0 = rate*(3-mix)
    def rhs(t,state):
        r = state[0].real
        F,V = np.split(state[1:],2)
        h = rate*r*(mix+(1-mix)*r)
        ell = rate*r*(2*mix+3*(1-mix)*r)
        b = -3*h*rate*(1-mix)*r*r
        return np.concatenate(([-r*h],V,-(ell+h)*V-(b+k*k*(c*c*r+(alpha*k)**2))*F))
    Q = np.concatenate(([1.],F0, -ell0-1j*omega))
    out = solve_ivp(rhs,(0,times[-1]),Q,t_eval=times,method="DOP853",
                    atol=rtol*.05,rtol=rtol)
    assert out.success
    F,V = np.split(out.y[1:],2)
    r = out.y[0].real
    W = -np.imag(F.conj()*V)/omega[:,None]
    Wexact = r**3*(mix+(1-mix)*r)
    assert np.max(abs(W-Wexact)) < 300*rtol
    return F,r

def envelope(c,rate,mix,M=160):
    # Gauss-Legendre quadrature applied to the positive-frequency spatial integral.
    k, quadrature = roots_legendre(M)
    k = (k+1)*4
    F, _ = response(k,c,rate,mix,np.array([T]))
    weights = np.exp(-.5*(w*(k-kstar))**2)-np.exp(-.5*(w*(k+kstar))**2)
    weights *= quadrature
    H = weights*F[:,0]/weights.sum()
    def value(x):
        return np.dot(H,np.exp(1j*k*x))
    def sq(x):
        return abs(value(x))**2

    def derivative(x):
        z = np.exp(1j*k*x)
        return (np.vdot(np.dot(H,z),np.dot(H*1j*k,z))).real
    grid = np.linspace(-5.,15.,201)
    i = np.argmax([sq(x) for x in grid])
    assert 0 < i < grid.size-1
    x = brentq(derivative,grid[i-1],grid[i+1],xtol=1.e-13)
    return x,abs(value(x))

def index(y):
    a,b,c = y
    return (a-2*b+c)/(a+2*b+c)

def area_test(c,rate,mix,step=.0125):
    grid = np.linspace(0,T,round(T/step)+1)
    Q, r = response(kstar,c,rate,mix,grid,rtol=5.e-14)
    periods = grid[[len(grid)//3,2*len(grid)//3,-1]]
    assert np.allclose(periods,[T/3,2*T/3,T])
    area = (1-r[[len(grid)//3,2*len(grid)//3,-1]]**2)/(2*rate)
    exact = index(periods/area)
    def polygons(stride):
        z=Q[0,::stride]
        assert (z.size-1)%3==0
        increments = -np.imag(z[:-1].conj()*z[1:])
        return np.cumsum(increments)[(z.size-1)//3-1::(z.size-1)//3]
    S1,S2,S3,S4 = [polygons(j) for j in (8,4,2,1)]
    raw = index(periods/S1)
    extrap = index(periods/((4*S2-S1)/3))
    fine = index(periods/((4*S4-S3)/3))
    return exact,raw,extrap,fine

if __name__=="__main__":
    print("Speeds, alpha",speeds,alpha)
    s = (alpha*kstar)**2
    vg = (speeds**2+2*s)/np.sqrt(speeds**2+s)
    ratio = (vg[0]**2-vg[1]**2)/(speeds[0]**2-speeds[1]**2)
    assert abs(ratio-1+s**2/np.prod(speeds**2+s)) < 1e-14
    print("Squared group-speed contrast relative to acoustic contrast",ratio)
    for c in speeds:
        g=(c**2+2*(alpha*kstar)**2)/np.sqrt(c**2+(alpha*kstar)**2)
        print("acoustic, group", c*T,g*T)
        for rate in (0.,.0005,.005,.05):
            a = np.array(envelope(c,rate,0))
            b = np.array(envelope(c,rate,.5))
            print("rate",rate,"pure",a,"mixed",b,"difference",a-b)
            print("physical values in table", *(f"{v:.5f}" for v in [a[0],b[0],a[1],b[1]]))
            for mix,base in [(0,a),(.5,b)]:
                ref=np.array(envelope(c,rate,mix,256))
                print("grid change",ref-base)
                assert np.max(abs(ref-base))<2.e-10
                if rate>0:
                    exact,raw,quad,fine=area_test(c,rate,mix)
                    print("area index (exact from n, polygon h=.1, extrapolated, fine):",
                          *(f"{v:.8g}" for v in [exact,raw,quad,fine]))
                    assert abs(exact-fine)<2.e-11
                    if mix == 0:
                        assert abs(exact) < 1.e-10
                    else:
                        assert exact > 0
    print("Packet checks passed.")
