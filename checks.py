"""Numerical checks for Sound speeds in a decaying gas of thulium atoms.
Run python3 checks.py with NumPy and SciPy installed. No input data files.
"""
import numpy as np
from scipy.constants import atomic_mass, hbar, mu_0, physical_constants, pi
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from itertools import combinations

a0 = physical_constants["Bohr radius"][0]
mag = 4 * physical_constants["Bohr magneton"][0]
mass = 168.934 * atomic_mass
d = mu_0 * mag**2 * mass / (12 * pi * hbar**2 * a0)
rho0 = np.sqrt((90 - d)/(90 + 2*d))
x = np.array([1-np.sqrt(3/7), 1, 1+np.sqrt(3/7), 2])/2

def data(par, T, times=x):
    """Distances and analytic sensitivities in fixed dimensionless units.

    par = (initial axial speed, q1, q2, q3, transverse/axial ratio)
    with -2 v'/v = q1 + q2 v**2 + q3 v**4. All times positive and
    distinct. The last axial time also has a transverse observation.
    """
    v0, a, b, c, rho = par
    def rhs(t, y):
        v = y[0]
        u = v*v
        rate = -(a + b*u + c*u*u)/2
        dv = -(a + 3*b*u + 5*c*u*u)/2
        source = -0.5*v*np.array([0, 1, u, u*u])
        return np.r_[v*rate, v, dv*y[2:6]+source, y[2:6]]
    initial = np.zeros(10)
    initial[0] = v0
    initial[2] = 1
    sol = solve_ivp(rhs, (0,T), initial, t_eval=T*times, method="DOP853",
                    rtol=4e-14, atol=2e-16, max_step=T/12)
    if not sol.success:
        raise RuntimeError(sol.message)
    axial = sol.y[1]
    obs = np.r_[axial, rho*axial[-1]]
    J = np.zeros((len(times)+1,5))
    J[:-1,:4] = sol.y[6:10].T
    J[-1,:4] = rho*J[-2,:4]
    J[-1,4] = axial[-1]
    return obs, J

def summary():
    print("Dipole length in Bohr radii", d)
    for a in (79,90,101):
        speeds = 1e3*np.sqrt(4*pi*hbar**2*1e20*a0/mass**2*np.array([a+2*d,a-d]))
        print("a (Bohr), speeds (mm/s), ratio:", a, *speeds, speeds[0]/speeds[1])
        if a == 90:
            # Constant relative normal drift. Rotate the polarization at fixed a.
            drift = 1.0  # mm/s
            along, across = speeds
            theta = np.arccos(np.sqrt((drift**2-across**2)/(along**2-across**2)))
            print("Critical angle (degrees)", np.degrees(theta))
            for angle in [0., np.pi/4, theta, np.pi/2]:
                c = np.hypot(along*np.cos(angle), across*np.sin(angle))
                print("Angle and extreme signed speeds (mm/s)", np.degrees(angle),
                      drift-c, drift+c)
            assert abs(np.hypot(along*np.cos(theta), across*np.sin(theta))-drift) < 1e-13
            assert drift-along < 0 < drift-across
    print("Pure losses: s, r1/s, r2/s, r3/s")
    for s in (.05,.25,.5,1,2):
        r = [-2*np.expm1(-s/2),2*np.expm1(.5*np.log1p(s)),
             2*np.expm1(.75*np.log1p(2*s))/3]
        print(s, " ".join(f"{z/s:.5f}" for z in r))
        for j in range(3):
            par=[1,*np.eye(3)[j],rho0]
            assert abs(data(par,s)[0][-2]-r[j])<1e-12
    par = np.array([1.,.2,.3,.5,rho0])
    # At v0=1 and q1+q2+q3=1, eta=-1, and det(d b/d q)=1/8.
    factor = x.prod()*np.prod([b-a for a,b in combinations(x,2)])/(2*6*12*8)
    print("times",x,"rho",rho0)
    print("T, smallest singular value, condition number, |det|/T^11, relative to limit")
    for T in (1,.5,.25,.125,.0625,.03125,.01,.005):
        obs,J = data(par,T)
        svals = np.linalg.svd(J,compute_uv=False)
        scaled=abs(np.linalg.det(J))/T**11
        print(f"{T:g} {svals[-1]:.6g} {svals[0]/svals[-1]:.6g} {scaled:.6g} {scaled/factor:.6g}")
    assert abs(scaled/factor-1)<.04
    print("Exact synthetic test at T=1 (rounding below is for display only)")
    target,J=data(par,1.)
    print("distances", target)
    I = np.eye(5)
    step = 1.e-5
    finite=np.column_stack([(data(par+step*e,1.)[0]-data(par-step*e,1.)[0])/(2*step) for e in I])
    assert np.max(abs(finite-J))<1e-9
    fit=least_squares(lambda p: 1e5*(data(p,1.)[0]-target),
                      [.95,.4,.4,.2,.65],jac=lambda p:1e5*data(p,1.)[1],
                      bounds=([0]*5,[np.inf]*4+[1]), xtol=1.e-13,gtol=1.e-13,ftol=1.e-13)
    print("fit",fit.x)
    assert fit.success and np.max(np.abs(fit.x-par))<1e-8
    print("Rounded positions:", " ".join(f"{z:.6f}" for z in target))
    alternative = [1.00044609,.30581720,0,.70835260,rho0]
    change = data(alternative,1.)[0]-target
    print("Change when fitting without two-body loss", change)
    assert np.max(abs(change)) < 1.6e-5
    for T in (1.,.5,.25,.125,.0625):
        distance = data(par,T)[0][-2]-data([1,.35,0,.65,rho0],T)[0][-2]
        print("T and normalized separation:",T,160*distance/T**4)
        assert 0 < distance < T**4/160
    print("All checks passed.")

if __name__ == "__main__":
    summary()
