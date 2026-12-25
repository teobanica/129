"""Dipolar Thomas-Fermi expansion, using NumPy and SciPy.

Run python3 expansion.py. The two CSVs contain pixel readings, not raw data.
Coordinates in 1191 x 1684 page rasters, origin at the top left (zero-based).
Sources: Davletov et al. arXiv:2003.00346, p.8 Fig.3a, and Kumpilov et al.
arXiv:2311.06795, p.13 Fig.5d. The 2020 measurements are the blue condensate
markers, not the orange thermal markers. The 2024 midranges summarize all
visible points per time. They are NOT means of the individual measurements.
To repeat the digitization with access to comparable rasters, supply two local
RGB raster paths in chronological order (optional, requires Pillow). Slight
changes in rendering, compression and antialiasing can shift the readings.
"""
import sys
from itertools import product
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares, minimize_scalar
from functools import lru_cache

DIP = 21.864853023848326  # Bohr radii, 168.934 u and 4 mu_B
FREQ = (23.,137.,197.)   # Hz

@lru_cache(None)
def rule(order):
    r,w = np.polynomial.legendre.leggauss(order)
    t = (1+r)/2
    return 1/t**2-1,w/t**3

def coeff(R,j=2,order=48):
    # s = min(R)^2 (t^(-2) - 1), with the smallest radius scaled to 1.
    s,w = rule(order)
    sizes = R/np.min(R)
    b = sizes**2
    U = 1/(b[:,None]+s)
    f = .5*np.prod(sizes)*w*U[j]*np.sqrt(U.prod(axis=0))
    K = b*(U@f)
    K[j]*=3
    return K, f.sum()

def model(times,eps,freq=FREQ,j=2,order=48,tol=2e-10,raw=False):
    # radii in units of c_* times 1 ms; c_*^2=g n_peak(0)/m
    om = np.array(freq)*2*np.pi/1000
    def pressure(r):
        return 1-eps+3*eps*coeff(r,j,order)[0]
    def residual(z):
        r = np.exp(z)
        return (.5*(om*r)**2-pressure(r))
    R0 = np.exp(least_squares(residual,np.log(np.sqrt(2)/om),gtol=1e-13,ftol=1e-13,xtol=1e-13).x)
    assert np.max(abs(residual(np.log(R0)))) < 1e-9
    V0 = np.prod(R0)
    def rhs(t,y):
        r=y[:3]
        return np.hstack((y[3:],2*pressure(r)*V0/(r*np.prod(r))))
    s=solve_ivp(rhs,(0,max(times)), np.r_[R0,[0]*3], method='DOP853',t_eval=times,rtol=tol,atol=tol*.1)
    if not s.success: raise RuntimeError(s.message)
    if raw: return R0,s.y
    return s.y[2]/s.y[0]

def marks(path,year):
    """Digitize marker extents inside narrow strips, optional check only."""
    from PIL import Image
    page=np.asarray(Image.open(path).convert('RGB')).astype(float)
    assert page.shape[:2]==(1684,1191)
    x,y=np.arange(1191),np.arange(1684)
    mask=page[:,:,2]-page[:,:,0]>39
    earlier=(year==2020)
    times=np.arange(4.5,16.75,.5) if earlier else np.arange(0.,17.75,.5)
    for t in times:
        col=230+30.45*(t-4) if earlier else 688+20*t
        width=mask[:,abs(x-col)<5].sum(axis=1)
        if earlier:
            # Remove the legend, thin theory curve and error-bar stems.
            p=y[(width>=6)&(y>(406 if t<9 else 347))&(y<570)]
            peak=p[np.argmax(width[p])]
            p=p[abs(p-peak)<8]
        else:
            p=y[(width>=3)&(y>661)&(y<872)]
        yield t,min(p),max(p)

def observations(year):
    data=Path(__file__).with_name(f'expansion_{year}.csv')
    t,lo,hi=np.loadtxt(data,delimiter=',',skiprows=1).T
    # Graph axes: in 2020 y=584.5 and 404.5 denote 0.5 and 2.0;
    # in 2024 y=880.5 and 705.5 denote 0.0 and 1.5.
    offset,slope=(644.5,120.) if year==2020 else (880.5,175/1.5)
    if len(sys.argv)==3:
        raster=sys.argv[1 if year==2020 else 2]
        new=np.array(list(marks(raster,year)))
        print(year,'maximum absolute shift in pixels vs CSV:',
              abs(new[:,1:]-np.array([lo,hi]).T).max())
    return t,(offset-(lo+hi)*.5)/slope

def check(t,eps):
    r0,y=model(t,eps,raw=True)
    V0=np.prod(r0)
    C=np.array([coeff(r)[1] for r in y[:3].T])
    energy=np.sum(y[3:]**2,axis=0)*.5+2*(1-eps+3*eps*C)*V0/y[:3].prod(axis=0)
    E0=2*(1-eps+3*eps*coeff(r0)[1])
    err=max(abs(energy/E0-1))
    alt=max(abs(y[2]/y[0]-model(t,eps,order=96,tol=1.e-12)))
    assert max(err,alt)<1e-8
    print('energy relative drift and quadrature/solver check:',err,alt)

def sensitivity(t,h):
    eps=DIP/90
    r=model(t,eps)
    g=(model(t,eps+h)-model(t,eps-h))/(2*h)
    perp=g-(g@r)/(r@r)*r
    return np.linalg.norm(g)/np.linalg.norm(perp)

def rho(e):
    return np.sqrt((1+2*e)/(1-e))

def fit2020(t,q,freq=FREQ):
    def rms(e):
        return np.sqrt(np.mean((model(t,e,freq,tol=3e-9)-q)**2))
    ans=minimize_scalar(rms,bounds=(0.,.9),method='bounded',options={'xatol':1.e-7})
    assert ans.success
    return ans.x,ans.fun,rms(DIP/90)

def fit2024(t,q,e):
    # The middle frequency is imposed here as an illustration of confounding.
    def freqs(pair):
        x,z=pair
        return x,np.sqrt(x*z),z
    def err(pair):
        return model(t,e,freqs(pair),tol=5.e-9)-q
    ans=least_squares(err,[50.,130.],bounds=([10.,30.],[120.,300.]),ftol=1.e-10,xtol=1.e-10)
    assert ans.success
    return freqs(ans.x), np.sqrt(np.mean(ans.fun**2))

def series(t,q):
    print(' '.join(f'({a:g},{b:.4f})' for a,b in zip(t,q)))

def main():
    np.set_printoptions(precision=5)
    t,q=observations(2020)
    print('2020: digitized ratios and grid for model plot')
    series(t,q)
    grid=np.arange(4.,16.8,.5)
    for e in (0.,DIP/101,DIP/90,DIP/79):
        print('e, speed ratio, RMS', e,rho(e),np.sqrt(np.mean((model(t,e)-q)**2)))
        series(grid,model(grid,e))
    print('Rz/Rx at 16.5 ms, field x/y/z:',
          [float(model([16.5],DIP/90,j=j)[0]) for j in (0,1,2)])
    check(t,DIP/90)
    for start in [4.5,8,10,12,14]:
        ix=t>=start
        e,rms,nom=fit2020(t[ix],q[ix])
        print(f'start {start}: count {sum(ix)} e {e:.6f} ratio {rho(e):.5f} RMS {rms:.5f} nominal {nom:.6f}')
        if start==4.5:
            check(t,e)
            for emax in (DIP/90,e):
                dev = np.abs(model(t,emax)-q)
                print("maximum absolute deviation, e, residual, time (ms):",
                      emax,dev.max(),t[np.argmax(dev)])
            series(grid,model(grid,e))
        if start in (4.5,14):
            factors=[sensitivity(t[ix],h) for h in (1e-4,5e-5)]
            assert abs(factors[0]/factors[1]-1)<2e-5
            print('sensitivity factors',np.array(factors))
            corners=[fit2020(t[ix],q[ix],f)[0] for f in product([22,24],[131,143],[196,198])]
            print('frequency corner range',min(corners),max(corners))
    ages=np.array([0.,4.5,10.,16.5])
    e0=DIP/90
    results=[]
    for step in (1e-4,5e-5):
        dlog=np.log(model(ages,e0+step)/model(ages,e0-step))/(2*step)
        ampl=3/(2*(1+2*e0)*(1-e0)*abs(dlog))
        results.append(np.c_[ages,model(ages,e0),dlog,ampl])
    print("single-image sensitivity, time, ratio, log derivative, amplification")
    print(results[-1])
    np.testing.assert_allclose(results[0],results[1],rtol=1e-6)
    t,q=observations(2024)
    print('2024: digitized midranges')
    series(t,q)
    for e in [.15,.25,.40]:
        f,rms=fit2024(t,q,e)
        print(f'e {e:.2f} speed ratio {rho(e):.4f} f {np.array(f)} RMS {rms:.5f}')
        series(t,model(t,e,f))
    print('Expansion checks passed.')

if __name__=='__main__':
    main()
