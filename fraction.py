"""Sharp bound on the share of the constant fractional rate at the last age."""
import numpy as np
from itertools import combinations
from scipy.optimize import brentq
from tm_decay import measurements
p = 0.4

def logmean(a,b,w,F):
    # log of the upper curve at fractional time w between counts a and b
    u=(b/a)**p
    if F == 0:
        q = w+(1-w)*u
    else:
        q = 1+np.expm1((1-w)*np.log1p(F*(u-1)))/F
    return np.log(b)-np.log(q)/p

def check(t,y,F):
    i,j,k=np.array(list(combinations(range(len(t)),3))).T
    good=y[i]>y[k]
    i,j,k=i[good],j[good],k[good]
    w = (t[j]-t[i])/(t[k]-t[i])
    errors = (np.log(y[j])-logmean(y[i],y[k],w,F))/2
    arg = np.argmax(errors)
    triple=i[arg],j[arg],k[arg]
    i,j,k=triple
    gap = errors[arg]
    curve=logmean(y[i],y[k],(t-t[i])/(t[k]-t[i]),F)+gap
    return gap,triple,np.max(abs(curve-np.log(y)))

if __name__ == "__main__":
    T,N=measurements()
    t,y=T[T>=1.5],N[T>=1.5]
    for err in (0.111,0.115,0.12,0.13,0.14,0.15):
        F=brentq(lambda f:check(t,y,f)[0]-err,0,1,xtol=1e-14)
        gap,idx,fit=check(t,y,F)
        assert idx[2]==len(t)-1 and max(abs(fit-err),abs(gap-err))<1e-10
        assert check(t,y,F-1e-7)[0]>err>check(t,y,F+1e-7)[0]
        # Verify the coefficients of the attaining curve, in the units of
        # Section 9, with Y in thousands of atoms.
        i,j,k=idx
        b1=-np.log1p(F*((y[k]/y[i])**p-1))/(p*(t[k]-t[i]))
        b2=b1*(1-F)/(F*(np.exp(err)*y[k])**p)
        z=(np.exp(err)*y[k])**(-p)
        U=(z+b2/b1)*np.exp(p*b1*(t-t[k]))-b2/b1
        assert b1>0 and b2>0 and min(U)>0
        assert abs(np.max(abs(-np.log(U)/p-np.log(y)))-err)<1e-10
        print(err,F,gap,idx,t[list(idx)],fit,'b1,b2',b1,b2)
