"""Trapped acoustic rays. Integer determinant certificate and numerical scales.
The algebraic check uses integer operations only. The floating-point tests
after that check use NumPy and the equilibrium routine from expansion.py.
"""
from itertools import product, permutations
from math import comb, factorial, prod

E = [p for p in product(range(4), repeat=3) if 0 < sum(p) <= 3]
indices = {e:i for i,e in enumerate(E)}
u = [(1,0,0),(0,1,0),(0,0,1)]
weights = (21,12,8)

def matrix(X,Y,Z):
    M = [[0]*22 for _ in range(22)]
    for i,a in enumerate((X,Y,Z)):
        for k,e in enumerate(E):
            if e[i] == 0:
                continue
            d = list(e)
            d[i] -= 1
            r = 2*e[i]
            if sum(d):
                M[indices[tuple(d)]][k] += a*r*(r-1)
            for j in range(3):
                w = list(d)
                w[j] += 1
                M[indices[tuple(w)]][k] -= a*r*(r-1)
            M[k][k] -= 2*a*r
        M[19+i][indices[u[i]]] = 2*a
    for j,c in enumerate(weights):
        for k,e in enumerate(E):
            m = sum(e)
            mult = factorial(m)//prod(factorial(r) for r in e)
            M[k][19+j] = 5*(c*(m==1)+21*(-1)**m*comb(j+1,m)*mult)
        for i in range(3):
            M[19+i][19+j] = -2*c
    return M

def det(M):
    """Fraction-free elimination with row pivoting, overwrites M."""
    old = sign = 1
    n = len(M)
    for k in range(n-1):
        p = next((p for p in range(k,n) if M[p][k]),None)
        if p is None:
            return 0
        if p != k:
            M[p],M[k] = M[k],M[p]
            sign *= -1
        a = M[k][k]
        for i in range(k+1,n):
            for j in range(k+1,n):
                q,r = divmod(a*M[i][j]-M[i][k]*M[k][j],old)
                assert r == 0
                M[i][j] = q
        old = a
    return sign*M[-1][-1]

def polynomial(X,Y,Z):
    def S(*powers):
        return sum(X**i * Y**j * Z**k for i,j,k in set(permutations(powers)))
    P = (2400*S(5,2,0)-1440*S(4,3,0)+13060*S(5,1,1)
         +25087*S(4,2,1)+19950*S(3,3,1)+47547*S(3,2,2))
    return -3221831062388736000*(X*Y*Z)**3*(X-Y)*(X-Z)*(Y-Z)*P

def coefficients(j,replace):
    # Determinant by first r rows and a subset of columns. Track exponents.
    # No interpolation in the sign test for the axial response.
    rows = [i for i,e in enumerate(E) if sum(e) == j]
    size = len(rows)
    basis = [matrix(*a) for a in u]
    D = {0:{(0,0,0):1}}
    for r,i in enumerate(rows):
        for mask in [mask for mask in D if mask.bit_count() == r]:
            for c,k in enumerate(rows):
                if mask & (1<<c):
                    continue
                sign = (-1)**(mask >> (c+1)).bit_count()
                if replace and E[k] == (j,0,0):
                    terms = [((0,0,0),-basis[0][i][18+j])]
                else:
                    terms = [(u[s],basis[s][i][k]) for s in range(3) if basis[s][i][k]]
                target = D.setdefault(mask | (1<<c),{})
                for m,w in D[mask].items():
                    for e,z in terms:
                        f = tuple(x+y for x,y in zip(m,e))
                        target[f] = target.get(f,0)+w*z*sign
    return [v for v in D[(1<<size)-1].values() if v]

def certificate():
    for x in range(20):
        for y in range(20-x):
            assert det(matrix(x,y,1)) == polynomial(x,y,1), (x,y)
    print("All 210 integer values agree.")
    for j in (2,3):
        for replaced in (False,True):
            co = coefficients(j,replaced)
            print("degree, replaced, count, min, max:",j,replaced,len(co),min(co),max(co))
            assert all(x*(-1 if j == 3 and replaced else 1)>0 for x in co)

def ray_example():
    import numpy as np
    from expansion import model
    eps = 21.864853023848326/90
    R,_ = model(np.array([0.,1.]),eps,raw=True)
    a = (R.min()/R)**2
    M = np.array(matrix(*a),dtype=float)
    p = np.linalg.solve(M[:19,:19],-M[:19,19:]/105)
    G = M[19:,:19]@p
    H = -np.array([6*ai*p[indices[tuple(3*k for k in e)]] for ai,e in zip(a,u)])
    w = np.array(weights)/21
    A = G-2*w/5
    assert np.allclose(G.sum(axis=0),w-1)
    assert np.allclose(H[:,:2],0)
    assert np.allclose(np.linalg.det(M),polynomial(*a),rtol=1.e-7,atol=0.)
    om = np.sqrt([1-eps,1-eps,1+2*eps])/R
    print("R in c_* ms",R,"angular rates in ms^-1",om,"frozen transits in ms",np.pi/(2*om))
    print("G",G,"H",H,"normalized accelerations",A,sep="\n")
    print("singular values",np.linalg.svd(A,compute_uv=False),"condition",np.linalg.cond(A))
    angles = np.array([.4,.9,1.35])
    for i in range(3):
        t = angles/om[i]/1000
        s,c = np.sin(angles),np.cos(angles)
        J = (-np.outer(t*s,w)/5+np.outer(c*s**2,G[i])/(2*om[i]*1000)
             +np.outer(c*s**4,H[i])/(4*om[i]*1000))
        print("axis",i,"times in s",t,"Jacobian (fraction of initial radius) in s",J)
        print("singular values (s)",np.linalg.svd(J,compute_uv=False))
        print("3-body minus 2-body (unit central rates)",J[:,2]-J[:,1])
    print("Checks passed.")

if __name__ == "__main__":
    certificate()
    ray_example()
