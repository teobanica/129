"""Condensed-atom counts from Kumpilov et al., PRA 109, 033313 (2024).
Preprint https://arxiv.org/pdf/2311.06795v4 page 9, Fig. 4(d).
Run python3 tm_decay.py with NumPy. Approximate digitized data only.

The optional argument --raster page9.png repeats the extraction on a rendering
of the cited PDF page in 1191 x 1684 pixels. Requires Pillow and SciPy. Other
renderers can shift/merge markers. The supplied pixel coordinates define the
reproducible input to all reported calculations. No scan is redistributed.
"""
from pathlib import Path
from itertools import combinations
import argparse
import numpy as np

SX, SY = 66.758, 11.444  # pixels per second and per 1000 condensed atoms
X0, Y0 = 697.117, 1105.686  # zero ticks, top left pixel center at (0,0)
CENTERS = Path(__file__).with_name("tm_decay.csv")


def extract(file):
    from PIL import Image
    from scipy import ndimage as ndi
    img = np.asarray(Image.open(file).convert("RGB"), dtype=int)
    assert img.shape == (1684, 1191, 3)

    def center(row, tick):
        ix = np.arange(tick - 1, tick + 2)
        return np.average(ix, weights=255 - row[ix])

    tx = [center(img[1107,:,0], x) for x in (697,764,831,897,964,1031)]
    ty = [center(img[:,1033,0], y) for y in (1106,1048,991,934)]
    print("tick fits (slope, intercept):", np.polyfit(range(6), tx, 1),
          np.polyfit([0,5,10,15], ty, 1))
    # Blue data disks and the much narrower blue theoretical line.
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[901:1110,759:1035] = True
    mask &= img[:,:,2]-img[:,:,0] > 55
    d = ndi.distance_transform_edt(mask)
    y,x = np.where((d==ndi.maximum_filter(d,5)) & (d>2))
    hits = sorted((i,j) for i,j in zip(x,y) if i>=765)
    groups = []
    for i,j in hits:
        if not groups or i-groups[-1][-1][0]>1:
            groups.append([])
        groups[-1].append((i,j))
    return np.array([np.mean(group, axis=0) for group in groups])


def measurements():
    x,y = np.loadtxt(CENTERS, delimiter=",", skiprows=1, unpack=True)
    t = (x-X0)/SX
    n = (Y0-y)/SY
    assert np.all(np.diff(t)>0) and np.all(n>0)
    return t,n


def log_chord(t, ta, tb, a, b, p):
    s = (t-ta)/(tb-ta)
    if p == 0:
        return (1-s)*np.log(a)+s*np.log(b)
    value = (1-s)*a**(-p)+s*b**(-p)
    assert np.all(value>0)
    return -np.log(value)/p


def triple(t, n, p, both=False):
    """Lower bound for all mixtures of powers >=p; both signs for pure p."""
    ii = np.array(list(combinations(range(len(n)),3)))
    i,j,k = ii.T
    gap = (np.log(n[j])-log_chord(t[j], t[i], t[k], n[i], n[k], p))/2
    arg = np.argmax(abs(gap) if both else gap)
    return gap[arg], ii[arg]


def pure(t, n, p):
    """Pure-power fit from the largest absolute triple. Check all residuals.
    This certificate works for these data. It need not always provide a
    decaying, positive curve outside the winning triple on arbitrary input.
    """
    g, (i,j,k) = triple(t,n,p,True)
    assert n[i] > n[k]
    def curve(u):
        return g + log_chord(u, t[i], t[k], n[i], n[k], p)
    error = max(abs(np.log(n)-curve(t)))
    assert abs(error-abs(g)) < 1.e-10
    return curve,error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raster", help="Optional raster check, see docstring.")
    args = parser.parse_args()
    if args.raster:
        measured = extract(args.raster)
        raw = np.loadtxt(CENTERS, delimiter=",", skiprows=1)
        print("markers:",len(measured))
        if raw.shape == measured.shape:
            print("max pixel discrepancy:", np.max(abs(raw-measured)))
    T,Y = measurements()
    print("Digitized values (seconds, thousands)")
    print(" ".join(f"({a:.4f},{b:.4f})" for a,b in zip(T,Y)))
    for cut in (1,1.5,2,2.5,3):
        t,n = T[T>=cut],Y[T>=cut]
        print(f"\nAfter {cut:.1f} s, {len(t)} points. Mixed lower and pure upper:")
        for p in (0.,.4,.8):
            low,support = triple(t,n,p)
            curve,err = pure(t,n,p)
            print(f"p={p:.1f}  {low:.8f}  {err:.8f}  "
                  f"triple at {t[support]}  observed {n[support]}")
            if cut==1.5:
                print("multiplicative error", np.exp(err))
                print("predicted at triple", np.exp(curve(t[support])))
                print("unshifted chord at middle",n[support[1]]*np.exp(-2*low))
                span = t[-1]-t[0]
                z = curve(t[0])-curve(t[-1])
                coefficient = np.expm1(p*z)/span if p else z/span
                print("initial count, shape coefficient:", np.exp(curve(t[0])), coefficient)
                report_t = t[triple(t,n,.8)[1]]
                print("normalized speeds at pure-3 triple:", np.exp((curve(report_t)-curve(t[0]))/5))
                print("coordinates of fitted curve")
                print(" ".join(f"({a:.4f},{np.exp(curve(a)):.4f})"
                               for a in np.linspace(t[0], t[-1], 35)))
        if cut!=1.5:
            continue
        # Simultaneous one-pixel stress test at fixed window membership.
        i,j,k = triple(t,n,.8)[1]
        ht,hN = 1/SX,1/SY
        assert min(np.diff(t))>2*ht and n[i]-hN>n[k]+hN
        # Lower bound via the same witness with the most favorable readout.
        lo = (np.log(n[j]-hN)-log_chord(t[j]-ht,t[i]+ht,t[k]+ht,
                                         n[i]+hN,n[k]+hN,.8))/2
        # Upper bound via the original exponential, checking endpoint errors.
        curve,_ = pure(t,n,0)
        hi = max(np.max(abs(np.log(n+z*hN)-curve(t+w*ht)))
                 for z in (-1,1) for w in (-1,1))
        print(f"1-pixel perturbation: pure 3 lower {lo:.7f}, exponential upper {hi:.7f}")
        assert lo>hi
        # Remove one observation and compare a pure-3 lower bound with
        # the sharp exponential fit recomputed on the remaining data.
        leave = []
        for r in range(len(t)):
            tt,nn = np.delete(t,r),np.delete(n,r)
            leave.append((triple(tt,nn,.8)[0],pure(tt,nn,0)[1]))
        print("Leave-one-out, smallest pure 3 lower and largest exponential upper:",
              min(a for a,b in leave),max(b for a,b in leave))
        assert min(a-b for a,b in leave)>0


if __name__=="__main__":
    main()
