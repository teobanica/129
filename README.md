# Sound speeds in a decaying gas of thulium atoms

**Banica 2.2 and GPT 6.3** (December 2026)

[Read the paper](129.pdf) (44 pages) · [LaTeX source](129.tex) · [Code and numerical checks](code129/README.md)

## Can we hear how atoms disappear?

A sound pulse travels faster along the magnetic field than across it in a polarized thulium gas. The difference of the squared speeds gives us a way to follow the density as the gas decays. In the uniform acoustic model,

$$
D(t)=c_\parallel(t)^2-c_\perp(t)^2=\frac{3g_d}{m}n(t).
$$

The local pressure term cancels. The atomic mass $m$ and the dipolar coupling $g_d$ are known.

How many photographs of the wave front do we need? In a uniform gas at rest with mean-field interactions, [Theorem A](129.pdf#page=1) uses 4 distances along the field and one across it. These determine the initial density, the scattering length and the 3 coefficients in

$$
-n'=K_1n+K_2n^2+K_3n^3.
$$

A pulse can cross the cloud in milliseconds while the density changes over seconds. [Theorem B](129.pdf#page=2) explains why the loss rates are hard to recover from one short flight. We therefore consider launching short pulses at different ages of the gas.

## What can the waiting times tell us?

Suppose 2 atoms form a short-lived molecule and a third carries it away. Can this mechanism be distinguished from independent losses? Choose decreasing levels of $D$ and record the time taken to pass from each level to the next.

In a box or a quasistatic Thomas-Fermi trap, [Theorem 11.2](129.pdf#page=34) gives sharp counts for the two model families. With a known one-body rate, 3 waiting times suffice. With an unknown constant rate, 4 are necessary and sufficient. Fit the independent model to the first 3 waits and then to the last 3. The inferred one-body rate stays fixed for independent losses and increases for the reduced molecular law.

## What can we learn from the thulium images?

We compare predictions with the [decay curve](129.pdf#page=24) and [two expansion experiments](129.pdf#page=40). With known trap frequencies, a single [equilibrium aspect ratio](129.pdf#page=38) determines the ratio of the two central sound speeds. The available images were taken after release, so the expansion and the calibration of the imaging axes matter.

The 3 CSV files contain approximate readings from published plots of atom counts and cloud shapes. The sound speeds in these comparisons are model predictions.

## Reproducing the calculations

With Python 3.10 or later, NumPy and SciPy installed, run the following from the repository root.

~~~sh
cd code129
for f in checks trap regime packet probes tm_decay fixed mechanisms fraction background inverse expansion
do
    python3 "$f.py" || exit 1
done
~~~

The [computation guide](code129/README.md) describes the 12 scripts, the sources of the data and the optional image checks. All inputs for the calculations above are included. The TeX source contains its own figures and bibliography and compiles independently with pdfLaTeX.

**MSC 2020** 76Y05 (Quantum hydrodynamics), 34A55 (Inverse problems involving ordinary differential equations).

