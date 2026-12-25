# Sound speeds in a decaying gas of thulium atoms

Companion to 129.tex. Run the scripts from this directory. They read
the supplied CSV files and print their results. The TeX file contains all
plot coordinates or formulas and compiles independently with pdfLaTeX.

Python 3.10 or later, NumPy and SciPy are needed. The tested versions are
Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. No downloads or image files are
needed to reproduce the tables from the supplied readings. Leave assertions
enabled. On a shell supporting the following loop, run all twelve checks with

    for f in checks trap regime packet probes tm_decay fixed mechanisms fraction background inverse expansion
    do
        python3 "$f.py" || exit 1
    done

## What the scripts do

* checks.py covers the uniform inverse problem and the numerical examples in Sections 1–5, including the critical angle for upstream propagation.
* trap.py includes the 210 integer evaluations for Theorem 7.2, the polynomial coefficient checks for Lemma 7.3, the ray derivatives and their singular values. It imports the equilibrium calculation in expansion.py.
* regime.py checks the axisymmetric two-body current symbolically by integer interpolation and computes the energy, lengths and atom numbers of Sections 6–7.
* packet.py integrates the uniform mode equations and calculates the synthetic packet maxima and the area test in Section 8.
* probes.py calculates the dispersive rays and the optimal comparison of two ages in Sections 8–9. It imports packet.py, trap.py, expansion.py and tm_decay.py.
* tm_decay.py converts the 31 readings in tm_decay.csv into times and counts, checks the bounds for mixtures and the pure-power fits, then varies the time window, omissions and pixel positions in Section 9.
* fixed.py checks all 10 fits with a prescribed or capped one-body rate in Section 9, including the second optimal-age calculation. It also checks the four-point bounds on the unrestricted fits to the three late portions of the curve. It imports tm_decay.py.
* mechanisms.py compares the waiting times in the box and trap, checks the timestamp bound and simulates the separation of time scales in Section 10.
* fraction.py uses tm_decay.py to find the lower bounds on the final share of the constant fractional rate in Section 10. It checks the attaining curves against all 25 selected readings.
* background.py reproduces the sign reversal, the corrected tests, the sliding fits and the timestamp tolerances in Section 11. The rates and times in these calculations are synthetic. Only the ratio of the first and last counts in the final example is read from the data, through tm_decay.py.
* inverse.py recovers the third radius and central speeds by adaptive quadrature and scalar inversion, using 28 synthetic equilibria from expansion.py for Section 12, including both orderings of the transverse trap frequencies.
* expansion.py uses both expansion CSV files for the comparison, quadrature and energy checks, timing windows, calibration sensitivity and frequency fits, maximum absolute residuals and single-image error factors in Section 12.

## Origin and limitations of the inputs

The three CSV files are our approximate readings of published graphs. We
have no original absorption images, individual experimental runs or
independent measurements of sound. Pixel coordinates refer to page images
1191 pixels wide and 1684 high, measured from the top left. The articles
and their images are not distributed here.

* tm_decay.csv records the centers of the blue count markers after 1 s in D. A. Kumpilov et al., Phys. Rev. A 109, 033313 (2024), [preprint v4, page 9, Fig. 4(d)](https://arxiv.org/pdf/2311.06795v4).
* expansion_2024.csv records the visible vertical ranges of the marker groups in [the same preprint, page 13, Fig. 5(d)](https://arxiv.org/pdf/2311.06795v4). The calculation uses midranges, which can differ from sample means.
* expansion_2020.csv records the blue condensate markers in E. T. Davletov et al., Phys. Rev. A 102, 011302(R) (2020), [preprint, page 8, Fig. 3(a)](https://arxiv.org/pdf/2003.00346).

Optional digitization checks in tm_decay.py and expansion.py require Pillow
and local page rasters. See the script headers. Pixel coordinates can change
with rendering software. The comparisons are conditional on the models and
calibrations described in the article. Errors of fit are descriptive bounds
for those readings. They do not measure experimental uncertainty.
