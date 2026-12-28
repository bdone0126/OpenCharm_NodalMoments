# Numerical supplement
## Identifiability of radial nodes in open-charm production

This archive checks the paper starting at the tabulated reduced Bethe–Salpeter decay traces. The hypotheses, charges, bin selection, source coefficients and moment witnesses are fixed. The archive contains neither raw detector events nor the original bound-state wave functions or solver. It verifies witnesses and predictions without repeating the historical parameter searches. This distinction matters for non-unique minima.

### Running the checks

Use a fresh writable directory and a Python environment with the packages in requirements.txt. The reference run used CPython 3.14.4 and the listed versions. With the dependencies installed, verification is offline.

    python3 -m pip install -r requirements.txt
    python3 verify.py

Run without Python optimization. The verifier checks the bundled digests, runs the tests below and writes four vector plots to figures/. It caches fonts in build/. The source package for the article already contains the plots. Font and PDF bytes can differ across platforms. The ball-arithmetic tables compare formatted values for the reference FLINT version. Keep those dependencies fixed for an exact replay.

### Files and evidence

| File | What the check does | Tables and input arrays in data/ |
|---|---|---|
| inverse.py | Compares the two current identities with an independent exact linear solution for 3632 fixtures and separate boundary controls | check_inverse, check_inverse_controls and checks.json at the archive root |
| roots.py | Reconstructs the direct and projected columns, isolates 240 critical determinants using 224-bit balls and tests the charge-transfer boxes | norm, grid, match, vertices, scheme, trace, roots, check_isolation, check_transfer |
| screen.py | Evaluates two-sided norm lower bounds, 96 branch tests for the three ambiguous cases and two explicit completions | screen.npz, completion, dual, decisions |
| completion_check.py | Checks both bounded completions at the isolated roots using 224-bit balls, certified threshold integrals, the symmetry correction and positive principal minors | roots, check_isolation, contacts, screen and trace inputs used by roots.py |
| kernels.py | Recomputes both sets of inverse continuum blocks from the packet prescription, weights and external legs. Checks the case 13 vertices against the ten-wave trace | trace, real.npz, response.npz, screen.npz |
| physics.py | Evaluates four complex energies per contact pair, ten-wave determinants, all 18 predictions for both reference means, parallel-source controls and 90 fixed and individual comparisons | contacts.npz, amplitudes, transfer, rates, parameters, parallel, background, individual, fixed, counts, weights |
| moment.py | Uses a Schur complement and an orthogonal projector to check the common-test bounds at 192 and 320 bits, including deliberate rounding and analytic toy examples | pair, critical, check_moment, check_roundoff, check_toy |
| audit.py | Independently checks the signed width, source sign and both orthogonal branches, root containment and refinements, momentum-space loop integrals, raw contact identities, helicity bilinears, threshold witnesses and PV spectral density in the physical angle | contacts, screen, roots, check_isolation, real, response, parameters, pair, critical |
| figures.py | Regenerates the root inventory, contact pairs, binned comparisons and angular projection with mixture margins | same data as above |

A table name without an extension refers to a CSV file. Names beginning with check_ are the expected outputs of the exact checks. All NPZ files contain numerical arrays only. The archive also retains diagnostic columns in the original tables. The tests use the keys specified by the code. No interpretation of unused fit diagnostics as data is intended.

### Conventions and decoding

1. The input unit of energy is GeV, except where MeV is indicated. In roots.csv, legacy means the direct trace, projected includes the two time-like Dirac matrices, BS sets the first matching energy to 4.110 and old selects the higher anchor. Digits of partition group the five labels PP, PV, P0, P2 and F2. Repeat the first group for the second PP row. The defining intervals are [lo/den,hi/den]. The independent check uses its own scale column. The four consecutive pairs of columns a2 through a9 are the undeformed and weighted reduced components or their trace inputs. The common 3S row has s=999 in match.csv.
2. screen.npz uses a case number followed by an underscore. A, B are the two rescaled matrices, h is the rescaled unit shift direction, L the six threshold factors and D the dimensionless bare diagonal. In completion.csv, open means the preliminary norm test was inconclusive. Read decisions.csv, column combined1_20, for the final decision after the separate dual checks. The screening decisions use floating point. The two accepted completions also have separate ball-arithmetic checks at their exact roots in completion_check.py. contacts.npz stores both surviving completions with shifts, energy samples and their diagonal loop matrices in the rescaled basis. The sign and normalization of every external leg must be transformed together.
3. In real.npz the historical key T denotes the common inverse block H. R and V are the reference and candidate, e gives 196 response nodes. Divide weight by its sum. The additional source entry is unused. The row order is two charged PV packets, two neutral PV packets, charged and neutral PP, then three charged and three neutral VV waves. The projected VV rows have zero-based indices 6 to 8. In response.npz, H is the calibration block at 546 nodes, G contains the normalized observation weights, legs the four charged factors and rotation the LS-to-helicity rotation.
4. rates.csv contains the six charged PP values in nb derived from [BESIII, PRL 133, 081901, supplemental table 2](https://journals.aps.org/prl/supplemental/10.1103/PhysRevLett.133.081901/Supplemental_Material.pdf) in pb and the four TT, TL, LL triplets in nb from [Belle, PRD 97, 012002, table III](https://arxiv.org/abs/1707.09167v2). The two reported errors are combined in quadrature. The extra 6% calibration allowance is a modelling choice. All 18 entries are development data.
5. The 90 rows in parameters.csv are correlated solutions indexed by alt, tau and seed. A and B have keys (0,0,0) and (0,0,2). In x the first two coefficients are the bare current, then three sets of four polynomial coefficients on charged PP, P0, P2 and F2 in ascending powers of (E−4.1112)/0.060. The final entry is the relative-scale pull. tau gives the generating contact coefficient in MeV. parallel.csv contains separate illustrative degree-eight fits with a Chebyshev basis in (E−4.110)/0.030. They do not define the two reference means.
6. In pair.csv the last three rows contain the high-precision checks for A, B and their equal intensity and cost mixture. The cost column is the square root of the penalty. The last row of critical.csv uses the separately normalized intensities and tB is the weight of B. For the polynomial array [a,b,c,d,e] use a+(b+id)x+(c+ie)x² with x=(E−4.1112)/0.0015. The multiplier vector lam is converted into the signed weight −lam/(1−lam). The fixed filter in weights.csv and the optimum common threshold witness in critical.csv have different purposes.
7. The original decimal entries that represent binary floating inputs are parsed as binary64 before conversion to balls. Do not round or re-export the CSV files with a spreadsheet. Rounding the critical multiplier to twelve decimal places reverses a leading minor. The resulting numerical enclosure is conditional on these arrays. It does not include BS truncation, a change of beam response, experimental uncertainty, or errors in a model of the hidden channels.

### Reference results

The symbolic tests have zero disagreements. There are 17 isolated records, of which 7 and 13 pass the specified finite-scale scenario. The ten-wave rank test excludes their transferred identities. At the 1 MeV allowance, the two endpoint margin lower bounds exceed 5.64 and 15.42 in units of 10⁻⁶. An equal-mixture upper bound is below −4.8111 in those units. The common threshold lies between 0.0543321 and 0.0543323 MeV. The allowance is a norm of one interaction row. It has no interpretation as an experimental resolution or as a fitted width.

### Conventions for the revised manuscript

The PV density uses the factor 1/(96π⁴) with the physical cosine measure dz. In kernels.py the mapping of the unit intervals includes dz = 2 dv. The audit integrates the physical cosine directly. The factor-of-two test in the audit log is a normalization control only. The stored response arrays and all other files in data/ are unchanged from the first archive. Coincident energies of the two integration rules are counted at an absolute tolerance of 10⁻¹³ GeV. These integration nodes do not constitute additional observations. The two fitted means A and B both use R. The coefficient V determines the common normal. The contact matrices and the block interaction have different units. Read the limits of the tests in sections 4, 5 and 7 before interpreting the bounds.
