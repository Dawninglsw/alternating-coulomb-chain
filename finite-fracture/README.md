# First fracture of a finite-period alternating Coulomb chain

[中文摘要](README.zh-CN.md) · [Model and proof for 32 ions](finite-fracture-32.md) · [Proofs for 16 and 24 ions](fracture32/finite-fracture-16-24.md)

At zero temperature, an ordered neutral cell of alternating charges repeats along a line. The total cell length is fixed and all periodic images are included. In units of the zero-pressure uniform spacing, the pair potential at separation r and index difference m is c/r⁶ + (−1)ᵐ/r, with c = ln(2)/(6ζ(6)). At the first coexistence point, the uniform chain and a relaxed chain with one wide gap have the same minimum energy.

| Ions per cell | Critical extension | Mean strain | Wide gap |
|---:|---:|---:|---:|
| 16 | 1.79884158537 | 11.24276% | 2.49499 |
| 24 | 2.23558210911 | 9.31493% | 2.93014 |
| 32 | 2.59893175939 | 8.12166% | 3.29349 |

The table gives rounded values. The linked notes provide rigorous enclosures. For 32 ions the equilibrium tension drops by 80.52%. The first harmonic loss of restoring force along the homogeneous branch occurs at 17.79099% strain. At coexistence the minimum barrier for continuous fixed-length paths repeated in every cell is approximately 0.03466953652 in energy units per cell.

## Reproduce

Use Python 3 with mpmath 1.3.0. From this folder, run:

```sh
python -B fracture32/run_all.py
```

The 15 checks cover the finite-size thresholds, the competing configurations, the transition saddle and the path barrier. Compare the results with the [verification log](fracture32/verified-output.txt). The notes and data are an AI-assisted research record with internal review.
