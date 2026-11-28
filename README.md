# Crystallization of alternating Coulomb chains under compression

[中文说明](README.zh-CN.md) · [Letter (PDF)](paper/letter.pdf) · [Supplement (PDF)](paper/supplement.pdf) · [REVTeX source](paper/letter.tex)

Consider an infinite ordered chain of alternating charges with an even periodic cell, mean particle density ρ and gaps of arbitrary positive lengths. Every pair has a repulsive core A/rᵖ and the charge-dependent interaction ±B/r. For A,B>0 and p>1, the uniform chain is the unique global energy minimizer up to translation whenever (A/B)ρᵖ⁻¹ ≥ π²/(8p). A sharper sufficient bound divides this right-hand side by the odd-integer sum $Z_o(p+1)=\sum_{j\ge1,\,j\,\mathrm{odd}}j^{-p-1}$. The bounds are independent of cell size and include equality.

The proof groups successive neighbor shells to control the conditionally convergent Coulomb interaction. It extends to charge tails 1/rᑫ for 0<q<p and bounds the energy penalty for distorted gaps. It gives separate lower bounds on the critical coupling from period-two distortions and cells containing a large void. The full harmonic spectrum becomes positive (apart from translation) at couplings above the period-two threshold. For p=6, q=1 and dimensionless coupling 2/25, the uniform chain is a strict local minimum in every fixed even cell, but a 64-site pattern has rigorously lower energy. The exact all-period critical density remains open. The question about a Coulomb tail appears immediately after Theorem 2.8 of Bétermin, Knüpfer and Nolte. [Original article](https://doi.org/10.1007/s10955-020-02603-2)

## Reproduce

Run `python scripts/check_chain.py` from this directory using Python 3. See [the numerical check](scripts/check_chain.py) for the configurations and convergence controls.

The manuscript uses REVTeX 4.2. With TeX Live and latexmk installed, run `latexmk -pdf -halt-on-error letter.tex` and `latexmk -pdf -halt-on-error supplement.tex` in `paper/`. The repository includes a [GitHub Actions workflow](.github/workflows/check.yml). The bundled PDF is a locally rendered reading copy.

## Formal check

For the Coulomb case, the Lean file checks a neighboring even–odd shell comparison under its finite input inequalities. At p=2, q=1 it also checks the scalar endpoint identity and strictness. The infinite sums, noninteger exponents, spectral analysis and global minimizing theorem have analytic proofs in the paper. Use Lean 4.36.0 and run `lean lean/PaperKernel.lean` from the repository root. [Lean source](lean/PaperKernel.lean)

This is an unsubmitted AI-assisted research manuscript, released for independent scrutiny.
