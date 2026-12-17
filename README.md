# Graph Factorization and Intermediate Subfactors

Here you will find the tools used in [here](https://arxiv.org/pdf/2509.00227) to determine the graph factorization of the 4-star $S(3,3,3,3)$. The factorization into *building blocks* are done in `graph_fact.py` using the tools in `graph_fact_tools.py` and saved in `result.pkl`. 

If you only need to see all the possible norms for intermediate subfactors, load `result.pkl` in `graph_norms.ipynb` and execute all cells. A table with all the norms will be produced at the end.

## Quick check

`verify_factorizations.py` is an independent check that runs in a few seconds and does not need `result.pkl`:

```
python verify_factorizations.py
```

It uses the fact that, since $G$ is a 0/1 matrix, a factorization $G=G_1G_2$ (no isolated vertices) is the same as a partition of the edges of $G$ into complete bipartite subgraphs, one for each middle vertex. It enumerates these partitions up to automorphisms of $G$, counts the maximal chains of building blocks with Burnside's lemma, and computes $\|G_1\|^2$, $\|G_2\|^2$ exactly. For $S(3,3,3,3)$ it reports

- 54800 maximal chains (up to isomorphism), all of length 11;
- 54 non-isomorphic factorizations $G=G_1G_2$;
- none of them with $\{\|G_1\|^2,\|G_2\|^2\}=\{2,\frac{3+\sqrt5}{2}\}$, and none with positive Perron–Frobenius eigenvectors for both $G_1$ and $G_2$.

## Changes (December 2026)

Earlier versions of this repository contained two bugs.

- **Missing factorizations.** `Fact()` only split off building blocks as row splittings on the left of the remaining matrix and column splittings on its right, one entry at a time (plus a hand-made input for the 2+2 splitting of the degree 4 vertex). Every chain it produced therefore consisted of all splittings followed by all merges, and it found only 12240 of the 54800 maximal chains and 35 of the 54 factorizations. `Fact()` now peels off every building block: splitting a row (or column) into any two parts, and merging two equal rows (or columns). The special `[E, A1]` input is no longer needed.
- **Wrong norms.** `pf_norms` in `graph_norms.ipynb` kept only eigenvalues `ev` with `ev.is_real` true. SymPy writes roots of irreducible cubics with Cardano's formula, and for these `is_real` returns `None`, so the largest eigenvalue was silently dropped. The norms are now computed exactly as the largest real root of the characteristic polynomial. The cell that displays the eigenspaces also always used pair 25 instead of the pair being displayed.

`result.pkl` is no longer included in the repository because it is too large for GitHub. Run `graph_fact.py` to generate it before using `graph_norms.ipynb`.
