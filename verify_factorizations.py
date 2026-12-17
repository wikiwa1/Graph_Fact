"""Independent, fast check of the factorizations G = G1 G2 of the 4-star S(3,3,3,3).

Since G is a 0/1 matrix, a factorization G = G1 G2 (nonnegative integer matrices, no isolated
vertices) is the same as a partition of the edges of G into bicliques R_k x C_k, one for each
middle vertex k (G1 and G2 are then automatically 0/1).  Two factorizations are isomorphic iff the
partitions differ by a side-preserving automorphism of G.

A building block either splits one biclique R x C into R x C1, R x C2, or merges R1 x C, R2 x C into
(R1 u R2) x C.  So maximal chains are the paths of such moves from the row stars (G1 = I) to the
column stars (G2 = I); each has 7 splits and 4 merges, i.e. length 11.  Chains up to isomorphism are
counted with Burnside's lemma.

Prints: number of maximal chains, number of factorizations, and for each factorization the exact
norms ||G1||^2, ||G2||^2 and whether G1, G2 admit a positive Perron-Frobenius eigenvector.
Runs in a few seconds.
"""
import itertools
from functools import lru_cache
import numpy as np
import sympy as sp
import networkx as nx
from networkx.algorithms.isomorphism import GraphMatcher, categorical_node_match

G = np.array([
    [1,0,1,0,0,0,0,0],
    [0,1,0,1,0,0,0,0],
    [0,0,1,1,1,1,0,0],
    [0,0,0,0,1,0,1,0],
    [0,0,0,0,0,1,0,1],
], dtype=int)
m, n = G.shape
edges = [(i, j) for i in range(m) for j in range(n) if G[i, j]]

def blk(R, C):
    return (frozenset(R), frozenset(C))

row_stars = frozenset(blk([i], [j for j in range(n) if G[i, j]]) for i in range(m))
col_stars = frozenset(blk([i for i in range(m) if G[i, j]], [j]) for j in range(n))

def moves(p):
    for b in p:                                   # split R x C -> R x C1, R x C2
        R, C = b
        Cl = sorted(C)
        for k in range(len(Cl) - 1):
            for S in itertools.combinations(Cl[1:], k):
                C1 = frozenset((Cl[0],) + S)
                yield (p - {b}) | {blk(R, C1), blk(R, C - C1)}
    for b1, b2 in itertools.combinations(list(p), 2):   # merge R1 x C, R2 x C
        if b1[1] == b2[1]:
            yield (p - {b1, b2}) | {blk(b1[0] | b2[0], b1[1])}

# all reachable partitions = all factorizations (labelled)
parts = {row_stars}
frontier = [row_stars]
while frontier:
    frontier = [q for p in frontier for q in moves(p) if q not in parts and not parts.add(q)]

# side-preserving automorphisms of G
B = nx.Graph()
B.add_nodes_from((('r', i), {'side': 0}) for i in range(m))
B.add_nodes_from((('c', j), {'side': 1}) for j in range(n))
B.add_edges_from((('r', i), ('c', j)) for i, j in edges)
auts = list(GraphMatcher(B, B, node_match=categorical_node_match('side', None)).isomorphisms_iter())

def act(s, p):
    return frozenset(blk([s[('r', i)][1] for i in R], [s[('c', j)][1] for j in C]) for R, C in p)

def n_paths(ok):
    @lru_cache(maxsize=None)
    def f(p):
        return 1 if p == col_stars else sum(f(q) for q in moves(p) if ok(q))
    return f(row_stars)

chains = sum(n_paths(lambda p, s=s: act(s, p) == p) for s in auts) // len(auts)

# factorizations up to isomorphism (orbit representatives), excluding G1 = I and G2 = I
reps, seen = [], set()
for p in sorted(parts, key=lambda p: sorted((sorted(R), sorted(C)) for R, C in p)):
    if p in seen:
        continue
    seen.update(act(s, p) for s in auts)
    if p not in (row_stars, col_stars):
        reps.append(p)

def factors(p):
    bl = sorted(p, key=lambda b: (sorted(b[0]), sorted(b[1])))
    G1 = sp.Matrix(m, len(bl), lambda i, k: int(i in bl[k][0]))
    G2 = sp.Matrix(len(bl), n, lambda k, j: int(j in bl[k][1]))
    return G1, G2

def sq_norm(M):
    """exact largest eigenvalue of M M^t"""
    return max(sp.Poly((M * M.T).charpoly().as_expr()).real_roots())

def positive_eigvec(M):
    """M M^t has a positive eigenvector for ||M||^2 iff all connected components have the same norm"""
    Bm = nx.Graph()
    Bm.add_nodes_from([('r', i) for i in range(M.rows)] + [('c', j) for j in range(M.cols)])
    Bm.add_edges_from((('r', i), ('c', j)) for i in range(M.rows) for j in range(M.cols) if M[i, j])
    norms = set()
    for comp in nx.connected_components(Bm):
        rs = sorted(i for t, i in comp if t == 'r'); cs = sorted(j for t, j in comp if t == 'c')
        norms.add(sq_norm(M.extract(rs, cs)))
    return len(norms) == 1

target = {sp.Integer(2), (3 + sp.sqrt(5)) / 2}
print(f"labelled factorizations: {len(parts)},  |Aut(G)| = {len(auts)}")
print(f"maximal chains up to isomorphism: {chains}")
print(f"nontrivial factorizations up to isomorphism: {len(reps)}")
bad = 0
print(" #  q   ||G1||^2   ||G2||^2   posEV(G1) posEV(G2)")
for k, p in enumerate(reps, 1):
    G1, G2 = factors(p)
    assert G1 * G2 == sp.Matrix(G)
    a, b = sq_norm(G1), sq_norm(G2)
    hit = any(sp.simplify(a - x) == 0 for x in target) and any(sp.simplify(b - x) == 0 for x in target) \
        and sp.simplify(a - b) != 0
    bad += hit
    print(f"{k:2d} {G1.cols:2d}  {float(a):9.6f}  {float(b):9.6f}   {positive_eigvec(G1)!s:9} {positive_eigvec(G2)!s:9}"
          + ("   <-- norms {2, (3+sqrt5)/2}" if hit else ""))
print(f"factorizations with {{||G1||^2, ||G2||^2}} = {{2, (3+sqrt5)/2}}: {bad}")
