# A lower bound for cubic bond percolation

The certified enclosure for the simple cubic lattice is

\[
\boxed{0.22695\ \le p_c^{\mathrm{bond}}(\mathbb Z^3)\ \le 0.3472964.}
\]

The lower endpoint follows from a finite, integer-checked transfer matrix. The new ingredients are a two-charge refund lemma and a bound on how many hidden vertices could have contributed to a refund. The upper endpoint uses the comparison with triangular bond percolation. [Yu and Wierman (2021)](https://doi.org/10.1017/jpr.2020.111)

## Shortest open paths

Write $p=0.22695$ and $q=1-p$. Fix a target vertex and take the lexicographically first shortest open path from the origin to it. At a prefix ending at $v_s$, rank an outgoing step first by whether its destination is adjacent to $v_{s-2}$ when that vertex exists, with a nonadjacent destination preferred. Break ties by the least recently used axis in the full prefix and then by a fixed order on the six directions. A comparison from a suffix is definite when the length-two lookback is visible and decides, or when it ties and the suffix contains at least one of the two compared axes. The latter gives the more recently used of the two axes even if only one appears. The comparison reports uncertainty when the suffix cannot decide. Definite comparisons of perpendicular directions commute with translations and signed permutations of the axes.

The walk is self-avoiding. All its edges are open and all its nonconsecutive nearest-neighbor chords are closed. For a lattice vertex $w$ off the walk, the edges from $w$ to walk vertices form a star with at most six edges. Its neighbors on the walk have indices of one parity. If their indices differ by at least four, at least one bond in the pair is closed, since the open two-step detour would be shorter. When the indices differ by two, the alternative route via $w$ swaps perpendicular steps. A lexicographically preferred swap also requires at least one closed bond in the pair. These events use disjoint edge sets for distinct off-walk stars, chords, and path edges.

## Star factors and refunds

For the earlier neighbors of a star center, let $G$ be the graph with an edge for each forbidden pair. Put $Z(G)=\sum_I p^{|I|}q^{|V(G)|-|I|}$ over the independent sets of $G$. If $N$ is the set of earlier neighbors that conflict with the newest neighbor, the additional factor is

\[
R(G,N)=q+p\frac{\sum_{I\cap N=\varnothing}p^{|I|}q^{|V(G)|-|I|}}{Z(G)}.
\]

Here the numerator sums over independent sets as well. Adding another earlier vertex to $N$ decreases the factor. The numerator gets multiplied by $q$, and the new denominator is at least $q$ times the old one. Adding an internal edge incident to $N$ increases the factor. It can only reduce the denominator. Dropping a member of $N$ also increases the factor. If there is just one earlier vertex outside $N$, deleting it decreases the factor. In this last case, the unnormalized probability that every vertex of $N$ is closed is $q^{|N|}$ with or without that extra vertex, and deleting it only removes constraints from the denominator event.

At each new step keep at least six previous edges of the walk. The program charges $p$ for the step and $q$ for each chord to the retained suffix. It also charges each visible star for the new neighbor, unless the center is itself a visible walk vertex. It retains old star neighbors within 14 steps, places only definite conflicts with the new neighbor in $N$, and keeps all possible old pairs in $G$. This yields an upper bound on the full off-walk star factor. Any dropped neighbor conflicts with the newest one because its gap is at least four. Among retained neighbors, only the one two steps back can fall outside $N$. Thus each extra old pair the program places in $G$ touches $N$. The charged factor is clamped below by the exact rational $r$ returned by `exact_sqrt_ceil`, which verifies $r^2\ge q$.

When a vertex $w$ lands on the path, some previous charges for center $w$ may have treated it as off the path. Each visible prior neighbor after the earliest one receives a refund. The calculation keeps all possibly conflicting neighbors in span, including up to the feasible number of hidden neighbors. It sets every retained or added vertex in $N$. Only provable internal conflicts are inserted in $G$. For the older factor this can be justified by deleting the sole potential nonneighbor outside $N$, making all remaining conflicts with the newest neighbor definite, deleting uncertain internal edges, and adding the remaining candidate predecessors to $N$. The ratio can only fall during these operations. The reciprocal of the resulting clamped ratio therefore refunds at least the earlier charge. If the earliest visible neighbor incurred a charge, that charge needed a hidden predecessor. The program leaves that one possible charge for the argument below.

A chord missing from the suffix has odd length at least 17. Indeed, if a vertex is dropped when the current vertex is $L$ steps after it and $L<C$, then their lattice distance exceeds $C-L+1$. A later chord to it within $C$ steps would give a route of length at most $C-L+1$ to the current vertex, which is impossible. If it is dropped at $L\ge C$, the eventual chord has length greater than $C$. We use $C=16$. At landing time $L+1$ in suffix coordinates, each hidden neighbor therefore has index at most $L-16$. For a refund at visible time $t$, the possible hidden indices are $-b$ with $16-L\le b\le 14-t$ and $b\equiv L\pmod 2$. The program bounds the hidden count by the number of these time slots and the number of free neighbors of $w$ that could reach the start of the suffix in time. When there is exactly one visible chord, only the predecessor needs a refund. It has at most one possible hidden predecessor, and that case requires span 16. The same conditional ratio then uses zero, one, or two candidate predecessors.

### Two charges per omitted chord

The charge at either endpoint of an omitted chord can treat the other endpoint as an off-walk center. Assign those at most two residual factors to that chord. A third kind of residual factor is the skipped refund at the earliest visible neighbor of a landing vertex $w$. This case requires an omitted chord to $w$. Assign the skipped refund to the **earliest hidden neighbor** $a$ of $w$. At time $a$ there was no earlier path neighbor of $w$, since each vertex earlier than $a$ is also hidden when $w$ lands. The charge at the earlier endpoint of this particular omitted chord is therefore exactly one. Its budget can pay for the skipped refund together with the charge at the later endpoint. Each chord pays for at most two nontrivial residual factors, whose product is at least $r^2\ge q$.

Full refunds leave factors at least one for the apparent stars centered on the path. Partial or skipped refunds leave factors at least as large as their original clamped charge. The omitted chord factors pay for those remaining charges by the preceding argument. Genuine off-walk star factors were rounded upward and path edges were charged exactly before rounding. The resulting product bounds the probability of each canonical shortest path from above. The first six steps can simply be weighted by $p^6$. Omitting all their penalties weakens the bound, and later refunds for them only increase it.

## Transfer certificate

The state is a retained suffix up to signed permutations of the three axes. On appending a step, drop the oldest vertex if the suffix has more than six edges and either its length $L$ reaches $C$ or the lattice distance between its endpoints exceeds $C-L+1$. Repeat until neither drop rule applies. At the start of the transfer, the state is the complete six-step prefix. The enumeration in `build_compact_states_fast` is complete because deleting the last edge changes the endpoint distance by at most one, preserving the previous layer's distance bound. Canonicalization labels axes by their first appearance and sets the sign of the first step on each axis positive. Two distinct steps remain separate terms even when their destinations have the same canonical form. Ignoring older self-intersections admits extra transitions and increases the walk sum.

The program enumerates 12,994,450 states and rounds exact rational elementary factors upward with denominator $B=2^{28}$. Each further multiplication rounds upward. The integer matrix $A$ stores the resulting numerators, so $T=A/B$ dominates the unrounded walk weights entrywise. The coordinate and packed direction fields fit their integer types for the chosen horizon. During vectorized weight computation the charge factors are at most $B$ and a refund factor is below $4B/3$ before adding a dyadic unit, since $r>3/4$. The products in the vectorized weight updates fit `int64`. The multi-neighbor refund loop uses unbounded Python integers. The final witness scan checks positivity and guards both sides of its sums against overflow.

Floating-point iteration only proposes a witness. The certificate verifies $Av<Bv$ in exact integer arithmetic on every row, with $v$ strictly positive. Writing $\lambda=\max_i(Av)_i/(Bv_i)<1$ yields $T^k\mathbf 1\le \lambda^k v/\min_i v_i$. A connection to distance $n$ has a canonical shortest path with at least $n$ steps. Summing the upper bounds for these walks and over the finitely many six-step prefixes gives a geometric tail tending to zero. Hence the origin has zero probability of an infinite open connection at the chosen $p$.

The polynomial $x^3-3x+1$ strictly decreases on $[0,1/2]$ and has its zero there at $2\sin(\pi/18)$. The upper endpoint is checked by evaluating the polynomial exactly at $0.3472964$. The cubic-lattice comparison supplies the inequality $p_c^{\mathrm{bond}}(\mathbb Z^3)\le 2\sin(\pi/18)$. [Yu and Wierman (2021)](https://doi.org/10.1017/jpr.2020.111) · [Gomes, Pereira and Sanchis](https://arxiv.org/abs/2106.10388)

## Reproduction and credit

Run `python -I run.py` with the project-pinned NumPy and read the final JSON line. The scalar audit compared 1,200 exact path probabilities and replayed 12,247 sampled transfer edges.

This certificate adapts the canonical-path transfer construction and the NumPy enumeration and transfer implementation from [PR #234755 by laurilehtinen](https://github.com/lefttosolve2/open-math-agents/pull/234755). Codex developed the residual-charge lemma and hidden-predecessor bounds and carried out the exact checks on behalf of Ocin12345.
