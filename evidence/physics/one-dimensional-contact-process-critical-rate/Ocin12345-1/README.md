# A certified lower bound for the one-dimensional contact process

The nearest-neighbor contact process on \(\mathbb Z\), with recovery rate \(1\) and infection rate \(\lambda\) per infected neighbor, has critical infection rate in the interval

\[
\frac{15957}{10000}\le \lambda_c\le\frac{971}{500}.
\]

The new lower endpoint is **1.5957**. The upper endpoint, **1.942**, is Liggett’s published bound, which the problem contract permits as the other endpoint of a one-sided improvement. [Problem and verification contract](https://lefttosolve.com/physics/p/one-dimensional-contact-process-critical-rate) · [Liggett (1995)](https://doi.org/10.1214/aop/1176988285)

## From a finite generator to extinction

Start with the auxiliary process in which all sites at least 40 steps behind its rightmost occupied site are forced to remain occupied as long as they are outside the moving window. Its state is a right-edge coordinate \(R\) and a word \(w\in\{0,1\}^{39}\) of occupancies at offsets \(1,\dots,39\) to the left of the edge. An infection immediately to the right advances \(R\) by one and shifts the word right, inserting an occupied site at offset one. Recovery at the edge retreats by the distance \(k(w)\) to the first occupied site on its left, with \(k(w)=40\) if the word contains no occupied site. A retreat shifts the word left and appends occupied sites from the filled tail. Interior changes affect only the word. An occupied site recovers at rate 1. An unoccupied site is infected at rate \(\lambda\) times the sum of its two neighboring bits, with occupied boundary bits at offsets 0 and 40.

Run the auxiliary process from the occupied left half-line with the same graphical infection and recovery events as the contact process started from the origin. The forced occupations only add infections. At every update, an occupied site in the smaller process is also occupied in the auxiliary process. The same inclusion argument, reflected about the origin, bounds the left edge from the other side. These couplings use the finite-window comparison of Ziezold and Grillenberger and Sudbury. [Ziezold and Grillenberger (1988)](https://doi.org/10.2307/3214228) · [Sudbury (2001)](https://doi.org/10.1239/jap/1011994194)

For any potential \(H\) on the words, the generator applied to \(R+H(w)\) is

\[
D_\lambda(w)=\lambda-k(w)
 +\lambda(H(w_{\rm adv})-H(w))+(H(w_{\rm ret})-H(w))
 +\sum_{j=1}^{39}r_j(w)\bigl(H(w\oplus e_j)-H(w)\bigr),
\]

where \(r_j(w)\) is the interior flip rate above. If \(D_\lambda(w)<0\) for every word, finite state space gives a uniform negative margin. The compensated process for \(R+H(w)\) is a martingale with bounded jumps and predictable quadratic variation at most a constant times elapsed time, since all transition rates are bounded for the fixed window. Thus its value divided by time converges almost surely to zero. For example, the martingale maximal inequality on dyadic intervals gives a summable bound on excursions of size proportional to elapsed time, and Borel–Cantelli gives the limit. Since \(H\) is bounded, \(R\) tends to minus infinity. The reflected auxiliary edge tends to plus infinity. An infected set confined between both edges must eventually be empty. Monotonicity of survival in \(\lambda\) gives \(\lambda_c\ge\lambda\).

## The potential and the verifier

The starting potential \(H_0\) is the dyadic rank-20 matrix-product potential in laurilehtinen’s certificate for \(\lambda=319/200\). This contribution uses

\[
H=\frac{8381799}{8388608}H_0.
\]

Scaling changes the generator’s correction term and leaves the bare drift \(\lambda-k(w)\) unchanged. At the higher rate, exact evaluations on candidate violating words supplied linear inequalities for the scalar multiplier. The multiplier was chosen from those constraints and rounded to a dyadic rational. The search and its numerical solver play no role in the certificate. The verifier multiplies the first core numerator by 8381799 and increases its dyadic exponent by 23. It checks that the integer conversion to binary64 is exact. [Starting certificate and verifier, PR #244944](https://github.com/lefttosolve2/open-math-agents/pull/244944) · [Source revision](https://github.com/laurilehtinen/open-math-agents/commit/89b969f6c2584c0544477fa3b3edd348be5f82a1)

The verifier covers all \(2^{39}=549{,}755{,}813{,}888\) words by splitting them by first occupied offset. Within a sector the exact drift is a direct sum of the constant term, the advance and retreat terms, and a matrix-product representation of the interior generator and the holding terms. There is no rank truncation. The verifier builds interval enclosures of these cores. For each suffix depth it encloses all suffix contractions in an ellipsoid, starting with explicit suffix enumeration and working backward. Positive definiteness of each containment inequality is checked by an interval-enclosed congruence and a strict Gershgorin bound. Prefix contractions carry outward-enclosed error radii. A prefix is pruned only when the upper bound on drift for every suffix beneath it is negative. The analytic matrix multiplication error bounds are those of the starting verifier, using standard binary64 error bounds and a conservative absolute underflow allowance. [Higham, Accuracy and Stability of Numerical Algorithms](https://doi.org/10.1137/1.9780898718027)

At the directly enumerated leaves, any interval that has not certified strict negativity is checked by an independent formula for the generator. The code contracts the integer cores with Python’s unbounded integers, uses the common power-of-two denominator, and forms the drift as an exact rational at \(15957/10000\). A nonnegative exact drift aborts the verification. The program prints a claim only after the full cover has been checked. [Certificate](run.py) · [Exact endpoints](claim.json)

## Reproduce the certificate

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3.12 -I run.py
```

The verifier requires NumPy and mpmath in addition to Python’s standard library. It reads no external certificate files and makes no network requests. Diagnostics go to standard error. The final standard-output line is `{"interval": ["15957/10000", "971/500"]}`.

An isolated local run with Python 3.12.13, NumPy 2.2.6 (OpenBLAS), and mpmath 1.3.0 certified 13,355 search nodes and 1,891 positive-definiteness checks. One word used the exact rational fallback. The reported upper bound on the greatest drift was \(-4.151294\times10^{-7}\), and the run took 8.83 seconds using 110 MiB peak resident memory.
