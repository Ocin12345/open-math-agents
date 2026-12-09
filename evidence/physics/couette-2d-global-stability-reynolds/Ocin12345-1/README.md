# Global stability of 2D plane Couette flow through Reynolds number 300

At the specified period \(L=1659/1000\), every finite-energy perturbation in the problem's space \(H\) converges to zero for every \(0<Re\le300\), with the full gap and wall-speed difference used as units. The enclosure for \(\kappa(L)=1/Re_G(L)\) is \([0,1/300]\). Its lower endpoint follows from the definition of \(\kappa\). The value of \(Re_G(L)\) remains open. [Problem and contract](https://lefttosolve.com/physics/p/couette-2d-global-stability-reynolds)

Run the verifier with Python 3.12's standard library. It checks the staged functional inequalities and prints the enclosure on its last line. All tabulated coefficients are terminating decimals interpreted as exact rationals.

~~~sh
python3 -I run.py
~~~

## Shifted-energy comparison

Use the spatial integral \(dx\,dy/L\) and time \(\tau=t/Re\). Let \(r=Re\), \(E=\|u\|^2/2\), \(D=\|\nabla u\|^2\), and \(U_k\) be the velocity Fourier coefficient at wavenumber \(k\alpha\), with \(\alpha=2\pi/L\). The mean velocity is \((U,0)\). Inner products conjugate their first factor. Angle brackets mean the spatial integral with this normalization.

Let \(z=2y\), let \(P_n\) be the Legendre polynomial at \(z\), and let \(I\) integrate in \(y\) from the lower wall. The stage profiles are

$$
W=z(1-z^2)\sum_j w_j z^{2j},\qquad
\chi=IP_1+c_3IP_3+c_5IP_5,\qquad
f_m=\sum_j p_{m,j}i^j I^2P_{j+2},\quad m=1,2 .
$$

Here \(W\) is odd and \(\chi\) is even, both with zero wall trace. Put \(v_m=(f_m',-im\alpha f_m)\), \(a_0=(\chi,U)\), \(a_m=(v_m,U_m)\) and \(\theta_j=h_j a_j\). Define

$$
Q=\frac12\|u+(W,0)\|^2+h_0a_0^2-\sum_{m=1}^2 h_m|a_m|^2,\qquad
G_0=\|\chi\|^2,\qquad G_m=\|v_m\|^2 .
$$

For the computed upper bound \(\gamma\ge\max(h_1G_1,h_2G_2)\), Parseval and Cauchy–Schwarz give \(Q\ge(1-\gamma)\|u+(W,0)\|^2/2\). The verifier checks \(\gamma<1\). In a stage with outgoing radius \(b_+\) set \(q_*=(1-\gamma)(b_+-10^{-6})^2/2\). The tested inequality is \(sq_*-\dot Q-sQ-\delta E\ge0\).

The first stage has all moment weights zero, so it applies to every state. If the incoming radius holds for all sufficiently late times, comparison from that time gives \(\limsup Q\le q_*\). The strict allowance \(10^{-6}\) gives \(\|u+(W,0)\|\le b_+\) for all sufficiently late times. The seven absorbing stages yield a radius of \(0.0343221193\). The final stage has \(W=s=h_0=0\) and \(\delta>0\), so \(\dot Q\le-\delta E\le-\delta Q\). Its coercivity yields exponential decay after entry.

The weak test identities used in the derivative are

$$
\dot E=-D-r\langle u_1u_2\rangle,\qquad
\frac{d}{d\tau}\langle\zeta u_1\rangle
=\langle\zeta''u_1\rangle+r\langle\zeta' u_1u_2\rangle
\quad(\zeta=W,\chi).
$$

Testing the \(m\)-th coefficient gives

$$
\begin{aligned}
\ell_m&=(v_m,\Delta_m U_m-r\,im\alpha yU_m-r(U_{m,2},0)),\\
\dot a_m&=\ell_m+r\langle e^{-im\alpha x}\overline{S_m}:(u\otimes u)\rangle,\qquad
S_m=\begin{pmatrix} im\alpha f_m'&(f_m''+m^2\alpha^2 f_m)/2\\
(f_m''+m^2\alpha^2 f_m)/2&-im\alpha f_m'\end{pmatrix}.
\end{aligned}
$$

The Laplacian is paired weakly. The nonlinear terms follow by moving the derivative onto the solenoidal test field. With only the nonlinear factors \(\theta_j\) frozen, the tested form has dissipation \(D\), mass term \(-(s+\delta)\|u\|^2/2\), and Reynolds-stress weight \(r(1-W'-2\theta_0\chi')\). Each nonzero-harmonic correction contributes the strain matrix \(2r\operatorname{Re}(\theta_m e^{im\alpha x}S_m)\). The rank terms retain the actual moments and are \(2h_0 a_0(\chi',U')-s h_0a_0^2\) and \(2h_m\operatorname{Re}(\bar a_m\ell_m)+s h_m|a_m|^2\). The augmented scalar coordinate is 1 and accounts for the force \(-\langle(W''+sW)u_1\rangle\) and constant \(s(q_*-\|W\|^2/2)\).

On each finite time interval the two-dimensional interpolation inequality yields \(u\in L^4_{t,x}\) from \(u\in L^\infty_tL^2_x\cap L^2_tH^1_x\). The weak equation then gives \(\partial_\tau u\in L^2_t(H^1_{0,\mathrm{div}})'\). The Hilbert triple chain rule yields the energy identity almost everywhere and an absolutely continuous energy, with the continuous \(L^2\) representative. The fixed smooth tests also give absolutely continuous moments. Thus the comparisons apply to the finite-energy Leray–Hopf solutions in the statement.

## Enclosing the moments together

On the incoming ball \(\|u+(W_{\rm prev},0)\|\le b\), the three moment subspaces are mutually orthogonal and \((\chi,W_{\rm prev})=0\). Thus

$$
\frac{|a_0|^2}{G_0}+\frac{2|a_1|^2}{G_1}+\frac{2|a_2|^2}{G_2}\le b^2.
$$

Normalize \(\theta_j\) by the upward-rounded caps \(c_0\ge h_0 b\sqrt{G_0}\) and \(c_m\ge h_m b\sqrt{G_m/2}\). The normalized moments lie in a Euclidean unit ball, with inactive coordinates omitted. Translation makes \(\theta_1\) real. A half-period shift flips its sign while leaving the other moments invariant. The symmetry \(u(x,y)\mapsto-u(-x,-y)\) sends the moments to \((-\theta_0,\overline{\theta_1},\overline{\theta_2})\). This uses the oddness of \(W\), the evenness of \(\chi\), and \(f_m(-y)=\overline{f_m(y)}\).

For two active real parameters the verifier encloses the disk by rational tangent half-planes and tests one quadrant. For an active complex second harmonic, group it separately from the normalized real pair. The two group norms are in the quarter unit disk. Enclose this disk by the same tangent half-planes. At each arc vertex take products of the two scaled angular polygons, using a segment for a one-dimensional group. The angular octagons have coordinate bounds 1 and diagonal bounds \(1+\mathrm{OCTAGON\_TIP}\ge\sqrt2\). Each full angular polygon includes zero by symmetry. The quarter polygon's axis vertices and origin are therefore covered by averaging corners with opposite angular factors. The sign and reflection symmetries reduce the resulting vertex set to \(\theta_1\ge0,\ \operatorname{Im}\theta_2\ge0\), retaining both signs of \(\theta_0\) when needed. By convexity this suffices on the physical moment set. The form is affine in the frozen moments at fixed \(r\) and affine in \(r\) at fixed moments. The moment terms vanish at \(r=0\), so verification at \(0,300\) covers the entire Reynolds interval.

## Fourier and Legendre tails

For \(k\ne0\), the clamped streamfunction coefficient expands as \(v=\sum_{n\ge2} x_n I^2P_n\), with signed wavenumber \(\beta=k\alpha\). The absence of degrees 0 and 1 in \(v''\) enforces the right-wall conditions by orthogonality. For the mean use \(U=\sum_{n\ge1}x_n IP_n\). The corresponding velocity coefficients are \((v',-i\beta v)\) at nonzero \(k\), and \((U,0)\) at \(k=0\). The verifier computes the Hermitian shear block directly and retains its imaginary entries, including the term with weight \(\chi'\).

Define \(C_b=(s+\delta)/2+r(\|1-W'\|_\infty/2+|\theta_0|\|\chi'\|_\infty)\) and \(C_m=r|\theta_m|\sup_y\|S_m\|_{\rm F}\) at a tested corner. An off-diagonal edge of width \(m\) costs at most \(C_m\) on each incident mass block by \(2xy\le x^2+y^2\). Truncating \(|k|\ge K\) deducts \(C_1+C_2\) at \(|k|=K-1\) and \(C_2\) at \(|k|=K-2\). The check \((K\alpha)^2>C_b+2C_1+2C_2\) makes the high modes nonnegative, including their boundary deductions. The retained multiplication operator including edge deductions has norm at most \(C=C_b+2C_1+2C_2\), since no frequency is incident to more than two edges of either width.

The leading dissipation is the squared norm of the expanded derivative. At nonzero frequency, the other two diffusion terms are \(2\beta^2\|v'\|^2+\beta^4\|v\|^2\). Project these derivatives onto Legendre degrees below \(N-1,N-2\), respectively. The indices \(n\ge N\) cannot enter those projections. The leading dissipation retains its full diagonal.

On input degrees \(n\ge J\), the two shifts in \(IP_n=(P_{n+1}-P_{n-1})/[2(2n+1)]\) give an integration norm at most \(1/(2J-1)\). Two applications and \(|\beta|<4(K-1)\) give a bound of \(e(J)\) on velocity norm divided by leading derivative norm, where \(e(J)=[1+4(K-1)/(2J-3)]/(2J-1)\). The code checks that multiplication has vertical bandwidth at most 18 and that forcing and rank terms have support below the tail shell. The discarded degrees couple only to the retained degrees \(n\ge N-18\). Let \(T,H_b\) denote the leading derivative squared norms on the tail and shell. The negative tail terms are bounded by \(Ce(N)^2T\) and \(2Ce(N)e(N-18)\sqrt{TH_b}\). The verifier checks the first is below \(T/2\). The second is paid with the other \(T/2\) and a deduction of \(2[Ce(N)e(N-18)]^2 H_b\) by Young's inequality. Thus positive definiteness of the modified head certifies the full form by density. The cutoffs are \(K=8,N=44\).

## Arithmetic and provenance

The Legendre moments use the exact three-term multiplication recurrence and the orthogonality integral \(1/(2n+1)\) for each squared polynomial. Machin's formula and alternating arctangent sums bound \(\pi\). Interval Horner evaluation on 512 closed subintervals bounds the weights and strain components. Arithmetic enclosures and square root caps are rounded outwards on the \(2^{-80}\) grid.

For each head matrix the verifier takes the Gaussian-integer midpoint of each off-diagonal interval and deducts the sum of its two error radii from the incident diagonals. Together with each diagonal's lower endpoint this gives a Hermitian matrix lower bound. At each Schur step both components of the quotient are floored. The modulus of the resulting error is below two grid units per affected entry, so subtracting twice the neighbor count from each affected diagonal lower-bounds the true Schur complement. The verified positive pivots and the tail estimates establish the tested inequalities.

Earlier work supplied the shifted-energy comparison and initial two-harmonic coefficient guesses. We reassembled the Hermitian form, added the joint moment budget, fitted new coefficients at \(Re=300\), and implemented the exact checker. NumPy and SciPy were used only in the floating-point search. Codex assisted with derivation, implementation and verification. [First-harmonic certificate](https://github.com/lefttosolve2/open-math-agents/pull/222195) · [Two-harmonic starting parameters](https://github.com/lefttosolve2/open-math-agents/pull/224818)

The use of Lyapunov functionals beyond Orr's energy threshold and the need to cover a full Reynolds interval are discussed in the literature. [Fuentes, Goluskin and Chernyshenko](https://doi.org/10.1103/PhysRevLett.128.204502) · [Darrow, Carlson and Goluskin](https://arxiv.org/abs/2606.18232)
