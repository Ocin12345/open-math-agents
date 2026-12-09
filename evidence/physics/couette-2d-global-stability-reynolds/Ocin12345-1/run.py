"""Exact enclosure of the 2D plane Couette global-stability threshold.

The constants below are a witness. All checks use integers and rationals;
the search that produced the constants is not needed to verify them.
"""

import json
from fractions import Fraction as F
from functools import lru_cache
from math import isqrt


REYNOLDS = "300"
STAGES = ((('0.4154829279', '-0.1425910683', '0.043212066', '-0.1145428141', '0.01686', '-0.054451', '0.051641'),
  '19.4307598359',
  '0',
  '0',
  '0',
  ('1',),
  '0',
  ('1',),
  '0',
  '0.1179626418',
  '0'),
 (('0.3250952987',
   '-0.1853476652',
   '0.059084957',
   '-0.0852762219',
   '0.001349',
   '-0.005481',
   '0.045967'),
  '12.1946191052',
  '31.1456444406',
  '0.7715363213',
  '0.1764',
  ('1', '-0.0066', '-0.52957', '-2.54136', '-0.00275', '0.50602', '0.50553'),
  '12.2323705981',
  ('1',),
  '0',
  '0.1135223091',
  '0'),
 (('0.2430524039',
   '-0.1411761738',
   '-0.0844133701',
   '-0.051858048',
   '0.004923',
   '-0.027609',
   '0.121618'),
  '8.8929965673',
  '38.3768192295',
  '0.7640800847',
  '0.06129',
  ('1', '0.1101', '-0.94428', '-1.53991', '-0.9583', '0.62909', '0.95499'),
  '25.2364649152',
  ('1',),
  '0',
  '0.1022789047',
  '0'),
 (('0.1809658479',
   '-0.0703125037',
   '-0.0941689726',
   '-0.0169032526',
   '-0.011625',
   '0.036971',
   '0.033738'),
  '8.2469443279',
  '45.3654290057',
  '0.6696126266',
  '-0.28902',
  ('1', '0.14253', '-0.9044', '-1.19632', '-0.54564', '0.59457', '0.43884'),
  '32.9013644992',
  ('1',),
  '0',
  '0.0869892946',
  '0'),
 (('0.1596084845',
   '-0.064379972',
   '-0.0624147424',
   '-0.0253040966',
   '-0.000002',
   '0.055323',
   '-0.007548'),
  '8.4506112386',
  '45.066649411',
  '0.7097809302',
  '-0.04609',
  ('1', '0.25249', '-0.55807', '-1.68305', '-0.75231', '-0.38561', '0.97373'),
  '31.6779974947',
  ('1',),
  '0',
  '0.0780658918',
  '0'),
 (('0.1574115537',
   '-0.1386188826',
   '0.0373136913',
   '-0.0332485229',
   '-0.001621',
   '0.043006',
   '-0.018999'),
  '8.0152446173',
  '47.7254895412',
  '0.7702704254',
  '-0.15583',
  ('1', '0.02918', '-0.17848', '-1.27658', '-0.49989', '-0.24466', '1.23347'),
  '33.8481926093',
  ('1',),
  '0',
  '0.0716065363',
  '0'),
 (('0.0666167654', '-0.068956696', '0.0011904074', '0.0081942406', '0.017047', '0.036035', '-0.041569'),
  '8.5959423278',
  '66.9096279153',
  '0.5474931638',
  '-0.48762',
  ('1', '0.22921', '-0.70226', '-1.13026', '-0.06985', '0.38121', '0.26559'),
  '51.500901124',
  ('1', '-0.03962', '0.42508', '-0.3564', '-0.65013', '-1.22535', '-0.46761'),
  '4.0832',
  '0.0343221193',
  '0'),
 (('0',),
  '0',
  '0',
  '0',
  '0',
  ('1', '-0.05289', '-0.31851', '-1.31466', '-0.09647', '0.33699', '1.36144'),
  '62.6993',
  ('1', '-0.20772', '-0.03553', '0.47545', '-0.12234', '-1.66013', '-1.40921'),
  '13.4145',
  '0',
  '0.01'))


BITS = 80
SCALE = 1 << BITS
K = 8
N = 44
BAND = 18


class Interval:
    """Closed interval with endpoints in units of 2**(-BITS)."""

    __slots__ = ("low", "high")

    def __init__(self, low, high):
        self.low, self.high = low, high

    def __add__(self, other):
        other = point(other)
        return Interval(self.low + other.low, self.high + other.high)

    __radd__ = __add__

    def __neg__(self):
        return Interval(-self.high, -self.low)

    def __sub__(self, other):
        return self + -point(other)

    def __rsub__(self, other):
        return point(other) + -self

    def __mul__(self, other):
        other = point(other)
        products = (self.low * other.low, self.low * other.high,
                    self.high * other.low, self.high * other.high)
        return Interval(min(products) // SCALE, -(-max(products) // SCALE))

    __rmul__ = __mul__

    def cap(self):
        return F(max(abs(self.low), abs(self.high)), SCALE)

    def zero(self):
        return self.low == self.high == 0


def point(value):
    if isinstance(value, Interval):
        return value
    numerator = value.numerator * SCALE
    denominator = value.denominator
    return Interval(numerator // denominator, -(-numerator // denominator))


def sqrt_up(value):
    require(value >= 0, "negative square root bound")
    target = value.numerator * SCALE * SCALE
    floor = isqrt(target // value.denominator)
    return F(floor + (floor * floor * value.denominator < target), SCALE)


ZERO = point(0)


class ComplexInterval:
    """Complex interval assembled from two independent real intervals."""

    __slots__ = ("real", "imag")

    def __init__(self, real=ZERO, imag=ZERO):
        self.real, self.imag = point(real), point(imag)

    def __add__(self, other):
        return ComplexInterval(self.real + other.real, self.imag + other.imag)

    def conj(self):
        return ComplexInterval(self.real, -self.imag)

    def mul(self, other):
        return ComplexInterval(self.real * other.real - self.imag * other.imag,
                               self.real * other.imag + self.imag * other.real)

    def scale(self, coefficient):
        return ComplexInterval(self.real * coefficient, self.imag * coefficient)

    def times_i(self):
        return ComplexInterval(-self.imag, self.real)

    def zero(self):
        return self.real.zero() and self.imag.zero()


CZ = ComplexInterval()


def require(condition, description):
    if not condition:
        raise RuntimeError(description)


def atan_reciprocal(q):
    low = sum((F((-1)**j, (2 * j + 1) * q**(2 * j + 1)) for j in range(38)), F(0))
    high = low + F(1, 77 * q**77)
    return Interval(point(low).low, point(high).high)


ALPHA = (16 * atan_reciprocal(5) - 4 * atan_reciprocal(239)) * F(2000, 1659)


def poly_add(left, right):
    coeffs = [F(0)] * max(len(left), len(right))
    for i, c in enumerate(left):
        coeffs[i] += c
    for i, c in enumerate(right):
        coeffs[i] += c
    return tuple(coeffs)


def poly_scale(poly, factor):
    return tuple(factor * c for c in poly)


def dy(poly):
    return tuple(2 * i * c for i, c in enumerate(poly) if i)


@lru_cache(None)
def legendre(n):
    if n == 0:
        return (F(1),)
    if n == 1:
        return (F(0), F(1))
    return poly_add((F(0),) + poly_scale(legendre(n - 1), F(2 * n - 1, n)),
                    poly_scale(legendre(n - 2), F(1 - n, n)))


@lru_cache(None)
def primitive(n, order):
    if order == 0:
        return ((n, F(1)),)
    coefficients = {}
    for j, c in primitive(n, order - 1):
        require(j > 0, "constant primitive outside the chosen basis")
        a = c / (2 * (2 * j + 1))
        coefficients[j + 1] = coefficients.get(j + 1, F(0)) + a
        coefficients[j - 1] = coefficients.get(j - 1, F(0)) - a
    return tuple((j, c) for j, c in sorted(coefficients.items()) if c)


@lru_cache(None)
def times_z(n, order, degree):
    if degree == 0:
        return primitive(n, order)
    coefficients = {}
    for j, c in times_z(n, order, degree - 1):
        coefficients[j + 1] = coefficients.get(j + 1, F(0)) + c * F(j + 1, 2 * j + 1)
        if j:
            coefficients[j - 1] = coefficients.get(j - 1, F(0)) + c * F(j, 2 * j + 1)
    return tuple(sorted(coefficients.items()))


@lru_cache(None)
def moment(i, p, j, q, degree=0):
    if abs(i - j) > p + q + degree or (i + p + j + q + degree) % 2:
        return ZERO
    right = dict(times_z(j, q, degree))
    return point(sum((a * right.get(k, 0) / (2 * k + 1) for k, a in primitive(i, p)), F(0)))


@lru_cache(None)
def diff_parts(i, j):
    # Project the two lower derivative contributions onto degrees < N-1 and N-2.
    parts = []
    for order in (1, 2):
        right = dict(primitive(j, order))
        parts.append(point(sum((a * right.get(k, 0) / (2 * k + 1)
                                for k, a in primitive(i, order) if k < N - order), F(0))))
    return tuple(parts)


def weighted(i, p, j, q, coeffs):
    value = ZERO
    for degree, coefficient in coeffs:
        value += coefficient * moment(i, p, j, q, degree)
    return value


def complex_weighted(i, p, j, q, coeffs):
    value = CZ
    for degree, coefficient in coeffs:
        value = value + coefficient.scale(moment(i, p, j, q, degree))
    return value


def monomials(n, order):
    result = ()
    for j, c in primitive(n, order):
        result = poly_add(result, poly_scale(legendre(j), c))
    return result


def stream(profile, order):
    real, imag = (), ()
    for j, c in enumerate(profile):
        term = poly_scale(monomials(j + 2, order), c * (-1)**(j // 2))
        if j % 2:
            imag = poly_add(imag, term)
        else:
            real = poly_add(real, term)
    return real, imag


def complex_polynomial(real, imag):
    return tuple(ComplexInterval(real[j] if j < len(real) else 0,
                                 imag[j] if j < len(imag) else 0)
                 for j in range(max(len(real), len(imag))))


def strain(m, profile):
    beta = m * ALPHA
    second = complex_polynomial(*stream(profile, 0))
    first = complex_polynomial(*stream(profile, 1))
    value = complex_polynomial(*stream(profile, 2))
    p = tuple(c.times_i().scale(beta) for c in first)
    q = tuple(((second[j] if j < len(second) else CZ) +
               v.scale(beta * beta)).scale(F(1, 2)) for j, v in enumerate(value))
    return p, q


def sparse_real(coeffs):
    return tuple((j, point(v)) for j, v in enumerate(coeffs) if v)


def supremum(coeffs):
    if not coeffs:
        return F(0)
    cap = F(0)
    for i in range(-256, 256):
        x = Interval(i * (SCALE // 256), (i + 1) * (SCALE // 256))
        result = ZERO
        for c in reversed(coeffs):
            result = point(c) + x * result
        cap = max(cap, result.cap())
    return cap


def strain_cap(p, q):
    components = (supremum(tuple(getattr(c, part) for c in poly))
                  for poly in (p, q) for part in ("real", "imag"))
    return sqrt_up(2 * sum(x * x for x in components))


def wall_profile(weights):
    result = [F(0)] * (2 * len(weights) + 2)
    for j, coefficient in enumerate(weights):
        result[2 * j + 1] += coefficient
        result[2 * j + 3] -= coefficient
    return tuple(result)


def poly_norm2(poly):
    return sum((a * b / (i + j + 1) for i, a in enumerate(poly)
                for j, b in enumerate(poly) if (i + j) % 2 == 0), F(0))


@lru_cache(None)
def linear_block(k, i, j):
    beta = k * ALPHA
    b2 = beta * beta
    g = moment(i, 1, j, 1)
    d = moment(i, 0, j, 0)
    if not k:
        return g, d, d, ZERO
    g += b2 * moment(i, 2, j, 2)
    pp, vv = diff_parts(i, j)
    dp = d + 2 * b2 * pp + b2 * b2 * vv
    d += 2 * b2 * moment(i, 1, j, 1) + b2 * b2 * moment(i, 2, j, 2)
    transport = beta * (moment(i, 1, j, 2) -
                         (moment(i, 1, j, 1, 1) + b2 * moment(i, 2, j, 2, 1)) * F(1, 2))
    return g, d, dp, transport


def shear(k, i, j, weight):
    return ComplexInterval(imag=(k * ALPHA) *
        (weighted(i, 2, j, 1, weight) - weighted(i, 1, j, 2, weight)) * F(1, 2))


def harmonic_rows(k, profile, reynolds):
    phases = (ComplexInterval(1), ComplexInterval(0, 1),
              ComplexInterval(-1), ComplexInterval(0, -1))
    rows = {}
    for j in range(2, N):
        g, ell = CZ, CZ
        for q, value in enumerate(profile):
            if not value:
                continue
            line = phases[(-q if k > 0 else q) % 4].scale(value)
            gmat, diff, _, adv = linear_block(k, q + 2, j)
            g = g + line.scale(gmat)
            ell = ell + line.mul(ComplexInterval(-diff, reynolds * adv))
        rows[j] = g, ell
    return rows


def harmonic_norm(k, profile):
    rows = harmonic_rows(k, profile, 0)
    phases = (ComplexInterval(1), ComplexInterval(0, 1),
              ComplexInterval(-1), ComplexInterval(0, -1))
    return sum((rows[j + 2][0].mul(phases[j % 4].scale(value)).real
                for j, value in enumerate(profile)), ZERO).cap()


def neighbor(k, m, i, j, p, q):
    x, y = k * ALPHA, (k + m) * ALPHA
    answer = complex_weighted(i, 1, j, 1, p)
    if not x.zero() and not y.zero():
        answer = answer + complex_weighted(i, 2, j, 2, p).scale(-(x * y))
    if not y.zero():
        answer = answer + complex_weighted(i, 2, j, 1, q).times_i().scale(y)
    if not x.zero():
        answer = answer + complex_weighted(i, 1, j, 2, q).times_i().scale(-x)
    return answer


def quarter_polygon():
    # Unit-circle outer tangents with rational normal vectors.
    t = F(198912367, 10**9)
    u, v = (1 - t * t) / (1 + t * t), 2 * t / (1 + t * t)
    w = F(707106781, 10**9)
    normals = ((F(1), F(0)), (u, v), (w, w), (v, u), (F(0), F(1)))
    require(all(a * a + b * b <= 1 for a, b in normals), "polygon support too short")
    vertices = []
    for (a, b), (c, d) in zip(normals, normals[1:]):
        det = a * d - b * c
        require(det > 0, "unsorted polygon normals")
        x, y = (d - b) / det, (a - c) / det
        require(x >= 0 and y >= 0 and all(p * x + q * y <= 1 for p, q in normals),
                "invalid polygon intersection")
        vertices.append((x, y))
    require(vertices[0][0] == 1 and vertices[-1][1] == 1, "polygon misses an axis")
    return tuple(vertices)


QUARTER = quarter_polygon()
OCTAGON_TIP = F(414213563, 10**9)
require((1 + OCTAGON_TIP) ** 2 >= 2 and OCTAGON_TIP < 1, "octagon support too short")
UPPER = ((F(1), OCTAGON_TIP), (OCTAGON_TIP, F(1)),
         (-OCTAGON_TIP, F(1)), (F(-1), OCTAGON_TIP))


def vertices(active0, active1, active2):
    if not active2:
        if active0 and active1:
            return tuple((a, b, 0, 0) for a, b in QUARTER)
        return ((int(active0), int(active1), 0, 0),)
    if not (active0 or active1):
        return ((0, 0, 1, 0),)
    if active0 and active1:
        first = UPPER
    elif active0:
        first = ((-1, 0), (1, 0))
    else:
        first = ((0, 1),)
    second = UPPER if active1 else ((1, 0),)
    # Enclose the two group norms by the quarter polygon. Its axis segments
    # are already in the convex hull after averaging the reflected phases.
    return tuple((r0 * a, r0 * b, r2 * c, r2 * d)
                 for r0, r2 in QUARTER for a, b in first for c, d in second)


def add_matrix(target, i, j, value):
    if value.zero():
        return
    if i > j:
        i, j, value = j, i, value.conj()
    key = i, j
    target[key] = target.get(key, CZ) + value


def add_scaled(target, entries, coefficient):
    if not coefficient.zero():
        for (i, j), term in entries.items():
            add_matrix(target, i, j, term.mul(coefficient))


def certify_positive(entries, phases):
    """Exact downward Hermitian Schur complements on the working grid."""
    rows = [dict() for _ in phases]
    losses = [0] * len(phases)
    for (i, j), entry in entries.items():
        if i == j:
            rows[i][j] = entry.real.low, 0
            continue
        for _ in range((phases[j] - phases[i]) % 4):
            entry = entry.times_i()
        ar, ai = entry.real, entry.imag
        a = (ar.low + ar.high) // 2
        b = (ai.low + ai.high) // 2
        radius = ar.high - a + ai.high - b
        if a or b:
            rows[i][j] = a, b
        losses[i] += radius
        losses[j] += radius
    for i, lost in enumerate(losses):
        rows[i][i] = rows[i].get(i, (0, 0))[0] - lost, 0

    smallest = None
    for i, row in enumerate(rows):
        pivot = row.pop(i)[0]
        require(pivot > 0, f"nonpositive Schur pivot {i}: {pivot}")
        smallest = pivot if smallest is None else min(smallest, pivot)
        neighbors = sorted((j, a, b) for j, (a, b) in row.items() if a or b)
        guard = 2 * len(neighbors)
        for index, (j, a, b) in enumerate(neighbors):
            target = rows[j]
            for k, c, d in neighbors[index:]:
                x, y = target.get(k, (0, 0))
                target[k] = x - (a * c + b * d) // pivot, y - (a * d - b * c) // pivot
            target[j] = target[j][0] - guard, 0
        row.clear()
    return smallest


class Head:
    def __init__(self):
        self.modes = tuple(range(-K + 1, K))
        self.vertical = {k: range(2 if k else 1, N) for k in self.modes}
        pairs = [(k, n) for k in self.modes for n in self.vertical[k]]
        self.indices = {pair: i for i, pair in enumerate(pairs)}
        self.phases = tuple(n - 2 for _, n in pairs)
        self.leading = tuple((i, F(1, 2 * n + 1)) for i, (_, n) in enumerate(pairs)
                             if n >= N - BAND)
        self.edges = {}, {}
        for k in self.modes:
            for i in self.vertical[k]:
                for j in range(i, min(i + 5, N)):
                    key = self.indices[k, i], self.indices[k, j]
                    mass = ComplexInterval(linear_block(k, i, j)[0])
                    if abs(k) == K - 1:
                        self.edges[0][key] = mass
                    if abs(k) >= K - 2:
                        self.edges[1][key] = mass

    def linear_forms(self, reynolds, stage):
        base, mean_shear = {}, {}
        s, h0, h1, h2, decay = stage.s, stage.h0, stage.h1, stage.h2, stage.delta
        if s:
            extra = len(self.phases)
            add_matrix(base, extra, extra, ComplexInterval(stage.constant))
        for k in self.modes:
            if abs(k) == 1 and h1:
                rows, h = harmonic_rows(k, stage.p1, reynolds), h1
            elif abs(k) == 2 and h2:
                rows, h = harmonic_rows(k, stage.p2, reynolds), h2
            else:
                rows, h = {}, 0
            for i in self.vertical[k]:
                ii = self.indices[k, i]
                if not k and s:
                    forcing = weighted(i, 1, 0, 0, stage.force)
                    add_matrix(base, ii, extra, ComplexInterval(-forcing * F(1, 2)))
                for j in range(i, min(N, i + BAND + 1)):
                    jj = self.indices[k, j]
                    g, _, d, _ = linear_block(k, i, j)
                    term = ComplexInterval(d - g * ((s + decay) / 2))
                    if k and reynolds:
                        term = term + shear(k, i, j, stage.production).scale(reynolds)
                        if h0:
                            add_matrix(mean_shear, ii, jj,
                                       shear(k, i, j, stage.chi_prime).scale(-2 * reynolds))
                    if rows:
                        gi, li = rows[i]
                        gj, lj = rows[j]
                        term = term + (gi.conj().mul(lj) + li.conj().mul(gj) +
                                       gi.conj().mul(gj).scale(s)).scale(h / 2)
                    if not k and h0:
                        gi, di = stage.mean_rows[i]
                        gj, dj = stage.mean_rows[j]
                        term = term + ComplexInterval((gi * dj + di * gj - s * gi * gj) * h0)
                    add_matrix(base, ii, jj, term)
        return base, mean_shear

    def coupling(self, m, p, q, reynolds):
        # Store row k, column k+m (the conjugate of the raising block).
        p = tuple((j, c) for j, c in enumerate(p) if not c.zero())
        q = tuple((j, c) for j, c in enumerate(q) if not c.zero())
        weights = {}
        for k in self.modes[:-m]:
            a = k + m
            for i in self.vertical[a]:
                for j in range(max(self.vertical[k].start, i - BAND), min(N, i + BAND + 1)):
                    value = neighbor(k, m, i, j, p, q).conj().scale(reynolds)
                    add_matrix(weights, self.indices[k, j], self.indices[a, i], value)
        return weights

    def check(self, stage, reynolds, base, mean_shear, couplings, vertex):
        th0, th1, th2r, th2i = vertex
        matrix = base.copy()
        add_scaled(matrix, mean_shear, ComplexInterval(th0))
        add_scaled(matrix, couplings[0], ComplexInterval(th1))
        add_scaled(matrix, couplings[1], ComplexInterval(th2r, -th2i))
        edge1 = reynolds * abs(th1) * stage.strain_caps[0]
        edge2 = reynolds * sqrt_up(th2r * th2r + th2i * th2i) * stage.strain_caps[1]
        diagonal = (stage.s + stage.delta) / 2 + reynolds * (
            stage.production_cap / 2 + abs(th0) * stage.chi_cap)
        cutoff = (K * ALPHA) * (K * ALPHA)
        require(F(cutoff.low, SCALE) > diagonal + 2 * edge1 + 2 * edge2, "horizontal tail")
        add_scaled(matrix, self.edges[0], ComplexInterval(-edge1))
        add_scaled(matrix, self.edges[1], ComplexInterval(-edge2))
        lower_order = diagonal + 2 * edge1 + 2 * edge2

        def tail_norm(j):
            return (1 + F(4 * (K - 1), 2 * j - 3)) / (2 * j - 1)

        require(F(ALPHA.high, SCALE) < 4 and N - BAND >= 3, "primitive tail parameters")
        eps = tail_norm(N)
        require(lower_order * eps * eps < F(1, 2), "vertical tail")
        cost = 2 * (lower_order * eps * tail_norm(N - BAND)) ** 2
        for i, lead in self.leading:
            add_matrix(matrix, i, i, ComplexInterval(-cost * lead))
        return certify_positive(matrix, self.phases + ((0,) if stage.s else ()))


class Stage:
    def __init__(self, row, incoming, final):
        w, s, h0, c3, c5, p1, h1, p2, h2, outgoing, delta = row
        self.s, self.h0, self.h1, self.h2, self.delta = map(F, (s, h0, h1, h2, delta))
        self.p1, self.p2 = tuple(map(F, p1)), tuple(map(F, p2))
        self.outgoing = F(outgoing)
        require(min(self.h0, self.h1, self.h2) >= 0, "negative moment weight")
        wall = wall_profile(tuple(map(F, w)))
        if final:
            require(not any(wall) and not self.s and not self.h0 and self.delta > 0 and not self.outgoing,
                    "invalid decay stage")
        else:
            require(self.s > 0 and 0 <= self.delta and self.outgoing > F(1, 10**6),
                    "invalid absorbing stage")
        require(max(len(self.p1), len(self.p2)) + 6 < N - BAND and len(wall) < N - BAND,
                "rank and forcing terms must miss the tail shell")
        production = poly_add((F(1),), poly_scale(dy(wall), -1))
        self.production = sparse_real(production)
        self.production_cap = supremum(production)
        self.force = sparse_real(poly_add(dy(dy(wall)), poly_scale(wall, self.s)))
        chi = ((1, F(1)), (3, F(c3)), (5, F(c5)))
        chi_poly, chi_derivative = (), ()
        for n, value in chi:
            chi_poly = poly_add(chi_poly, poly_scale(monomials(n, 1), value))
            chi_derivative = poly_add(chi_derivative, poly_scale(legendre(n), value))
        self.chi_prime = sparse_real(chi_derivative)
        self.chi_cap = supremum(chi_derivative) if self.h0 else F(0)
        self.mean_rows = {j: (sum((moment(i, 1, j, 1) * c for i, c in chi), ZERO),
                              sum((moment(i, 0, j, 0) * c for i, c in chi), ZERO))
                          for j in range(1, N)}
        g1 = harmonic_norm(1, self.p1)
        g2 = harmonic_norm(2, self.p2)
        gamma = max(self.h1 * g1, self.h2 * g2)
        require(gamma < 1, "noncoercive stage")
        self.constant = self.s / 2 * (
            (1 - gamma) * (self.outgoing - F(1, 10**6)) ** 2 - poly_norm2(wall))
        require(not self.s or self.constant > 0, "nonpositive comparison constant")
        self.caps = (self.h0 * incoming * sqrt_up(poly_norm2(chi_poly)),
                     self.h1 * incoming * sqrt_up(g1 / 2),
                     self.h2 * incoming * sqrt_up(g2 / 2))
        self.strains = tuple(strain(m, p) if cap else ((), ()) for m, p, cap in
                             ((1, self.p1, self.caps[1]), (2, self.p2, self.caps[2])))
        self.strain_caps = tuple(strain_cap(p, q) for p, q in self.strains)
        degree = max(len(wall) - 1, len(chi_derivative),
                     *(1 + len(poly) for pair in self.strains for poly in pair))
        require(degree + 2 <= BAND, "insufficient polynomial bandwidth")


def main():
    head = Head()
    incoming = F(0)
    no_coupling = ({}, {})
    origin = (F(0),) * 4
    reynolds = F(REYNOLDS)
    require(reynolds > 0 and len(STAGES) > 1, "invalid certificate")
    for j, row in enumerate(STAGES, 1):
        stage = Stage(row, incoming, j == len(STAGES))
        require(j != 1 or not (stage.h0 or stage.h1 or stage.h2), "first stage must be unconditional")
        try:
            base, _ = head.linear_forms(F(0), stage)
            pivot = head.check(stage, F(0), base, {}, no_coupling, origin)
            base, shear_matrix = head.linear_forms(reynolds, stage)
            couplings = tuple(head.coupling(m, p, q, reynolds) if p else {} for m, (p, q) in
                              enumerate(stage.strains, 1))
            c0, c1, c2 = stage.caps
            corners = vertices(bool(c0), bool(c1), bool(c2))
            for a, b, c, d in corners:
                current = head.check(stage, reynolds, base, shear_matrix, couplings,
                                     (c0 * a, c1 * b, c2 * c, c2 * d))
                pivot = min(pivot, current)
        except RuntimeError as error:
            raise RuntimeError(f"stage {j}: {error}") from error
        print(f"stage {j} verified at {1 + len(corners)} vertices (minimum grid pivot {pivot})", flush=True)
        incoming = stage.outgoing
    interval = ["0", str(1 / reynolds)]
    print(json.dumps({"interval": interval}))


if __name__ == "__main__":
    main()
