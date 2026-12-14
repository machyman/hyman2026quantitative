#!/usr/bin/env python3
"""check_cg.py -- exact checks of three findings from an independent review round (CG-4, CG-19, CG-12).

Paper anchor (hyman2026quantitative v2_5_5)
    CG-4: the block identity Delta_{m q_k + r} = m Delta_{q_k} + Delta_r on N <= X = m0 q_k, with
          |Delta_{q_k}| >= ||q_k (b - a)||, used in the proof of Theorem 3.1(ii) (the numbers
          m B + Delta_r form an arithmetic progression with step at least c) and Lemma 2.5.
    CG-19: S_N = sum_{n <= N} 1/(n ||n alpha||) against (ln N)^2 for alpha = log10 2, the sum bounded
          in Lemma S8.4 (Supplement Section S8.2).
    CG-12: the star discrepancy D*_N at N = 31622 for alpha = phi, sqrt 2, sqrt 3: values of
          Supplement Figure S1 (Proposition S4.1).

Method
    CG-4: 120 random continued fractions with k = 2..5 small quotients, one quotient in [300, 1500]
          and a small tail; alpha is evaluated at 50 digits.  For a random interval [0, b) or
          [log10 d, log10(d+1)), every N = m q_k + r <= m0 q_k is checked against the identity, and
          Delta_{q_k} against its lower bound.
    CG-19: float64 running sum for n <= 10^6; reports the last N with S_N/(ln N)^2 > 1.5.
    CG-12: D*_N = max_i max((i+1)/N - x_(i), x_(i) - i/N) over the sorted fractional parts
          (50-digit arithmetic for {n alpha}).

Usage
    python3 -I check_cg.py

Output
    Three blocks: 'CG-4 identity: N checked ..., failures 0'; the CG-19 ratio at N = 2 and the last
    N with ratio > 1.5; log10 D*_N for the three quadratic irrationals.

Runtime
    About 20 s to 1 minute (CG-4 dominates).

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Seed fixed: random.seed(7) at the top.  The CG-4 cases depend only on this seed.

References
    Kuipers and Niederreiter (1974). Uniform Distribution of Sequences. Wiley.
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    CG-n labels are the finding numbers of review session S18b; the statement numbers above are those
    of v2_5_5.  Saved log: check_cg_output.txt (made in session S28); check.sh reruns it with --all.
"""
import random
import math
import mpmath as mp

mp.mp.dps = 50
random.seed(7)


def frac(x):
    """Fractional part {x} = x - floor(x).

    Parameters
    ----------
    x : mpmath.mpf
        Real number.

    Returns
    -------
    mpmath.mpf
        {x} in [0, 1).
    """
    return x - mp.floor(x)


def dist(x):
    """Distance ||x|| from x to the nearest integer.

    Parameters
    ----------
    x : mpmath.mpf
        Real number.

    Returns
    -------
    mpmath.mpf
        min({x}, 1 - {x}).
    """
    f = frac(x)
    return min(f, 1 - f)


bad = tot = 0
for trial in range(120):
    k = random.randint(2, 5)
    # prefix of k small quotients, one large quotient a_{k+1}, then a small tail
    pq = [random.randint(1, 4) for _ in range(k)] + [random.randint(300, 1500)] + [random.randint(1, 4) for _ in range(20)]
    x = mp.mpf(0)
    # alpha = [0; pq] evaluated from the tail upwards, at 50 digits
    for a in reversed(pq):
        x = 1 / (a + x)
    al = x
    q0, q1 = 0, 1
    qs = [1]
    # convergent denominators q_0 = 1, q_1, ...; q = q_k and qn = q_{k+1}
    for a in pq:
        q0, q1 = q1, a * q1 + q0
        qs.append(q1)
    q, qn = qs[k], qs[k + 1]
    # interval [0, b) or [log10 d, log10(d+1)), and its clearance mu from the lattice j/q_k
    if random.random() < 0.5:
        A, B = mp.mpf(0), mp.log10(random.randint(2, 9))
        mu = dist(q * B)
    else:
        d = random.randint(2, 8)
        A, B = mp.log10(d), mp.log10(d + 1)
        mu = min(dist(q * A), dist(q * B))
    # m0 = floor(mu q_{k+1}/q_k): the no-crossing range of Lemma 2.5(c)
    m0 = int(mp.floor(mu * qn / q))
    if m0 < 2:
        continue
    X = m0 * q
    cnt, D = 0, [mp.mpf(0)]
    # exact deviation Delta_N for N <= X, at 50 digits
    for n in range(1, X + 1):
        if A <= frac(n * al) < B:
            cnt += 1
        D.append(cnt - n * (B - A))
    Bq = D[q]
    for m in range(m0):
        for r in range(1, q + 1):
            N = m * q + r
            tot += 1
            # CG-4: Delta_{mq+r} = m Delta_q + Delta_r on the no-crossing range
            if abs(D[N] - (m * Bq + D[r])) > mp.mpf(10) ** -25:
                bad += 1
    # and |Delta_q| >= ||q (b - a)||, the step of the progression in the proof of Theorem 3.1(ii)
    if abs(Bq) < dist(q * (B - A)) - mp.mpf(10) ** -25:
        bad += 1
print("CG-4 identity: N checked", tot, "failures", bad)

assert bad == 0, "the CG-4 block identity failed"
al = math.log10(2)
S, last = 0.0, None
for n in range(1, 10 ** 6 + 1):
    t = (n * al) % 1.0
    # CG-19: S_N = sum 1/(n ||n alpha||), the sum of Lemma S8.4
    S += 1.0 / (n * min(t, 1 - t))
    if n >= 2 and S / math.log(n) ** 2 > 1.5:
        last = n
print("CG-19: S_2/(ln 2)^2 =", round(1 / al / 1 + 1 / (2 * min((2 * al) % 1, 1 - (2 * al) % 1)), 4) / math.log(2) ** 2, " last N with ratio > 1.5:", last)

N = 31622
for name, a in (("phi", (1 + mp.sqrt(5)) / 2), ("sqrt2", mp.sqrt(2)), ("sqrt3", mp.sqrt(3))):
    xs = sorted(float(frac(n * a)) for n in range(1, N + 1))
    # CG-12: star discrepancy of the sorted points (Supplement Figure S1)
    Dstar = max(max((i + 1) / N - xs[i], xs[i] - i / N) for i in range(N))
    print("CG-12: log10 D*_N(%s) at N=%d: %.5f" % (name, N, math.log10(Dstar)))
