#!/usr/bin/env python3
"""s7_lemma58_controls.py -- step-by-step Monte Carlo controls for the proof of Lemma 3.2.

Paper anchor (hyman2026quantitative v2_5_5)
    Proof of Lemma 3.2 (mismatched denominators), beta = log10 2: Step 3 (the first-moment bound
    E_C[B_n] <= A + n/4, eq. (bad-count)), the denominator tail P_C(Q_n >= 2^(5n)) < 0.8^n (from
    eq. (denominator-tail) and Markov's inequality) and Step 5 (E_C[1{none of E_{k+1..k+n}}
    exp(pi_1 + ... + pi_n)] <= 1).  Remark 3.4 reports that each value is within its bound in all
    three cylinders.

Method
    The proof works inside a continued-fraction cylinder C with (q_{k-1}, q_k) = (q', q).  Under
    normalized Lebesgue measure on C the tail [0; a_{k+1}, a_{k+2}, ...] has
    P(a_{k+1} >= m) = (1+s)/(m+s), s = q'/q, and the same law holds at every later step with the
    current ratio s.  The script samples the tail from this exact law and reports, with c = 1/500:
      Step 3  the Monte Carlo mean of B_n (the number of j <= n with ||q_{k+j} beta|| < c) at
              n = 10, 50, 150, and the slope between n = 50 and n = 150 (uniform phases: 2c = 0.004);
      tail    the frequency of q_{k+5} >= 2^25 q_k, against 0.8^5;
      Step 5  the mean of 1{no success} exp(sum pi) at n = 40, with m_i = i + 2 and pi_j the conditional
              probability of E_{k+j}; the estimator is heavy-tailed, so its standard error is printed.
    Cylinders: a generic one and two adversarial ones whose pair (q', q) consists of consecutive
    convergent denominators of beta itself, so that both starting phases are very close to 0.
    Phases are exact: q is a Python integer and beta is scaled by 10^400.

Usage
    python3 -I s7_lemma58_controls.py

Output
    For each cylinder: the starting phases, the Step 3 means and slope, the tail frequency and the
    Step 5 mean with its standard error.  Saved log: s7_lemma58_controls_output.txt.

Runtime
    About 10 s to 3 minutes, depending on the machine.

Dependencies
    Python 3.8+, mpmath.

Reproducibility
    Seed fixed: random.Random(20261115) inside main().

References
    Khinchin (1964). Continued Fractions. University of Chicago Press.

Notes
    The first printed line names the slope 0.24, the constant of the draft the script was written for
    (then Lemma 5.8).  The current Step 3 states E_C[B_n] <= A + n/4, a weaker bound, so the printed
    slopes test it as well.
"""
import math
import random
from mpmath import mp, log10, floor as mpfloor

mp.dps = 420
SC = 10 ** 400
BETA = int(mpfloor(log10(2) * SC))
C = 1 / 500


def norm(q):
    """||q beta|| for beta = log10 2, exactly from the scaled integer BETA.

    Parameters
    ----------
    q : int
        Convergent denominator.

    Returns
    -------
    float
        Distance from q log10 2 to the nearest integer.
    """
    r = (q * BETA) % SC
    return min(r, SC - r) / SC


def sample_a(s, rng):
    """Sample the next partial quotient from P(a >= m) = (1+s)/(m+s).

    Parameters
    ----------
    s : float
        Current ratio q_{j-1}/q_j.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    int
        A partial quotient a >= 1.
    """
    u = rng.random() or 1e-300
    return max(1, int((1 + s) / u - s))


def run(qp, q, n, samples, rng):
    """Simulate the tail of the continued fraction in one cylinder.

    Parameters
    ----------
    qp : int
        q' = q_{k-1}.
    q : int
        q = q_k, coprime to qp.
    n : int
        Number of steps simulated after k.
    samples : int
        Number of Monte Carlo paths.
    rng : random.Random
        Seeded generator.

    Returns
    -------
    tuple
        (dict n -> mean B_n at n = 10, 50, n; P(Q_5 >= 2^25); (mean, s.e.) of the Step 5 quantity at n = 40).
    """
    checkpoints = [10, 50, n]
    tot = {m: 0 for m in checkpoints}
    tail5 = 0
    step5 = 0.0
    step5_sq = 0.0
    x40 = 0.0
    for _ in range(samples):
        q0, q1 = qp, q
        bad = 0
        none = True
        sum_pi = 0.0
        a = sample_a(q0 / q1, rng)                 # a_{k+1}
        for j in range(1, n + 1):
            q0, q1 = q1, a * q1 + q0               # q1 = q_{k+j}
            s = q0 / q1
            a = sample_a(s, rng)                   # a_{k+j+1}
            # a bad index: ||q_{k+j} beta|| < c (Step 3)
            good = norm(q1) >= C
            if not good:
                bad += 1
            # m_i = i + 2: a slowly growing threshold sequence for the events E_i of Step 5
            m_i = j + 2                            # threshold sequence m_{k+j}
            # pi_j = P(a_{k+j+1} >= m_j | past) on good indices, 0 on bad ones (Step 1(b))
            pi = (1 + s) / (m_i + s) if good else 0.0
            sum_pi += pi
            if good and a >= m_i:
                none = False
            if j in tot:
                tot[j] += bad
            # tail event Q_5 >= 2^25: P_C(Q_n >= 2^(5n)) < 0.8^n by eq. (denominator-tail)
            if j == 5 and q1 >= q * 2 ** 25:       # Q_5 >= q_{k+5}/q_k - 1, so this over-counts slightly
                tail5 += 1
            if j == 40:
                # Step 5: 1{none of E_{k+1..k+40}} exp(pi_1 + ... + pi_40), whose mean is at most 1
                x40 = math.exp(sum_pi) if none else 0.0
        step5 += x40
        step5_sq += x40 * x40
    mean5 = step5 / samples
    se5 = math.sqrt(max(step5_sq / samples - mean5 ** 2, 0.0) / samples)
    return {m: tot[m] / samples for m in checkpoints}, tail5 / samples, (mean5, se5)


def main():
    """Run the three cylinders and print the controls."""
    rng = random.Random(20261115)
    n, samples = 150, 12000
    cylinders = [("generic (q', q) = (1, 3)", 1, 3),
                 ("adversarial (2136, 13301)", 2136, 13301),
                 ("adversarial (325147, 6107016)", 325147, 6107016)]
    print(f"c = 1/500; bound slope 0.24; uniform-phase slope {2 * C}")
    for name, qp, q in cylinders:
        # a cylinder needs coprime (q', q); the proof of Lemma 3.2 works inside one cylinder
        assert math.gcd(qp, q) == 1
        means, tail5, step5 = run(qp, q, n, samples, rng)
        assert 0 <= tail5 <= 1, "a frequency must lie in [0, 1]"
        print(f"{name}: starting phases {norm(qp):.2e}, {norm(q):.2e}")
        print("   Step 3  mean B_n:", ", ".join(f"n={m}: {v:.3f}" for m, v in means.items()),
              f"| slope between n=50 and n={n}: {(means[n] - means[50]) / (n - 50):.4f}")
        print(f"   tail    P(Q_5 >= 2^25) ~ {tail5:.4f}  (bound 0.8^5 = {0.8 ** 5:.4f})")
        print(f"   Step 5  E[1{{none}} exp(sum pi)] at n = 40 ~ {step5[0]:.3f} +/- {step5[1]:.3f} (one standard error; bound 1)")


if __name__ == "__main__":
    main()
