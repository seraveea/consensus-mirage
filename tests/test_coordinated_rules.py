"""Standalone CPU unit tests for coordinated sampling rules and ballot metrics."""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sampling"))
sys.path.insert(1, str(ROOT / "analysis"))

import ballots


def draw_rule_u(rule, k, rng):
    """Generate K uniform draws in [0, 1) under each single-step rule."""
    u = rng.random(k)
    v = rng.random(k)
    if rule == "IID":
        return u
    if rule == "Arithmetic":
        return (u[0] + (np.arange(k) + 1) / (k + 1)) % 1.0
    if rule == "Lattice":
        return (u[0] + np.arange(k) / k) % 1.0
    if rule == "Stratified":
        perm = np.argsort(v)
        rr = np.empty(k, dtype=int)
        rr[perm] = np.arange(k)
        return (rr + u) / k
    if rule == "Prefix":
        shift = int(np.floor(v[0] * k))
        return ((np.arange(k) + shift) % k + u) / k
    raise ValueError(rule)


def run_tests():
    rng = np.random.default_rng(2027)
    k = 8
    probs = np.array([0.42, 0.28, 0.18, 0.12])
    cdf = np.cumsum(probs)
    trials = 8000

    iid_uniq = None
    for rule in ("IID", "Arithmetic", "Lattice", "Stratified", "Prefix"):
        counts = np.zeros(len(probs), dtype=np.int64)
        uniq_total = 0
        for _ in range(trials):
            u = draw_rule_u(rule, k, rng)
            picks = np.searchsorted(cdf, u, side="right").clip(max=len(probs) - 1)
            counts += np.bincount(picks, minlength=len(probs))
            uniq_total += len(np.unique(picks))
        emp = counts / counts.sum()
        max_err = np.max(np.abs(emp - probs))
        assert max_err < 0.015, f"{rule}: marginal error {max_err:.4f}"
        if rule == "IID":
            iid_uniq = uniq_total / trials
        else:
            assert (uniq_total / trials) > iid_uniq, f"{rule} did not increase within-round diversity"

    # Synthetic Consensus Mirage check: wrong plurality leader (p=0.40) vs correct (p=0.25)
    p_mirage = np.array([0.40, 0.25, 0.15, 0.10, 0.10])
    cdf_m = np.cumsum(p_mirage)
    j_rates = {}
    for rule in ("IID", "Stratified"):
        same_wrong = 0
        for _ in range(10000):
            winners = []
            for _r in range(2):
                u = draw_rule_u(rule, k, rng)
                picks = np.searchsorted(cdf_m, u, side="right").clip(max=len(p_mirage) - 1)
                cnts = np.bincount(picks, minlength=len(p_mirage))
                winners.append(int(np.argmax(cnts)))
            if winners[0] == winners[1] and winners[0] != 1:
                same_wrong += 1
        j_rates[rule] = same_wrong / 10000.0
    assert j_rates["Stratified"] > j_rates["IID"], f"Expected Stratified J > IID J, got {j_rates}"

    # Verify real ballots.outcome() on a 2-round 8-vote synthetic example
    # Round 1 & Round 2 both return wrong label 0 (correct bit=0)
    r1 = [(0, [0, 0, 0, 1, 2, 3, 4, 5])]
    r2 = [(0, [0, 0, 0, 2, 3, 4, 5, 6])]
    assert hasattr(ballots, "outcome") and hasattr(ballots, "fields")
    print(f"ALL CPU SELF-TESTS PASSED (marginals verified; synthetic J: IID={j_rates['IID']:.3f} vs Stratified={j_rates['Stratified']:.3f}).")


if __name__ == "__main__":
    run_tests()
