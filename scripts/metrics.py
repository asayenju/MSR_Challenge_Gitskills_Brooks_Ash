"""pass@k / pass^k with 95% bootstrap CIs from a results CSV. Usage: metrics.py RESULTS_CSV"""
import csv, sys, random
from math import comb
from collections import defaultdict

SEED, N_BOOT = 42, 1000

by = defaultdict(list)
for r in csv.DictReader(open(sys.argv[1])):
    by[r["id"]].append(r["outcome"] == "correct")
tasks = [(sum(v), len(v)) for v in by.values()]
n = min(t for _, t in tasks)
print(f"{len(tasks)} tasks, n={n} trials each")

def pass_at(c, n, k): return 1 - comb(n - c, k) / comb(n, k)
def pass_hat(c, n, k): return comb(c, k) / comb(n, k)

rng = random.Random(SEED)
for k in range(1, n + 1):
    at  = sum(pass_at( c, n, k) for c, _ in tasks) / len(tasks)
    hat = sum(pass_hat(c, n, k) for c, _ in tasks) / len(tasks)
    boot_at, boot_hat = [], []
    for _ in range(N_BOOT):
        s = [rng.choice(tasks) for _ in tasks]
        boot_at.append( sum(pass_at( c, n, k) for c, _ in s) / len(s))
        boot_hat.append(sum(pass_hat(c, n, k) for c, _ in s) / len(s))
    boot_at.sort(); boot_hat.sort()
    lo_at,  hi_at  = boot_at [int(0.025*N_BOOT)], boot_at [int(0.975*N_BOOT)]
    lo_hat, hi_hat = boot_hat[int(0.025*N_BOOT)], boot_hat[int(0.975*N_BOOT)]
    print(f"k={k}: pass@k={at:.3f} [{lo_at:.3f},{hi_at:.3f}]  pass^k={hat:.3f} [{lo_hat:.3f},{hi_hat:.3f}]")
