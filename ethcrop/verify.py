"""Compare two metrics.json files: every metric value must match within a tolerance.

    python -m ethcrop.verify reported.json reproduced.json [--tol 1e-6]

Walks the "metrics" and "floors" trees and the data counts; prints every difference; exit 1 if any exceeds tol.
"""
import argparse
import json
import sys


def walk(a, b, path, out):
    if isinstance(a, dict):
        for k in set(a) | set(b if isinstance(b, dict) else {}):
            walk(a.get(k), (b or {}).get(k) if isinstance(b, dict) else None, f"{path}.{k}", out)
    elif isinstance(a, list):
        if not isinstance(b, list) or len(a) != len(b):
            out.append((path, a, b))
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        out.append((path, a, b, abs(a - b)))
    elif a != b:
        out.append((path, a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("reported")
    ap.add_argument("reproduced")
    ap.add_argument("--tol", type=float, default=1e-6)
    a = ap.parse_args()
    A, B = json.load(open(a.reported)), json.load(open(a.reproduced))
    out = []
    for key in ("metrics", "floors", "data"):
        walk(A.get(key), B.get(key), key, out)
    bad = [o for o in out if len(o) == 3 or o[3] > a.tol]
    n = sum(1 for o in out if len(o) == 4)
    print(f"{n} numbers compared, {len(bad)} differ by more than {a.tol}")
    for o in bad[:50]:
        print("  ", *o)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
