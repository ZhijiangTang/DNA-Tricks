"""Apply the three screening rules to one complete candidate pool."""
import argparse
import csv
import math
import statistics as stats
import sys


def screen(rows):
    rows = list(rows)
    spreads = []
    for row in rows:
        scores = [float(row[key]) for key in ("run1", "run2", "run3")]
        spread = stats.pstdev(scores)
        if not math.isfinite(spread) or spread <= 0:
            raise ValueError("Log dispersion requires finite, nonconstant scores")
        spreads.append(math.log(spread))
    threshold = stats.mean(spreads) + stats.pstdev(spreads)
    for row, spread in zip(rows, spreads):
        def value(key):
            raw = (row.get(key) or "").strip()
            if not raw:
                return None
            number = float(raw)
            if not math.isfinite(number):
                raise ValueError(f"Invalid {key}")
            return number

        base, small, large = map(value, ("baseline", "small", "large"))
        checks = {
            "stable": spread < threshold,
            "benefit": None if None in (base, large) else large > base,
            "scaling": None if None in (small, large) else large >= small,
        }
        decision = "unknown" if None in checks.values() else (
            "keep" if all(checks.values()) else "reject")
        yield [row["dataset"], *("?" if v is None else v for v in checks.values()),
               decision, ",".join(k for k, v in checks.items() if v is False)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scores", default="examples/scores.csv")
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["dataset", "stable", "benefit", "scaling", "decision", "failed"])
    with open(args.scores, newline="", encoding="utf-8") as stream:
        writer.writerows(screen(csv.DictReader(stream)))
