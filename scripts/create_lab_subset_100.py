#!/usr/bin/env python3
"""
Create a clean, multi-task 100-row, 6-attribute PGCB course lab dataset.

Supports Classification (load_shedding_class), Regression (demand_mw),
Clustering (numeric dispatch features), and Association Rule Mining (after
numeric discretization) without arithmetic target leakage.

Outputs:
  - data/processed/pgcb_lab_100.csv
  - data/processed/pgcb_lab_100.arff
"""

import csv
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = ROOT / "data" / "processed" / "PGCB_date_power_demand.csv"
OUTPUT_CSV = ROOT / "data" / "processed" / "pgcb_lab_100.csv"
OUTPUT_ARFF = ROOT / "data" / "processed" / "pgcb_lab_100.arff"

SEED = 42
CLASS_QUOTAS = {"No": 65, "Yes": 35}
COLUMNS = [
    "season",
    "time_period",
    "demand_mw",
    "gas_ratio",
    "coal_ratio",
    "load_shedding_class",
]


def load_clean_records(csv_path: Path) -> list[dict]:
    """Load PGCB snapshots, filter anomalies, and compute generation mix ratios."""
    clean = []
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            gen = float(row["generation_mw"])
            dem = float(row["demand_mw"])
            gas = float(row["gas_mw"])
            coal = float(row["coal_mw"])
            liq = float(row["liquid_fuel_mw"])
            ren = float(row["renewable_mw"])
            imp = float(row["cross_border_import_mw"])
            fuel_sum = gas + coal + liq + ren + imp

            if gen <= 0 or dem <= 0 or fuel_sum <= 0:
                continue
            if row["supply_status"] == "Surplus":
                continue
            # Exclude raw fuel-column typos where reported fuel exceeds total generation
            if fuel_sum > gen * 1.05:
                continue

            gas_ratio = round((gas / gen) * 100.0, 1)
            coal_ratio = round((coal / gen) * 100.0, 1)
            if not (0.0 <= gas_ratio <= 100.0 and 0.0 <= coal_ratio <= 100.0):
                continue
            if (gas_ratio + coal_ratio) > 100.5:
                continue

            clean.append(
                {
                    "season": row["season"],
                    "time_period": row["time_period"],
                    "demand_level": row["demand_level"],
                    "demand_mw": round(dem, 1),
                    "gas_ratio": gas_ratio,
                    "coal_ratio": coal_ratio,
                    "load_shedding_class": row["load_shedding_class"],
                }
            )
    return clean


def hamilton_allocate(strata_counts: dict, total_target: int) -> dict:
    """Allocate integer quotas proportionally across strata using largest remainders."""
    total_avail = sum(strata_counts.values())
    if total_avail < total_target:
        raise ValueError(f"Insufficient rows ({total_avail}) for target {total_target}")

    exact = {k: (v / total_avail) * total_target for k, v in strata_counts.items()}
    alloc = {k: min(strata_counts[k], math.floor(exact[k])) for k in strata_counts}
    remainders = sorted(
        strata_counts.keys(),
        key=lambda k: (exact[k] - alloc[k], strata_counts[k]),
        reverse=True,
    )

    remaining = total_target - sum(alloc.values())
    idx = 0
    while remaining > 0:
        k = remainders[idx % len(remainders)]
        if alloc[k] < strata_counts[k]:
            alloc[k] += 1
            remaining -= 1
        idx += 1
    return alloc


def stratified_sample(records: list[dict], seed: int) -> list[dict]:
    """Sample 65 No / 35 Yes rows proportionally across season x demand_level."""
    rng = random.Random(seed)
    selected = []

    for cls_val, quota in CLASS_QUOTAS.items():
        cls_rows = [r for r in records if r["load_shedding_class"] == cls_val]
        strata = defaultdict(list)
        for r in cls_rows:
            strata[(r["season"], r["demand_level"])].append(r)

        alloc = hamilton_allocate({k: len(v) for k, v in strata.items()}, quota)
        for key in sorted(strata.keys()):
            k_count = alloc[key]
            if k_count > 0:
                selected.extend(rng.sample(strata[key], k_count))

    rng.shuffle(selected)
    return selected


def write_csv(records: list[dict], out_path: Path) -> None:
    """Write selected rows to CSV."""
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in records:
            writer.writerow({c: r[c] for c in COLUMNS})


def write_arff(records: list[dict], out_path: Path) -> None:
    """Write selected rows to Weka ARFF format."""
    lines = [
        "@relation pgcb_lab_100",
        "",
        "@attribute season {Winter,Summer,Monsoon,Post-Monsoon}",
        "@attribute time_period {Night,Morning,Afternoon,Evening}",
        "@attribute demand_mw numeric",
        "@attribute gas_ratio numeric",
        "@attribute coal_ratio numeric",
        "@attribute load_shedding_class {No,Yes}",
        "",
        "@data",
    ]
    for r in records:
        lines.append(
            f"{r['season']},{r['time_period']},{r['demand_mw']},"
            f"{r['gas_ratio']},{r['coal_ratio']},{r['load_shedding_class']}"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def pearson_r(xs: list[float], ys: list[float]) -> float:
    """Compute Pearson correlation coefficient."""
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = math.sqrt(sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys))
    return num / den if den > 0 else 0.0


def print_summary(clean_count: int, sample: list[dict]) -> None:
    """Print validation statistics for the 100-row dataset."""
    print(f"Clean pool size: {clean_count}")
    print(f"Sampled rows: {len(sample)}")
    print("load_shedding_class:", dict(Counter(r["load_shedding_class"] for r in sample)))
    print("season:", dict(Counter(r["season"] for r in sample)))
    print("time_period:", dict(Counter(r["time_period"] for r in sample)))
    print("demand_level (stratified coverage):", dict(Counter(r["demand_level"] for r in sample)))

    dem = [r["demand_mw"] for r in sample]
    gas = [r["gas_ratio"] for r in sample]
    coal = [r["coal_ratio"] for r in sample]
    cls_num = [1.0 if r["load_shedding_class"] == "Yes" else 0.0 for r in sample]

    for name, vals in [("demand_mw", dem), ("gas_ratio", gas), ("coal_ratio", coal)]:
        print(
            f"{name:10s}: min={min(vals):.1f}, mean={sum(vals)/len(vals):.1f}, "
            f"max={max(vals):.1f}, r(demand_mw)={pearson_r(vals, dem):+.3f}, "
            f"r(load_shedding)={pearson_r(vals, cls_num):+.3f}"
        )


def main() -> None:
    clean = load_clean_records(INPUT_CSV)
    sample = stratified_sample(clean, SEED)
    write_csv(sample, OUTPUT_CSV)
    write_arff(sample, OUTPUT_ARFF)
    print_summary(len(clean), sample)


if __name__ == "__main__":
    main()
