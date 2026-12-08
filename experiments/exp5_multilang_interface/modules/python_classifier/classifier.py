#!/usr/bin/env python3
"""
Standalone Python Application Module: PGCB Grid Load-Shedding Classifier.

Implements the Exp 5 Execution Contract:
  python3 classifier.py --input <csv_path> --params <json_string>

Algorithms (zero external dependencies):
  - decision_tree: Hybrid C4.5 Gain Ratio Decision Tree with numeric thresholds
                   and pessimistic error pruning (CF = 0.25).
  - naive_bayes:   Hybrid Naive Bayes (Laplace-smoothed categorical likelihoods +
                   per-class Gaussian densities in log-probability space).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REQUIRED_COLUMNS = [
    "season",
    "time_period",
    "demand_mw",
    "gas_ratio",
    "coal_ratio",
    "load_shedding_class",
]
CATEGORICAL_COLS = ["season", "time_period"]
NUMERIC_COLS = ["demand_mw", "gas_ratio", "coal_ratio"]
TARGET_COL = "load_shedding_class"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PGCB Load-Shedding Classifier Module")
    parser.add_argument("--input", required=True, help="Path to input CSV dataset")
    parser.add_argument("--params", default="{}", help="JSON parameter string")
    return parser.parse_args()


def load_dataset(csv_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        missing = [c for c in REQUIRED_COLUMNS if c not in columns]
        if missing:
            raise ValueError(
                f"Dataset missing required columns: {', '.join(missing)}. Found: {', '.join(columns)}"
            )
        rows: list[dict[str, Any]] = []
        for idx, raw in enumerate(reader, start=2):
            row: dict[str, Any] = {
                "season": (raw["season"] or "").strip(),
                "time_period": (raw["time_period"] or "").strip(),
                TARGET_COL: (raw[TARGET_COL] or "").strip(),
            }
            if not row["season"] or not row["time_period"] or not row[TARGET_COL]:
                raise ValueError(f"Empty categorical value on CSV line {idx}")
            for col in NUMERIC_COLS:
                try:
                    row[col] = float(raw[col])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid numeric value for '{col}' on CSV line {idx}: {raw[col]!r}") from exc
            rows.append(row)

    if len(rows) < 10:
        raise ValueError(f"Dataset must contain at least 10 rows for evaluation (got {len(rows)})")
    return rows, columns


# ---------------------------------------------------------------------------
# Hybrid C4.5 Decision Tree
# ---------------------------------------------------------------------------
def entropy(data: list[dict[str, Any]]) -> float:
    total = len(data)
    if total == 0:
        return 0.0
    counts = Counter(r[TARGET_COL] for r in data)
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


def majority_stats(data: list[dict[str, Any]], fallback: str = "No") -> tuple[str, int, int]:
    if not data:
        return fallback, 0, 0
    counts = Counter(r[TARGET_COL] for r in data)
    max_count = max(counts.values())
    tied = [lbl for lbl, cnt in counts.items() if cnt == max_count]
    label = fallback if fallback in tied else sorted(tied)[0]
    total = len(data)
    return label, total, total - max_count


def pessimistic_errors(total: int, errors: int, z: float = 0.67449) -> float:
    if total == 0:
        return 0.0
    if errors == 0:
        return total * (1.0 - math.pow(0.25, 1.0 / total))
    if errors + 0.5 >= total:
        return float(total)
    f = (errors + 0.5) / total
    z2 = z * z
    r = (f + z2 / (2 * total) + z * math.sqrt(f * (1 - f) / total + z2 / (4 * total * total))) / (
        1 + z2 / total
    )
    return total * r


def _best_numeric_split(
    data: list[dict[str, Any]], attr: str, base_ent: float, min_samples_leaf: int
) -> tuple[str, float, float, dict[str, list[dict[str, Any]]], str, float] | None:
    total = len(data)
    sorted_rows = sorted(data, key=lambda r: r[attr])
    values = [r[attr] for r in sorted_rows]
    total_counts = Counter(r[TARGET_COL] for r in sorted_rows)
    left_counts: Counter[str] = Counter()
    best = None

    for i in range(total - 1):
        left_counts[sorted_rows[i][TARGET_COL]] += 1
        left_n = i + 1
        right_n = total - left_n
        if values[i] == values[i + 1]:
            continue
        if left_n < min_samples_leaf or right_n < min_samples_leaf:
            continue

        left_ent = -sum((c / left_n) * math.log2(c / left_n) for c in left_counts.values() if c > 0)
        right_ent = -sum(
            ((total_counts[k] - left_counts[k]) / right_n)
            * math.log2((total_counts[k] - left_counts[k]) / right_n)
            for k in total_counts
            if (total_counts[k] - left_counts[k]) > 0
        )
        p_left = left_n / total
        p_right = right_n / total
        weighted_ent = p_left * left_ent + p_right * right_ent
        split_info = -(p_left * math.log2(p_left) + p_right * math.log2(p_right))
        info_gain = base_ent - weighted_ent

        if info_gain > 1e-9 and split_info > 1e-9:
            threshold = round((values[i] + values[i + 1]) / 2.0, 2)
            if best is None or info_gain > best[1]:
                partitions = {
                    f"<= {threshold}": sorted_rows[:left_n],
                    f"> {threshold}": sorted_rows[left_n:],
                }
                best = (attr, info_gain, info_gain / split_info, partitions, "numeric", threshold)
    return best


def _find_best_split(
    data: list[dict[str, Any]],
    attributes: list[str],
    cat_domain: dict[str, list[str]],
    min_samples_leaf: int,
) -> tuple[str | None, float, float, dict[str, list[dict[str, Any]]] | None, str | None, float | None]:
    total = len(data)
    base_ent = entropy(data)
    candidates = []

    for attr in attributes:
        if attr in NUMERIC_COLS:
            cand = _best_numeric_split(data, attr, base_ent, min_samples_leaf)
            if cand is not None:
                candidates.append(cand)
            continue

        partitions: dict[str, list[dict[str, Any]]] = {v: [] for v in cat_domain[attr]}
        for row in data:
            partitions.setdefault(row[attr], []).append(row)

        if sum(1 for sub in partitions.values() if len(sub) >= min_samples_leaf) < 2:
            continue

        weighted_ent = 0.0
        split_info = 0.0
        for subset in partitions.values():
            n_sub = len(subset)
            if n_sub > 0:
                ratio = n_sub / total
                weighted_ent += ratio * entropy(subset)
                split_info -= ratio * math.log2(ratio)

        info_gain = base_ent - weighted_ent
        if info_gain > 1e-9 and split_info > 1e-9:
            candidates.append((attr, info_gain, info_gain / split_info, partitions, "nominal", None))

    if not candidates:
        return None, 0.0, 0.0, None, None, None

    avg_gain = sum(c[1] for c in candidates) / len(candidates)
    above_avg = [c for c in candidates if c[1] >= avg_gain - 1e-9]
    best_attr, best_ig, best_gr, best_parts, split_type, threshold = max(above_avg, key=lambda x: x[2])
    return best_attr, best_ig, best_gr, best_parts, split_type, threshold


def build_tree(
    data: list[dict[str, Any]],
    attributes: list[str],
    cat_domain: dict[str, list[str]],
    min_samples_leaf: int,
    max_depth: int,
    depth: int = 0,
    fallback: str = "No",
) -> dict[str, Any]:
    maj_label, total, errors = majority_stats(data, fallback)
    if not data:
        return {"type": "leaf", "label": fallback, "total": 0, "errors": 0}

    counts = Counter(r[TARGET_COL] for r in data)
    if len(counts) == 1 or not attributes or total < 2 * min_samples_leaf or depth >= max_depth:
        return {"type": "leaf", "label": maj_label, "total": total, "errors": errors}

    best_attr, best_ig, best_gr, parts, split_type, threshold = _find_best_split(
        data, attributes, cat_domain, min_samples_leaf
    )
    if best_attr is None or parts is None:
        return {"type": "leaf", "label": maj_label, "total": total, "errors": errors}

    next_attrs = attributes if split_type == "numeric" else [a for a in attributes if a != best_attr]
    branches = {
        key: build_tree(
            sub,
            next_attrs,
            cat_domain,
            min_samples_leaf=min_samples_leaf,
            max_depth=max_depth,
            depth=depth + 1,
            fallback=maj_label,
        )
        for key, sub in parts.items()
    }
    return {
        "type": "node",
        "attribute": best_attr,
        "split_type": split_type,
        "threshold": threshold,
        "info_gain": best_ig,
        "gain_ratio": best_gr,
        "label": maj_label,
        "total": total,
        "errors": errors,
        "branches": branches,
    }


def _subtree_est_err(node: dict[str, Any]) -> float:
    if node["type"] == "leaf":
        return pessimistic_errors(node["total"], node["errors"])
    return sum(_subtree_est_err(ch) for ch in node["branches"].values())


def prune_tree(node: dict[str, Any], tolerance: float = 0.1) -> dict[str, Any]:
    if node["type"] == "leaf":
        return node
    pruned_branches = {k: prune_tree(v, tolerance) for k, v in node["branches"].items()}
    updated = {**node, "branches": pruned_branches}
    if pessimistic_errors(updated["total"], updated["errors"]) <= _subtree_est_err(updated) + tolerance:
        return {"type": "leaf", "label": updated["label"], "total": updated["total"], "errors": updated["errors"]}
    return updated


def predict_tree(tree: dict[str, Any], row: dict[str, Any]) -> str:
    node = tree
    while node["type"] == "node":
        attr = node["attribute"]
        val = row.get(attr)
        if node["split_type"] == "numeric":
            key = f"<= {node['threshold']}" if float(val) <= node["threshold"] else f"> {node['threshold']}"
        else:
            key = str(val)
        child = node["branches"].get(key)
        if child is None:
            return node["label"]
        node = child
    return node["label"]


def format_tree(node: dict[str, Any], prefix: str = "") -> list[str]:
    if node["type"] == "leaf":
        return [f"{prefix}{node['label']} ({node['total']}.0 / {node['errors']}.0)"]
    lines: list[str] = []
    attr = node["attribute"]
    for key, child in node["branches"].items():
        cond = f"{attr} {key}" if node["split_type"] == "numeric" else f"{attr} = {key}"
        if child["type"] == "leaf":
            lines.append(f"{prefix}{cond}: {child['label']} ({child['total']}.0 / {child['errors']}.0)")
        else:
            lines.append(f"{prefix}{cond}:")
            lines.extend(format_tree(child, prefix + "|   "))
    return lines


def compute_root_gain_ratios(
    data: list[dict[str, Any]], cat_domain: dict[str, list[str]], min_samples_leaf: int
) -> list[dict[str, Any]]:
    base_ent = entropy(data)
    total = len(data)
    results = []
    for attr in CATEGORICAL_COLS + NUMERIC_COLS:
        if attr in NUMERIC_COLS:
            cand = _best_numeric_split(data, attr, base_ent, min_samples_leaf)
            gr = cand[2] if cand else 0.0
            detail = f"split <= {cand[5]}" if cand else "no valid split"
        else:
            parts: dict[str, list[dict[str, Any]]] = {v: [] for v in cat_domain[attr]}
            for r in data:
                parts.setdefault(r[attr], []).append(r)
            weighted_ent = sum((len(s) / total) * entropy(s) for s in parts.values() if s)
            split_info = -sum((len(s) / total) * math.log2(len(s) / total) for s in parts.values() if s)
            ig = max(0.0, base_ent - weighted_ent)
            gr = ig / split_info if split_info > 1e-9 else 0.0
            detail = f"{len(parts)} categories"
        results.append({"attribute": attr, "gain_ratio": gr, "detail": detail})
    results.sort(key=lambda x: x["gain_ratio"], reverse=True)
    max_gr = max((r["gain_ratio"] for r in results), default=1.0) or 1.0
    return [
        {
            "label": f"{r['attribute']} ({r['detail']})",
            "value": round(r["gain_ratio"], 4),
            "display_value": f"GR {r['gain_ratio']:.3f}",
            "pct": round((r["gain_ratio"] / max_gr) * 100.0, 1),
            "tone": "accent" if i == 0 else "neutral",
        }
        for i, r in enumerate(results)
    ]


# ---------------------------------------------------------------------------
# Hybrid Naive Bayes (Categorical Laplace + Numeric Gaussian)
# ---------------------------------------------------------------------------
def fit_naive_bayes(train: list[dict[str, Any]], cat_domain: dict[str, list[str]]) -> dict[str, Any]:
    classes = sorted({r[TARGET_COL] for r in train})
    n_total = len(train)
    priors: dict[str, float] = {}
    cat_probs: dict[str, dict[str, dict[str, float]]] = {}
    gauss_params: dict[str, dict[str, tuple[float, float]]] = {}

    for cls in classes:
        subset = [r for r in train if r[TARGET_COL] == cls]
        n_cls = len(subset)
        priors[cls] = n_cls / n_total

        cat_probs[cls] = {}
        for col in CATEGORICAL_COLS:
            vocab = cat_domain[col]
            counts = Counter(r[col] for r in subset)
            denom = n_cls + len(vocab)
            cat_probs[cls][col] = {val: (counts[val] + 1.0) / denom for val in vocab}

        gauss_params[cls] = {}
        for col in NUMERIC_COLS:
            vals = [r[col] for r in subset]
            mean = sum(vals) / n_cls
            var = sum((v - mean) ** 2 for v in vals) / max(1, n_cls - 1)
            std = math.sqrt(max(var, 1e-6))
            gauss_params[cls][col] = (mean, std)

    return {"classes": classes, "priors": priors, "cat_probs": cat_probs, "gauss_params": gauss_params}


def predict_naive_bayes(model: dict[str, Any], row: dict[str, Any]) -> str:
    best_cls = model["classes"][0]
    best_logp = -float("inf")
    for cls in model["classes"]:
        logp = math.log(max(model["priors"][cls], 1e-12))
        for col in CATEGORICAL_COLS:
            p = model["cat_probs"][cls][col].get(row[col], 1e-6)
            logp += math.log(max(p, 1e-12))
        for col in NUMERIC_COLS:
            mean, std = model["gauss_params"][cls][col]
            z = (row[col] - mean) / std
            logp += -0.5 * math.log(2.0 * math.pi * std * std) - 0.5 * z * z
        if logp > best_logp:
            best_logp = logp
            best_cls = cls
    return best_cls


def format_naive_bayes(model: dict[str, Any]) -> str:
    lines = ["Hybrid Naive Bayes Learned Parameters", "=" * 42]
    for cls in model["classes"]:
        lines.append(f"\nClass '{cls}' (Prior P = {model['priors'][cls]:.3f}):")
        for col in NUMERIC_COLS:
            mean, std = model["gauss_params"][cls][col]
            lines.append(f"  {col:<14} ~ N(mu={mean:8.2f}, sigma={std:6.2f})")
        for col in CATEGORICAL_COLS:
            dist = ", ".join(f"{k}:{v:.2f}" for k, v in sorted(model["cat_probs"][cls][col].items()))
            lines.append(f"  {col:<14} -> {{ {dist} }}")
    return "\n".join(lines)


def compute_nb_effect_bars(model: dict[str, Any]) -> list[dict[str, Any]]:
    if "Yes" not in model["gauss_params"] or "No" not in model["gauss_params"]:
        return []
    bars = []
    for col in NUMERIC_COLS:
        m1, s1 = model["gauss_params"]["Yes"][col]
        m0, s0 = model["gauss_params"]["No"][col]
        pooled = math.sqrt((s1 * s1 + s0 * s0) / 2.0) or 1.0
        d = abs(m1 - m0) / pooled
        bars.append({"col": col, "d": d, "m_yes": m1, "m_no": m0})
    bars.sort(key=lambda x: x["d"], reverse=True)
    max_d = max((b["d"] for b in bars), default=1.0) or 1.0
    return [
        {
            "label": f"{b['col']} (Yes {b['m_yes']:.1f} vs No {b['m_no']:.1f})",
            "value": round(b["d"], 3),
            "display_value": f"|d| = {b['d']:.2f}",
            "pct": round((b["d"] / max_d) * 100.0, 1),
            "tone": "accent" if i == 0 else "neutral",
        }
        for i, b in enumerate(bars)
    ]


# ---------------------------------------------------------------------------
# Evaluation Protocols & Metrics
# ---------------------------------------------------------------------------
def stratified_k_folds(rows: list[dict[str, Any]], k: int = 10, seed: int = 42) -> list[list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_class[r[TARGET_COL]].append(r)

    folds: list[list[dict[str, Any]]] = [[] for _ in range(k)]
    for cls in sorted(by_class):
        bucket = list(by_class[cls])
        rng.shuffle(bucket)
        for idx, item in enumerate(bucket):
            folds[idx % k].append(item)
    return folds


def stratified_holdout(
    rows: list[dict[str, Any]], train_ratio: float = 0.7, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rng = random.Random(seed)
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_class[r[TARGET_COL]].append(r)

    train: list[dict[str, Any]] = []
    test: list[dict[str, Any]] = []
    for cls in sorted(by_class):
        bucket = list(by_class[cls])
        rng.shuffle(bucket)
        split_idx = max(1, int(round(len(bucket) * train_ratio)))
        train.extend(bucket[:split_idx])
        test.extend(bucket[split_idx:])
    return train, test


def compute_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict[str, Any]:
    n = len(y_true)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for yt, yp in zip(y_true, y_pred):
        if yt in idx_map and yp in idx_map:
            matrix[idx_map[yt]][idx_map[yp]] += 1

    correct = sum(matrix[i][i] for i in range(len(labels)))
    accuracy = correct / n if n else 0.0

    # Cohen's Kappa
    pe = 0.0
    if n > 0:
        for i in range(len(labels)):
            row_sum = sum(matrix[i])
            col_sum = sum(matrix[r][i] for r in range(len(labels)))
            pe += (row_sum * col_sum) / (n * n)
    kappa = (accuracy - pe) / (1.0 - pe) if (1.0 - pe) > 1e-12 else 0.0

    per_class = []
    for i, lbl in enumerate(labels):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(labels)) if r != i)
        fn = sum(matrix[i][c] for c in range(len(labels)) if c != i)
        support = sum(matrix[i])
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) else 0.0
        per_class.append(
            {
                "label": lbl,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "support": support,
            }
        )

    return {
        "n": n,
        "correct": correct,
        "accuracy": accuracy,
        "kappa": kappa,
        "matrix": matrix,
        "per_class": per_class,
    }


def run_module(csv_path: Path, params: dict[str, Any]) -> dict[str, Any]:
    rows, columns = load_dataset(csv_path)

    algorithm = str(params.get("algorithm", "decision_tree"))
    if algorithm not in {"decision_tree", "naive_bayes"}:
        raise ValueError(f"Unsupported algorithm: {algorithm!r}")

    eval_mode = str(params.get("eval_mode", "cv_10"))
    if eval_mode not in {"cv_10", "split_70_30"}:
        raise ValueError(f"Unsupported eval_mode: {eval_mode!r}")

    min_samples_leaf = max(2, min(20, int(params.get("min_samples_leaf", 4))))
    max_depth = max(1, min(8, int(params.get("max_depth", 4))))

    cat_domain = {col: sorted({r[col] for r in rows}) for col in CATEGORICAL_COLS}
    labels = ["No", "Yes"] if {"No", "Yes"}.issubset({r[TARGET_COL] for r in rows}) else sorted(
        {r[TARGET_COL] for r in rows}
    )
    all_attrs = CATEGORICAL_COLS + NUMERIC_COLS

    def train_and_predict(train_rows: list[dict[str, Any]], test_rows: list[dict[str, Any]]) -> list[str]:
        if algorithm == "decision_tree":
            raw_tree = build_tree(
                train_rows,
                all_attrs,
                cat_domain,
                min_samples_leaf=min_samples_leaf,
                max_depth=max_depth,
            )
            tree = prune_tree(raw_tree)
            return [predict_tree(tree, r) for r in test_rows]
        nb_model = fit_naive_bayes(train_rows, cat_domain)
        return [predict_naive_bayes(nb_model, r) for r in test_rows]

    y_true: list[str] = []
    y_pred: list[str] = []
    if eval_mode == "cv_10":
        folds = stratified_k_folds(rows, k=10, seed=42)
        for i in range(len(folds)):
            test_fold = folds[i]
            train_fold = [r for j, f in enumerate(folds) if j != i for r in f]
            preds = train_and_predict(train_fold, test_fold)
            y_true.extend(r[TARGET_COL] for r in test_fold)
            y_pred.extend(preds)
        eval_label = "10-Fold Stratified CV"
    else:
        train_split, test_split = stratified_holdout(rows, train_ratio=0.7, seed=42)
        y_true = [r[TARGET_COL] for r in test_split]
        y_pred = train_and_predict(train_split, test_split)
        eval_label = f"70/30 Stratified Split (N={len(test_split)})"

    stats = compute_metrics(y_true, y_pred, labels)
    yes_stats = next((c for c in stats["per_class"] if c["label"] == "Yes"), stats["per_class"][-1])

    # Build full-dataset artifact for inspection
    if algorithm == "decision_tree":
        full_tree = prune_tree(
            build_tree(
                rows,
                all_attrs,
                cat_domain,
                min_samples_leaf=min_samples_leaf,
                max_depth=max_depth,
            )
        )
        model_text = "\n".join(format_tree(full_tree))
        model_title = "Induced C4.5 Decision Tree (Full Dataset)"
        chart_artifact = {
            "type": "bar_chart",
            "title": "Root Attribute Gain Ratio Ranking",
            "subtitle": "C4.5 information gain ratio on full dataset",
            "bars": compute_root_gain_ratios(rows, cat_domain, min_samples_leaf),
        }
    else:
        full_nb = fit_naive_bayes(rows, cat_domain)
        model_text = format_naive_bayes(full_nb)
        model_title = "Hybrid Naive Bayes Model Summary (Full Dataset)"
        chart_artifact = {
            "type": "bar_chart",
            "title": "Numeric Feature Class Separation (Cohen's d)",
            "subtitle": "Standardized mean separation between Load Shedding Yes vs No",
            "bars": compute_nb_effect_bars(full_nb),
        }

    per_class_rows = [
        [
            c["label"],
            f"{c['precision'] * 100:.1f}%",
            f"{c['recall'] * 100:.1f}%",
            f"{c['f1']:.3f}",
            str(c["support"]),
        ]
        for c in stats["per_class"]
    ]

    return {
        "module_id": "python_classifier",
        "language": "Python",
        "method": "Classification",
        "status": "ok",
        "metrics": [
            {
                "label": f"Accuracy ({'10-Fold CV' if eval_mode == 'cv_10' else '70/30 Split'})",
                "value": f"{stats['accuracy'] * 100:.1f}%",
                "sublabel": f"{stats['correct']}/{stats['n']} correct",
                "tone": "accent",
            },
            {
                "label": "Cohen's Kappa",
                "value": f"{stats['kappa']:.3f}",
                "sublabel": "chance-adjusted agreement",
                "tone": "neutral",
            },
            {
                "label": f"Recall ({yes_stats['label']})",
                "value": f"{yes_stats['recall'] * 100:.1f}%",
                "sublabel": f"Precision {yes_stats['precision'] * 100:.1f}%",
                "tone": "neutral",
            },
            {
                "label": f"F1-Score ({yes_stats['label']})",
                "value": f"{yes_stats['f1']:.3f}",
                "sublabel": eval_label,
                "tone": "neutral",
            },
        ],
        "artifacts": [
            {
                "type": "confusion_matrix",
                "title": f"Confusion Matrix (N = {stats['n']})",
                "labels": labels,
                "matrix": stats["matrix"],
            },
            {
                "type": "code_block",
                "title": model_title,
                "content": model_text,
            },
            chart_artifact,
            {
                "type": "table",
                "title": "Per-Class Classification Summary",
                "columns": ["Class", "Precision", "Recall", "F1-Score", "Support"],
                "rows": per_class_rows,
                "right_align_cols": [1, 2, 3, 4],
            },
        ],
        "details": {
            "dataset": csv_path.name,
            "rows": len(rows),
            "columns": columns,
            "algorithm": algorithm,
            "eval_mode": eval_mode,
            "params": {
                "algorithm": algorithm,
                "eval_mode": eval_mode,
                "min_samples_leaf": min_samples_leaf,
                "max_depth": max_depth,
            },
        },
    }


def main() -> int:
    args = parse_args()
    try:
        params = json.loads(args.params) if args.params else {}
        if not isinstance(params, dict):
            raise ValueError("--params must decode to a JSON object")
        payload = run_module(Path(args.input), params)
        print(json.dumps(payload, indent=2))
        return 0
    except Exception as exc:  # noqa: BLE001
        err_payload = {
            "module_id": "python_classifier",
            "language": "Python",
            "method": "Classification",
            "status": "error",
            "error": str(exc),
        }
        print(json.dumps(err_payload, indent=2))
        print(f"[python_classifier] Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
