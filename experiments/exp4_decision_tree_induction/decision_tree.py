#!/usr/bin/env python3
"""
Experiment 4: Implementation of Decision Tree Induction Algorithm (C4.5 / J48-style)
Dataset: Reduced PGCB Lab Dataset (data/processed/pgcb_lab_100.csv)
Supports both categorical (season, time_period) and continuous numeric
(demand_mw, gas_ratio, coal_ratio) attributes via C4.5 Gain Ratio.
"""

import csv
import math
import sqlite3
from collections import Counter
from pathlib import Path


# ---------------------------------------------------------------------------
# Step 1: Read CSV File
# ---------------------------------------------------------------------------
def read_csv_file(csv_path):
    """Read dataset records and column headers from a CSV file."""
    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames)
        records = [row for row in reader]
    return columns, records


# ---------------------------------------------------------------------------
# Step 2: Create Database Connection & Load Data
# ---------------------------------------------------------------------------
def create_connection(db_path, columns, records, table_name="operational_grid"):
    """Create a SQLite connection, store CSV rows, and fetch training records."""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    col_defs = ", ".join(f'"{col}" TEXT' for col in columns)
    cur.execute(f'DROP TABLE IF EXISTS "{table_name}"')
    cur.execute(f'CREATE TABLE "{table_name}" ({col_defs})')

    placeholders = ", ".join("?" for _ in columns)
    rows_to_insert = [tuple(rec[c] for c in columns) for rec in records]
    cur.executemany(
        f'INSERT INTO "{table_name}" VALUES ({placeholders})', rows_to_insert
    )
    conn.commit()

    # Fetch records back via SQL query
    quoted_cols = ", ".join(f'"{c}"' for c in columns)
    cur.execute(f'SELECT {quoted_cols} FROM "{table_name}"')
    fetched_rows = [dict(zip(columns, row)) for row in cur.fetchall()]
    return conn, fetched_rows


# ---------------------------------------------------------------------------
# Information-Theoretic Helpers (Entropy, Gain Ratio, Pessimistic Error)
# ---------------------------------------------------------------------------
def entropy(data, target_col):
    """Calculate Shannon Entropy H(S) of a dataset partition."""
    total = len(data)
    if total == 0:
        return 0.0
    counts = Counter(row[target_col] for row in data)
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


def majority_class_stats(data, target_col, fallback="No"):
    """Return (majority_label, total_count, error_count) with tie-breaking to fallback."""
    if not data:
        return fallback, 0, 0
    counts = Counter(row[target_col] for row in data)
    max_count = max(counts.values())
    tied = [lbl for lbl, cnt in counts.items() if cnt == max_count]
    majority_label = fallback if fallback in tied else tied[0]
    total = len(data)
    return majority_label, total, total - max_count


def pessimistic_errors(total, errors, z=0.67449):
    """
    Quinlan's C4.5 upper-bound error estimate (CF=0.25, continuity-corrected).
    Returns estimated error count on unseen data for a node with (total, errors).
    """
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


# ---------------------------------------------------------------------------
# Step 3: Core Decision Tree Functions
# ---------------------------------------------------------------------------
def stopping_condition(data, attributes, target_col, min_samples=2, default_class="No"):
    """
    Check termination criteria: empty subset, pure class, no attributes left, or < min_samples.
    Returns (should_stop, leaf_node).
    """
    if not data:
        return True, {"type": "leaf", "label": default_class, "total": 0, "errors": 0}

    counts = Counter(row[target_col] for row in data)
    maj_label, total, errors = majority_class_stats(data, target_col, default_class)

    if len(counts) == 1 or not attributes or total < min_samples:
        return True, {"type": "leaf", "label": maj_label, "total": total, "errors": errors}
    return False, None


def _is_numeric_attr(data, attr, attribute_values=None):
    """Detect whether an attribute holds continuous numeric values."""
    if attribute_values and attribute_values.get(attr) == "numeric":
        return True
    try:
        for row in data:
            float(row[attr])
        return len(data) > 0
    except (ValueError, TypeError):
        return False


def _best_numeric_split(data, attr, target_col, base_entropy, min_samples=2):
    """Evaluate C4.5 binary threshold splits (<= t, > t) for a numeric attribute."""
    total = len(data)
    sorted_rows = sorted(data, key=lambda r: float(r[attr]))
    values = [float(r[attr]) for r in sorted_rows]

    # Prefix class counts to evaluate every candidate split in O(N)
    total_counts = Counter(r[target_col] for r in sorted_rows)
    left_counts = Counter()
    best = None

    for i in range(total - 1):
        lbl = sorted_rows[i][target_col]
        left_counts[lbl] += 1
        left_n = i + 1
        right_n = total - left_n

        # Only split between distinct values and when both sides meet min_samples
        if values[i] == values[i + 1]:
            continue
        if left_n < min_samples or right_n < min_samples:
            continue

        # C4.5 boundary check: only test midpoints where class distribution can change
        if sorted_rows[i][target_col] == sorted_rows[i + 1][target_col] and len(
            set(r[target_col] for r in sorted_rows if float(r[attr]) == values[i])
        ) == 1 and len(
            set(r[target_col] for r in sorted_rows if float(r[attr]) == values[i + 1])
        ) == 1:
            continue

        left_ent = -sum(
            (c / left_n) * math.log2(c / left_n) for c in left_counts.values() if c > 0
        )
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
        info_gain = base_entropy - weighted_ent

        if info_gain > 1e-9 and split_info > 1e-9:
            threshold = round((values[i] + values[i + 1]) / 2.0, 2)
            # C4.5 penalty: subtract log2(N_splits) / N? Keep pure IG/GR for threshold selection
            if best is None or info_gain > best[1]:
                left_rows = sorted_rows[:left_n]
                right_rows = sorted_rows[left_n:]
                partitions = {f"<= {threshold}": left_rows, f"> {threshold}": right_rows}
                best = (attr, info_gain, info_gain / split_info, partitions, "numeric", threshold)

    return best


def find_best_split(data, attributes, target_col, attribute_values, min_samples=2):
    """
    Evaluate all candidate attributes (nominal and numeric) using C4.5 Gain Ratio.
    Returns (best_attribute, best_gain_ratio, best_partitions, split_type, threshold).
    """
    total = len(data)
    base_entropy = entropy(data, target_col)
    candidates = []

    for attr in attributes:
        if _is_numeric_attr(data, attr, attribute_values):
            cand = _best_numeric_split(data, attr, target_col, base_entropy, min_samples)
            if cand is not None:
                candidates.append(cand)
            continue

        partitions = {val: [] for val in attribute_values[attr]}
        for row in data:
            partitions[row[attr]].append(row)

        # C4.5 rule: at least two branches must hold >= min_samples instances
        if sum(1 for s in partitions.values() if len(s) >= min_samples) < 2:
            continue

        weighted_ent = 0.0
        split_info = 0.0
        for subset in partitions.values():
            n_sub = len(subset)
            if n_sub > 0:
                ratio = n_sub / total
                weighted_ent += ratio * entropy(subset, target_col)
                split_info -= ratio * math.log2(ratio)

        info_gain = base_entropy - weighted_ent
        if info_gain > 1e-9 and split_info > 1e-9:
            candidates.append((attr, info_gain, info_gain / split_info, partitions, "nominal", None))

    if not candidates:
        return None, 0.0, None, None, None

    avg_gain = sum(c[1] for c in candidates) / len(candidates)
    above_avg = [c for c in candidates if c[1] >= avg_gain - 1e-9]
    best_attr, _, best_gr, best_parts, split_type, threshold = max(above_avg, key=lambda x: x[2])
    return best_attr, best_gr, best_parts, split_type, threshold


def createModel(
    data, attributes, target_col, attribute_values, default_class="No", min_samples=2
):
    """Recursively build the decision tree model from training records."""
    stop, leaf = stopping_condition(data, attributes, target_col, min_samples, default_class)
    if stop:
        return leaf

    maj_label, total, errors = majority_class_stats(data, target_col, default_class)
    best_attr, best_gr, partitions, split_type, threshold = find_best_split(
        data, attributes, target_col, attribute_values, min_samples
    )
    if best_attr is None:
        return {"type": "leaf", "label": maj_label, "total": total, "errors": errors}

    # Nominal attributes are consumed once split; numeric attributes may split again on finer intervals
    remaining_attrs = (
        attributes if split_type == "numeric" else [a for a in attributes if a != best_attr]
    )
    branches = {
        branch_key: createModel(
            subset,
            remaining_attrs,
            target_col,
            attribute_values,
            default_class=maj_label,
            min_samples=min_samples,
        )
        for branch_key, subset in partitions.items()
    }
    return {
        "type": "node",
        "attribute": best_attr,
        "split_type": split_type,
        "threshold": threshold,
        "gain_ratio": best_gr,
        "label": maj_label,
        "total": total,
        "errors": errors,
        "branches": branches,
    }


def _subtree_estimated_errors(node):
    """Sum pessimistic errors across all leaves of a subtree."""
    if node["type"] == "leaf":
        return pessimistic_errors(node["total"], node["errors"])
    return sum(_subtree_estimated_errors(child) for child in node["branches"].values())


def prune_model(tree, tolerance=0.1):
    """
    Post-prune the tree using C4.5 Pessimistic Error Pruning (bottom-up).
    Collapses a subtree into a leaf when leaf_error <= subtree_error + tolerance.
    """
    if tree["type"] == "leaf":
        return tree

    pruned_branches = {val: prune_model(child, tolerance) for val, child in tree["branches"].items()}
    tree = {**tree, "branches": pruned_branches}

    leaf_est = pessimistic_errors(tree["total"], tree["errors"])
    subtree_est = _subtree_estimated_errors(tree)
    if leaf_est <= subtree_est + tolerance:
        return {"type": "leaf", "label": tree["label"], "total": tree["total"], "errors": tree["errors"]}
    return tree


def classify(tree, sample):
    """Predict the target class label for an unseen sample dictionary."""
    node = tree
    while node["type"] == "node":
        attr = node["attribute"]
        val = sample.get(attr)
        if node.get("split_type") == "numeric":
            try:
                num_val = float(val)
            except (ValueError, TypeError):
                return node["label"]
            branch_key = (
                f"<= {node['threshold']}"
                if num_val <= node["threshold"]
                else f"> {node['threshold']}"
            )
            parent_label = node["label"]
            node = node["branches"].get(branch_key)
            if node is None:
                return parent_label
        elif val in node["branches"]:
            node = node["branches"][val]
        else:
            return node["label"]
    return node["label"]


def display_tree(tree, indent=""):
    """Display the decision tree in WEKA J48-style indented text format."""
    if tree["type"] == "leaf":
        err = f"/{tree['errors']:.1f}" if tree["errors"] > 0 else ""
        return f": {tree['label']} ({tree['total']:.1f}{err})"

    lines = []
    attr = tree["attribute"]
    is_num = tree.get("split_type") == "numeric"
    for val, child in tree["branches"].items():
        cond = f"{attr} {val}" if is_num else f"{attr} = {val}"
        if child["type"] == "leaf":
            err = f"/{child['errors']:.1f}" if child["errors"] > 0 else ""
            lines.append(f"{indent}{cond}: {child['label']} ({child['total']:.1f}{err})")
        else:
            lines.append(f"{indent}{cond}")
            lines.append(display_tree(child, indent + "|   "))
    return "\n".join(lines)


def tree_stats(tree):
    """Return (num_leaves, total_nodes) for tree complexity analysis."""
    if tree["type"] == "leaf":
        return 1, 1
    leaves, nodes = 0, 1
    for child in tree["branches"].values():
        l, n = tree_stats(child)
        leaves += l
        nodes += n
    return leaves, nodes


if __name__ == "__main__":
    import random

    base_dir = Path(__file__).resolve().parent
    csv_file = base_dir.parent.parent / "data" / "processed" / "pgcb_lab_100.csv"
    db_file = base_dir / "exp4_pgcb_lab_100.db"

    columns, raw_records = read_csv_file(csv_file)
    target_col, feature_cols = columns[-1], columns[:-1]

    conn, records = create_connection(db_file, columns, raw_records, table_name="pgcb_lab_100")
    conn.close()

    attribute_values = {
        col: "numeric"
        if _is_numeric_attr(records, col)
        else list(dict.fromkeys(r[col] for r in records))
        for col in feature_cols
    }

    unpruned_tree = createModel(records, feature_cols, target_col, attribute_values)
    pruned_tree = prune_model(unpruned_tree)

    print("=== Python C4.5 Pruned Decision Tree (pgcb_lab_100.csv) ===")
    print(display_tree(pruned_tree))
    leaves, size = tree_stats(pruned_tree)
    print(f"\nNumber of Leaves : {leaves}")
    print(f"Size of the tree : {size}")
    correct = sum(1 for r in records if classify(pruned_tree, r) == r[target_col])
    print(f"Training Accuracy: {correct}/{len(records)} ({100.0 * correct / len(records):.2f}%)")

    # 10-fold stratified cross-validation
    yes_rows = [r for r in records if r[target_col] == "Yes"]
    no_rows = [r for r in records if r[target_col] == "No"]
    rng = random.Random(42)
    rng.shuffle(yes_rows)
    rng.shuffle(no_rows)
    folds = [[] for _ in range(10)]
    for i, r in enumerate(yes_rows):
        folds[i % 10].append(r)
    for i, r in enumerate(no_rows):
        folds[i % 10].append(r)

    cv_correct = 0
    for i in range(10):
        test_set = folds[i]
        train_set = [r for j in range(10) if j != i for r in folds[j]]
        cv_tree = prune_model(createModel(train_set, feature_cols, target_col, attribute_values))
        cv_correct += sum(1 for r in test_set if classify(cv_tree, r) == r[target_col])
    print(f"10-Fold CV Acc   : {cv_correct}/{len(records)} ({100.0 * cv_correct / len(records):.2f}%)")
