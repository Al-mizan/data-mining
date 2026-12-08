#!/usr/bin/env python3
"""
Step 4: Compare Python Decision Tree Induction Output against WEKA J48 Output.
Generates evaluation metrics, confusion matrices, and Graphviz PNG of the tree.
"""

import random
import subprocess
import time
from pathlib import Path

from decision_tree import (
    _is_numeric_attr,
    classify,
    createModel,
    create_connection,
    display_tree,
    prune_model,
    read_csv_file,
    tree_stats,
)


def compute_metrics(y_true, y_pred, pos_label="Yes", neg_label="No"):
    """Compute confusion matrix, accuracy, precision, recall, F1, and Kappa."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == pos_label and yp == pos_label)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == neg_label and yp == neg_label)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == neg_label and yp == pos_label)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == pos_label and yp == neg_label)
    n = len(y_true)
    acc = (tp + tn) / n
    prec_yes = tp / (tp + fp) if (tp + fp) else 0.0
    rec_yes = tp / (tp + fn) if (tp + fn) else 0.0
    f1_yes = (2 * prec_yes * rec_yes / (prec_yes + rec_yes)) if (prec_yes + rec_yes) else 0.0
    prec_no = tn / (tn + fn) if (tn + fn) else 0.0
    rec_no = tn / (tn + fp) if (tn + fp) else 0.0

    # Cohen's Kappa
    pe = (((tn + fp) * (tn + fn)) + ((fn + tp) * (fp + tp))) / (n * n)
    kappa = (acc - pe) / (1.0 - pe) if pe < 1.0 else 0.0

    return {
        "n": n,
        "correct": tp + tn,
        "incorrect": fp + fn,
        "accuracy": acc * 100.0,
        "kappa": kappa,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "prec_yes": prec_yes * 100.0,
        "rec_yes": rec_yes * 100.0,
        "f1_yes": f1_yes,
        "prec_no": prec_no * 100.0,
        "rec_no": rec_no * 100.0,
    }


def stratified_cv(records, feature_cols, target_col, attribute_values, k=10, seed=1):
    """Run k-fold stratified cross-validation using our Python C4.5 implementation."""
    yes_rows = [r for r in records if r[target_col] == "Yes"]
    no_rows = [r for r in records if r[target_col] == "No"]
    rng = random.Random(seed)
    rng.shuffle(yes_rows)
    rng.shuffle(no_rows)

    folds = [[] for _ in range(k)]
    for i, r in enumerate(yes_rows):
        folds[i % k].append(r)
    for i, r in enumerate(no_rows):
        folds[i % k].append(r)

    y_true, y_pred = [], []
    for i in range(k):
        test_set = folds[i]
        train_set = [r for j in range(k) if j != i for r in folds[j]]
        t = prune_model(createModel(train_set, feature_cols, target_col, attribute_values))
        for r in test_set:
            y_true.append(r[target_col])
            y_pred.append(classify(t, r))
    return compute_metrics(y_true, y_pred)


def tree_to_dot(tree):
    """Convert our Python Decision Tree dict into Graphviz DOT syntax."""
    lines = [
        "digraph PythonC45Tree {",
        '  rankdir=TB;',
        '  node [fontname="Helvetica", fontsize=11];',
        '  edge [fontname="Helvetica", fontsize=10];',
    ]
    counter = [0]

    def visit(node):
        nid = f"N{counter[0]}"
        counter[0] += 1
        if node["type"] == "leaf":
            err_str = f"/{node['errors']:.1f}" if node["errors"] > 0 else ""
            fill = "#fed7d7" if node["label"] == "Yes" else "#c6f6d5"
            border = "#c53030" if node["label"] == "Yes" else "#2f855a"
            lines.append(
                f'  {nid} [label="{node["label"]} ({node["total"]:.1f}{err_str})", '
                f'shape=box, style="filled,rounded", fillcolor="{fill}", color="{border}"];'
            )
            return nid

        lines.append(
            f'  {nid} [label="{node["attribute"]}", shape=ellipse, '
            f'style="filled", fillcolor="#ebf8ff", color="#2b6cb0"];'
        )
        is_num = node.get("split_type") == "numeric"
        for val, child in node["branches"].items():
            cid = visit(child)
            edge_lbl = val if is_num else f"= {val}"
            lines.append(f'  {nid} -> {cid} [label="{edge_lbl}"];')
        return nid

    visit(tree)
    lines.append("}")
    return "\n".join(lines)


def main():
    base_dir = Path(__file__).resolve().parent
    trees_dir = base_dir / "trees"
    trees_dir.mkdir(parents=True, exist_ok=True)

    csv_file = base_dir.parent.parent / "data" / "processed" / "pgcb_lab_100.csv"
    arff_file = base_dir.parent.parent / "data" / "processed" / "pgcb_lab_100.arff"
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

    t0 = time.perf_counter()
    unpruned = createModel(records, feature_cols, target_col, attribute_values)
    pruned = prune_model(unpruned)
    build_sec = time.perf_counter() - t0

    leaves_u, size_u = tree_stats(unpruned)
    leaves_p, size_p = tree_stats(pruned)

    y_true = [r[target_col] for r in records]
    y_pred_train = [classify(pruned, r) for r in records]
    train_metrics = compute_metrics(y_true, y_pred_train)
    cv_metrics = stratified_cv(records, feature_cols, target_col, attribute_values, k=10, seed=1)

    print("=== PYTHON C4.5 IMPLEMENTATION RESULTS ===")
    print(f"Unpruned -> Leaves: {leaves_u}, Tree Size: {size_u}")
    print(f"Pruned   -> Leaves: {leaves_p}, Tree Size: {size_p}, Build time: {build_sec:.4f}s")
    print(display_tree(pruned))
    print("\nTraining Metrics:", train_metrics)
    print("10-Fold CV Metrics:", cv_metrics)

    # Render Graphviz PNG
    dot_path = trees_dir / "python_c45_tree.dot"
    png_path = trees_dir / "python_c45_tree.png"
    dot_path.write_text(tree_to_dot(pruned), encoding="utf-8")
    subprocess.run(["dot", "-Tpng", "-Gdpi=180", str(dot_path), "-o", str(png_path)], check=True)
    print(f"\nGenerated tree image: {png_path}")

    # Run WEKA J48 for direct comparison
    weka_cmd = [
        "java",
        "--add-opens",
        "java.base/java.lang=ALL-UNNAMED",
        "-cp",
        "/mnt/apps/apps/weka-3-8-7/weka.jar",
        "weka.classifiers.trees.J48",
        "-t",
        str(arff_file),
    ]
    res = subprocess.run(weka_cmd, capture_output=True, text=True, check=True)
    (base_dir / "weka_j48_output.txt").write_text(res.stdout, encoding="utf-8")
    print("\n=== WEKA J48 OUTPUT SAVED TO weka_j48_output.txt ===")
    print(res.stdout)


if __name__ == "__main__":
    main()
