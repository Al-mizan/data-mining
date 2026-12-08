#!/usr/bin/env python3
"""Automated unit and live HTTP integration tests for Experiment 5 Workbench."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

EXP5_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EXP5_DIR))

import server  # noqa: E402


class TestCoordinatorUnit(unittest.TestCase):
    def test_dataset_path_confinement(self) -> None:
        ok_path = server.resolve_safe_dataset("data/processed/pgcb_lab_100.csv")
        self.assertTrue(ok_path.is_file())
        self.assertEqual(ok_path.name, "pgcb_lab_100.csv")

        for bad in [
            "../etc/passwd",
            "scripts/create_lab_subset_100.py",
            "experiments/exp5_multilang_interface/modules/registry.json",
            "data/warehouse/pgcb_dw.db",
        ]:
            with self.assertRaises(ValueError, msg=f"Should reject {bad}"):
                server.resolve_safe_dataset(bad)

    def test_param_validation_and_clamping(self) -> None:
        registry = server.load_registry()
        py_mod = next(m for m in registry["modules"] if m["id"] == "python_classifier")
        clamped = server.validate_params(
            py_mod, {"algorithm": "naive_bayes", "min_samples_leaf": 999, "max_depth": -3}
        )
        self.assertEqual(clamped["algorithm"], "naive_bayes")
        self.assertEqual(clamped["eval_mode"], "cv_10")
        self.assertEqual(clamped["min_samples_leaf"], 20)
        self.assertEqual(clamped["max_depth"], 1)

        with self.assertRaises(ValueError):
            server.validate_params(py_mod, {"algorithm": "random_forest"})

    def test_lazy_compile_and_execute_java_apriori(self) -> None:
        registry = server.load_registry()
        java_mod = next(m for m in registry["modules"] if m["id"] == "java_apriori")
        class_file = EXP5_DIR / java_mod["binary_file"]
        if class_file.exists():
            class_file.unlink()

        ds = server.resolve_safe_dataset("data/processed/pgcb_lab_100.csv")
        outcome = server.execute_module(
            java_mod,
            ds,
            {"binning": "quantile", "target_filter": "load_shedding_yes", "max_rules": 10},
        )
        self.assertTrue(outcome["ok"], outcome)
        self.assertIsNotNone(outcome["ipc_trace"]["compile_step"])
        self.assertTrue(class_file.exists())

        table = next(a for a in outcome["result"]["artifacts"] if a["type"] == "table")
        self.assertGreater(len(table["rows"]), 0)
        for row in table["rows"]:
            self.assertEqual(row[1], "load_shedding=Yes")


class TestLiveHTTPWorkbench(unittest.TestCase):
    httpd: ThreadingHTTPServer
    thread: threading.Thread
    base_url: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), server.WorkbenchHandler)
        port = cls.httpd.server_address[1]
        cls.base_url = f"http://127.0.0.1:{port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _get_json(self, path: str) -> tuple[int, dict]:
        with urlopen(f"{self.base_url}{path}", timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, body: dict) -> tuple[int, dict]:
        req = Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=20) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_ui_and_metadata_endpoints(self) -> None:
        with urlopen(f"{self.base_url}/", timeout=5) as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("PGCB Data Mining Workbench", html)

        status, reg = self._get_json("/api/registry")
        self.assertEqual(status, 200)
        ids = {m["id"] for m in reg["modules"]}
        self.assertEqual(ids, {"python_classifier", "java_apriori"})

        status, ds_list = self._get_json("/api/datasets")
        self.assertEqual(status, 200)
        self.assertTrue(any(d["path"] == "data/processed/pgcb_lab_100.csv" for d in ds_list["datasets"]))

        status, preview = self._get_json("/api/dataset?path=data/processed/pgcb_lab_100.csv")
        self.assertEqual(status, 200)
        self.assertEqual(preview["total_rows"], 100)
        self.assertTrue(preview["compatible"])

    def test_execute_python_and_java_via_http(self) -> None:
        # Python C4.5 decision tree
        status, py_out = self._post_json(
            "/api/run",
            {
                "module_id": "python_classifier",
                "dataset": "data/processed/pgcb_lab_100.csv",
                "params": {"algorithm": "decision_tree", "eval_mode": "cv_10"},
            },
        )
        self.assertEqual(status, 200, py_out)
        self.assertTrue(py_out["ok"])
        cm = next(a for a in py_out["result"]["artifacts"] if a["type"] == "confusion_matrix")
        self.assertEqual(sum(sum(r) for r in cm["matrix"]), 100)

        # Python Naive Bayes 70/30
        status, nb_out = self._post_json(
            "/api/run",
            {
                "module_id": "python_classifier",
                "dataset": "data/processed/pgcb_lab_100.csv",
                "params": {"algorithm": "naive_bayes", "eval_mode": "split_70_30"},
            },
        )
        self.assertEqual(status, 200, nb_out)
        nb_cm = next(a for a in nb_out["result"]["artifacts"] if a["type"] == "confusion_matrix")
        self.assertEqual(sum(sum(r) for r in nb_cm["matrix"]), 30)

        # Java compile + Apriori run
        c_status, c_out = self._post_json("/api/compile", {"module_id": "java_apriori"})
        self.assertEqual(c_status, 200, c_out)
        self.assertTrue(c_out["ok"])

        status, java_out = self._post_json(
            "/api/run",
            {
                "module_id": "java_apriori",
                "dataset": "data/processed/pgcb_lab_100.csv",
                "params": {"min_support": 0.15, "min_confidence": 0.70, "binning": "domain"},
            },
        )
        self.assertEqual(status, 200, java_out)
        self.assertTrue(java_out["ok"])
        self.assertEqual(java_out["ipc_trace"]["exit_code"], 0)

    def test_incompatible_dataset_surfaces_ipc_error(self) -> None:
        status, out = self._post_json(
            "/api/run",
            {
                "module_id": "python_classifier",
                "dataset": "data/warehouse/dim_date.csv",
                "params": {},
            },
        )
        self.assertEqual(status, 400)
        self.assertFalse(out["ok"])
        self.assertIn("missing required columns", out["error"])
        self.assertEqual(out["ipc_trace"]["exit_code"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
