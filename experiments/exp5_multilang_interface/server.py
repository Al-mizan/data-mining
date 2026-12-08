#!/usr/bin/env python3
"""
Experiment 5 Coordinator Server: Multi-Language Application Module Workbench.

Zero-dependency Python stdlib HTTP server that:
  1. Reads modules/registry.json (Module Registry).
  2. Serves the single-page Web UI from ui/.
  3. Confines dataset access strictly to <repo_root>/data/.
  4. Validates/clamps parameters against registry schemas.
  5. Lazily compiles compiled modules (e.g., Java) when missing or stale.
  6. Executes individual Application Modules via subprocess.run(..., shell=False)
     and captures structured JSON stdout, stderr, exit code, and latency.
"""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import shutil
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

EXP5_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP5_DIR.parent.parent
DATA_DIR = (REPO_ROOT / "data").resolve()
REGISTRY_PATH = EXP5_DIR / "modules" / "registry.json"
UI_DIR = EXP5_DIR / "ui"

SUBPROCESS_TIMEOUT_SECONDS = 15
REQUIRED_LAB_COLUMNS = [
    "season",
    "time_period",
    "demand_mw",
    "gas_ratio",
    "coal_ratio",
    "load_shedding_class",
]


def load_registry(registry_path: Path = REGISTRY_PATH) -> dict[str, Any]:
    with registry_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_safe_dataset(rel_or_path: str) -> Path:
    """Resolve a dataset path and strictly confine it inside <repo_root>/data/."""
    if not rel_or_path or not isinstance(rel_or_path, str):
        raise ValueError("Dataset path must be a non-empty string")
    raw = Path(rel_or_path)
    candidate = (REPO_ROOT / raw).resolve() if not raw.is_absolute() else raw.resolve()
    try:
        candidate.relative_to(DATA_DIR)
    except ValueError as exc:
        raise ValueError("Dataset path must stay inside the repository data/ directory") from exc
    if candidate.suffix.lower() != ".csv":
        raise ValueError("Only .csv dataset files are supported")
    if not candidate.is_file():
        raise FileNotFoundError(f"Dataset file not found: {candidate.relative_to(REPO_ROOT)}")
    return candidate


def list_datasets() -> list[dict[str, Any]]:
    """Discover CSV files inside data/ and check compatibility with the lab schema."""
    results: list[dict[str, Any]] = []
    if not DATA_DIR.exists():
        return results
    for csv_file in sorted(DATA_DIR.rglob("*.csv")):
        rel = csv_file.relative_to(REPO_ROOT).as_posix()
        compatible = False
        columns: list[str] = []
        row_count = 0
        try:
            with csv_file.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                columns = [c.strip() for c in next(reader, [])]
                compatible = all(req in columns for req in REQUIRED_LAB_COLUMNS)
                row_count = sum(1 for row in reader if any(cell.strip() for cell in row))
        except OSError:
            continue
        results.append(
            {
                "path": rel,
                "name": csv_file.name,
                "rows": row_count,
                "columns": len(columns),
                "compatible": compatible,
                "is_default": rel == "data/processed/pgcb_lab_100.csv",
            }
        )
    results.sort(key=lambda item: (not item["is_default"], not item["compatible"], item["path"]))
    return results


def read_dataset_preview(csv_path: Path, limit: int = 100) -> dict[str, Any]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        columns = list(reader.fieldnames or [])
        all_rows = [row for row in reader]

    class_counts: dict[str, int] = {}
    if "load_shedding_class" in columns:
        for row in all_rows:
            lbl = (row.get("load_shedding_class") or "").strip()
            if lbl:
                class_counts[lbl] = class_counts.get(lbl, 0) + 1

    return {
        "path": csv_path.relative_to(REPO_ROOT).as_posix(),
        "name": csv_path.name,
        "total_rows": len(all_rows),
        "columns": columns,
        "compatible": all(req in columns for req in REQUIRED_LAB_COLUMNS),
        "class_counts": class_counts,
        "rows": all_rows[:limit],
    }


def validate_params(module_def: dict[str, Any], raw_params: dict[str, Any] | None) -> dict[str, Any]:
    """Validate and clamp user-supplied parameters strictly against registry.json schema."""
    if raw_params is None:
        raw_params = {}
    if not isinstance(raw_params, dict):
        raise ValueError("Parameters payload must be a JSON object")

    validated: dict[str, Any] = {}
    for schema in module_def.get("parameters", []):
        name = schema["name"]
        ptype = schema["type"]
        val = raw_params.get(name, schema.get("default"))

        if ptype == "select":
            options = schema.get("options", [])
            val_str = str(val)
            if val_str not in options:
                raise ValueError(f"Invalid value {val_str!r} for '{name}'. Allowed: {options}")
            validated[name] = val_str
        elif ptype == "number":
            step = schema.get("step", 1)
            is_int = isinstance(step, int) and isinstance(schema.get("min", 0), int) and isinstance(
                schema.get("max", 0), int
            )
            try:
                num = int(val) if is_int else float(val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Parameter '{name}' must be numeric (got {val!r})") from exc
            lo = schema.get("min")
            hi = schema.get("max")
            if lo is not None:
                num = max(lo, num)
            if hi is not None:
                num = min(hi, num)
            validated[name] = int(num) if is_int else round(float(num), 4)
        else:
            validated[name] = val
    return validated


def _module_paths(module_def: dict[str, Any]) -> tuple[Path, Path | None, Path | None]:
    working_dir = (EXP5_DIR / module_def["working_dir"]).resolve()
    source_file = (EXP5_DIR / module_def["source_file"]).resolve() if module_def.get("source_file") else None
    binary_file = (EXP5_DIR / module_def["binary_file"]).resolve() if module_def.get("binary_file") else None
    return working_dir, source_file, binary_file


def inspect_module_status(module_def: dict[str, Any]) -> dict[str, Any]:
    runtime_bin = module_def.get("runtime", "")
    runtime_path = shutil.which(runtime_bin) if runtime_bin else None
    _, source_file, binary_file = _module_paths(module_def)
    needs_compile = bool(module_def.get("compile_cmd"))
    compiled = True
    stale = False

    if needs_compile and binary_file is not None:
        if not binary_file.exists():
            compiled = False
        elif source_file is not None and source_file.exists():
            stale = source_file.stat().st_mtime > binary_file.stat().st_mtime
            compiled = not stale

    return {
        "runtime_available": runtime_path is not None,
        "runtime_path": runtime_path,
        "needs_compile": needs_compile,
        "compiled": compiled,
        "stale": stale,
        "source_exists": source_file.exists() if source_file else False,
        "binary_exists": binary_file.exists() if binary_file else False,
    }


def compile_module(module_def: dict[str, Any]) -> dict[str, Any]:
    compile_cmd = module_def.get("compile_cmd")
    working_dir, _, _ = _module_paths(module_def)
    if not compile_cmd:
        return {
            "ok": True,
            "skipped": True,
            "module_id": module_def["id"],
            "command": [],
            "command_display": "(interpreted runtime — no compilation required)",
            "working_dir": str(working_dir.relative_to(REPO_ROOT)),
            "exit_code": 0,
            "duration_ms": 0.0,
            "stdout": "",
            "stderr": "",
        }

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            list(compile_cmd),
            cwd=working_dir,
            shell=False,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": proc.returncode == 0,
            "skipped": False,
            "module_id": module_def["id"],
            "command": list(compile_cmd),
            "command_display": " ".join(compile_cmd),
            "working_dir": str(working_dir.relative_to(REPO_ROOT)),
            "exit_code": proc.returncode,
            "duration_ms": duration_ms,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        }
    except subprocess.TimeoutExpired as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "skipped": False,
            "module_id": module_def["id"],
            "command": list(compile_cmd),
            "command_display": " ".join(compile_cmd),
            "working_dir": str(working_dir.relative_to(REPO_ROOT)),
            "exit_code": -1,
            "duration_ms": duration_ms,
            "stdout": exc.stdout or "",
            "stderr": f"Compilation timed out after {SUBPROCESS_TIMEOUT_SECONDS}s",
        }


def execute_module(
    module_def: dict[str, Any], dataset_path: Path, raw_params: dict[str, Any] | None
) -> dict[str, Any]:
    validated_params = validate_params(module_def, raw_params)
    working_dir, _, _ = _module_paths(module_def)
    status_before = inspect_module_status(module_def)

    if not status_before["runtime_available"]:
        raise RuntimeError(f"Runtime executable not found on PATH: {module_def.get('runtime')}")

    compile_trace = None
    if status_before["needs_compile"] and (not status_before["compiled"] or status_before["stale"]):
        compile_trace = compile_module(module_def)
        if not compile_trace["ok"]:
            return {
                "ok": False,
                "error": f"Auto-compilation failed with exit code {compile_trace['exit_code']}",
                "result": None,
                "ipc_trace": {
                    "module_id": module_def["id"],
                    "language": module_def["language"],
                    "command_display": compile_trace["command_display"],
                    "working_dir": compile_trace["working_dir"],
                    "exit_code": compile_trace["exit_code"],
                    "duration_ms": compile_trace["duration_ms"],
                    "compile_step": compile_trace,
                    "stdout": compile_trace["stdout"],
                    "stderr": compile_trace["stderr"],
                },
            }

    params_json = json.dumps(validated_params, separators=(",", ":"))
    argv = [*module_def["run_cmd"], "--input", str(dataset_path), "--params", params_json]
    rel_dataset = dataset_path.relative_to(REPO_ROOT).as_posix()
    command_display = " ".join([*module_def["run_cmd"], "--input", rel_dataset, "--params", f"'{params_json}'"])

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            argv,
            cwd=working_dir,
            shell=False,
            capture_output=True,
            text=True,
            timeout=SUBPROCESS_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired as exc:
        duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "ok": False,
            "error": f"Subprocess timed out after {SUBPROCESS_TIMEOUT_SECONDS}s",
            "result": None,
            "ipc_trace": {
                "module_id": module_def["id"],
                "language": module_def["language"],
                "command_display": command_display,
                "working_dir": str(working_dir.relative_to(REPO_ROOT)),
                "exit_code": -1,
                "duration_ms": duration_ms,
                "compile_step": compile_trace,
                "stdout": exc.stdout or "",
                "stderr": exc.stderr or "",
            },
        }

    duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    parsed_result = None
    parse_error = None
    if proc.stdout.strip():
        try:
            parsed_result = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            parse_error = f"Malformed JSON on stdout: {exc}"
    else:
        parse_error = "Module produced empty stdout"

    ok = proc.returncode == 0 and parsed_result is not None and parsed_result.get("status") == "ok"
    err_msg = None
    if not ok:
        if parsed_result and parsed_result.get("error"):
            err_msg = str(parsed_result["error"])
        elif parse_error:
            err_msg = parse_error
        else:
            err_msg = f"Module exited with code {proc.returncode}"

    return {
        "ok": ok,
        "error": err_msg,
        "result": parsed_result,
        "ipc_trace": {
            "module_id": module_def["id"],
            "language": module_def["language"],
            "command_display": command_display,
            "working_dir": str(working_dir.relative_to(REPO_ROOT)),
            "exit_code": proc.returncode,
            "duration_ms": duration_ms,
            "compile_step": compile_trace,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
        },
    }


def _find_module(registry: dict[str, Any], module_id: str) -> dict[str, Any]:
    for mod in registry.get("modules", []):
        if mod["id"] == module_id:
            return mod
    raise KeyError(f"Unknown module_id: {module_id!r}")


class WorkbenchHandler(BaseHTTPRequestHandler):
    server_version = "PGCBWorkbench/1.0"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        if not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        content = file_path.read_bytes()
        mime, _ = mimetypes.guess_type(str(file_path))
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 1_048_576:
            raise ValueError("Request body empty or exceeds 1 MiB limit")
        raw = self.rfile.read(length)
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON request body must be an object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        if path in {"/", "/index.html"}:
            self._send_file(UI_DIR / "index.html")
            return
        if path in {"/styles.css", "/app.js"}:
            self._send_file(UI_DIR / path.lstrip("/"))
            return
        if path == "/api/registry":
            registry = load_registry()
            enriched = []
            for mod in registry.get("modules", []):
                enriched.append({**mod, "status": inspect_module_status(mod)})
            self._send_json(
                HTTPStatus.OK,
                {
                    "dataset_default": registry.get("dataset_default", "data/processed/pgcb_lab_100.csv"),
                    "contract": registry.get("contract", {}),
                    "modules": enriched,
                },
            )
            return
        if path == "/api/datasets":
            self._send_json(HTTPStatus.OK, {"datasets": list_datasets()})
            return
        if path == "/api/dataset":
            qs = parse_qs(parsed.query)
            rel = (qs.get("path") or ["data/processed/pgcb_lab_100.csv"])[0]
            try:
                ds_path = resolve_safe_dataset(rel)
                self._send_json(HTTPStatus.OK, read_dataset_preview(ds_path))
            except (ValueError, FileNotFoundError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            body = self._read_json_body()
            registry = load_registry()

            if parsed.path == "/api/compile":
                mod = _find_module(registry, str(body.get("module_id", "")))
                trace = compile_module(mod)
                self._send_json(
                    HTTPStatus.OK if trace["ok"] else HTTPStatus.BAD_REQUEST,
                    {**trace, "status": inspect_module_status(mod)},
                )
                return

            if parsed.path == "/api/run":
                mod = _find_module(registry, str(body.get("module_id", "")))
                ds_rel = str(body.get("dataset") or registry.get("dataset_default"))
                ds_path = resolve_safe_dataset(ds_rel)
                outcome = execute_module(mod, ds_path, body.get("params"))
                status = HTTPStatus.OK if outcome["ok"] else HTTPStatus.BAD_REQUEST
                self._send_json(status, {**outcome, "module_status": inspect_module_status(mod)})
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"ok": False, "error": str(exc)})
        except (ValueError, FileNotFoundError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(exc)})


def main() -> int:
    parser = argparse.ArgumentParser(description="PGCB Multi-Language Data Mining Workbench Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8055, help="Bind port (default 8055)")
    args = parser.parse_args()

    httpd = ThreadingHTTPServer((args.host, args.port), WorkbenchHandler)
    print(f"PGCB Data Mining Workbench running at http://{args.host}:{args.port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down workbench server.")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
