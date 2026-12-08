# Subprocess CLI and JSON Execution Contract

- **Status**: accepted

To support independent Python and Java data mining modules from a single web workbench without coupling runtimes or requiring external frameworks, each **Application Module** executes as an isolated child subprocess invoked via `<run_cmd> --input <csv_path> --params <json_string>` and writes a single standardized JSON payload (`{module_id, language, method, metrics, artifacts, details}`) to `stdout`, configured declaratively in `modules/registry.json`.

## Considered Options

- **Per-language HTTP microservices (e.g., Flask + Javalin/Spring Boot)**: Rejected because managing multiple long-lived daemon ports, health checks, and external Java/Python HTTP dependencies adds operational complexity for a local course workbench.
- **In-process FFI bridges (`JPype` / `Py4J`)**: Rejected because embedding a JVM inside Python breaks process isolation, complicates error capture, and ties module authoring to Python-specific bridge libraries.
- **Module-specific UI renderers**: Rejected in favor of declarative typed `artifacts` blocks (`confusion_matrix`, `table`, `code_block`, `bar_chart`) so future language modules can be added via `registry.json` without editing frontend rendering logic.

## Consequences

- Java (`AprioriModule.java`) pays cold JVM startup latency (~100–250 ms) per execution, which is acceptable for interactive 100-row lab experiments in exchange for full process isolation and clean timeout/exit-code handling.
- Compiled modules (`Java`) are compiled lazily by the coordinator when missing or stale relative to source, and can also be manually recompiled from the UI with `javac` `stdout`/`stderr` surfaced in the IPC trace.
- All subprocess invocations must use `shell=False` with `registry.json`-validated parameters and dataset paths confined to the repository `data/` directory.
