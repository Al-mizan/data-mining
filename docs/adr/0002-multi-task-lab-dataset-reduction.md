# Multi-Task 100-Row Lab Dataset Reduction

- **Status**: accepted

To support Classification, Clustering, Association Rule Mining, and Regression on a single 100-row, 6-column course lab dataset (`pgcb_lab_100`), we sample from `data/processed/PGCB_date_power_demand.csv` rather than `data/warehouse/pgcb_mining_ready.csv`, keeping `season`, `time_period`, `demand_mw`, derived `gas_ratio` and `coal_ratio`, and binary `load_shedding_class` (`No`/`Yes`) with a controlled `65 No / 35 Yes` stratified sample across `season × demand_level`.

## Considered Options

- **Keep raw `generation_mw`, `supply_status`, or `load_shedding_mw`**: Rejected because `demand_mw` and `generation_mw` create trivial arithmetic leakage (`demand_mw - generation_mw ≈ load_shedding_mw`) for both classification and regression.
- **Use `pgcb_mining_ready.csv` columns as-is**: Rejected because it omits `coal_ratio` (highest empirical Information Gain at `0.2518` and strong correlation with `demand_mw` at `+0.5288`) and uses 3-tier `Load_Shedding_Class` (`None`/`Moderate`/`Severe`), which leaves too few `Severe` test cases at $N=100$.
- **Proportional 84/16 or Equal 50/50 sampling**: Rejected because 84/16 leaves only ~5 positive rows in a 30% test split, while 50/50 heavily distorts mean `demand_mw` for regression and clustering.

## Consequences

- `pgcb_lab_100` intentionally excludes `generation_mw`, `supply_status`, `liquid_fuel_ratio` (near-zero linear correlation with `demand_mw`), and `import_ratio` to fit the 6-column budget without leakage.
- Rows with missing fuel breakdowns, `Surplus` outliers, or fuel-sum discrepancies (`gas_ratio + coal_ratio > 100.5%` or individual ratios outside `[0, 100]`) are excluded prior to sampling.
- Association rule mining (e.g., Weka Apriori) requires discretizing the three numeric columns (`demand_mw`, `gas_ratio`, `coal_ratio`) during preprocessing.
