#!/usr/bin/env python3
"""
ETL Pipeline for PGCB Power Grid Data Warehouse
Extracts raw data from Excel, cleans anomalies, transforms into conformed dimensions
and periodic snapshot fact table, and loads into SQLite & CSVs.
Also produces a clean Weka ARFF file for academic data mining.
"""

import os
import sqlite3
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import datetime

ROOT_DIR = Path(__file__).resolve().parent.parent
SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
EXCEL_PATH = ROOT_DIR / "data/processed/PGCB_date_power_demand.xlsx"
OUTPUT_DIR = ROOT_DIR / "data/warehouse"
DB_PATH = OUTPUT_DIR / "pgcb_dw.db"

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("Step 1: Extracting Raw Data...")
print("=" * 60)
df_raw = pd.read_excel(EXCEL_PATH)
print(f"Loaded {len(df_raw):,} raw records from {EXCEL_PATH}")

# Ensure datetime type and sort
df_raw['datetime'] = pd.to_datetime(df_raw['datetime'])
df_raw = df_raw.sort_values('datetime').reset_index(drop=True)

print("\n" + "=" * 60)
print("Step 2: Cleaning Data & Handling Outliers...")
print("=" * 60)

# Check duplicate timestamps
initial_count = len(df_raw)
df_clean = df_raw.drop_duplicates(subset=['datetime'], keep='last').copy()
dedup_count = initial_count - len(df_clean)
print(f"Removed {dedup_count} duplicate timestamp records.")

# Impute numeric NaNs to 0.0 and ensure float type for all numeric columns
fuel_cols = ['gas', 'liquid_fuel', 'coal', 'hydro', 'solar', 'wind',
             'india_bheramara_hvdc', 'india_tripura', 'india_adani', 'nepal']
for col in fuel_cols:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0.0).astype(float)

for col in ['generation_mw', 'demand_mw', 'load_shedding']:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce').fillna(0.0).astype(float)

# Track data quality
# 1 = Valid, 2 = Outlier Clamped / Corrected
df_clean['quality_key'] = 1

# Fix known typos and anomalies based on physical grid limits (Max Bangladesh peak is ~16,500 MW)
# Outlier 1: generation_mw > 25,000 (e.g. 64,526,500 MW typo)
gen_outliers = df_clean['generation_mw'] > 25000
if gen_outliers.any():
    print(f"Fixing {gen_outliers.sum()} extreme generation outliers (clamping to demand - load_shedding)...")
    df_clean.loc[gen_outliers, 'generation_mw'] = (
        df_clean.loc[gen_outliers, 'demand_mw'] - df_clean.loc[gen_outliers, 'load_shedding']
    ).clip(lower=0.0)
    df_clean.loc[gen_outliers, 'quality_key'] = 2

# Outlier 2: demand_mw > 25,000 (typos with extra zero, e.g. 156,050 MW)
dem_outliers = df_clean['demand_mw'] > 25000
if dem_outliers.any():
    print(f"Fixing {dem_outliers.sum()} extreme demand outliers (extra zero typos)...")
    # In PGCB records, these were extra zero typos: e.g. 156050 -> 15605.0
    df_clean.loc[dem_outliers, 'demand_mw'] = (df_clean.loc[dem_outliers, 'demand_mw'] / 10.0).round(1)
    df_clean.loc[dem_outliers, 'quality_key'] = 2

# Outlier 3: Cross border HVDC / import errors > 2,000 MW (line rating is 1,000 MW for Bheramara)
hvdc_outliers = df_clean['india_bheramara_hvdc'] > 2000
if hvdc_outliers.any():
    print(f"Fixing {hvdc_outliers.sum()} HVDC import spikes exceeding line capacity...")
    df_clean.loc[hvdc_outliers, 'india_bheramara_hvdc'] = 1000.0
    df_clean.loc[hvdc_outliers, 'quality_key'] = 2

# Consolidated Columns
df_clean['renewable_mw'] = df_clean['hydro'] + df_clean['solar'] + df_clean['wind']
df_clean['cross_border_import_mw'] = (
    df_clean['india_bheramara_hvdc'] + df_clean['india_tripura'] +
    df_clean['india_adani'] + df_clean['nepal']
)
df_clean['capacity_deficit_mw'] = (df_clean['demand_mw'] - df_clean['generation_mw']).clip(lower=0.0)

# Compute interval duration (delta t)
time_diffs = df_clean['datetime'].diff().shift(-1).dt.total_seconds() / 3600.0
# Default last row to 1.0 hr, clamp to reasonable bounds (0.5 for 30min peak, 1.0 for hourly)
df_clean['interval_hours'] = time_diffs.apply(lambda x: 0.5 if (0.4 <= x <= 0.6) else 1.0).fillna(1.0)

# Energy Delivered Measures (MWh)
df_clean['demand_mwh'] = (df_clean['demand_mw'] * df_clean['interval_hours']).round(2)
df_clean['generation_mwh'] = (df_clean['generation_mw'] * df_clean['interval_hours']).round(2)
df_clean['load_shedding_mwh'] = (df_clean['load_shedding'] * df_clean['interval_hours']).round(2)
df_clean['gas_mwh'] = (df_clean['gas'] * df_clean['interval_hours']).round(2)
df_clean['coal_mwh'] = (df_clean['coal'] * df_clean['interval_hours']).round(2)
df_clean['liquid_fuel_mwh'] = (df_clean['liquid_fuel'] * df_clean['interval_hours']).round(2)
df_clean['renewable_mwh'] = (df_clean['renewable_mw'] * df_clean['interval_hours']).round(2)
df_clean['cross_border_import_mwh'] = (df_clean['cross_border_import_mw'] * df_clean['interval_hours']).round(2)

print("\n" + "=" * 60)
print("Step 3: Building Dimension Tables...")
print("=" * 60)

# 1. dim_date
dates = pd.to_datetime(df_clean['datetime'].dt.date.unique()).sort_values()
dim_date_records = []
for d in dates:
    date_key = int(d.strftime("%Y%m%d"))
    # Season in Bangladesh
    # Dec, Jan, Feb -> Winter
    # Mar, Apr, May -> Summer
    # Jun, Jul, Aug, Sep -> Monsoon
    # Oct, Nov -> Post-Monsoon
    m = d.month
    if m in [12, 1, 2]:
        season = 'Winter'
    elif m in [3, 4, 5]:
        season = 'Summer'
    elif m in [6, 7, 8, 9]:
        season = 'Monsoon'
    else:
        season = 'Post-Monsoon'
        
    # Bangladesh weekend: Friday (weekday 4) and Saturday (weekday 5)
    is_weekend = 1 if d.weekday() in [4, 5] else 0
    
    dim_date_records.append({
        'date_key': date_key,
        'full_date': d.strftime("%Y-%m-%d"),
        'year': d.year,
        'month': m,
        'month_name': d.strftime("%b"),
        'day': d.day,
        'day_of_week': d.weekday() + 1, # 1=Mon, 7=Sun
        'day_name': d.strftime("%A"),
        'is_weekend': is_weekend,
        'season': season
    })
dim_date = pd.DataFrame(dim_date_records)
print(f"Generated dim_date: {len(dim_date):,} distinct dates ({dim_date['full_date'].min()} to {dim_date['full_date'].max()})")

# 2. dim_time
dim_time_records = []
# 24 hours * 2 intervals (00, 30) = 48 intervals
for h in range(24):
    for m in [0, 30]:
        time_key = h * 100 + m
        time_24 = f"{h:02d}:{m:02d}"
        if 0 <= h < 6:
            period = 'Night'
        elif 6 <= h < 12:
            period = 'Morning'
        elif 12 <= h < 17:
            period = 'Afternoon'
        else:
            period = 'Evening'
            
        dim_time_records.append({
            'time_key': time_key,
            'time_24': time_24,
            'hour_24': h,
            'minute': m,
            'time_period': period
        })
dim_time = pd.DataFrame(dim_time_records)
print(f"Generated dim_time: {len(dim_time)} intraday slots.")

# 3. dim_operational_peak
dim_operational_peak = pd.DataFrame([
    {'peak_key': 1, 'peak_period_name': 'Day Peak', 'is_peak_window': 1},
    {'peak_key': 2, 'peak_period_name': 'Evening Peak', 'is_peak_window': 1},
    {'peak_key': 3, 'peak_period_name': 'Off-Peak', 'is_peak_window': 0}
])
print(f"Generated dim_operational_peak: {len(dim_operational_peak)} states.")

# 4. dim_data_quality
dim_data_quality = pd.DataFrame([
    {'quality_key': 1, 'quality_status': 'Valid', 'description': 'Verified telemetry passing physical grid validation'},
    {'quality_key': 2, 'quality_status': 'Outlier Clamped', 'description': 'Typo or corrupt spike clamped to physical line/grid rating'},
    {'quality_key': 3, 'quality_status': 'Deduplicated', 'description': 'Duplicate timestamp resolved'}
])

# 5. dim_grid_status
def classify_supply(row):
    if row['load_shedding'] > 0 or (row['demand_mw'] - row['generation_mw']) > 100:
        return 'Deficit'
    elif abs(row['demand_mw'] - row['generation_mw']) <= 100:
        return 'Balanced'
    else:
        return 'Surplus'

def classify_ls(ls_val):
    if ls_val == 0:
        return 'None'
    elif ls_val < 500:
        return 'Moderate (<500 MW)'
    else:
        return 'Severe (>=500 MW)'

def classify_demand(dem_val):
    if dem_val < 7000:
        return 'Low (<7k MW)'
    elif dem_val < 10000:
        return 'Medium (7k-10k MW)'
    elif dem_val < 13000:
        return 'High (10k-13k MW)'
    else:
        return 'Peak (>13k MW)'

df_clean['supply_status'] = df_clean.apply(classify_supply, axis=1)
df_clean['load_shedding_tier'] = df_clean['load_shedding'].apply(classify_ls)
df_clean['demand_level'] = df_clean['demand_mw'].apply(classify_demand)

# Build unique grid status dimension records
status_combinations = df_clean[['supply_status', 'load_shedding_tier', 'demand_level']].drop_duplicates().reset_index(drop=True)
status_combinations['grid_status_key'] = status_combinations.index + 1
dim_grid_status = status_combinations[['grid_status_key', 'supply_status', 'load_shedding_tier', 'demand_level']]
print(f"Generated dim_grid_status: {len(dim_grid_status)} distinct grid condition combinations.")

print("\n" + "=" * 60)
print("Step 4: Mapping Keys & Building Fact Table...")
print("=" * 60)

# Map date_key
df_clean['date_key'] = df_clean['datetime'].dt.strftime("%Y%m%d").astype(int)

# Map time_key (round minutes to 0 or 30)
minute_rounded = df_clean['datetime'].dt.minute.apply(lambda m: 30 if m >= 15 and m < 45 else 0)
df_clean['time_key'] = df_clean['datetime'].dt.hour * 100 + minute_rounded

# Map peak_key
def get_peak_key(remarks):
    if pd.isna(remarks):
        return 3 # Off-Peak
    r = str(remarks).strip().lower()
    if 'day' in r:
        return 1
    elif 'evening' in r:
        return 2
    else:
        return 3
df_clean['peak_key'] = df_clean['remarks'].apply(get_peak_key)

# Map grid_status_key
df_clean = df_clean.merge(
    dim_grid_status,
    on=['supply_status', 'load_shedding_tier', 'demand_level'],
    how='left'
)

# Assemble fact table
fact_cols = [
    'date_key', 'time_key', 'peak_key', 'grid_status_key', 'quality_key',
    'interval_hours',
    'demand_mw', 'generation_mw', 'load_shedding_mw', 'capacity_deficit_mw',
    'gas_mw', 'coal_mw', 'liquid_fuel_mw', 'renewable_mw', 'cross_border_import_mw',
    'demand_mwh', 'generation_mwh', 'load_shedding_mwh',
    'gas_mwh', 'coal_mwh', 'liquid_fuel_mwh', 'renewable_mwh', 'cross_border_import_mwh'
]

# Rename raw columns for fact consistency
df_clean['load_shedding_mw'] = df_clean['load_shedding']
df_clean['gas_mw'] = df_clean['gas']
df_clean['coal_mw'] = df_clean['coal']
df_clean['liquid_fuel_mw'] = df_clean['liquid_fuel']

fact_grid_dispatch = df_clean[fact_cols].copy()
fact_grid_dispatch.insert(0, 'dispatch_id', range(1, len(fact_grid_dispatch) + 1))
print(f"Generated fact_grid_dispatch: {len(fact_grid_dispatch):,} rows and {len(fact_cols) + 1} columns.")

print("\n" + "=" * 60)
print("Step 5: Exporting CSVs & Loading SQLite Database...")
print("=" * 60)

# Export CSVs
dim_date.to_csv(os.path.join(OUTPUT_DIR, "dim_date.csv"), index=False)
dim_time.to_csv(os.path.join(OUTPUT_DIR, "dim_time.csv"), index=False)
dim_operational_peak.to_csv(os.path.join(OUTPUT_DIR, "dim_operational_peak.csv"), index=False)
dim_grid_status.to_csv(os.path.join(OUTPUT_DIR, "dim_grid_status.csv"), index=False)
dim_data_quality.to_csv(os.path.join(OUTPUT_DIR, "dim_data_quality.csv"), index=False)
fact_grid_dispatch.to_csv(os.path.join(OUTPUT_DIR, "fact_grid_dispatch.csv"), index=False)
print(f"All 5 dimension CSVs and fact table CSV saved to '{OUTPUT_DIR}/'.")

# Populate SQLite
if os.path.exists(DB_PATH):
    os.remove(DB_PATH)

conn = sqlite3.connect(DB_PATH)
with open(SCHEMA_PATH, "r") as f:
    conn.executescript(f.read())

dim_date.to_sql("dim_date", conn, if_exists="append", index=False)
dim_time.to_sql("dim_time", conn, if_exists="append", index=False)
dim_operational_peak.to_sql("dim_operational_peak", conn, if_exists="append", index=False)
dim_grid_status.to_sql("dim_grid_status", conn, if_exists="append", index=False)
dim_data_quality.to_sql("dim_data_quality", conn, if_exists="append", index=False)
fact_grid_dispatch.to_sql("fact_grid_dispatch", conn, if_exists="append", index=False)

conn.commit()
print(f"Successfully loaded Star Schema into SQLite database: '{DB_PATH}'")

print("\n" + "=" * 60)
print("Step 6: Generating Academic Data Mining Datasets (.csv & .arff)...")
print("=" * 60)

# Create a rich, clean denormalized dataset for classification / clustering
# Target variable: Load_Shedding ('None', 'Moderate', 'Severe')
mining_df = df_clean.merge(dim_date[['date_key', 'season', 'is_weekend']], on='date_key', how='left')
mining_df = mining_df.merge(dim_time[['time_key', 'time_period']], on='time_key', how='left')
mining_df = mining_df.merge(dim_operational_peak[['peak_key', 'peak_period_name']], on='peak_key', how='left')

# Simplified target class for classification algorithms
def get_ls_class(ls):
    if ls == 0:
        return 'None'
    elif ls < 500:
        return 'Moderate'
    else:
        return 'Severe'

mining_df['Load_Shedding_Class'] = mining_df['load_shedding_mw'].apply(get_ls_class)
mining_df['Weekend'] = mining_df['is_weekend'].apply(lambda w: 'Weekend' if w == 1 else 'Weekday')

# Calculate ratios
total_gen = mining_df['generation_mw'].replace(0, np.nan)
mining_df['Gas_Ratio'] = ((mining_df['gas_mw'] / total_gen) * 100).fillna(0).round(1)
mining_df['Liquid_Fuel_Ratio'] = ((mining_df['liquid_fuel_mw'] / total_gen) * 100).fillna(0).round(1)
mining_df['Renewable_Ratio'] = ((mining_df['renewable_mw'] / total_gen) * 100).fillna(0).round(1)
mining_df['Import_Ratio'] = ((mining_df['cross_border_import_mw'] / total_gen) * 100).fillna(0).round(1)

export_mining_cols = [
    'season', 'time_period', 'peak_period_name', 'Weekend',
    'demand_level', 'supply_status',
    'demand_mw', 'generation_mw', 'Gas_Ratio', 'Liquid_Fuel_Ratio',
    'Renewable_Ratio', 'Import_Ratio', 'Load_Shedding_Class'
]

mining_export = mining_df[export_mining_cols].rename(columns={
    'season': 'Season',
    'time_period': 'Time_Period',
    'peak_period_name': 'Operational_Peak',
    'demand_level': 'Demand_Level',
    'supply_status': 'Supply_Status',
    'demand_mw': 'Demand_MW',
    'generation_mw': 'Generation_MW'
})

csv_mining_path = os.path.join(OUTPUT_DIR, "pgcb_mining_ready.csv")
mining_export.to_csv(csv_mining_path, index=False)
print(f"Data Mining CSV saved to '{csv_mining_path}' ({len(mining_export):,} instances, {len(export_mining_cols)} features).")

# Generate Weka ARFF
arff_path = os.path.join(OUTPUT_DIR, "pgcb_mining_ready.arff")
with open(arff_path, "w") as f:
    f.write("@relation PGCB_Power_Grid_Dispatch_Mining\n\n")
    f.write("@attribute Season {Winter, Summer, Monsoon, Post-Monsoon}\n")
    f.write("@attribute Time_Period {Night, Morning, Afternoon, Evening}\n")
    f.write("@attribute Operational_Peak {'Day Peak', 'Evening Peak', 'Off-Peak'}\n")
    f.write("@attribute Weekend {Weekday, Weekend}\n")
    f.write("@attribute Demand_Level {'Low (<7k MW)', 'Medium (7k-10k MW)', 'High (10k-13k MW)', 'Peak (>13k MW)'}\n")
    f.write("@attribute Supply_Status {Surplus, Balanced, Deficit}\n")
    f.write("@attribute Demand_MW numeric\n")
    f.write("@attribute Generation_MW numeric\n")
    f.write("@attribute Gas_Ratio numeric\n")
    f.write("@attribute Liquid_Fuel_Ratio numeric\n")
    f.write("@attribute Renewable_Ratio numeric\n")
    f.write("@attribute Import_Ratio numeric\n")
    f.write("@attribute Load_Shedding_Class {None, Moderate, Severe}\n\n")
    f.write("@data\n")
    
    for row in mining_export.itertuples(index=False):
        f.write(f"'{row.Season}', '{row.Time_Period}', '{row.Operational_Peak}', '{row.Weekend}', "
                f"'{row.Demand_Level}', '{row.Supply_Status}', "
                f"{row.Demand_MW}, {row.Generation_MW}, {row.Gas_Ratio}, {row.Liquid_Fuel_Ratio}, "
                f"{row.Renewable_Ratio}, {row.Import_Ratio}, '{row.Load_Shedding_Class}'\n")

print(f"Weka ARFF file saved to '{arff_path}'.")
print("\nETL Pipeline Execution Complete!")
conn.close()
