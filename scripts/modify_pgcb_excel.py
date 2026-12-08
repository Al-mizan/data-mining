#!/usr/bin/env python3
"""
Modify PGCB_date_power_demand.xlsx according to the Data Mining & Star Schema suggestions:
- Clean 432 duplicate timestamps and extreme sensor/typo outliers.
- Consolidate sparse renewables (hydro+solar+wind) into renewable_mw.
- Consolidate 4 sparse cross-border imports into cross_border_import_mw.
- Add temporal and operational mining features (Season, Time_Period, Operational_Peak, Weekend).
- Add classification targets (Supply_Status, Demand_Level, Load_Shedding_Class, Load_Shedding_Tier).
- Add dual energy measures (MWh = MW * interval_hours).
- Add a structured Data Dictionary sheet for academic coursework evaluation.
"""

import os
from pathlib import Path
import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
EXCEL_TARGET = ROOT_DIR / "data/processed/PGCB_date_power_demand.xlsx"
BACKUP_PATH = ROOT_DIR / "data/raw/PGCB_date_power_demand.xlsx.orig"

print("Reading verified raw dataset...")
df_raw = pd.read_excel(BACKUP_PATH)
df_raw['datetime'] = pd.to_datetime(df_raw['datetime'])
df_raw = df_raw.sort_values('datetime').reset_index(drop=True)

# 1. Deduplicate timestamps
df = df_raw.drop_duplicates(subset=['datetime'], keep='last').copy()
print(f"Deduplicated: {len(df_raw)} -> {len(df)} records.")

# 2. Convert numerics to float and impute NaNs
fuel_cols = ['gas', 'liquid_fuel', 'coal', 'hydro', 'solar', 'wind',
             'india_bheramara_hvdc', 'india_tripura', 'india_adani', 'nepal']
for col in fuel_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0).astype(float)

for col in ['generation_mw', 'demand_mw', 'load_shedding']:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0).astype(float)

# 3. Clean Outliers
# Generation typo: 64,526,500 MW -> clamped to demand - load_shedding
gen_bad = df['generation_mw'] > 25000
if gen_bad.any():
    df.loc[gen_bad, 'generation_mw'] = (df.loc[gen_bad, 'demand_mw'] - df.loc[gen_bad, 'load_shedding']).clip(lower=0.0)

# Demand typos: 10x extra zero typos (e.g. 156050 -> 15605)
dem_bad = df['demand_mw'] > 25000
if dem_bad.any():
    df.loc[dem_bad, 'demand_mw'] = (df.loc[dem_bad, 'demand_mw'] / 10.0).round(1)

# Import spikes > 2000 MW -> clamped to line rating
hvdc_bad = df['india_bheramara_hvdc'] > 2000
if hvdc_bad.any():
    df.loc[hvdc_bad, 'india_bheramara_hvdc'] = 1000.0

# 4. Temporal & Calendar Features
m = df['datetime'].dt.month
conditions = [
    m.isin([12, 1, 2]),
    m.isin([3, 4, 5]),
    m.isin([6, 7, 8, 9])
]
choices = ['Winter', 'Summer', 'Monsoon']
df['season'] = np.select(conditions, choices, default='Post-Monsoon')

h = df['datetime'].dt.hour
h_cond = [
    (h >= 0) & (h < 6),
    (h >= 6) & (h < 12),
    (h >= 12) & (h < 17)
]
h_choice = ['Night', 'Morning', 'Afternoon']
df['time_period'] = np.select(h_cond, h_choice, default='Evening')

# Operational Peak from remarks
def clean_peak(remarks):
    if pd.isna(remarks):
        return 'Off-Peak'
    r = str(remarks).strip().lower()
    if 'day' in r:
        return 'Day Peak'
    elif 'evening' in r:
        return 'Evening Peak'
    else:
        return 'Off-Peak'

df['operational_peak'] = df['remarks'].apply(clean_peak)

# Weekend in Bangladesh (Friday = 4, Saturday = 5 in dt.weekday)
df['weekend'] = df['datetime'].dt.weekday.apply(lambda wd: 'Weekend' if wd in [4, 5] else 'Weekday')

# 5. Categorical Grid Status & Data Mining Target Features
def get_supply_status(row):
    if row['load_shedding'] > 0 or (row['demand_mw'] - row['generation_mw']) > 100:
        return 'Deficit'
    elif abs(row['demand_mw'] - row['generation_mw']) <= 100:
        return 'Balanced'
    else:
        return 'Surplus'

def get_demand_level(d):
    if d < 7000:
        return 'Low'
    elif d < 10000:
        return 'Medium'
    elif d < 13000:
        return 'High'
    else:
        return 'Peak'

def get_ls_tier(ls):
    if ls == 0:
        return 'None'
    elif ls < 500:
        return 'Moderate (<500 MW)'
    else:
        return 'Severe (>=500 MW)'

df['supply_status'] = df.apply(get_supply_status, axis=1)
df['demand_level'] = df['demand_mw'].apply(get_demand_level)
df['load_shedding_class'] = df['load_shedding'].apply(lambda ls: 'No' if ls == 0 else 'Yes')
df['load_shedding_tier'] = df['load_shedding'].apply(get_ls_tier)

# 6. Consolidated Fuel Generation Columns
df['renewable_mw'] = (df['hydro'] + df['solar'] + df['wind']).round(1)
df['cross_border_import_mw'] = (
    df['india_bheramara_hvdc'] + df['india_tripura'] +
    df['india_adani'] + df['nepal']
).round(1)
df['gas_mw'] = df['gas'].round(1)
df['coal_mw'] = df['coal'].round(1)
df['liquid_fuel_mw'] = df['liquid_fuel'].round(1)
df['capacity_deficit_mw'] = (df['demand_mw'] - df['generation_mw']).clip(lower=0.0).round(1)
df['load_shedding_mw'] = df['load_shedding'].round(1)
df['generation_mw'] = df['generation_mw'].round(1)
df['demand_mw'] = df['demand_mw'].round(1)

# 7. Energy Measures (MWh)
diffs = df['datetime'].diff().shift(-1).dt.total_seconds() / 3600.0
df['interval_hours'] = diffs.apply(lambda x: 0.5 if (0.4 <= x <= 0.6) else 1.0).fillna(1.0)
df['generation_mwh'] = (df['generation_mw'] * df['interval_hours']).round(2)
df['demand_mwh'] = (df['demand_mw'] * df['interval_hours']).round(2)
df['load_shedding_mwh'] = (df['load_shedding_mw'] * df['interval_hours']).round(2)

# Final Column Selection (Only essential columns for Data Mining & OLAP)
final_cols = [
    'datetime',
    'season',
    'time_period',
    'operational_peak',
    'weekend',
    'demand_level',
    'supply_status',
    'load_shedding_class',
    'load_shedding_tier',
    'generation_mw',
    'demand_mw',
    'load_shedding_mw',
    'capacity_deficit_mw',
    'gas_mw',
    'coal_mw',
    'liquid_fuel_mw',
    'renewable_mw',
    'cross_border_import_mw',
    'interval_hours',
    'generation_mwh',
    'demand_mwh',
    'load_shedding_mwh'
]

df_final = df[final_cols].copy()
print(f"Final Cleaned DataFrame shape: {df_final.shape}")

# Data Dictionary DataFrame
data_dict = pd.DataFrame([
    {
        'Column Name': 'datetime',
        'Data Type': 'DATETIME',
        'Description & Calculation': 'Observation timestamp (hourly or half-hourly during peak)',
        'Original Raw Column(s)': 'datetime',
        'Data Mining / OLAP Role': 'Temporal identifier'
    },
    {
        'Column Name': 'season',
        'Data Type': 'CATEGORICAL',
        'Description & Calculation': 'Winter (Dec-Feb), Summer (Mar-May), Monsoon (Jun-Sep), Post-Monsoon (Oct-Nov)',
        'Original Raw Column(s)': 'datetime (derived)',
        'Data Mining / OLAP Role': 'Seasonal attribute for tree splitting and OLAP roll-up'
    },
    {
        'Column Name': 'time_period',
        'Data Type': 'CATEGORICAL',
        'Description & Calculation': 'Night (00-05), Morning (06-11), Afternoon (12-16), Evening (17-23)',
        'Original Raw Column(s)': 'datetime (derived)',
        'Data Mining / OLAP Role': 'Diurnal slicing attribute'
    },
    {
        'Column Name': 'operational_peak',
        'Data Type': 'CATEGORICAL',
        'Description & Calculation': 'Grid dispatch operational window: Day Peak, Evening Peak, Off-Peak',
        'Original Raw Column(s)': 'remarks',
        'Data Mining / OLAP Role': 'High-correlation feature for load shedding prediction'
    },
    {
        'Column Name': 'weekend',
        'Data Type': 'CATEGORICAL',
        'Description & Calculation': 'Weekend (Friday, Saturday in Bangladesh) vs Weekday',
        'Original Raw Column(s)': 'datetime (derived)',
        'Data Mining / OLAP Role': 'Demand pattern differentiator'
    },
    {
        'Column Name': 'demand_level',
        'Data Type': 'CATEGORICAL',
        'Description & Calculation': 'Low (<7k MW), Medium (7k-10k MW), High (10k-13k MW), Peak (>13k MW)',
        'Original Raw Column(s)': 'demand_mw (binned)',
        'Data Mining / OLAP Role': 'Discretized feature for association rules and decision trees'
    },
    {
        'Column Name': 'supply_status',
        'Data Type': 'CATEGORICAL',
        'Description & Calculation': 'Surplus (Gen > Dem), Balanced (Gen ≈ Dem), Deficit (Dem > Gen or LS > 0)',
        'Original Raw Column(s)': 'generation_mw, demand_mw, load_shedding',
        'Data Mining / OLAP Role': 'Grid stability status indicator'
    },
    {
        'Column Name': 'load_shedding_class',
        'Data Type': 'BINARY',
        'Description & Calculation': 'Yes (Load Shedding > 0 MW) vs No (0 MW)',
        'Original Raw Column(s)': 'load_shedding (binned)',
        'Data Mining / OLAP Role': 'Primary binary classification target'
    },
    {
        'Column Name': 'load_shedding_tier',
        'Data Type': 'CATEGORICAL',
        'Description & Calculation': 'None (0 MW), Moderate (<500 MW), Severe (>=500 MW)',
        'Original Raw Column(s)': 'load_shedding (binned)',
        'Data Mining / OLAP Role': 'Multi-class classification target'
    },
    {
        'Column Name': 'generation_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'Instantaneous net generation injected into grid (corrupt spikes cleansed)',
        'Original Raw Column(s)': 'generation_mw',
        'Data Mining / OLAP Role': 'Instantaneous power measure (Semi-additive)'
    },
    {
        'Column Name': 'demand_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'Instantaneous grid demand (10x typo extra zeros cleansed)',
        'Original Raw Column(s)': 'demand_mw',
        'Data Mining / OLAP Role': 'Instantaneous power measure (Semi-additive)'
    },
    {
        'Column Name': 'load_shedding_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'Instantaneous power curtailment / load shedding',
        'Original Raw Column(s)': 'load_shedding',
        'Data Mining / OLAP Role': 'Instantaneous deficit measure (Semi-additive)'
    },
    {
        'Column Name': 'capacity_deficit_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'max(0, demand_mw - generation_mw)',
        'Original Raw Column(s)': 'demand_mw - generation_mw',
        'Data Mining / OLAP Role': 'Net grid shortfall measure'
    },
    {
        'Column Name': 'gas_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'Gas-fired generation (domestic thermal baseload/peaker)',
        'Original Raw Column(s)': 'gas',
        'Data Mining / OLAP Role': 'Primary fuel dispatch measure'
    },
    {
        'Column Name': 'coal_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'Coal-fired generation (Rampal, Payra, Matarbari, Barapukuria)',
        'Original Raw Column(s)': 'coal',
        'Data Mining / OLAP Role': 'Baseload thermal measure'
    },
    {
        'Column Name': 'liquid_fuel_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'Furnace oil (HFO) and diesel (HSD) generation',
        'Original Raw Column(s)': 'liquid_fuel',
        'Data Mining / OLAP Role': 'High-cost peaker dispatch measure'
    },
    {
        'Column Name': 'renewable_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'Consolidated hydro + solar + wind (eliminates pre-2017 sparsity)',
        'Original Raw Column(s)': 'hydro + solar + wind',
        'Data Mining / OLAP Role': 'Total clean/renewable energy measure'
    },
    {
        'Column Name': 'cross_border_import_mw',
        'Data Type': 'NUMERIC (MW)',
        'Description & Calculation': 'Consolidated Bheramara HVDC + Tripura + Adani Godda + Nepal',
        'Original Raw Column(s)': 'india_bheramara_hvdc + india_tripura + india_adani + nepal',
        'Data Mining / OLAP Role': 'Total international interconnection import measure'
    },
    {
        'Column Name': 'interval_hours',
        'Data Type': 'NUMERIC (hr)',
        'Description & Calculation': 'Dispatch duration window: 0.5 for half-hourly peak or 1.0 for hourly',
        'Original Raw Column(s)': 'derived from timestamp delta',
        'Data Mining / OLAP Role': 'Multiplier to convert Power (MW) to Energy (MWh)'
    },
    {
        'Column Name': 'generation_mwh',
        'Data Type': 'NUMERIC (MWh)',
        'Description & Calculation': 'generation_mw * interval_hours',
        'Original Raw Column(s)': 'derived',
        'Data Mining / OLAP Role': 'Cumulative energy generated (Fully-additive)'
    },
    {
        'Column Name': 'demand_mwh',
        'Data Type': 'NUMERIC (MWh)',
        'Description & Calculation': 'demand_mw * interval_hours',
        'Original Raw Column(s)': 'derived',
        'Data Mining / OLAP Role': 'Cumulative energy demanded (Fully-additive)'
    },
    {
        'Column Name': 'load_shedding_mwh',
        'Data Type': 'NUMERIC (MWh)',
        'Description & Calculation': 'load_shedding_mw * interval_hours',
        'Original Raw Column(s)': 'derived',
        'Data Mining / OLAP Role': 'Cumulative energy curtailed (Fully-additive)'
    }
])

print(f"Writing updated Excel workbook to: {EXCEL_TARGET}...")
with pd.ExcelWriter(EXCEL_TARGET, engine='openpyxl') as writer:
    df_final.to_excel(writer, sheet_name='PGCB_Power_Data', index=False)
    data_dict.to_excel(writer, sheet_name='Data_Dictionary', index=False)

print("Excel workbook successfully written!")
