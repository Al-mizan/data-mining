-- ============================================================================
-- Star Schema DDL for PGCB Power Grid Data Warehouse
-- Tailored for Data Mining Coursework and OLAP Analytics
-- ============================================================================

PRAGMA foreign_keys = ON;

-- ----------------------------------------------------------------------------
-- Dimension 1: dim_date (Calendar Dimension)
-- ----------------------------------------------------------------------------
DROP TABLE IF EXISTS fact_grid_dispatch;
DROP TABLE IF EXISTS dim_date;
DROP TABLE IF EXISTS dim_time;
DROP TABLE IF EXISTS dim_operational_peak;
DROP TABLE IF EXISTS dim_grid_status;
DROP TABLE IF EXISTS dim_data_quality;

CREATE TABLE dim_date (
    date_key        INTEGER PRIMARY KEY, -- Format: YYYYMMDD
    full_date       TEXT NOT NULL,       -- ISO Date: YYYY-MM-DD
    year            INTEGER NOT NULL,
    month           INTEGER NOT NULL,    -- 1-12
    month_name      TEXT NOT NULL,       -- Jan, Feb, ...
    day             INTEGER NOT NULL,    -- 1-31
    day_of_week     INTEGER NOT NULL,    -- 1=Monday ... 7=Sunday
    day_name        TEXT NOT NULL,       -- Monday, Tuesday, ...
    is_weekend      INTEGER NOT NULL,    -- 1 for Friday & Saturday (Bangladesh), 0 otherwise
    season          TEXT NOT NULL        -- Winter, Summer, Monsoon, Post-Monsoon
);

-- ----------------------------------------------------------------------------
-- Dimension 2: dim_time (Intraday Time Dimension)
-- ----------------------------------------------------------------------------
CREATE TABLE dim_time (
    time_key        INTEGER PRIMARY KEY, -- Format: HHMM (e.g., 0, 100, 1830)
    time_24         TEXT NOT NULL,       -- HH:MM string
    hour_24         INTEGER NOT NULL,    -- 0-23
    minute          INTEGER NOT NULL,    -- 0 or 30
    time_period     TEXT NOT NULL        -- Night, Morning, Afternoon, Evening
);

-- ----------------------------------------------------------------------------
-- Dimension 3: dim_operational_peak (Grid Operational Window)
-- ----------------------------------------------------------------------------
CREATE TABLE dim_operational_peak (
    peak_key            INTEGER PRIMARY KEY,
    peak_period_name    TEXT NOT NULL,   -- 'Day Peak', 'Evening Peak', 'Off-Peak'
    is_peak_window      INTEGER NOT NULL -- 1 if peak, 0 if off-peak
);

-- ----------------------------------------------------------------------------
-- Dimension 4: dim_grid_status (Junk / Data Mining Classification Dimension)
-- ----------------------------------------------------------------------------
CREATE TABLE dim_grid_status (
    grid_status_key     INTEGER PRIMARY KEY,
    supply_status       TEXT NOT NULL,   -- 'Surplus', 'Balanced', 'Deficit'
    load_shedding_tier  TEXT NOT NULL,   -- 'None', 'Moderate (<500 MW)', 'Severe (>=500 MW)'
    demand_level        TEXT NOT NULL    -- 'Low (<7k MW)', 'Medium (7k-10k MW)', 'High (10k-13k MW)', 'Peak (>13k MW)'
);

-- ----------------------------------------------------------------------------
-- Dimension 5: dim_data_quality (ETL Audit Dimension)
-- ----------------------------------------------------------------------------
CREATE TABLE dim_data_quality (
    quality_key         INTEGER PRIMARY KEY,
    quality_status      TEXT NOT NULL,   -- 'Valid', 'Outlier Clamped', 'Deduplicated'
    description         TEXT NOT NULL
);

-- ----------------------------------------------------------------------------
-- Fact Table: fact_grid_dispatch (Periodic Snapshot Fact Table)
-- Grain: One record per grid dispatch observation (hourly / half-hourly)
-- ----------------------------------------------------------------------------
CREATE TABLE fact_grid_dispatch (
    dispatch_id             INTEGER PRIMARY KEY AUTOINCREMENT,
    
    -- Foreign Keys to Dimensions
    date_key                INTEGER NOT NULL,
    time_key                INTEGER NOT NULL,
    peak_key                INTEGER NOT NULL,
    grid_status_key         INTEGER NOT NULL,
    quality_key             INTEGER NOT NULL,
    
    -- Temporal Observation Duration
    interval_hours          REAL NOT NULL, -- 0.5 or 1.0 hour
    
    -- Instantaneous Power Measures (Semi-additive Megawatts - MW)
    demand_mw               REAL NOT NULL,
    generation_mw           REAL NOT NULL,
    load_shedding_mw        REAL NOT NULL,
    capacity_deficit_mw     REAL NOT NULL, -- demand_mw - generation_mw
    gas_mw                  REAL NOT NULL,
    coal_mw                 REAL NOT NULL,
    liquid_fuel_mw          REAL NOT NULL,
    renewable_mw            REAL NOT NULL, -- hydro + solar + wind
    cross_border_import_mw  REAL NOT NULL, -- bheramara + tripura + adani + nepal
    
    -- Energy Delivered Measures (Fully-additive Megawatt-hours - MWh)
    demand_mwh              REAL NOT NULL, -- demand_mw * interval_hours
    generation_mwh          REAL NOT NULL, -- generation_mw * interval_hours
    load_shedding_mwh       REAL NOT NULL, -- load_shedding_mw * interval_hours
    gas_mwh                 REAL NOT NULL,
    coal_mwh                REAL NOT NULL,
    liquid_fuel_mwh         REAL NOT NULL,
    renewable_mwh           REAL NOT NULL,
    cross_border_import_mwh REAL NOT NULL,

    FOREIGN KEY (date_key) REFERENCES dim_date(date_key),
    FOREIGN KEY (time_key) REFERENCES dim_time(time_key),
    FOREIGN KEY (peak_key) REFERENCES dim_operational_peak(peak_key),
    FOREIGN KEY (grid_status_key) REFERENCES dim_grid_status(grid_status_key),
    FOREIGN KEY (quality_key) REFERENCES dim_data_quality(quality_key)
);

-- ----------------------------------------------------------------------------
-- Performance Indexes for OLAP Query Slicing
-- ----------------------------------------------------------------------------
CREATE INDEX idx_fact_date ON fact_grid_dispatch(date_key);
CREATE INDEX idx_fact_time ON fact_grid_dispatch(time_key);
CREATE INDEX idx_fact_peak ON fact_grid_dispatch(peak_key);
CREATE INDEX idx_fact_grid_status ON fact_grid_dispatch(grid_status_key);
CREATE INDEX idx_fact_quality ON fact_grid_dispatch(quality_key);
