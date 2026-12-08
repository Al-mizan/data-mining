# Grid Power & Demand Data Warehouse

Standardized business concepts and domain vocabulary for the Bangladesh Power Grid Company (PGCB) power generation, demand dispatch, and load-shedding data warehouse.

## Language

**Power Demand**:
The instantaneous electrical power requested across the national grid at a given timestamp, measured in Megawatts (MW).
_Avoid_: Electrical consumption, power requirement, load volume

**Power Generation**:
The instantaneous net electrical power injected into the national grid from domestic power stations and cross-border interconnectors, measured in Megawatts (MW).
_Avoid_: Power production, supply volume, generated capacity

**Load Shedding**:
The deliberate, controlled curtailment of electrical load by grid operators to maintain grid frequency and stability when total demand exceeds available generation, measured in Megawatts (MW).
_Avoid_: Blackout, outage, power cut, load curtailment

**Electrical Energy**:
The cumulative quantity of electrical work delivered over an interval of time, calculated as power multiplied by duration, measured in Megawatt-hours (MWh).
_Avoid_: Power total, summed wattage, cumulative MW

**Interconnector Import**:
Electrical power imported into the national grid across international cross-border transmission lines (e.g., Bheramara HVDC, Tripura, Adani Godda, Nepal), measured in Megawatts (MW).
_Avoid_: Foreign power, external supply, border feed

**Generation Mix Ratio**:
The percentage share of total **Power Generation** contributed by a specific fuel source or interconnector import at a given dispatch interval.
_Avoid_: Fuel percentage, power share, generation fraction

**Operational Peak**:
A designated operational dispatch window during the day (specifically Day Peak and Evening Peak) when consumer demand reaches diurnal high points, requiring peaker plant mobilization.
_Avoid_: Rush hour, high-demand interval, peak hours

**Grid Status**:
The qualitative operational regime of the national transmission system at a dispatch interval, characterized by supply-demand balance and load-shedding severity.
_Avoid_: Grid health, power condition

**Data Quality Audit**:
The classification of an operational data record reflecting whether its readings conform to physical grid capacities or required sanitization (e.g., deduplication or spike clamping).
_Avoid_: Error log, data check

## Data Mining Workbench

**Application Module**:
An independent, language-agnostic data mining executable registered in the workbench that executes a single mining method on a dataset and emits standardized results.
_Avoid_: Plugin, worker, script, micro-app

**Module Registry**:
The authoritative catalog declaring each available **Application Module**, its runtime and compilation commands, and its configurable parameter schema.
_Avoid_: Manifest, config list, plugin index

**Execution Contract**:
The uniform invocation and output protocol decoupling the coordinator and user interface from any individual **Application Module** runtime.
_Avoid_: IPC spec, glue protocol, module API
