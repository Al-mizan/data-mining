# Wide Periodic Snapshot Star Schema for Grid Analytics

To avoid fan-out multiplication when joining generation sources with grid-level metrics (demand and load-shedding), we adopted a wide periodic snapshot star schema. Grid dispatch is modeled as a unified snapshot per timestamp, storing consolidated generation categories and dual metrics (instantaneous MW and cumulative MWh) surrounded by conformed date, time, operational peak, and grid status dimensions.
