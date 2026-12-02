# Part A — Data Foundation and Statistical Audit

## Cleaning and Preprocessing Audit Log

| Step | Row Count | Missing Cells (distance_km, prep_time_min, rider_load, weather) | Notes |
| :--- | ---: | ---: | :--- |
| Raw input | 12400 | 1245 | Loaded with literal 'NA' preserved until step 2 |
| Cleaning step 1 (deduplicate) | 12000 | 1200 | Exact duplicate rows removed (keep='first') |
| Cleaning step 2 (standardise strings & NA weather) | 12000 | 1440 | City normalised; literal 'NA' in weather converted to missing |
| Cleaning step 3 (parse types & timestamps) | 12000 | 1440 | order_value_inr -> float; order_ts parsed by explicit format |
| Cleaning step 4 (remove impossible values) | 11960 | 1437 | Dropped items == 0 and distance_km < 0; extreme baskets kept |
