
## 3. Drift Tables (Generated via mlops.drift)

### Unshifted (`data/test.csv` vs `data/test.csv`)
| feature         | role                | bins_used | ks_stat | ks_p | psi | status   |
| --------------- | ------------------- | --------- | ------- | ---- | --- | -------- |
| items           | model feature       | 6         | 0.0     | 1.0  | 0.0 | no drift |
| order_value_inr | model feature       | 10        | 0.0     | 1.0  | 0.0 | no drift |
| distance_km     | model feature       | 10        | 0.0     | 1.0  | 0.0 | no drift |
| prep_time_min   | not a model feature | 10        | 0.0     | 1.0  | 0.0 | no drift |
| rider_load      | not a model feature | 5         | 0.0     | 1.0  | 0.0 | no drift |
| promo_used      | model feature       | 1         | 0.0     | 1.0  | 0.0 | no drift |
| weather         | model feature       | 4         | nan     | nan  | 0.0 | no drift |

### Shifted (`build_shifted_test(test_df, seed=42)`)
| feature         | role                | bins_used | ks_stat | ks_p | psi    | status            |
| --------------- | ------------------- | --------- | ------- | ---- | ------ | ----------------- |
| items           | model feature       | 6         | 0.0     | 1.0  | 0.0    | no drift          |
| order_value_inr | model feature       | 10        | 0.0     | 1.0  | 0.0    | no drift          |
| distance_km     | model feature       | 10        | 0.6276  | 0.0  | 9.5297 | significant drift |
| prep_time_min   | not a model feature | 10        | 0.0     | 1.0  | 0.0    | no drift          |
| rider_load      | not a model feature | 5         | 0.0     | 1.0  | 0.0    | no drift          |
| promo_used      | model feature       | 1         | 0.0     | 1.0  | 0.0    | no drift          |
| weather         | model feature       | 4         | nan     | nan  | 0.2401 | significant drift |
