# River Power Generation Optimizer — Branch and Bound

An interactive Streamlit teaching application for multi-period hydroelectric water-release scheduling using a custom Branch and Bound search.

## Features
- Define reservoir capacity, minimum storage, initial storage, and terminal storage interval.
- Configure turbine release bounds and a discretization increment.
- Enter period-specific river inflows, electricity prices, and energy demand caps.
- Maximize total electricity revenue or total generated energy.
- Enforce reservoir storage feasibility and automatically account for overflow spillage.
- Branch and Bound search with a valid optimistic objective bound and terminal-storage feasibility pruning.
- Report search nodes, pruning counts, candidate grid size, and terminal leaves.
- Visualize releases, spillage, storage trajectory, and energy generation.
- Download the resulting operating schedule as CSV.

## Model
For period `t`, beginning storage is `S[t]`, natural inflow is `I[t]`, and turbine release is `q[t]`.

`available = S[t] + I[t] - q[t]`

A candidate is rejected if `available < minimum_storage`. Overflow is recorded as spill:
`spill[t] = max(0, available - capacity)`

Ending storage:
`S[t+1] = min(capacity, available)`

Energy generation:
`E[t] = min(conversion * q[t], demand_cap[t])`

Revenue:
`R[t] = electricity_price[t] * E[t]`

The selected objective is to maximize either `sum(E[t])` or `sum(R[t])`, subject to the terminal storage interval.

The release decision is selected from a discrete grid from the specified minimum to maximum release, including the maximum endpoint. Consequently, the certified optimum is the global optimum **over that grid**, not over every possible continuous release value.

## Branch and Bound
The search tree has one level per period. Each outgoing branch represents a candidate release. The algorithm:
1. Applies the water balance and storage constraints.
2. Prunes a partial schedule if its optimistic terminal-storage interval cannot intersect the required terminal interval.
3. Calculates an optimistic objective bound by independently allowing each remaining period to achieve its maximum possible generation and objective contribution. This ignores water coupling, so it is a valid upper bound for this maximization model.
4. Prunes a node if its bound cannot exceed the best complete feasible schedule found so far.
5. Reports whether the search completed or stopped at the user-defined node limit.

If the node limit is reached, the best schedule found is feasible but global optimality is **not certified**.

## Assumptions and limitations
- One reservoir and one hydroelectric plant.
- Deterministic inflows and electricity prices.
- Fixed linear energy conversion coefficient (fixed-head approximation).
- Turbine release is the sole controllable water discharge.
- Overflow beyond reservoir capacity is automatically spilled.
- No ramp-rate constraints, minimum up/down times, multiple turbine units, nonlinear efficiency/head effects, evaporation, conveyance losses, environmental flow distinct from turbine release, or uncertainty scenarios.
- The demand cap is an energy cap per period, not a power cap unless the period duration is one hour.

This is an educational optimization model, not an operational dispatch system. Real-world use requires validated hydrological, civil, environmental, turbine, grid, and market constraints.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Create a new app in Streamlit Community Cloud.
3. Select the repository and `app.py` as the entry point.

## Suggested repository name
`River_Power_Generation_Optimization_Branch_and_Bound`
