import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from dataclasses import dataclass

st.set_page_config(page_title="River Power Generation | Branch and Bound", page_icon="🌊", layout="wide")

st.title("🌊 River Power Generation Optimizer")
st.caption("A discrete, multi-period hydroelectric scheduling laboratory using Branch and Bound search.")

with st.expander("Model assumptions and mathematical formulation", expanded=False):
    st.markdown(r"""
**Decision:** turbine water release \(q_t\) in each period, selected from a user-defined discrete grid.

\[
S_{t+1}=\min\{S_{\max},\,S_t+I_t-q_t\},\qquad
W_t=\max\{0,S_t+I_t-q_t-S_{\max}\}
\]
Here \(S_t\) is beginning storage, \(I_t\) is inflow, and \(W_t\) is spill. A decision is infeasible if post-release storage is below \(S_{\min}\). The terminal storage must lie in the user-specified interval.

\[
E_t=\min(\eta\,H\,q_t,\;D_t), \qquad
R_t=p_t E_t
\]
\(E_t\) is generated energy (MWh per period), \(p_t\) is the period electricity price, and \(D_t\) is the optional energy/demand cap. The model uses a fixed-head linear conversion coefficient \(\eta H\), entered directly as MWh per unit of water release.

**Objective:** maximize total revenue \(\sum_t R_t\), or total energy \(\sum_t E_t\).

This is a deterministic, single-reservoir, fixed-head teaching model. It does not model nonlinear turbine efficiency curves, head-dependent generation, multiple reservoirs, unit commitment, transmission losses, or uncertainty.
""")

st.sidebar.header("Plant and search settings")
n = st.sidebar.number_input("Number of periods", min_value=2, max_value=12, value=4, step=1)
capacity = st.sidebar.number_input("Reservoir capacity (water units)", min_value=1.0, value=100.0, step=10.0)
min_storage = st.sidebar.number_input("Minimum storage (water units)", min_value=0.0, value=10.0, step=5.0)
initial_storage = st.sidebar.number_input("Initial storage (water units)", min_value=float(min_storage), max_value=float(capacity), value=min(float(capacity), 60.0), step=5.0)
terminal_min = st.sidebar.number_input("Minimum terminal storage", min_value=float(min_storage), max_value=float(capacity), value=min(float(capacity), 20.0), step=5.0)
terminal_max = st.sidebar.number_input("Maximum terminal storage", min_value=float(terminal_min), max_value=float(capacity), value=float(capacity), step=5.0)
q_min = st.sidebar.number_input("Minimum turbine release per period", min_value=0.0, value=5.0, step=1.0)
q_max = st.sidebar.number_input("Maximum turbine release per period", min_value=float(q_min), value=30.0, step=1.0)
step = st.sidebar.number_input("Release discretization step", min_value=0.1, value=5.0, step=0.5, help="Smaller steps improve resolution but increase search size.")
conversion = st.sidebar.number_input("Energy conversion (MWh per water unit)", min_value=0.0001, value=0.8, step=0.1, format="%.4f")
objective = st.sidebar.selectbox("Objective", ["Maximize revenue", "Maximize generated energy"])
node_limit = st.sidebar.number_input("Maximum search nodes", min_value=100, max_value=5_000_000, value=250_000, step=10_000)

st.subheader("Period data")
default = pd.DataFrame({
    "Period": [f"Period {i+1}" for i in range(int(n))],
    "Natural inflow": [15.0, 20.0, 10.0, 25.0][:int(n)] if int(n)<=4 else [15.0]*int(n),
    "Electricity price": [60.0, 90.0, 50.0, 100.0][:int(n)] if int(n)<=4 else [60.0]*int(n),
    "Energy demand cap": [1e9]*int(n)
})
if "period_data" not in st.session_state or len(st.session_state.period_data) != int(n):
    st.session_state.period_data = default
period_df = st.data_editor(st.session_state.period_data, num_rows="fixed", use_container_width=True,
                           column_config={
                               "Natural inflow": st.column_config.NumberColumn(min_value=0.0),
                               "Electricity price": st.column_config.NumberColumn(min_value=0.0),
                               "Energy demand cap": st.column_config.NumberColumn(min_value=0.0, help="Maximum energy that can be sold/generated in this period.")
                           }, key="period_editor")
st.session_state.period_data = period_df

def release_grid(lo, hi, inc):
    vals = list(np.arange(lo, hi + inc*1e-9, inc))
    vals = [float(x) for x in vals if x <= hi + 1e-8]
    if not vals or abs(vals[0]-lo)>1e-8:
        vals.insert(0, float(lo))
    if abs(vals[-1]-hi)>1e-8:
        vals.append(float(hi))
    return sorted(set(round(x, 8) for x in vals))

@dataclass
class Node:
    t: int
    storage: float
    energy: float
    revenue: float
    releases: tuple
    spills: tuple
    storages: tuple

def solve(data, cfg):
    n = len(data)
    choices = release_grid(cfg["qmin"], cfg["qmax"], cfg["step"])
    best = None
    nodes = 0
    pruned_bound = 0
    pruned_feas = 0
    leaves = 0
    truncated = False
    trace = []
    # Safe optimistic bound: each remaining period earns its independent maximum
    # possible contribution, ignoring water availability and storage coupling.
    per_period_best = []
    for row in data:
        max_e = min(cfg["conv"] * cfg["qmax"], float(row["Energy demand cap"]))
        if cfg["objective"] == "Maximize revenue":
            per_period_best.append(max_e * float(row["Electricity price"]))
        else:
            per_period_best.append(max_e)

    def dfs(t, storage, energy, revenue, releases, spills, storages):
        nonlocal best, nodes, pruned_bound, pruned_feas, leaves, truncated
        if nodes >= cfg["limit"]:
            truncated = True
            return
        nodes += 1
        current = revenue if cfg["objective"] == "Maximize revenue" else energy
        optimistic = current + sum(per_period_best[t:])
        if best is not None:
            incumbent = best["revenue"] if cfg["objective"] == "Maximize revenue" else best["energy"]
            if optimistic <= incumbent + 1e-9:
                pruned_bound += 1
                return
        # A coarse but valid terminal feasibility interval under remaining release limits.
        if t < n:
            remaining_inflow = sum(float(data[j]["Natural inflow"]) for j in range(t, n))
            # Spill can occur in intermediate periods, so an aggregate lower
            # storage estimate is not safe. The aggregate maximum is a valid
            # optimistic upper bound on reachable terminal storage.
            max_possible = min(cfg["cap"], storage + remaining_inflow - (n-t)*cfg["qmin"])
            if max_possible < cfg["termmin"] - 1e-8:
                pruned_feas += 1
                return
        if t == n:
            leaves += 1
            if cfg["termmin"]-1e-8 <= storage <= cfg["termmax"]+1e-8:
                score = revenue if cfg["objective"] == "Maximize revenue" else energy
                if best is None or score > best["score"] + 1e-9:
                    best = {"score": score, "energy": energy, "revenue": revenue,
                            "releases": releases, "spills": spills, "storages": storages}
            return

        row = data[t]
        inflow = float(row["Natural inflow"])
        price = float(row["Electricity price"])
        demand = float(row["Energy demand cap"])
        for q in choices:
            available = storage + inflow - q
            if available < cfg["smin"] - 1e-8:
                continue
            spill = max(0.0, available - cfg["cap"])
            next_storage = min(cfg["cap"], available)
            e = min(cfg["conv"] * q, demand)
            r = e * price
            dfs(t+1, next_storage, energy+e, revenue+r,
                releases+(q,), spills+(spill,), storages+(next_storage,))
            if truncated:
                return

    dfs(0, cfg["initial"], 0.0, 0.0, tuple(), tuple(), tuple())
    return best, {"nodes":nodes, "bound_prunes":pruned_bound, "feas_prunes":pruned_feas,
                  "leaves":leaves, "truncated":truncated, "grid_size":len(choices),
                  "theoretical_combinations":len(choices)**n}

if st.button("Run Branch and Bound", type="primary", use_container_width=True):
    errors=[]
    if min_storage > capacity: errors.append("Minimum storage cannot exceed reservoir capacity.")
    if initial_storage < min_storage or initial_storage > capacity: errors.append("Initial storage must be within storage limits.")
    if terminal_min > terminal_max: errors.append("Terminal storage interval is invalid.")
    if q_min > q_max: errors.append("Minimum release cannot exceed maximum release.")
    if (period_df[["Natural inflow","Electricity price","Energy demand cap"]] < 0).any().any():
        errors.append("Inflows, prices, and demand caps must be non-negative.")
    if errors:
        for e in errors: st.error(e)
    else:
        cfg={"cap":float(capacity),"smin":float(min_storage),"initial":float(initial_storage),
             "termmin":float(terminal_min),"termmax":float(terminal_max),
             "qmin":float(q_min),"qmax":float(q_max),"step":float(step),
             "conv":float(conversion),"objective":objective,"limit":int(node_limit)}
        data=period_df.to_dict("records")
        best, stats=solve(data,cfg)
        st.session_state.result=(best,stats,data,cfg)

if "result" in st.session_state:
    best, stats, data, cfg = st.session_state.result
    st.subheader("Optimization results")
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Search nodes", f'{stats["nodes"]:,}')
    c2.metric("Bound-pruned nodes", f'{stats["bound_prunes"]:,}')
    c3.metric("Feasibility prunes", f'{stats["feas_prunes"]:,}')
    c4.metric("Candidate combinations", f'{stats["theoretical_combinations"]:,}')
    if best:
        if stats["truncated"]:
            st.warning("Node limit reached. The best feasible schedule found is shown, but global optimality has not been proven.")
        else:
            st.success("Search completed. The best feasible schedule is globally optimal over the selected discrete release grid.")
        st.metric("Total revenue", f'{best["revenue"]:,.2f}', help="Revenue units = price units × MWh.")
        st.metric("Total generated energy", f'{best["energy"]:,.2f} MWh')
        result_df=pd.DataFrame({
            "Period":[x["Period"] for x in data],
            "Inflow":[x["Natural inflow"] for x in data],
            "Turbine release":best["releases"],
            "Spillage":best["spills"],
            "Ending storage":best["storages"],
            "Energy generated":[min(cfg["conv"]*q,float(x["Energy demand cap"])) for q,x in zip(best["releases"],data)],
            "Price":[x["Electricity price"] for x in data],
            "Revenue":[min(cfg["conv"]*q,float(x["Energy demand cap"]))*float(x["Electricity price"]) for q,x in zip(best["releases"],data)]
        })
        st.dataframe(result_df, use_container_width=True, hide_index=True)
        a,b=st.columns(2)
        with a:
            fig=px.bar(result_df,x="Period",y=["Turbine release","Spillage"],barmode="group",title="Water allocation by period")
            st.plotly_chart(fig,use_container_width=True)
        with b:
            fig=px.line(result_df,x="Period",y="Ending storage",markers=True,title="Reservoir storage trajectory")
            fig.add_hline(y=cfg["smin"],line_dash="dash",annotation_text="Minimum storage")
            fig.add_hline(y=cfg["cap"],line_dash="dash",annotation_text="Capacity")
            st.plotly_chart(fig,use_container_width=True)
        fig=px.bar(result_df,x="Period",y="Energy generated",title="Hydroelectric energy generation")
        st.plotly_chart(fig,use_container_width=True)
        csv=result_df.to_csv(index=False).encode("utf-8")
        st.download_button("Download schedule as CSV",csv,"river_power_schedule.csv","text/csv")
    else:
        if stats["truncated"]:
            st.warning("Search node limit reached before a feasible schedule was found. Increase the node limit or coarsen the release grid.")
        else:
            st.error("No feasible schedule exists on the selected release grid. Relax the constraints or change the discretization.")
    st.caption(f'Grid choices per period: {stats["grid_size"]} | Feasible terminal leaves examined: {stats["leaves"]:,} | Search truncated: {stats["truncated"]}')

with st.expander("How to interpret Branch and Bound"):
    st.markdown("""
1. Each search level represents one operating period.
2. Each branch corresponds to a candidate turbine release from the discrete release grid.
3. The algorithm updates storage using inflow, release, and overflow spill.
4. It rejects branches violating minimum storage or branches that cannot reach the terminal storage interval.
5. It computes an optimistic objective bound by assuming every remaining period can independently attain its maximum possible energy/revenue. Since this relaxes water and storage coupling, it is an upper bound for this maximization problem.
6. A node is pruned when its optimistic bound cannot beat the incumbent feasible schedule.
7. If the node limit is reached, the best feasible schedule is only an incumbent; optimality is not certified.
""")

st.info("Teaching model: results are optimal only for the specified discrete release grid and stated simplifying assumptions. Validate real plant operation with engineering, hydrological, environmental, and market data.")
