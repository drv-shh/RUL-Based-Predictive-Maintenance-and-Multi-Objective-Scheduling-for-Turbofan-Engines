"""Streamlit dashboard: RUL prediction + maintenance scheduling for C-MAPSS turbofan engines.

Run (from the project folder):   streamlit run dashboard/app.py

It only READS saved results (made by src/train_models.py and src/pipeline.py). The one live
computation is the 'quick re-solve' (exact min-makespan / min-cost MILP, about a second).
Every number is tagged:  PREDICTION | GROUND TRUTH | ASSUMPTION | DERIVED
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
import config
import data_prep
import scheduler as sc

BLUE, ORANGE, GREY, AQUA = "#257de0", "#f47230", "#8a8a8a", "#00b894"   # prediction / truth / assumption / derived
TAG = {"pred": ":blue-badge[PREDICTION]", "truth": ":orange-badge[GROUND TRUTH]",
       "assume": ":gray-badge[ASSUMPTION]", "derived": ":green-badge[DERIVED]"}
MODEL_NAMES = {"ridge": "Ridge regression", "random_forest": "Random forest", "lstm": "LSTM",
               "cnn_bilstm_att": "CNN-BiLSTM-Attention", "oracle": "Oracle (true labels, offline only)"}

st.set_page_config(page_title="RUL & Maintenance Scheduling", layout="wide")


# ----------------------------------------------------------------- cached loaders
@st.cache_data
def load_results(dataset):
    d = config.RESULTS_DIR / dataset
    out = {"info": json.loads((d / "run_info.json").read_text()),
           "last": pd.read_csv(d / "predictions_test_last.csv"),
           "cycle": pd.read_csv(d / "predictions_per_cycle.csv"),
           "summary": pd.read_csv(d / "metrics_summary.csv"),
           "by_run": pd.read_csv(d / "metrics_by_run.csv"),
           "sweep": pd.read_csv(d / "window_sweep.csv"), "cap": pd.read_csv(d / "cap_comparison.csv")}
    s = d / "scheduling"
    out["sched_ok"] = (s / "scheduling_summary.csv").exists()
    if out["sched_ok"]:
        out["sched_cfg"] = json.loads((s / "scheduling_config.json").read_text())
        out["sched_summary"] = pd.read_csv(s / "scheduling_summary.csv")
        out["sched_dir"] = s
    return out


@st.cache_data
def load_raw(dataset, split):
    return data_prep.load_raw(dataset, split)


def read_if_exists(path):
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def available_datasets():
    return [p.name for p in sorted(config.RESULTS_DIR.glob("FD00*")) if (p / "run_info.json").exists()]


# ----------------------------------------------------------------- plots
def fig_base(title, ytitle, xtitle="Cycle"):
    fig = go.Figure()
    fig.update_layout(title=title, xaxis_title=xtitle, yaxis_title=ytitle, height=340, margin=dict(l=10, r=10, t=50, b=10),
                      hovermode="x unified", legend=dict(orientation="h", y=-0.25))
    return fig


def gantt(schedule, jobs, n_resources, highlight=None):
    fig = go.Figure()
    jobs_i = jobs.set_index("engine")
    for _, r in schedule.iterrows():
        mine = highlight is not None and r["engine"] == highlight
        fig.add_trace(go.Bar(y=[f"Resource {int(r['resource']) + 1}"], x=[r["finish"] - r["start"]], base=[r["start"]],
                             orientation="h", text=[str(int(r["engine"]))], textposition="inside", insidetextanchor="middle",
                             marker=dict(color=ORANGE if mine else BLUE, line=dict(color="white", width=2)),
                             hovertemplate=(f"Engine {int(r['engine'])}<br>start {r['start']:.1f} - finish {r['finish']:.1f}"
                                            f"<br>deadline {jobs_i.loc[r['engine'], 'deadline']:.1f}<extra></extra>"), showlegend=False))
    fig.update_layout(height=120 + 70 * n_resources, barmode="overlay", xaxis_title="Scheduling time units (1 unit = 1 cycle if alpha = 1)",
                      yaxis=dict(categoryorder="array", categoryarray=[f"Resource {k + 1}" for k in reversed(range(n_resources))]),
                      margin=dict(l=10, r=10, t=30, b=10))
    return fig


def schedule_table(schedule, jobs):
    t = schedule.merge(jobs[["engine", "predicted_rul", "deadline", "duration"]], on="engine")
    t["resource"] = t["resource"].astype(int) + 1
    t["slack_before_deadline"] = (t["deadline"] - t["finish"]).round(2)
    return t.sort_values(["resource", "start"]).rename(columns={"predicted_rul": "predicted RUL (cycles)", "duration": "duration p (assumed)"})


# ----------------------------------------------------------------- page
datasets = available_datasets()
if not datasets:
    st.error("No results found. Run:  python src/train_models.py  and  python src/pipeline.py")
    st.stop()

st.title("Turbofan RUL prediction and maintenance scheduling")
st.caption("NASA C-MAPSS is simulated data. Maintenance durations, costs, buffers and resources are invented assumptions. "
           "Nothing here is an operational or aviation-ready maintenance plan.")

dataset = st.sidebar.selectbox("Dataset", datasets)
R = load_results(dataset)
models = [c.replace("pred_", "") for c in R["last"].columns if c.startswith("pred_")]
default_model = "cnn_bilstm_att" if "cnn_bilstm_att" in models else models[-1]
model = st.sidebar.selectbox("RUL model", models, index=models.index(default_model), format_func=MODEL_NAMES.get)
group = st.sidebar.radio("Engine group", ["Test engines", "Validation engines (held out from training)"])
is_test = group.startswith("Test")
engine_ids = sorted(R["last"]["unit"]) if is_test else sorted(R["info"]["val_engine_ids"])
engine = st.sidebar.selectbox("Engine", engine_ids)
st.sidebar.markdown("**Legend**  \n" + "  \n".join(TAG.values()))
st.sidebar.caption("Test engines: the official RUL label exists ONLY at the last observed cycle. "
                   "Validation engines come from the training files and have a true RUL at every cycle; the models never trained on them.")

tab_engine, tab_plan, tab_perf, tab_about = st.tabs(["Engine view", "Maintenance plan", "Model performance", "Assumptions and limits"])

# ================================================================= Engine view
with tab_engine:
    cyc = R["cycle"]
    cyc = cyc[(cyc["split"] == ("test" if is_test else "validation")) & (cyc["unit"] == engine)].sort_values("cycle")
    last_row = cyc.iloc[-1]
    predicted_last = float(last_row[f"pred_{model}"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last observed cycle", int(last_row["cycle"]))
    c2.metric("Predicted RUL (cycles)", f"{predicted_last:.1f}")
    c2.markdown(TAG["pred"] + f" {MODEL_NAMES[model]}")
    if is_test:
        actual = float(last_row["rul_true"])
        c3.metric("Actual RUL at last cycle", f"{actual:.0f}")
        c3.markdown(TAG["truth"] + " official NASA label")
    else:
        actual = float(last_row["rul_true"])
        c3.metric("Actual RUL at last cycle", f"{actual:.0f}")
        c3.markdown(TAG["truth"] + " engine run to failure")
    c4.metric("Prediction error (pred - actual)", f"{predicted_last - actual:+.1f}")
    c4.markdown(TAG["derived"] + (" positive = predicted too late (riskier)"))

    fig = fig_base("Predicted vs actual RUL", "RUL (cycles)")
    fig.add_trace(go.Scatter(x=cyc["cycle"], y=cyc[f"pred_{model}"], name="Predicted RUL (prediction)", line=dict(color=BLUE, width=2)))
    if is_test:
        fig.add_trace(go.Scatter(x=[last_row["cycle"]], y=[actual], name="Official RUL label (ground truth, last cycle only)",
                                 mode="markers", marker=dict(color=ORANGE, size=12, line=dict(color="white", width=2))))
        st.info("Test trajectories end before failure. NASA gives one true RUL per engine, at its last cycle, so no actual RUL is "
                "drawn for earlier cycles.")
    else:
        fig.add_trace(go.Scatter(x=cyc["cycle"], y=cyc["rul_true"], name="Actual RUL (ground truth)", line=dict(color=ORANGE, width=2)))
    st.plotly_chart(fig, width="stretch")

    raw = load_raw(dataset, "test" if is_test else "train")
    raw = raw[raw["unit"] == engine]
    usable = [c for c in R["info"]["feature_cols"] if c.startswith("s")]
    default_sensors = [s for s in ["s2", "s7", "s11", "s12"] if s in usable] or usable[:4]
    chosen = st.multiselect("Sensors (raw measured values; ground-truth data)", usable, default=default_sensors)
    cols = st.columns(2)
    for i, sensor in enumerate(chosen):
        f = fig_base(f"Sensor {sensor[1:]}", "raw value")
        f.add_trace(go.Scatter(x=raw["cycle"], y=raw[sensor], line=dict(color=AQUA, width=2), name=sensor))
        f.update_layout(height=260, showlegend=False)
        cols[i % 2].plotly_chart(f, width="stretch")
    st.markdown("**Operating conditions** (settings recorded by the simulator)")
    f = fig_base("Operating settings", "raw value")
    for s, colr in zip(["set1", "set2", "set3"], [BLUE, ORANGE, GREY]):
        f.add_trace(go.Scatter(x=raw["cycle"], y=raw[s], name=s, line=dict(color=colr, width=2)))
    f.update_layout(height=260)
    st.plotly_chart(f, width="stretch")
    if config.N_OPERATING_CONDITIONS[dataset] == 1:
        st.caption("This sub-dataset has a single operating condition, so the settings only vary by noise.")

# ================================================================= Maintenance plan
with tab_plan:
    if not R["sched_ok"]:
        st.warning("No scheduling results yet. Run:  python src/pipeline.py")
    else:
        cfg, sdir = R["sched_cfg"], R["sched_dir"]
        fleet = cfg["fleet"]
        st.markdown(f"Fleet of **{len(fleet)} test engines** drawn at random (seed {cfg['fleet_seed']}). "
                    f"Schedule solved with **{cfg['n_resources']} identical resources**.")
        a, b = st.columns(2)
        with a:
            st.markdown("**Deadline rule (Step 5.5)**  " + TAG["derived"])
            st.latex(r"\tilde r_i=\max(0,\;r_i-b),\qquad d_i=\alpha\,\tilde r_i")
        with b:
            st.markdown("**Inputs**")
            st.markdown(f"Predicted RUL r_i {TAG['pred']}  \nSafety buffer b = {cfg['safety_buffer_cycles']} cycles {TAG['assume']}  \n"
                        f"alpha = {cfg['alpha_units_per_cycle']} unit/cycle {TAG['assume']}  \n"
                        f"Durations p_i, costs m_i and e_i {TAG['assume']} (see Assumptions tab)")

        source = st.radio("Schedule based on", [model, "oracle"], horizontal=True, format_func=MODEL_NAMES.get,
                          help="'Oracle' uses the official true RUL labels. Offline reference only: not available in real operation.")
        row = R["sched_summary"].query("source == @source")
        row = row.iloc[0] if len(row) else None
        jobs = read_if_exists(sdir / f"jobs_{source}.csv")
        row_ = R["sched_summary"].query("source == @source")
        urgent = [int(float(x)) for x in str(row_.iloc[0]["excluded_urgent_engines"]).split() if x != "nan"] if len(row_) else []
        if urgent:
            st.warning(f"URGENT engines {urgent}: predicted RUL minus buffer is shorter than the maintenance duration, so under the Step 5 rules "
                       "no schedule can meet their deadline (strict Step 5 result: INFEASIBLE). They are flagged for immediate action and "
                       "left out of the MILP; all other engines are scheduled with every constraint intact. "
                       "Leaving them out is our own addition, not part of Step 5.")
        if engine in urgent:
            st.error(f"Engine {engine} is URGENT: it needs maintenance sooner than its deadline allows.")
        elif engine in fleet and len(jobs):
            j = jobs[jobs["engine"] == engine].iloc[0]
            st.success(f"Engine {engine} is in the fleet. Deadline d = {j['deadline']:.1f} units "
                       f"(usable RUL {j['usable_rul']:.1f}); assumed duration p = {j['duration']:.0f}.")
        else:
            pr = float(R["last"].set_index("unit").loc[engine, f"pred_{model}"]) if engine in R["last"]["unit"].values else None
            if pr is not None:
                d_val = cfg["alpha_units_per_cycle"] * max(0.0, pr - cfg["safety_buffer_cycles"])
                st.info(f"Engine {engine} is not in the scheduled fleet. Its deadline would be d = {d_val:.1f} units "
                        f"(predicted RUL {pr:.1f}, buffer {cfg['safety_buffer_cycles']}).")
            else:
                st.info("Validation engines are not part of the scheduled test fleet.")

        if row is None:
            st.warning("No scheduling result for this source.")
        elif row["status"] != "ok":
            st.error(f"Scheduling result: {row['status']}. Engines whose deadline is shorter than the maintenance duration: "
                     f"{row['infeasible_engines']}. The constraints were not relaxed (Step 5.6.5, constraint 4).")
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Smallest possible makespan", f"{row['min_makespan']:.1f}")
            m2.metric("Smallest possible modelled cost", f"{row['min_cost']:,.0f}")
            m3.metric("Max MIP gap of these two solves", f"{row['max_mip_gap']:.2%}")
            front = read_if_exists(sdir / f"front_{source}.csv")
            sched_all = read_if_exists(sdir / f"schedules_{source}.csv")
            if len(front):
                st.markdown("**Cost vs completion time trade-off (epsilon-constraint front)**  " + TAG["derived"])
                f = go.Figure(go.Scatter(x=front["makespan"], y=front["cost"], mode="lines+markers", line=dict(color=BLUE, width=2),
                                         marker=dict(size=10, line=dict(color="white", width=2)), text=front["point"],
                                         hovertemplate="point %{text}<br>makespan %{x:.1f}<br>cost %{y:,.0f}<extra></extra>"))
                f.update_layout(height=300, xaxis_title="f1 = makespan (units)", yaxis_title="f2 = modelled cost",
                                margin=dict(l=10, r=10, t=20, b=10))
                st.plotly_chart(f, width="stretch")
                st.caption("Solutions were solved with a 1% gap tolerance and a time limit; the front is only as exact as the solver "
                           "gaps. Unproven points are flagged in the table below.")
                st.dataframe(front[["point", "label", "makespan", "cost", "status"]].round(2), hide_index=True)
                k = st.slider("Front point to display (0 = fastest, last = cheapest)", 0, len(front) - 1, 0)
                chosen_sched = sched_all[sched_all["point"] == front.iloc[k]["point"]].drop(columns="point")
                st.markdown(f"**Recommended schedule, point {k}:** makespan {front.iloc[k]['makespan']:.1f}, cost {front.iloc[k]['cost']:,.0f}")
                st.plotly_chart(gantt(chosen_sched, jobs, cfg["n_resources"], highlight=engine), width="stretch")
                st.markdown("**Resource allocation**  " + TAG["derived"])
                st.dataframe(schedule_table(chosen_sched, jobs).round(2), hide_index=True)
                if source != "oracle":
                    true_rul = R["last"].set_index("unit")["rul_true"]
                    v = true_rul.loc[chosen_sched["engine"]]
                    late = chosen_sched.set_index("engine")["finish"] > cfg["alpha_units_per_cycle"] * v
                    st.caption(f"Offline check against official labels {TAG['truth']}: {int(late.sum())} of {len(late)} engines in this schedule "
                               "finish maintenance after their TRUE end of life. A real operator could not see this.")
            else:
                st.info("No Pareto front was saved for this source (front is computed for the headline model and the oracle).")

        st.markdown("---")
        with st.expander("Quick re-solve with other assumptions (fastest or cheapest schedule; solver gap is shown)"):
            q1, q2, q3 = st.columns(3)
            K = q1.number_input("Resources K", 1, 6, cfg["n_resources"])
            buf = q2.number_input("Safety buffer b (cycles)", 0.0, 40.0, float(cfg["safety_buffer_cycles"]))
            alpha = q3.number_input("alpha (units per cycle)", 0.1, 5.0, float(cfg["alpha_units_per_cycle"]))
            goal = st.radio("Objective", ["makespan", "cost"], horizontal=True)
            if st.button("Solve"):
                preds = R["last"].set_index("unit").loc[fleet, f"pred_{model}"].to_numpy()
                jobs_q = sc.make_jobs(fleet, preds, buffer=buf, alpha=alpha, seed=cfg["fleet_seed"])
                bad = sc.find_infeasible_jobs(jobs_q)
                if len(bad):    # same labelled policy as the pipeline (our addition, not Step 5)
                    st.warning("URGENT engines " + ", ".join(map(str, bad["engine"])) + ": deadline shorter than maintenance duration "
                               "(strict Step 5: infeasible). Left out of this solve.")
                    jobs_q = jobs_q.drop(bad.index).reset_index(drop=True)
                if True:
                    res = sc.solve_milp(jobs_q, int(K), goal)
                    if res["schedule"] is None:
                        st.error(f"Solver status: {res['status']} (deadlines and resource capacity cannot all be met).")
                    else:
                        problems = sc.check_schedule(jobs_q, int(K), res["schedule"])
                        st.write(f"Status **{res['status']}**, makespan {res['makespan']:.1f}, cost {res['cost']:,.0f}, gap {res['mip_gap']:.2%}; "
                                 f"constraint check: {'all constraints satisfied' if not problems else problems}")
                        st.plotly_chart(gantt(res["schedule"], jobs_q, int(K), highlight=engine), width="stretch")

# ================================================================= Model performance
with tab_perf:
    st.markdown("**Test-set metrics** " + TAG["pred"] + " vs " + TAG["truth"] + " (one prediction per test engine, at its last observed cycle)")
    S = R["summary"]
    primary = S[(S["split"] == "test") & (S["truth"] == "uncapped")].copy()
    primary["model"] = primary["model"].map(MODEL_NAMES)
    show = primary[["model", "MAE_mean", "MAE_std", "RMSE_mean", "RMSE_std", "PHM08_mean", "PHM08_std"]].round(2)
    st.dataframe(show.rename(columns={"MAE_mean": "MAE", "RMSE_mean": "RMSE", "PHM08_mean": "PHM08 score"}), hide_index=True)
    st.caption("Truth = official uncapped RUL. Mean and std are over training seeds (deep models: "
               f"{len(R['info']['seeds'])} seeds; baselines: 1 run, std shown as NaN). Lower is better for all three. "
               "Differences smaller than the seed-to-seed std should not be read as a ranking.")
    f = go.Figure(go.Bar(x=show["model"], y=show["RMSE_mean"], marker_color=BLUE, error_y=dict(type="data", array=show["RMSE_std"].fillna(0))))
    f.update_layout(title="Test RMSE (cycles)", height=300, margin=dict(l=10, r=10, t=50, b=10))
    st.plotly_chart(f, width="stretch")

    cap_t = S[(S["split"] == "test") & S["truth"].str.startswith("capped")].copy()
    with st.expander("Same models scored against CAPPED true RUL (how many papers report)"):
        cap_t["model"] = cap_t["model"].map(MODEL_NAMES)
        st.dataframe(cap_t[["model", "truth", "MAE_mean", "RMSE_mean", "PHM08_mean"]].round(2), hide_index=True)
        st.caption("Not comparable with the uncapped table above, and not the primary result.")

    st.markdown(f"**Predicted vs actual at the last cycle, all test engines** (selected model: {MODEL_NAMES[model]})")
    L = R["last"]
    f = go.Figure()
    f.add_trace(go.Scatter(x=L["rul_true"], y=L[f"pred_{model}"], mode="markers", name="test engines",
                           marker=dict(color=BLUE, size=8, line=dict(color="white", width=1)), text=L["unit"],
                           hovertemplate="engine %{text}<br>actual %{x}<br>predicted %{y:.1f}<extra></extra>"))
    top = float(max(L["rul_true"].max(), L[f"pred_{model}"].max()))
    f.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", line=dict(color=GREY, dash="dash"), name="perfect prediction"))
    f.update_layout(height=380, xaxis_title="Actual RUL (official label)", yaxis_title="Predicted RUL", margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(f, width="stretch")

    c1, c2 = st.columns(2)
    c1.markdown("**Window-length choice** (validation engines, LSTM, seed 0)")
    c1.dataframe(R["sweep"].round(2), hide_index=True)
    c2.markdown("**Capped vs uncapped training target** (validation)")
    c2.dataframe(R["cap"].drop(columns="use_cap").round(2), hide_index=True)

    if R["sched_ok"]:
        st.markdown("**How RUL source affects scheduling outcomes** (same fleet, same assumptions)")
        ss = R["sched_summary"].copy()
        ss["source"] = ss["source"].map(MODEL_NAMES)
        keep = [c for c in ["source", "status", "n_engines_deadline_shorter_than_duration", "min_makespan", "min_cost",
                            "minmakespan_n_after_true_failure", "mincost_n_after_true_failure"] if c in ss.columns]
        st.dataframe(ss[keep].round(1), hide_index=True)
        st.caption("'after true failure' = engines whose maintenance finishes later than their TRUE end of life "
                   "(offline check with official labels).")

# ================================================================= About
with tab_about:
    st.markdown(f"""
**What is real, what is assumed**
- {TAG['truth']} Sensor values, operating settings and official RUL labels come from NASA C-MAPSS (simulated engines).
- {TAG['pred']} RUL values come from models trained here (window length {R['info']['window_length']}, training cap {R['info']['rul_cap_used_for_training']}).
- {TAG['assume']} Maintenance duration (2-6 units), fixed cost (50 per unit time), unused-life cost (10 per unit), buffer, resource count and fleet choice are invented.
- {TAG['derived']} Deadlines, schedules and costs follow from the two lines above via the Step 5 formulation.

**Limits**
- Simulated data and invented maintenance inputs: results show model behaviour, not airline savings.
- Point predictions only; RUL uncertainty is not modelled. The cost-optimal end of the front finishes jobs exactly at their deadline, with no margin for prediction error.
- The deadline rule is a project rule, not a certified safety policy.
- MILP solves use a 1% gap tolerance and a time limit; the gap reached is recorded.
""")
