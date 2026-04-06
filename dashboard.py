"""
GLM Analysis Dashboard — Dark Mode
Fetches data from Google Sheets, runs GLM analysis, displays results.
"""

import io
import os
import warnings
import requests
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import dash
from dash import dcc, html, Input, Output
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px

warnings.filterwarnings("ignore")

# ── Google Sheets published CSV URLs ─────────────────────────────────────────
URL_RAW    = "https://docs.google.com/spreadsheets/d/e/2PACX-1vQ2rIYkMP1KXm-E97lw6oUhHvAyqFZ81Yokx8OM9irkUQM-FhmyvyDouRnBBVys14dJ_SMRTcyHeSse/pub?gid=1099730678&single=true&output=csv"
URL_SCORES = "https://docs.google.com/spreadsheets/d/e/2PACX-1vR8SOcj_nR3nFh8XcvuedpJCYZVfbdTOI1I7ZveZhPHxleA5K7I_lSIoP5lxneqgIeZc-lOGdJjDybf/pub?gid=1552756018&single=true&output=csv"

# ── Local fallback paths ──────────────────────────────────────────────────────
_DATA_DIR      = os.path.dirname(os.path.abspath(__file__))
LOCAL_PARTS    = [
    os.path.join(_DATA_DIR, "Raw_Data_Part_One.csv"),
    os.path.join(_DATA_DIR, "Raw_Data_Part_Two.csv"),
]
LOCAL_COMBINED = os.path.join(_DATA_DIR, "Raw_Data_Combined.csv")
LOCAL_SCORES   = os.path.join(_DATA_DIR, "Challenge_Scores.csv")

# ── GLM configuration ────────────────────────────────────────────────────────
CHALLENGE_CONFIGS = [
    {"name": "Challenge 1",     "target": "Challenge 1 score_frac",     "date": "2026-01-23"},
    {"name": "Challenge 2",     "target": "Challenge 2 score_frac",     "date": "2026-02-20"},
    {"name": "Challenge 3",     "target": "Challenge 3 score_frac",     "date": "2026-03-14"},
    {"name": "Final Challenge", "target": "Final Challenge score_frac", "date": None},
]

MAX_POINTS = {
    "Challenge 1 score": 37,
    "Challenge 2 score": 42,
    "Challenge 3 score": 39,
    "Final Challenge score": 72,
}

LEVEL_VARS = {
    "Silence": {
        "desc": "avg silence instances per meeting",
        "unit": "silence instance per meeting",
        "example_val": 3,
        "example_label": "a group averaging 3 silence instances per meeting",
    },
    "Exclusion": {
        "desc": "avg exclusion instances per meeting",
        "unit": "exclusion instance per meeting",
        "example_val": 3,
        "example_label": "a group averaging 3 exclusion instances per meeting",
    },
    "Absence": {
        "desc": "avg absence dysfunction per meeting (0=all present, 3=none present)",
        "unit": "absence dysfunction point per meeting",
        "example_val": 1.5,
        "example_label": "a group averaging 1.5 absence dysfunction points per meeting",
    },
}

FORMULA_A = "Y ~ Silence + Exclusion + Absence + C(Q('Group Section'))"


# ── Dark theme palette ────────────────────────────────────────────────────────
BG        = "#0D1117"
SURFACE   = "#161B22"
SURFACE2  = "#1C2128"
BORDER    = "#30363D"
TXT       = "#E6EDF3"
TXT_MUTED = "#8B949E"
ACCENT    = "#58A6FF"
SIG_CLR   = "#3FB950"
NS_CLR    = "#F85149"
PURPLE    = "#A371F7"
ORANGE    = "#F0883E"

PLOT_LAYOUT = dict(
    plot_bgcolor=SURFACE,
    paper_bgcolor=SURFACE,
    font=dict(family="Inter, system-ui, sans-serif", size=12, color=TXT),
    xaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER, color=TXT_MUTED),
    yaxis=dict(gridcolor=BORDER, linecolor=BORDER, zerolinecolor=BORDER, color=TXT_MUTED),
    margin=dict(l=20, r=20, t=48, b=20),
)

COLORS_MAP = {
    "Challenge 1":     ACCENT,
    "Challenge 2":     PURPLE,
    "Challenge 3":     ORANGE,
    "Final Challenge": SIG_CLR,
}


# ── Helpers ───────────────────────────────────────────────────────────────────
def clean_id(sec, num):
    try:
        return f"{str(sec).strip().upper()}-{int(num):02d}"
    except Exception:
        return None


def get_dysfunction_score(val):
    v = str(val).lower()
    if "none" in v or v.strip() == "0":
        return 3.0
    if "no" in v:
        return 2.0
    if "asynchronously" in v or "dispersed" in v:
        return 1.0
    return 0.0


def fetch_csv(url):
    resp = requests.get(url, timeout=25, allow_redirects=True)
    if resp.status_code != 200 or resp.text.strip().startswith("<!"):
        raise IOError(f"HTTP {resp.status_code}")
    return pd.read_csv(io.StringIO(resp.text))


# ── Core analysis ─────────────────────────────────────────────────────────────
def run_analysis():
    warn_msgs    = []
    source_notes = []

    try:
        raw_df = fetch_csv(URL_RAW)
        source_notes.append("Raw data: Google Sheets (live)")
    except Exception as e:
        warn_msgs.append(f"Raw sheet unavailable ({e}) — using local CSV.")
        if os.path.exists(LOCAL_COMBINED):
            raw_df = pd.read_csv(LOCAL_COMBINED)
        else:
            parts = [pd.read_csv(p) for p in LOCAL_PARTS if os.path.exists(p)]
            if not parts:
                raise FileNotFoundError("No local raw CSV files found.")
            raw_df = pd.concat(parts, ignore_index=True)
        source_notes.append("Raw data: local CSV (fallback)")

    try:
        scores_df = fetch_csv(URL_SCORES)
        source_notes.append("Scores: Google Sheets (live)")
    except Exception as e:
        warn_msgs.append(f"Scores sheet unavailable ({e}) — using local CSV.")
        if not os.path.exists(LOCAL_SCORES):
            raise FileNotFoundError("No local scores CSV found.")
        scores_df = pd.read_csv(LOCAL_SCORES)
        source_notes.append("Scores: local CSV (fallback)")

    sil_cols = [c for c in raw_df.columns if "SIL" in c]
    exc_cols = [c for c in raw_df.columns if "EXC" in c]
    att_cols = [c for c in raw_df.columns if "GA" in c or "Group Attendance" in c]
    if not sil_cols or not exc_cols or not att_cols:
        raise ValueError("Could not detect SIL / EXC / GA columns in raw data.")

    obs = raw_df.rename(columns={
        sil_cols[0]: "Silence",
        exc_cols[0]: "Exclusion",
        att_cols[0]: "Att_Raw",
    })[["Timestamp", "Section", "Group Number", "Silence", "Exclusion", "Att_Raw"]].copy()

    obs["Timestamp"] = pd.to_datetime(obs["Timestamp"], errors="coerce")
    obs = obs.dropna(subset=["Timestamp"])
    obs["Group_ID"]  = obs.apply(lambda x: clean_id(x["Section"], x["Group Number"]), axis=1)
    obs["Silence"]   = pd.to_numeric(obs["Silence"],   errors="coerce").fillna(0)
    obs["Exclusion"] = pd.to_numeric(obs["Exclusion"], errors="coerce").fillna(0)
    obs["Absence"]   = obs["Att_Raw"].apply(get_dysfunction_score)

    scores = scores_df.copy()
    scores["Group_ID"] = scores.apply(
        lambda x: clean_id(x["Group Section"], x["Group #"]), axis=1
    )
    for col, mval in MAX_POINTS.items():
        if col in scores.columns:
            raw_vals = pd.to_numeric(scores[col], errors="coerce")
            scores[f"{col}_frac"] = raw_vals / mval if raw_vals.max(skipna=True) > 1.1 else raw_vals

    results         = []
    model_summaries = []
    earliest        = obs["Timestamp"].min()

    for config in CHALLENGE_CONFIGS:
        if config["date"]:
            cutoff = pd.to_datetime(config["date"])
            sub    = obs[obs["Timestamp"] <= cutoff].copy()
        else:
            sub    = obs.copy()

        # Always show the last actual observation date within the window
        window_end = sub["Timestamp"].max().strftime("%b %d, %Y")

        window_start = earliest.strftime("%b %d, %Y")
        n_obs_window = len(sub)

        avgs = (
            sub.groupby("Group_ID")
            .agg({"Silence": "mean", "Exclusion": "mean", "Absence": "mean"})
            .reset_index()
        )
        data = (
            pd.merge(avgs, scores, on="Group_ID")
            .rename(columns={config["target"]: "Y"})
            .dropna(subset=["Y", "Silence", "Exclusion", "Absence"])
        )

        try:
            m  = smf.ols(formula=FORMULA_A, data=data).fit(cov_type="HC3")
            ci = m.conf_int()
            n  = len(data)

            model_summaries.append({
                "challenge":    config["name"],
                "r2":           round(m.rsquared, 4),
                "n":            n,
                "window_start": window_start,
                "window_end":   window_end,
                "n_obs":        n_obs_window,
            })

            for p in m.params.index:
                if p == "Intercept" or "Section" in p:
                    continue
                coef, pval, se = m.params[p], m.pvalues[p], m.bse[p]
                ci_lo, ci_hi   = ci.loc[p, 0], ci.loc[p, 1]
                sig            = pval < 0.05
                info           = LEVEL_VARS.get(p, {})
                direction      = "decrease" if coef < 0 else "increase"
                word           = "drop" if coef < 0 else "gain"
                pct            = abs(coef * 100)

                if sig:
                    per_unit = (
                        f"Every additional 1 {info.get('unit', p)} predicts a "
                        f"{pct:.2f}% grade {word}."
                    )
                    logic = (
                        f"Groups with higher {info.get('desc', p)} are predicted to "
                        f"{direction} in score (controlling for class section)."
                    )
                    ex_val = info.get("example_val", 1)
                    impact = (
                        f"{info.get('example_label', p).capitalize()} predicts a "
                        f"{abs(coef * ex_val * 100):.2f}% grade {word} vs. a group averaging zero."
                    )
                else:
                    per_unit = (
                        f"Point estimate: 1 {info.get('unit', p)} → "
                        f"{pct:.2f}% grade {word} (not significant — unreliable)."
                    )
                    logic = impact = ""

                results.append({
                    "Challenge":       config["name"],
                    "Variable":        p,
                    "Coefficient":     round(coef, 6),
                    "Std Error":       round(se, 6),
                    "CI Low":          round(ci_lo, 6),
                    "CI High":         round(ci_hi, 6),
                    "P-Value":         round(pval, 4),
                    "Significant":     sig,
                    "Per-Unit Impact": per_unit,
                    "Logic":           logic,
                    "Impact Example":  impact,
                    "R²":              round(m.rsquared, 4),
                    "N Groups":        n,
                })
        except Exception as e:
            warn_msgs.append(f"{config['name']}: model failed — {e}")

    return (
        pd.DataFrame(results),
        obs,
        scores,
        pd.DataFrame(model_summaries),
        warn_msgs,
        source_notes,
    )


# ── App ───────────────────────────────────────────────────────────────────────
app = dash.Dash(
    __name__,
    external_stylesheets=[
        dbc.themes.CYBORG,
        "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap",
    ],
    title="GLM Analysis Dashboard",
)
server = app.server  # exposed for Gunicorn / Render

# Inject global dark styles
app.index_string = """<!DOCTYPE html>
<html>
<head>
    {%metas%}
    <title>{%title%}</title>
    {%favicon%}
    {%css%}
    <style>
        * { box-sizing: border-box; }
        body { background: """ + BG + """ !important; color: """ + TXT + """; font-family: 'Inter', system-ui, sans-serif; margin: 0; }
        .card { background: """ + SURFACE + """ !important; border: 1px solid """ + BORDER + """ !important; border-radius: 12px !important; }
        .card-header { background: """ + SURFACE2 + """ !important; border-bottom: 1px solid """ + BORDER + """ !important; border-radius: 12px 12px 0 0 !important; }
        .nav-tabs { border-bottom: 1px solid """ + BORDER + """ !important; }
        .nav-tabs .nav-link { color: """ + TXT_MUTED + """ !important; border: none !important; border-radius: 8px 8px 0 0 !important; padding: 10px 20px; font-weight: 500; transition: all 0.2s; }
        .nav-tabs .nav-link:hover { color: """ + TXT + """ !important; background: """ + SURFACE2 + """ !important; }
        .nav-tabs .nav-link.active { color: """ + TXT + """ !important; background: """ + SURFACE + """ !important; border-bottom: 2px solid """ + ACCENT + """ !important; }
        .tab-content { background: """ + SURFACE + """; }
        .alert { border-radius: 10px !important; }
        .navbar { border-bottom: 1px solid """ + BORDER + """; }
        ::-webkit-scrollbar { width: 6px; height: 6px; }
        ::-webkit-scrollbar-track { background: """ + BG + """; }
        ::-webkit-scrollbar-thumb { background: """ + BORDER + """; border-radius: 3px; }
        ::-webkit-scrollbar-thumb:hover { background: """ + TXT_MUTED + """; }
    </style>
</head>
<body>
    {%app_entry%}
    <footer>{%config%}{%scripts%}{%renderer%}</footer>
</body>
</html>"""

app.layout = html.Div(
    style={"backgroundColor": BG, "minHeight": "100vh"},
    children=[

        # ── Navbar ────────────────────────────────────────────────────────────
        html.Div(
            style={
                "backgroundColor": SURFACE,
                "borderBottom": f"1px solid {BORDER}",
                "padding": "0 32px",
                "display": "flex",
                "alignItems": "center",
                "justifyContent": "space-between",
                "height": "64px",
                "position": "sticky",
                "top": "0",
                "zIndex": "1000",
            },
            children=[
                html.Div([
                    html.Span("GLM Behavioral Analysis",
                              style={"fontWeight": 700, "fontSize": "1.1rem", "color": TXT}),
                    html.Span("  ·  Group Dynamics → Challenge Performance",
                              style={"color": TXT_MUTED, "fontSize": "0.85rem", "marginLeft": "8px"}),
                ]),
                html.Button(
                    "Run Analysis",
                    id="run-btn",
                    style={
                        "backgroundColor": ACCENT,
                        "color": "#0D1117",
                        "border": "none",
                        "borderRadius": "8px",
                        "padding": "8px 20px",
                        "fontWeight": 700,
                        "fontSize": "0.9rem",
                        "cursor": "pointer",
                        "fontFamily": "inherit",
                        "transition": "opacity 0.2s",
                    },
                ),
            ],
        ),

        # ── Status bar ────────────────────────────────────────────────────────
        html.Div(id="status-bar"),

        # ── Main content ──────────────────────────────────────────────────────
        dcc.Loading(
            type="circle",
            color=ACCENT,
            children=html.Div(id="main-content"),
        ),

        dcc.Store(id="results-store"),
        dcc.Store(id="obs-store"),
        dcc.Store(id="scores-store"),
        dcc.Store(id="summary-store"),
    ],
)


# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(
    Output("results-store", "data"),
    Output("obs-store",     "data"),
    Output("scores-store",  "data"),
    Output("summary-store", "data"),
    Output("status-bar",    "children"),
    Input("run-btn",        "n_clicks"),
    prevent_initial_call=False,
)
def run_and_store(_):
    try:
        results_df, obs, scores, summary_df, warns, sources = run_analysis()
        status = html.Div(
            style={
                "backgroundColor": "#0F2A1A",
                "borderBottom": f"1px solid #1A5C2E",
                "padding": "10px 32px",
                "display": "flex",
                "alignItems": "center",
                "gap": "12px",
                "fontSize": "0.85rem",
            },
            children=[
                html.Span("●", style={"color": SIG_CLR, "fontSize": "10px"}),
                html.Span("Analysis complete — ", style={"color": SIG_CLR, "fontWeight": 600}),
                html.Span(
                    f"{len(results_df)} results across {results_df['Challenge'].nunique()} challenges",
                    style={"color": TXT},
                ),
                html.Span("·", style={"color": BORDER}),
                html.Span(" · ".join(sources), style={"color": TXT_MUTED}),
                *([html.Span(f"⚠ {w}", style={"color": ORANGE}) for w in warns] if warns else []),
            ],
        )
        return (
            results_df.to_json(date_format="iso", orient="split"),
            obs.to_json(date_format="iso", orient="split"),
            scores.to_json(date_format="iso", orient="split"),
            summary_df.to_json(date_format="iso", orient="split"),
            status,
        )
    except Exception as e:
        status = html.Div(
            style={"backgroundColor": "#2A0F0F", "borderBottom": f"1px solid #5C1A1A",
                   "padding": "10px 32px", "color": NS_CLR, "fontSize": "0.85rem"},
            children=[html.Strong("Error: "), str(e)],
        )
        return None, None, None, None, status


@app.callback(
    Output("main-content", "children"),
    Input("results-store", "data"),
    Input("obs-store",     "data"),
    Input("scores-store",  "data"),
    Input("summary-store", "data"),
)
def render_dashboard(results_json, obs_json, scores_json, summary_json):
    if not results_json:
        return html.Div(
            style={"textAlign": "center", "paddingTop": "120px", "color": TXT_MUTED},
            children=[
                html.Div("◈", style={"fontSize": "48px", "color": BORDER, "marginBottom": "16px"}),
                html.H5("Click Run Analysis to fetch data and generate results.",
                        style={"color": TXT_MUTED, "fontWeight": 400}),
            ],
        )

    results_df = pd.read_json(io.StringIO(results_json), orient="split")
    obs        = pd.read_json(io.StringIO(obs_json),     orient="split")
    summary_df = pd.read_json(io.StringIO(summary_json), orient="split")

    challenges  = results_df["Challenge"].unique().tolist()
    n_sig       = int(results_df["Significant"].sum())
    total_tests = len(results_df)
    avg_r2      = round(summary_df["r2"].mean(), 3) if not summary_df.empty else "N/A"

    # ── KPI cards ─────────────────────────────────────────────────────────────
    def kpi(label, value, color, sub=""):
        return html.Div(
            style={
                "backgroundColor": SURFACE,
                "border": f"1px solid {BORDER}",
                "borderRadius": "12px",
                "padding": "20px 24px",
                "flex": "1",
            },
            children=[
                html.Div(label, style={
                    "fontSize": "0.7rem", "fontWeight": 600,
                    "letterSpacing": "0.08em", "textTransform": "uppercase",
                    "color": TXT_MUTED, "marginBottom": "8px",
                }),
                html.Div(str(value), style={
                    "fontSize": "2rem", "fontWeight": 700, "color": color, "lineHeight": 1,
                }),
                html.Div(sub, style={"fontSize": "0.75rem", "color": TXT_MUTED, "marginTop": "4px"}) if sub else None,
            ],
        )

    kpi_row = html.Div(
        style={"display": "flex", "gap": "16px", "marginBottom": "24px"},
        children=[
            kpi("Challenges Modeled",  len(challenges),             ACCENT),
            kpi("Significant Results", f"{n_sig} / {total_tests}",  SIG_CLR,  "p < 0.05"),
            kpi("Avg Model R²",        avg_r2,                      PURPLE,   "variance explained"),
            kpi("Groups Observed",     int(obs["Group_ID"].nunique()), ORANGE),
        ],
    )

    # ── Forest plot ───────────────────────────────────────────────────────────
    vars_order = ["Silence", "Exclusion", "Absence"]
    fig_forest = go.Figure()

    for ch in challenges:
        sub = results_df[results_df["Challenge"] == ch].set_index("Variable")
        for i, var in enumerate(vars_order):
            if var not in sub.index:
                continue
            row = sub.loc[var]
            clr = SIG_CLR if row["Significant"] else NS_CLR
            fig_forest.add_trace(go.Scatter(
                x=[row["CI Low"], row["Coefficient"], row["CI High"]],
                y=[f"{var} — {ch}"] * 3,
                mode="lines+markers",
                marker=dict(symbol=["line-ns", "circle", "line-ns"], size=[12, 10, 12], color=clr),
                line=dict(color=clr, width=2),
                name=ch, legendgroup=ch, showlegend=(i == 0),
                hovertemplate=(
                    f"<b>{ch} — {var}</b><br>"
                    f"β = {row['Coefficient']:.4f}<br>"
                    f"95% CI [{row['CI Low']:.4f}, {row['CI High']:.4f}]<br>"
                    f"p = {row['P-Value']:.4f}<br>"
                    f"{'✅ Significant' if row['Significant'] else '❌ Not significant'}"
                    "<extra></extra>"
                ),
            ))

    fig_forest.add_vline(x=0, line_dash="dot", line_color=BORDER, line_width=1.5)
    fig_forest.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Coefficient Forest Plot", font=dict(size=14, color=TXT), x=0),
        xaxis_title="Coefficient (effect on score fraction)",
        legend=dict(orientation="h", y=-0.18, bgcolor="rgba(0,0,0,0)", font=dict(color=TXT)),
        height=420,
    )

    # ── R² bar chart ──────────────────────────────────────────────────────────
    fig_r2 = go.Figure(go.Bar(
        x=summary_df["challenge"],
        y=summary_df["r2"],
        marker=dict(
            color=[COLORS_MAP.get(c, ACCENT) for c in summary_df["challenge"]],
            opacity=0.85,
            line=dict(width=0),
        ),
        text=[f"{v:.3f}" for v in summary_df["r2"]],
        textposition="outside",
        textfont=dict(color=TXT, size=12),
        hovertemplate="<b>%{x}</b><br>R² = %{y:.4f}<extra></extra>",
    ))
    fig_r2.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Model R² by Challenge", font=dict(size=14, color=TXT), x=0),
        yaxis_title="R²",
        yaxis_range=[0, min(1, summary_df["r2"].max() * 1.35 + 0.05)],
        showlegend=False,
        height=320,
    )

    # ── Observations over time ────────────────────────────────────────────────
    obs["Timestamp"] = pd.to_datetime(obs["Timestamp"], errors="coerce")
    obs_time = obs.groupby(obs["Timestamp"].dt.date).size().reset_index()
    obs_time.columns = ["Date", "Observations"]
    fig_time = go.Figure(go.Bar(
        x=obs_time["Date"], y=obs_time["Observations"],
        marker=dict(color=ACCENT, opacity=0.7, line=dict(width=0)),
        hovertemplate="<b>%{x}</b><br>%{y} observations<extra></extra>",
    ))
    fig_time.update_layout(
        **PLOT_LAYOUT,
        title=dict(text="Observations Over Time", font=dict(size=14, color=TXT), x=0),
        showlegend=False,
        height=280,
    )

    # ── Significance badge ────────────────────────────────────────────────────
    def sig_badge(sig):
        if sig:
            return html.Span("Significant", style={
                "backgroundColor": "#0F2A1A",
                "color": SIG_CLR,
                "border": f"1px solid #1A5C2E",
                "padding": "3px 12px",
                "borderRadius": "20px",
                "fontSize": "0.75rem",
                "fontWeight": 600,
                "letterSpacing": "0.03em",
            })
        return html.Span("Not Significant", style={
            "backgroundColor": "#2A0F0F",
            "color": NS_CLR,
            "border": f"1px solid #5C1A1A",
            "padding": "3px 12px",
            "borderRadius": "20px",
            "fontSize": "0.75rem",
            "fontWeight": 600,
        })

    # ── Per-challenge tabs ────────────────────────────────────────────────────
    challenge_tabs = []
    for ch in challenges:
        ch_df = results_df[results_df["Challenge"] == ch]
        sm    = summary_df[summary_df["challenge"] == ch]
        r2    = sm.iloc[0]["r2"]           if not sm.empty else "N/A"
        n     = sm.iloc[0]["n"]            if not sm.empty else "?"
        ws    = sm.iloc[0]["window_start"] if not sm.empty else "—"
        we    = sm.iloc[0]["window_end"]   if not sm.empty else "—"
        n_obs = sm.iloc[0]["n_obs"]        if not sm.empty else "?"
        ch_clr = COLORS_MAP.get(ch, ACCENT)

        meta_bar = html.Div(
            style={
                "backgroundColor": SURFACE2,
                "border": f"1px solid {BORDER}",
                "borderRadius": "10px",
                "padding": "12px 18px",
                "marginBottom": "16px",
                "display": "flex",
                "gap": "24px",
                "flexWrap": "wrap",
                "alignItems": "center",
                "fontSize": "0.85rem",
            },
            children=[
                html.Span([
                    html.Span("R²  ", style={"color": TXT_MUTED}),
                    html.Span(str(r2), style={"color": ch_clr, "fontWeight": 700, "fontSize": "1rem"}),
                ]),
                html.Span("│", style={"color": BORDER}),
                html.Span([
                    html.Span("N  ", style={"color": TXT_MUTED}),
                    html.Span(f"{n} groups", style={"color": TXT, "fontWeight": 600}),
                ]),
                html.Span("│", style={"color": BORDER}),
                html.Span([
                    html.Span("Data window  ", style={"color": TXT_MUTED}),
                    html.Span(f"{ws} → {we}", style={"color": TXT, "fontWeight": 600}),
                    html.Span(f"  ({n_obs} obs)", style={"color": TXT_MUTED}),
                ]),
            ],
        )

        var_cards = []
        for _, row in ch_df.iterrows():
            is_sig = row["Significant"]
            left_border = f"3px solid {SIG_CLR if is_sig else BORDER}"

            var_cards.append(html.Div(
                style={
                    "backgroundColor": SURFACE,
                    "border": f"1px solid {BORDER}",
                    "borderLeft": left_border,
                    "borderRadius": "10px",
                    "marginBottom": "12px",
                    "overflow": "hidden",
                },
                children=[
                    # Card header
                    html.Div(
                        style={
                            "backgroundColor": SURFACE2,
                            "padding": "12px 18px",
                            "display": "flex",
                            "justifyContent": "space-between",
                            "alignItems": "center",
                            "borderBottom": f"1px solid {BORDER}",
                        },
                        children=[
                            html.Span(row["Variable"], style={
                                "fontWeight": 700, "fontSize": "1rem", "color": TXT,
                            }),
                            sig_badge(is_sig),
                        ],
                    ),
                    # Card body
                    html.Div(
                        style={"padding": "16px 18px", "display": "flex", "gap": "24px", "flexWrap": "wrap"},
                        children=[
                            # Stats column
                            html.Div(
                                style={"minWidth": "200px"},
                                children=[
                                    stat_row("β", f"{row['Coefficient']:.6f}"),
                                    stat_row("SE", f"{row['Std Error']:.6f}"),
                                    stat_row("95% CI", f"[{row['CI Low']:.4f}, {row['CI High']:.4f}]"),
                                    stat_row("p-value", f"{row['P-Value']:.4f}",
                                             color=SIG_CLR if is_sig else NS_CLR),
                                ],
                            ),
                            # Interpretation column
                            html.Div(
                                style={"flex": 1, "minWidth": "240px",
                                       "borderLeft": f"1px solid {BORDER}", "paddingLeft": "24px"},
                                children=[
                                    html.P(row["Per-Unit Impact"],
                                           style={"color": TXT_MUTED, "fontSize": "0.85rem",
                                                  "marginBottom": "6px"}),
                                    html.P(row["Logic"],
                                           style={"color": TXT, "fontSize": "0.85rem",
                                                  "marginBottom": "6px"}) if row["Logic"] else None,
                                    html.P(row["Impact Example"],
                                           style={"color": TXT_MUTED, "fontSize": "0.82rem",
                                                  "fontStyle": "italic", "marginBottom": 0}) if row["Impact Example"] else None,
                                ],
                            ),
                        ],
                    ),
                ],
            ))

        challenge_tabs.append(dbc.Tab(
            html.Div([meta_bar] + var_cards, style={"paddingTop": "16px"}),
            label=ch,
            tab_id=ch,
        ))

    results_section = html.Div(
        style={
            "backgroundColor": SURFACE,
            "border": f"1px solid {BORDER}",
            "borderRadius": "12px",
            "overflow": "hidden",
        },
        children=[
            dbc.Tabs(
                challenge_tabs,
                active_tab=challenges[0] if challenges else None,
                style={"padding": "0 16px", "backgroundColor": SURFACE2},
            ),
            html.Div(id="_tab_content_wrapper",
                     style={"padding": "0 16px 16px"}),
        ],
    )

    # Re-wrap tabs properly
    results_section = dbc.Card(
        dbc.CardBody(
            dbc.Tabs(challenge_tabs, active_tab=challenges[0] if challenges else None),
            style={"padding": "16px"},
        ),
        style={"backgroundColor": SURFACE, "border": f"1px solid {BORDER}", "borderRadius": "12px"},
    )

    return html.Div(
        style={"padding": "28px 32px"},
        children=[

            kpi_row,

            # Charts
            html.Div(
                style={"display": "flex", "gap": "16px", "marginBottom": "24px", "alignItems": "flex-start"},
                children=[
                    # Forest plot (wider)
                    html.Div(
                        style={"flex": 2, "backgroundColor": SURFACE, "border": f"1px solid {BORDER}",
                               "borderRadius": "12px", "padding": "8px"},
                        children=[dcc.Graph(figure=fig_forest, config={"displayModeBar": False})],
                    ),
                    # R² + timeline stacked
                    html.Div(
                        style={"flex": 1, "display": "flex", "flexDirection": "column", "gap": "16px"},
                        children=[
                            html.Div(
                                style={"backgroundColor": SURFACE, "border": f"1px solid {BORDER}",
                                       "borderRadius": "12px", "padding": "8px"},
                                children=[dcc.Graph(figure=fig_r2, config={"displayModeBar": False})],
                            ),
                            html.Div(
                                style={"backgroundColor": SURFACE, "border": f"1px solid {BORDER}",
                                       "borderRadius": "12px", "padding": "8px"},
                                children=[dcc.Graph(figure=fig_time, config={"displayModeBar": False})],
                            ),
                        ],
                    ),
                ],
            ),

            # Results tabs
            html.Div("Results by Challenge", style={
                "fontSize": "0.75rem", "fontWeight": 600, "letterSpacing": "0.08em",
                "textTransform": "uppercase", "color": TXT_MUTED, "marginBottom": "12px",
            }),
            results_section,

        ],
    )


# ── Stat row helper ───────────────────────────────────────────────────────────
def stat_row(label, value, color=None):
    return html.Div(
        style={"display": "flex", "gap": "8px", "marginBottom": "6px", "fontSize": "0.85rem"},
        children=[
            html.Span(label, style={"color": TXT_MUTED, "minWidth": "60px"}),
            html.Span(value, style={"color": color or TXT, "fontWeight": 600, "fontFamily": "monospace"}),
        ],
    )


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n  GLM Analysis Dashboard — Dark Mode")
    print("  Open http://127.0.0.1:8050 in your browser\n")
    app.run(debug=False, port=8050)
