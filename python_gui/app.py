# app.py
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Tuple

from dash import Dash, dcc, html, dash_table, Input, Output, State
import dash
import plotly.graph_objs as go

# ------------------------------
# Helpers
# ------------------------------

def to_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return 0.0

def make_vector_data(d: int, init: List[float] | None = None) -> List[Dict[str, Any]]:
    if init is None:
        init = [0.0] * d
    return [{"v": to_float(init[i]) if i < len(init) else 0.0} for i in range(d)]

def vector_from_data(data: List[Dict[str, Any]]) -> List[float]:
    return [to_float(row.get("v", 0.0)) for row in (data or [])]

def matrix_columns(d: int) -> List[Dict[str, Any]]:
    # keep columns compact
    return [{"name": f"c{j}", "id": f"c{j}", "type": "numeric"} for j in range(d)]

def make_matrix_data(d: int, init: List[List[float]] | None = None) -> List[Dict[str, Any]]:
    rows = []
    for i in range(d):
        row_values = init[i] if (init is not None and i < len(init)) else [0.0] * d
        row = {f"c{j}": to_float(row_values[j]) if j < len(row_values) else 0.0 for j in range(d)}
        rows.append(row)
    return rows

def matrix_from_data(data: List[Dict[str, Any]], d: int) -> List[List[float]]:
    out = []
    for i in range(d):
        row = data[i] if i < len(data) else {}
        out.append([to_float(row.get(f"c{j}", 0.0)) for j in range(d)])
    return out

def make_tensor3(d: int, init: List[List[List[float]]] | None = None) -> List[List[List[float]]]:
    if init is None:
        return [[[0.0 for _ in range(d)] for _ in range(d)] for _ in range(d)]
    T = []
    for i in range(d):
        plane = []
        Mi = init[i] if (i < len(init) and isinstance(init[i], list)) else []
        for r in range(d):
            row = Mi[r] if (r < len(Mi) and isinstance(Mi[r], list)) else []
            plane.append([to_float(row[c]) if c < len(row) else 0.0 for c in range(d)])
        T.append(plane)
    return T

def load_results_json(root: Path) -> Tuple[
    List[Tuple[float, float]], List[Tuple[float, float]], List[Tuple[float, float]], str
]:
    """
    Reads src/results.json (preferred) or src/sample_results.json (fallback) from project root.
    Returns:
      - list of (time_to_mat, zcb_price) sorted by time
      - list of (time_to_mat, put_price) sorted by time
      - list of (time_to_mat, call_price) sorted by time
      - status message
    """
    primary = root / "src/results.json"
    fallback = root / "src/sample_results.json"

    path = primary if primary.exists() else fallback
    if not path.exists():
        return [], [], [], f"No results found: {primary} missing and {fallback} missing."

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        return [], [], [], f"Failed to parse {path.name}: {e}"

    zcb_points: List[Tuple[float, float]] = []
    put_points: List[Tuple[float, float]] = []
    call_points: List[Tuple[float, float]] = []

    for k, v in data.items():
        try:
            if k.startswith("put_"):
                t = float(k.split("_", 1)[1])
                put_points.append((t, float(v)))
            elif k.startswith("call_"):
                t = float(k.split("_", 1)[1])
                call_points.append((t, float(v)))
            else:
                # assume zero coupon price at maturity k
                t = float(k)
                zcb_points.append((t, float(v)))
        except Exception:
            # ignore non-numeric keys
            continue

    zcb_points.sort(key=lambda x: x[0])
    put_points.sort(key=lambda x: x[0])
    call_points.sort(key=lambda x: x[0])

    used = path.name
    if used == fallback.name and not primary.exists():
        msg = f"Loaded sample results from {path}"
    else:
        msg = f"Loaded results from {path}"
    return zcb_points, put_points, call_points, msg

def build_yield_curve_figure(zcb_points: List[Tuple[float, float]]) -> go.Figure:
    fig = go.Figure()
    if zcb_points:
        ts = [t for t, _ in zcb_points]
        ps = [p for _, p in zcb_points]
        import math
        y_ts = []
        y_vals = []
        for t, p in zcb_points:
            if t > 0 and p > 0:
                y_ts.append(t)
                y_vals.append(-math.log(p) / t)
        fig.add_trace(go.Scatter(x=ts, y=ps, mode="lines+markers", name="ZCB Price"))
        if y_ts:
            fig.add_trace(go.Scatter(x=y_ts, y=y_vals, mode="lines+markers", name="Zero Yield"))
        fig.update_layout(
            title="ZCB Prices and Zero-Coupon Yield Curve",
            xaxis_title="Time to Maturity",
            yaxis_title="Price / Yield",
            hovermode="x unified",
            legend=dict(x=0.02, y=0.98),
        )
    else:
        fig.update_layout(title="No results to display yet")
    return fig

# ------------------------------
# App & Layout
# ------------------------------

DEFAULT_PATH = "params.json"

app = Dash(__name__)
app.title = "AffineTSM Parameters"

# Inject MathJax v3
app.index_string = """
<!DOCTYPE html>
<html>
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
        <script>
          window.MathJax = {
            tex: {inlineMath: [['$', '$'], ['\\\\(', '\\\\)']]},
            svg: {fontCache: 'global'}
          };
        </script>
        <script id="MathJax-script" async
          src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js"></script>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""

default_d = 2

def compact_table_style(max_width_px=420):
    return {
        "style_table": {"width": "100%", "maxWidth": f"{max_width_px}px", "overflowX": "auto"},
        "style_cell": {
            "textAlign": "right", "padding": "4px",
            "minWidth": "54px", "width": "54px", "maxWidth": "72px",
        },
    }

def make_layout(d: int) -> html.Div:
    k_table_style = compact_table_style(420)
    h_table_style = compact_table_style(520)

    inputs_pane = html.Div(
        style={
            "width": "560px", "maxWidth": "560px",
            "paddingRight": "16px", "borderRight": "1px solid #ddd",
        },
        children=[
            # Top controls: dimension, load/save
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "repeat(3, minmax(120px, 1fr))", "gap": "10px", "alignItems": "end"},
                children=[
                    html.Div([
                        dcc.Markdown("**Dimension** $d$"),
                        dcc.Input(id="dim", type="number", min=1, step=1, value=d, debounce=True,
                                  style={"width": "140px"}),
                    ]),
                    html.Button("Load JSON", id="btn-load", n_clicks=0, style={"width": "140px", "height": "34px"}),         
                    html.Button("Save JSON", id="btn-save", n_clicks=0, style={"width": "140px", "height": "34px"}),
                ]
            ),

            html.Hr(style={"margin": "10px 0"}),

            dcc.Markdown("### Current value of the process ($X_t$)"),
            dash_table.DataTable(
                id="table-x_t",
                columns=[{"name": "v", "id": "v", "type": "numeric"}],
                data=make_vector_data(d),
                editable=True,
                **k_table_style,
            ),

            html.Div(
                style={"display": "grid", "gridTemplateColumns": "160px 1fr", "gap": "12px",
                       "alignItems": "start", "marginTop": "10px"},
                children=[
                    html.Div([
                        dcc.Markdown("### Option strike $K$\n(scalar)"),
                        dcc.Input(id="strike", type="number", value=0.5, step="any", style={"width": "140px"}),
                    ]),
                    html.Div([
                        dcc.Markdown("### Time to mat. for ZCB in option $\delta$\n(scalar)"),
                        dcc.Input(id="delta", type="number", value=1, step="any", style={"width": "140px"}),
                    ]),
                ]
            ),

            dcc.Markdown("### $\\mu_z$ (Vector, length $d$)"),
            dash_table.DataTable(
                id="table-mu_z",
                columns=[{"name": "v", "id": "v", "type": "numeric"}],
                data=make_vector_data(d),
                editable=True,
                **k_table_style,
            ),

            dcc.Markdown("### $\\Sigma_z$ (Vector, length $d$)"),
            dash_table.DataTable(
                id="table-sigma_z",
                columns=[{"name": "v", "id": "v", "type": "numeric"}],
                data=make_vector_data(d),
                editable=True,
                **k_table_style,
            ),

            html.Div(
                style={"display": "grid", "gridTemplateColumns": "160px 1fr", "gap": "12px",
                       "alignItems": "start", "marginTop": "10px"},
                children=[
                    html.Div([
                        dcc.Markdown("### $\\ell_0$ (scalar)"),
                        dcc.Input(id="ell0", type="number", value=0.0, step="any", style={"width": "140px"}),
                    ]),
                    html.Div([
                        dcc.Markdown("### $\\ell_1$ (Vector, length $d$)"),
                        dash_table.DataTable(
                            id="table-ell1",
                            columns=[{"name": "v", "id": "v", "type": "numeric"}],
                            data=make_vector_data(d),
                            editable=True,
                            **k_table_style,
                        ),
                    ]),
                ]
            ),

            dcc.Markdown("### $K_0$ (Vector, length $d$)"),
            dash_table.DataTable(
                id="table-K0",
                columns=[{"name": "v", "id": "v", "type": "numeric"}],
                data=make_vector_data(d),
                editable=True,
                **k_table_style,
            ),

            dcc.Markdown("### $K_1$ (Matrix $d\\times d$)"),
            dash_table.DataTable(
                id="table-K1",
                columns=matrix_columns(d),
                data=make_matrix_data(d),
                editable=True,
                **h_table_style,
            ),

            # ρ0 and ρ1 side by side
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "160px 1fr", "gap": "12px",
                       "alignItems": "start", "marginTop": "10px"},
                children=[
                    html.Div([
                        dcc.Markdown("### $\\rho_0$ (scalar)"),
                        dcc.Input(id="rho0", type="number", value=0.0, step="any", style={"width": "140px"}),
                    ]),
                    html.Div([
                        dcc.Markdown("### $\\rho_1$ (Vector, length $d$)"),
                        dash_table.DataTable(
                            id="table-rho1",
                            columns=[{"name": "v", "id": "v", "type": "numeric"}],
                            data=make_vector_data(d),
                            editable=True,
                            **k_table_style,
                        ),
                    ]),
                ]
            ),

            dcc.Markdown("### $H_0$ (Matrix $d\\times d$)"),
            dash_table.DataTable(
                id="table-H0",
                columns=matrix_columns(d),
                data=make_matrix_data(d),
                editable=True,
                **h_table_style,
            ),

            dcc.Markdown("### $H_1$ (Tensor3 $d\\times d\\times d$)"),
            html.Div(
                style={"display": "grid", "gridTemplateColumns": "1fr 160px", "gap": "8px", "alignItems": "center"},
                children=[
                    html.Div([
                        dcc.Markdown("Plane index $i$ (select $H_1[i]$ to edit)"),
                        dcc.Slider(id="h1-plane-index", min=0, max=d-1, step=1, value=0,
                                   marks={i: str(i) for i in range(d)}),
                    ]),
                    dcc.Markdown(id="h1-plane-label", children="Editing $H_1[0]$"),
                ]
            ),
            dash_table.DataTable(
                id="table-H1-plane",
                columns=matrix_columns(d),
                data=make_matrix_data(d),
                editable=True,
                **h_table_style,
            ),

            # stores
            dcc.Store(id="store-H1", data=make_tensor3(d)),
            dcc.Store(id="store-status", data={"msg": ""}),
        ]
    )

    results_pane = html.Div(
        style={"flex": "1", "paddingLeft": "16px"},
        children=[
            dcc.Markdown("## Results"),
            html.Div(
                style={"display": "flex", "gap": "12px", "alignItems": "center"},
                children=[
                    html.Button("Run & Load Results", id="btn-run-app", n_clicks=0, style={"height": "36px"}),
                    html.Span("(Per-maturity option prices below)", style={"fontStyle": "italic"}),
                ]
            ),
            html.Div(style={"height": "8px"}),
            dash_table.DataTable(
                id="table-zcb",
                columns=[{"name": "Time to Maturity", "id": "t"},
                         {"name": "ZCB Price", "id": "p"}],
                data=[],
                style_table={"maxWidth": "740px", "overflowX": "auto"},
                style_cell={"textAlign": "right", "padding": "4px", "minWidth": "120px"},
            ),
            html.Div(style={"height": "12px"}),
            dcc.Graph(id="yield-curve", figure=go.Figure()),
            html.Div(style={"height": "12px"}),
            dash_table.DataTable(
                id="table-options",
                columns=[{"name": "Time to Maturity", "id": "t"},
                         {"name": "Put Price", "id": "put"},
                         {"name": "Call Price", "id": "call"}],
                data=[],
                style_table={"maxWidth": "740px", "overflowX": "auto"},
                style_cell={"textAlign": "right", "padding": "4px", "minWidth": "140px"},
            ),
            html.Pre(id="status",
                     style={"whiteSpace": "pre-wrap", "background": "#f6f8fa",
                            "padding": "8px", "borderRadius": "6px", "maxWidth": "740px", "marginTop": "12px"}),
        ]
    )

    # Page wrapper with Notation + two-column layout
    return html.Div(
        style={"maxWidth": "1200px", "margin": "0 auto",
               "fontFamily": "system-ui, -apple-system, Segoe UI, Roboto, sans-serif"},
        children=[
            html.H1("Term Structure and ZCB options with Affine Processes"),
            html.H2("By Jens August Strøm"),

            # Notation explanation (top, spans full width)
            html.Div([
                dcc.Markdown(
r"""
### Notation

We follow the notation from Duffie, Pan and Singleton (2000) and we indeed use the generalized Gil-Pelaez formula (Proposition 2) from their paper to value the options. We only consider the time homogenous case here.

Let $X_t$ be a multi-factor affine process with jumps:
$$
X_t = \mu(X_t)\,\mathrm{d}t + \sigma(X_t)\,\mathrm{d}W_t + \mathrm{d}J_t 
$$
And the short rate:
$$
R(X_t)=\rho_0+\rho_1\cdot X_t,\quad \rho_0\in\mathbb{R},\; \rho_1\in\mathbb{R}^d
$$

Where:
$$
\mu(X_t) = K_0 + K_1 X_t, \quad K_0 \in \mathbb{R}^d,\; K_1 \in \mathbb{R}^{d\times d}
$$

And the covariance satisfies
$$
\sigma(X_t)\sigma(X_t)^T=H_0+H_1X_t,\quad H_0\in \mathbb{R}^{d\times d},\; H_1\in \mathbb{R}^{d\times d\times d}
$$

$J_t$ is a compound Poisson process with stochastic intensity:
$$
J_t=\sum_i^{N_t} Z_i
$$

The jump size $Z_i$'s are iid. multivariate Gaussian with mean $\mu_Z$ and covariance $\Sigma_Z$ and $N_t$ is an integer-valued counting process with stochastic intensity:
$$
\Lambda(X_t)=\ell_0+\ell_1\cdot X_t,\quad \ell_0 \in \mathbb{R},\; \ell_1 \in \mathbb{R}^{d}
$$

The options we are valuing are ZCB puts and calls given by the price (here for a put):
$$
E_t^Q(\left(K-P(T,T+ \delta)\right)^+)
$$
""".strip()
                )
            ], style={"marginBottom": "8px"}),

            # Two-column: inputs (left) + results (right, with divider)
            html.Div(
                style={"display": "flex", "alignItems": "flex-start", "gap": "16px"},
                children=[inputs_pane, results_pane]
            ),

            # hidden trigger for MathJax refresh
            html.Div(id="mathjax-refresh", style={"display": "none"}),

            # Fire once after page load so static LaTeX is typeset
            dcc.Interval(id="mathjax-init", interval=200, n_intervals=0, max_intervals=1),

            # NEW: fire once on boot to try loading results.json/sample_results.json without running anything
            dcc.Interval(id="boot-load", interval=250, n_intervals=0, max_intervals=1),
        ]
    )

app.layout = make_layout(default_d)

# ------------------------------
# Callbacks (server-side)
# ------------------------------

# Return count matches outputs (16)
@app.callback(
    Output("table-K0", "data"),
    Output("table-rho1", "data"),
    Output("table-K1", "columns"),
    Output("table-K1", "data"),
    Output("table-H0", "columns"),
    Output("table-H0", "data"),
    Output("h1-plane-index", "max"),
    Output("h1-plane-index", "marks"),
    Output("h1-plane-index", "value"),
    Output("table-H1-plane", "columns"),
    Output("table-H1-plane", "data"),
    Output("store-H1", "data"),
    Output("table-sigma_z", "columns"),
    Output("table-mu_z", "data"),
    Output("table-ell1", "data"),
    Output("table-x_t", "data"),
    Input("dim", "value"),
    prevent_initial_call=True,
)
def on_dim_change(d):
    try:
        d = int(d)
        if d < 1:
            d = 1
    except Exception:
        d = 1
    cols = matrix_columns(d)
    zero_vec = make_vector_data(d)
    zero_mat = make_matrix_data(d)
    zero_tensor = make_tensor3(d)
    vec_cols = [{"name": "v", "id": "v", "type": "numeric"}]
    return (
        zero_vec,                 # table-K0.data
        zero_vec,                 # table-rho1.data
        cols, zero_mat,           # table-K1
        cols, zero_mat,           # table-H0
        d - 1, {i: str(i) for i in range(d)}, 0,  # slider
        cols, zero_mat,           # table-H1-plane
        zero_tensor,              # store-H1.data
        vec_cols,                 # table-sigma_z.columns
        zero_vec,                 # table-mu_z.data
        zero_vec,                 # table-ell1.data
        zero_vec,                 # table-x_t.data
    )

@app.callback(
    Output("store-H1", "data", allow_duplicate=True),
    Input("table-H1-plane", "data"),
    State("store-H1", "data"),
    State("h1-plane-index", "value"),
    State("dim", "value"),
    prevent_initial_call=True,
)
def on_edit_h1_plane(plane_data, T, idx, d):
    d = int(d) if d else default_d
    idx = int(idx) if idx else 0
    matrix = matrix_from_data(plane_data or [], d)
    T[idx] = matrix
    return T

@app.callback(
    Output("table-H1-plane", "data", allow_duplicate=True),
    Output("h1-plane-label", "children"),
    Input("h1-plane-index", "value"),
    State("store-H1", "data"),
    State("dim", "value"),
    prevent_initial_call=True,
)
def on_plane_idx_change(idx, T, d):
    d = int(d) if d else default_d
    idx = int(idx) if idx else 0
    plane = T[idx] if (T and 0 <= idx < len(T)) else [[0.0]*d for _ in range(d)]
    return make_matrix_data(d, plane), f"Editing $H_1[{idx}]$"

# Save: args order matches State; vectors treated properly.
@app.callback(
    Output("store-status", "data", allow_duplicate=True),
    Input("btn-save", "n_clicks"),
    State("table-K0", "data"),
    State("table-rho1", "data"),
    State("table-K1", "data"),
    State("table-H0", "data"),
    State("store-H1", "data"),
    State("table-mu_z", "data"),
    State("table-sigma_z", "data"),
    State("table-ell1", "data"),
    State("table-x_t", "data"),
    State("ell0", "value"),
    State("dim", "value"),
    State("rho0", "value"),
    State("strike", "value"),
    State("delta", "value"),
    prevent_initial_call=True,
)
def on_save(n_clicks, k0_data, rho1_data, k1_data, h0_data, H1,
            mu_z_data, sigma_z_data, ell1_data, x_t_data,
            ell0, d, rho0, strike, delta):
    if not n_clicks:
        raise dash.exceptions.PreventUpdate
    try:
        d = int(d) if d else 1
        payload = {
            "K0": vector_from_data(k0_data),
            "K1": matrix_from_data(k1_data, d),
            "H0": matrix_from_data(h0_data, d),
            "H1": make_tensor3(d, H1),
            "rho0": to_float(rho0),
            "rho1": vector_from_data(rho1_data),
            "ell0": to_float(ell0),
            "ell1": vector_from_data(ell1_data),
            "mu_z": vector_from_data(mu_z_data),
            "sigma_z": vector_from_data(sigma_z_data),
            "strike": to_float(strike),
            "delta": to_float(delta),
            "x_t": vector_from_data(x_t_data),
        }
        with open(DEFAULT_PATH, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return {"msg": f"Saved parameters to {DEFAULT_PATH}"}
    except Exception as e:
        return {"msg": f"Save failed: {e}"}

# Load: return order aligned; vectors constructed properly.
@app.callback(
    Output("dim", "value"),
    Output("rho0", "value"),
    Output("ell0", "value"),
    Output("strike", "value"),
    Output("delta", "value"),
    Output("table-mu_z", "data", allow_duplicate=True),
    Output("table-x_t", "data", allow_duplicate=True),
    Output("table-ell1", "data", allow_duplicate=True),
    Output("table-K0", "data", allow_duplicate=True),
    Output("table-rho1", "data", allow_duplicate=True),
    Output("table-K1", "columns", allow_duplicate=True),
    Output("table-K1", "data", allow_duplicate=True),
    Output("table-sigma_z", "columns", allow_duplicate=True),
    Output("table-sigma_z", "data", allow_duplicate=True),
    Output("table-H0", "columns", allow_duplicate=True),
    Output("table-H0", "data", allow_duplicate=True),
    Output("h1-plane-index", "max", allow_duplicate=True),
    Output("h1-plane-index", "marks", allow_duplicate=True),
    Output("h1-plane-index", "value", allow_duplicate=True),
    Output("table-H1-plane", "columns", allow_duplicate=True),
    Output("table-H1-plane", "data", allow_duplicate=True),
    Output("store-H1", "data", allow_duplicate=True),
    Output("store-status", "data", allow_duplicate=True),
    Input("btn-load", "n_clicks"),
    prevent_initial_call=True,
)
def on_load(n_clicks):
    if not n_clicks:
        raise dash.exceptions.PreventUpdate
    with open(DEFAULT_PATH, "r", encoding="utf-8") as f:
        j = json.load(f)

    K0, K1, H0, H1 = j["K0"], j["K1"], j["H0"], j["H1"]
    rho0, rho1 = j["rho0"], j["rho1"]
    ell0, ell1 = j["ell0"], j["ell1"]
    strike, delta = j["strike"], j["delta"]
    mu_z, sigma_z = j["mu_z"], j["sigma_z"]
    x_t = j["x_t"]

    d = int(len(K0))
    cols = matrix_columns(d)
    plane0 = H1[0] if H1 else [[0.0]*d for _ in range(d)]
    vec_cols = [{"name": "v", "id": "v", "type": "numeric"}]

    return (
        d, to_float(rho0), to_float(ell0), to_float(strike), to_float(delta),
        make_vector_data(d, mu_z),
        make_vector_data(d, x_t),
        make_vector_data(d, ell1),
        make_vector_data(d, K0),
        make_vector_data(d, rho1),
        cols, make_matrix_data(d, K1),
        vec_cols, make_vector_data(d, sigma_z),
        cols, make_matrix_data(d, H0),
        d-1, {i: str(i) for i in range(d)}, 0,
        cols, make_matrix_data(d, plane0),
        make_tensor3(d, H1),
        {"msg": f"Loaded parameters from {DEFAULT_PATH}"},
    )

# --- NEW on-boot loader: if results exist, show them immediately (no run) ---
@app.callback(
    Output("table-zcb", "data", allow_duplicate=True),
    Output("yield-curve", "figure", allow_duplicate=True),
    Output("table-options", "data", allow_duplicate=True),
    Output("store-status", "data", allow_duplicate=True),
    Input("boot-load", "n_intervals"),
    prevent_initial_call=True,
)
def on_boot_load(_n):
    try:
        here = Path(__file__).resolve().parent
        root = here.parent  # one level above this python file

        zcb_points, put_points, call_points, load_msg = load_results_json(root)

        table_zcb = [{"t": t, "p": p} for t, p in zcb_points]

        puts = dict(put_points)
        # Something is wrong with the integral calc in c++ right now
        for i in puts:
            if puts[i] < 0:
                puts[i] = 0
        calls = dict(call_points)
        maturities = sorted(set([t for t, _ in zcb_points]) | set(puts.keys()) | set(calls.keys()))
        table_opts = [{"t": t, "put": puts.get(t, None), "call": calls.get(t, None)} for t in maturities]

        fig = build_yield_curve_figure(zcb_points)

        return (
            table_zcb,
            fig,
            table_opts,
            {"msg": load_msg},
        )
    except Exception as e:
        return ([], go.Figure().update_layout(title="Error"),
                "Put prices: —", "Call prices: —", [],
                {"msg": f"Boot load failed: {e}"})

# --- Run external executable ("app") one level above this file, then load & display results ---
@app.callback(
    Output("store-status", "data", allow_duplicate=True),
    Output("table-zcb", "data", allow_duplicate=True),
    Output("yield-curve", "figure", allow_duplicate=True),
    Output("table-options", "data", allow_duplicate=True),
    Input("btn-run-app", "n_clicks"),
    prevent_initial_call=True,
)
def on_run_and_load(n_clicks):
    if not n_clicks:
        raise dash.exceptions.PreventUpdate
    try:
        here = Path(__file__).resolve().parent
        root = here.parent  # one level above this python file

        candidate = root / ("app.exe" if os.name == "nt" else "app")
        if candidate.exists():
            cmd = [str(candidate)]
        else:
            cmd = ["app"]

        # Run executable and wait for completion (so src/results.json is updated)
        completed = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
        run_msg = f"Ran '{cmd[0]}' with return code {completed.returncode}."
        if completed.stderr:
            run_msg += f" Stderr: {completed.stderr.strip()[:240]}"

        # Load results (src/results.json preferred, fallback to src/sample_results.json)
        zcb_points, put_points, call_points, load_msg = load_results_json(root)

        # Build ZCB table
        table_zcb = [{"t": t, "p": p} for t, p in zcb_points]

        # Build options table
        puts = dict(put_points)
        calls = dict(call_points)
        maturities = sorted(set([t for t, _ in zcb_points]) | set(puts.keys()) | set(calls.keys()))
        table_opts = [{"t": t, "put": puts.get(t, None), "call": calls.get(t, None)} for t in maturities]

        # Figure
        fig = build_yield_curve_figure(zcb_points)

        return (
            {"msg": f"{run_msg} {load_msg}"},
            table_zcb,
            fig,
            "Put prices: see table below",
            "Call prices: see table below",
            table_opts
        )
    except Exception as e:
        empty_fig = go.Figure().update_layout(title="Error")
        return ({"msg": f"Failed to run and load results: {e}"},
                [],
                empty_fig,
                "Put prices: —",
                "Call prices: —",
                [])

@app.callback(
    Output("status", "children"),
    Input("store-status", "data"),
)
def show_status(data):
    if not data:
        return ""
    return data.get("msg", "")

# ------------------------------
# Client-side callback: re-typeset MathJax after updates
# ------------------------------
app.clientside_callback(
    """
    function(initTick, statusText, planeLabel, dimVal) {
        if (window.MathJax && MathJax.typesetPromise) {
            MathJax.typesetPromise();
        }
        return "";
    }
    """,
    Output("mathjax-refresh", "children"),
    Input("mathjax-init", "n_intervals"),
    Input("status", "children"),
    Input("h1-plane-label", "children"),
    Input("dim", "value"),
)

if __name__ == "__main__":
    app.run(debug=True)
