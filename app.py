import dash
from dash import dcc, html, Input, Output, State, ctx, clientside_callback
import plotly.graph_objects as go
import psutil
import GPUtil
import time
import pandas as pd
from collections import deque
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib
import os
import math

# ─────────────────────────────────────────────
#  1. GLOBAL STATE
# ─────────────────────────────────────────────
DATA_BUFFER            = deque(maxlen=480)
TRAIN_BUFFER           = deque(maxlen=120)
VALIDATION_BUFFER      = deque(maxlen=60)
CPU_BUFFER             = deque(maxlen=5)
SCORE_BUFFER           = deque(maxlen=8)
CALIBRATION_SAMPLES    = 120
VALIDATION_SAMPLES     = 60
DEFAULT_CONTAMINATION  = 0.02
DEFAULT_TREES          = 200
ANOMALY_CONFIRMATION   = 5
ANOMALY_EVIDENCE_DECAY = 1.0
BASELINE_SCORE_MARGIN  = 0.015
CALIBRATION_WARMUP_SAMPLES = 15
SCORE_SMOOTH_WINDOW    = 8
ROLLING_MODEL_WINDOW   = 10
LONG_ROLLING_MODEL_WINDOW = 30
MIN_CPU_DISPLAY        = 1.0
MODEL_SCHEMA_VERSION   = 17

IF_MODEL    = IsolationForest(contamination="auto",
                              n_estimators=DEFAULT_TREES,
                              random_state=42)  # max_samples set dynamically at fit time
SCALER      = StandardScaler()
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = os.path.join(BASE_DIR, "if_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")

STATE = {
    "is_calibrated": False, "phase": "idle",
    "calib_count": 0, "valid_count": 0, "warmup_count": 0,
    "alert_cooldown": 0, "consecutive_anomalies": 0,
    "anomaly_evidence": 0.0,
    "score_threshold": None, "train_score_threshold": None,
    "last_score": None, "last_smoothed_score": None, "model_profile": None,
    "prev_net":  psutil.net_io_counters(),
    "prev_disk": psutil.disk_io_counters(),
    "prev_time": time.time(),
    "prev_cpu":  0.0,        # for CPU_Delta computation
    "prev_net_total": 0.0,   # for Net_Delta computation
    "is_running": False,
}

# Split Net and Disk I/O into directional features; add ratio and delta signals.
# GPU_% is retained for backwards-compat with the saved model but excluded from
# the live feature vector used for anomaly detection (see DETECT_FEATURES below).
FEATURES = [
    "CPU_%", "RAM_%", "GPU_%",
    "Net_RX_KB", "Net_TX_KB",           # directional net I/O (split from Net_Total_KB)
    "Disk_Read_KB", "Disk_Write_KB",    # directional disk I/O (split from Disk_IO_KB)
    "Net_Total_KB", "Disk_IO_KB",
    "Net_Disk_Ratio",                   # net_total / max(disk_total, 1) — separates file-copy from exfil
    "Read_Write_Ratio",
    "CPU_Delta", "Net_Delta",           # rate-of-change features — detect ramp-up
]
BASE_MODEL_FEATURES = [
    "CPU_%", "RAM_%",
    "Net_RX_KB", "Net_TX_KB",
    "Disk_Read_KB", "Disk_Write_KB",
]

# Features actually used for IF model training and inference (GPU excluded — low signal)
DETECT_FEATURES = [
    "CPU_%", "RAM_%",
    "Net_RX_KB", "Net_TX_KB",
    "Disk_Read_KB", "Disk_Write_KB",
    "Disk_Write_Share", "Net_TX_Share", "IO_Stress_KB",
    "Disk_Write_Duty", "Net_TX_Duty",
    "IO_Stress_Long_KB", "Disk_Write_Long_Duty", "Net_TX_Long_Duty",
    "Disk_Write_Persistence", "CPU_IO_Load", "CPU_Long_%",
]
PLOT_FEATURES = BASE_MODEL_FEATURES

LOG_FEATURES = [
    "Net_RX_KB", "Net_TX_KB", "Disk_Read_KB", "Disk_Write_KB",
    "IO_Stress_KB", "IO_Stress_Long_KB", "CPU_IO_Load",
]
SIGNED_LOG_FEATURES = []

# Legacy display-only composite columns kept for metric cards
DISPLAY_FEATURES = ["CPU_%", "RAM_%", "GPU_%", "Net_Total_KB", "Disk_IO_KB"]
FEAT_COLORS = [
    "#6366F1", "#10B981", "#F59E0B",
    "#06B6D4", "#F97316",
    "#8B5CF6", "#EC4899",
    "#64748B",
    "#14B8A6", "#F43F5E",
    "#0EA5E9", "#A855F7",
]
GRAPH_HEIGHT = "clamp(320px, calc(100vh - 330px), 760px)"


def signed_log1p(value):
    return (1 if value >= 0 else -1) * math.log1p(abs(value))


def temporal_model_frame(df):
    """Represent each IF sample as short-window telemetry.

    CPU/RAM use rolling averages; I/O uses rolling averages plus duty-cycle
    features so sustained stress separates from isolated desktop spikes.
    """
    raw = df[BASE_MODEL_FEATURES].copy()
    window = min(ROLLING_MODEL_WINDOW, max(len(raw), 1))
    long_window = min(LONG_ROLLING_MODEL_WINDOW, max(len(raw), 1))
    out = pd.DataFrame(index=raw.index)
    out["CPU_%"] = raw["CPU_%"].rolling(window, min_periods=1).mean()
    out["CPU_Long_%"] = raw["CPU_%"].rolling(long_window, min_periods=1).mean()
    out["RAM_%"] = raw["RAM_%"].rolling(window, min_periods=1).mean()
    for col in ["Net_RX_KB", "Net_TX_KB", "Disk_Read_KB", "Disk_Write_KB"]:
        if col in raw.columns:
            out[col] = raw[col].rolling(window, min_periods=1).mean()
    disk_total = out["Disk_Read_KB"] + out["Disk_Write_KB"]
    net_total = out["Net_RX_KB"] + out["Net_TX_KB"]
    out["Disk_Write_Share"] = out["Disk_Write_KB"] / disk_total.clip(lower=1.0)
    out["Net_TX_Share"] = out["Net_TX_KB"] / net_total.clip(lower=1.0)
    out["IO_Stress_KB"] = out["Disk_Write_KB"] + out["Net_TX_KB"]
    out["Disk_Write_Duty"] = (
        raw["Disk_Write_KB"].gt(1.0).rolling(window, min_periods=1).mean())
    out["Net_TX_Duty"] = (
        raw["Net_TX_KB"].gt(1.0).rolling(window, min_periods=1).mean())
    long_disk_write = raw["Disk_Write_KB"].rolling(long_window, min_periods=1).mean()
    long_net_tx = raw["Net_TX_KB"].rolling(long_window, min_periods=1).mean()
    out["IO_Stress_Long_KB"] = long_disk_write + long_net_tx
    out["Disk_Write_Long_Duty"] = (
        raw["Disk_Write_KB"].gt(1.0).rolling(long_window, min_periods=1).mean())
    out["Net_TX_Long_Duty"] = (
        raw["Net_TX_KB"].gt(1.0).rolling(long_window, min_periods=1).mean())
    out["Disk_Write_Persistence"] = out["Disk_Write_Duty"] * out["Disk_Write_Long_Duty"]
    out["CPU_IO_Load"] = (out["CPU_%"] / 100.0) * out["IO_Stress_KB"]
    return out[DETECT_FEATURES]


def prepare_model_frame(df, profile=None):
    """Apply preprocessing before the standalone Isolation Forest sees data."""
    out = temporal_model_frame(df)
    io_floor = (profile or {}).get("io_floor", {})
    for col in LOG_FEATURES:
        out[col] = (out[col] - float(io_floor.get(col, 0.0))).clip(lower=0).map(math.log1p)
    for col in SIGNED_LOG_FEATURES:
        out[col] = out[col].map(signed_log1p)
    return out


def fit_isolation_forest_from_baseline(df_train, threshold_quantile):
    """Fit the standalone IF model on the full observed normal baseline."""
    baseline_df = df_train.copy()
    clean_temporal = temporal_model_frame(baseline_df)
    profile = {
        "io_floor": {
            col: float(clean_temporal[col].median())
            for col in LOG_FEATURES
        }
    }

    X_baseline = prepare_model_frame(baseline_df, profile)
    SCALER.fit(X_baseline)
    Xs_baseline = SCALER.transform(X_baseline)

    IF_MODEL.set_params(max_samples=min(128, len(baseline_df)))
    IF_MODEL.fit(Xs_baseline)
    baseline_scores = pd.Series(IF_MODEL.score_samples(Xs_baseline))
    return float(baseline_scores.quantile(threshold_quantile)), len(baseline_df), profile


def smoothed_score_series(scores, window=SCORE_SMOOTH_WINDOW):
    return pd.Series(scores).rolling(window, min_periods=1).mean()


def smoothed_threshold_from_baseline(rows, profile, threshold_quantile):
    """Choose the operating point from sustained IF score behavior.

    Raw IF scores can dip briefly during ordinary desktop maintenance. The
    sustained score is still pure Isolation Forest output, just averaged over a
    short live window so normal bursts do not dominate the decision.
    """
    baseline_df = pd.DataFrame(list(rows))
    X_baseline = SCALER.transform(prepare_model_frame(baseline_df, profile))
    raw_scores = IF_MODEL.score_samples(X_baseline)
    smoothed_scores = smoothed_score_series(raw_scores)
    quantile_threshold = float(smoothed_scores.quantile(threshold_quantile))
    no_idle_fp_threshold = float(smoothed_scores.min() - BASELINE_SCORE_MARGIN)
    return min(quantile_threshold, no_idle_fp_threshold)


def load_saved_model():
    blob   = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    if isinstance(blob, dict):
        model = blob["model"]
    else:
        model = blob
        blob  = {}
    if blob.get("schema_version") != MODEL_SCHEMA_VERSION:
        raise ValueError(
            "Stale model: preprocessing changed. Delete if_model.pkl and "
            "scaler.pkl, then recalibrate before saving a new model."
        )
    # Guard: reject any scaler trained on a different feature vector.
    # Old 5-feature models will crash at transform() with a cryptic ValueError;
    # raising here gives an actionable message instead.
    if hasattr(scaler, "n_features_in_") and scaler.n_features_in_ != len(DETECT_FEATURES):
        raise ValueError(
            f"Stale model: scaler expects {scaler.n_features_in_} features but "
            f"the app now uses {len(DETECT_FEATURES)}. "
            "Delete if_model.pkl and scaler.pkl, then recalibrate on a quiet baseline."
        )
    return (
        model,
        scaler,
        blob.get("score_threshold"),
        blob.get("model_profile"),
        blob.get("train_score_threshold"),
    )


# ─────────────────────────────────────────────
#  2. THEME TOKENS  (light only)
# ─────────────────────────────────────────────
T = {
    "bg":      "#F0F2F7",
    "surface": "#FFFFFF",
    "border":  "#E2E6F0",
    "text":    "#1C1F2E",
    "muted":   "#8892A8",
    "label":   "#6B7280",
    "accent":  "#6366F1",
    "green":   "#16A34A",
    "red":     "#DC2626",
    "amber":   "#D97706",
    "grid":    "#E8ECF5",
    "shadow":  "0 1px 3px rgba(0,0,0,.08)",
}

GOOGLE_SANS = (
    "https://fonts.googleapis.com/css2?"
    "family=Google+Sans:wght@400;500;600;700&"
    "family=Google+Sans+Mono:wght@400;500&display=swap"
)

GLOBAL_CSS = """
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; overflow: hidden; background: #F0F2F7; color: #1C1F2E; }
body { font-family: 'Google Sans', 'Segoe UI', Arial, sans-serif; }

::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-thumb { border-radius: 2px; background: #C8D0E0; }

.rc-slider-mark-text {
    color: #4B5563 !important;
    font-family: 'Google Sans Mono', Consolas, monospace;
}
.rc-slider-mark-text-active { color: #6366F1 !important; }

.rc-slider-tooltip-inner {
    background-color: #FFFFFF !important;
    border: 1px solid #6366F1 !important;
    color: #1C1F2E !important;
    box-shadow: 0 4px 12px rgba(0,0,0,.12) !important;
    font-family: 'Google Sans Mono', Consolas, monospace;
    font-weight: 600;
}
.rc-slider-tooltip-arrow { border-top-color: #6366F1 !important; }
.rc-slider-tooltip-placement-bottom .rc-slider-tooltip-arrow { border-bottom-color: #6366F1 !important; }
.rc-slider-tooltip-placement-top    .rc-slider-tooltip-arrow { border-top-color: #6366F1 !important; }

.dash-slider-container output {
    background-color: #FFFFFF !important;
    color: #111827 !important;
    border: 1px solid #6366F1 !important;
    font-family: 'Google Sans Mono', monospace !important;
    font-size: 12px !important; font-weight: 600 !important;
    border-radius: 6px !important; padding: 2px 8px !important;
    margin-left: 12px !important; display: inline-block !important;
    vertical-align: middle !important;
}

.rc-slider-rail  { background: #E2E6F0 !important; }
.rc-slider-track { background: #6366F1 !important; }
.rc-slider-handle {
    border-color: #6366F1 !important; background: #fff !important;
    width: 14px !important; height: 14px !important; margin-top: -5px !important;
}
.rc-slider-handle:hover, .rc-slider-handle:active {
    box-shadow: 0 0 0 4px rgba(99,102,241,.2) !important;
}

@keyframes pulse-green { 0%,100%{opacity:1} 50%{opacity:.85} }
@keyframes pulse-red   { 0%,100%{opacity:1} 50%{opacity:.85} }
@keyframes pulse-amber { 0%,100%{opacity:1} 50%{opacity:.85} }

.ctrl-btn {
  width: 36px; height: 36px; border-radius: 9px;
  border: 1px solid; font-size: 15px; cursor: pointer;
  display: inline-flex; align-items: center; justify-content: center;
  transition: all .15s; position: relative;
  font-family: 'Google Sans', sans-serif;
}
.ctrl-btn:hover  { transform: translateY(-1px); filter: brightness(1.1); }
.ctrl-btn:active { transform: translateY(0);    filter: brightness(.95); }
.ctrl-btn::after {
  content: attr(title); position: absolute; bottom: -22px; left: 50%;
  transform: translateX(-50%); white-space: nowrap;
  background: rgba(0,0,0,.65); color: #fff;
  font-size: 10px; padding: 2px 6px; border-radius: 3px;
  opacity: 0; pointer-events: none; transition: opacity .15s;
}
.ctrl-btn:hover::after { opacity: 1; }

.mv { font-family: 'Google Sans Mono', monospace; font-size: 22px; font-weight: 500; line-height: 1.1; }
.ml { font-size: 10px; font-weight: 600; letter-spacing: 1px; margin-bottom: 4px; }
.mu { font-size: 11px; opacity: .55; margin-left: 2px; }
"""


# ─────────────────────────────────────────────
#  3. DASH APP
# ─────────────────────────────────────────────
app = dash.Dash(__name__, title="IF Anomaly Detector", update_title=None,
                external_stylesheets=[GOOGLE_SANS])

app.index_string = (
    "<!DOCTYPE html><html><head>{%metas%}<title>{%title%}</title>"
    "{%favicon%}{%css%}<style>" + GLOBAL_CSS + "</style></head>"
    "<body>{%app_entry%}"
    "<footer>{%config%}{%scripts%}{%renderer%}</footer></body></html>"
)


# ─────────────────────────────────────────────
#  4. HELPERS
# ─────────────────────────────────────────────
def card(cid, label, unit):
    return html.Div(
        style={"background": T["surface"], "border": f"1px solid {T['border']}",
               "borderRadius": "12px", "boxShadow": T["shadow"],
               "padding": "10px 14px", "flex": "1", "minWidth": "100px", "flexShrink": "0"},
        children=[
            html.Div(label, className="ml", id=f"ml-{cid}",
                     style={"color": T["label"]}),
            html.Span("0",  className="mv", id=cid, style={"color": T["text"]}),
            html.Span(unit, className="mu"),
        ])


def live_value(cid, label, unit, color):
    return html.Div(
        style={"display": "flex", "alignItems": "baseline", "gap": "5px",
               "minWidth": "0"},
        children=[
            html.Span(label,
                      style={"fontSize": "10px", "fontWeight": "700",
                             "letterSpacing": ".7px", "textTransform": "uppercase",
                             "color": color, "whiteSpace": "nowrap"}),
            html.Span("0", id=cid,
                      style={"fontFamily": "'Google Sans Mono', monospace",
                             "fontSize": "16px", "fontWeight": "600",
                             "color": color, "whiteSpace": "nowrap"}),
            html.Span(unit,
                      style={"fontSize": "10px", "color": T["muted"],
                             "whiteSpace": "nowrap"}),
        ])


def ibtn(bid, icon, tip, color):
    return html.Button(icon, id=bid, n_clicks=0, className="ctrl-btn", title=tip,
                       style={"border": f"1px solid {color}40", "background": f"{color}14",
                              "color": color})


def panel(extra=None):
    s = {"background": T["surface"], "border": f"1px solid {T['border']}",
         "borderRadius": "12px", "boxShadow": T["shadow"]}
    if extra:
        s.update(extra)
    return s


# ─────────────────────────────────────────────
#  5. LAYOUT
# ─────────────────────────────────────────────
app.layout = html.Div(
    style={"fontFamily": "'Google Sans', sans-serif",
           "background": T["bg"], "color": T["text"],
           "height": "100vh", "overflow": "hidden"},
    children=[
        dcc.Store(id="graph-open", data=True),

        html.Div(
            style={"height": "100vh", "display": "flex", "flexDirection": "column",
                   "padding": "14px 20px", "gap": "8px", "overflow": "hidden"},
            children=[

                # ── Header ──────────────────────────────────────────
                html.Div(
                    style={"display": "flex", "alignItems": "center",
                           "justifyContent": "space-between",
                           "paddingBottom": "10px",
                           "borderBottom": f"1px solid {T['border']}",
                           "flexShrink": "0"},
                    children=[
                        html.Div([
                            html.Span("IoT Sensor Telemetry",
                                      style={"fontSize": "17px", "fontWeight": "700",
                                             "letterSpacing": "-.3px"}),
                            html.Span("  ·  Isolation Forest",
                                      style={"fontSize": "12px", "fontWeight": "400",
                                             "marginLeft": "4px", "color": T["muted"]}),
                        ]),
                    ]),

                # ── Status + Calibration bar ─────────────────────────
                html.Div(style={"display": "flex", "gap": "8px",
                                "alignItems": "stretch", "flexShrink": "0"}, children=[

                    html.Div(id="status-message",
                             style={"padding": "8px 16px", "borderRadius": "10px",
                                    "border": f"1px solid {T['border']}",
                                    "background": T["surface"], "boxShadow": T["shadow"],
                                    "fontSize": "12px", "fontWeight": "600",
                                    "letterSpacing": "1px", "textTransform": "uppercase",
                                    "whiteSpace": "nowrap", "display": "flex",
                                    "alignItems": "center", "color": T["muted"]},
                             children="System idle"),

                    html.Div(
                        style=panel({"flex": "1", "padding": "8px 14px",
                                     "display": "flex", "flexDirection": "column",
                                     "justifyContent": "center", "gap": "5px"}),
                        children=[
                            html.Div(style={"display": "flex",
                                            "justifyContent": "space-between",
                                            "alignItems": "center"}, children=[
                                html.Div("Baseline Calibration",
                                         style={"fontSize": "10px", "fontWeight": "600",
                                                "letterSpacing": "1px",
                                                "textTransform": "uppercase",
                                                "color": T["muted"]}),
                                html.Span(f"0 / {CALIBRATION_SAMPLES}",
                                          id="calib-label",
                                          style={"fontFamily": "'Google Sans Mono', monospace",
                                                 "fontSize": "11px", "color": T["muted"]}),
                            ]),
                            html.Div(style={"height": "4px", "borderRadius": "999px",
                                            "overflow": "hidden",
                                            "background": T["border"]}, children=[
                                html.Div(id="calib-bar",
                                         style={"height": "100%", "width": "0%",
                                                "borderRadius": "999px",
                                                "background": T["accent"],
                                                "transition": "width .5s ease"}),
                            ]),
                        ]),
                ]),

                # Live IF Inputs
                html.Div(
                    style=panel({"padding": "8px 14px", "display": "grid",
                                 "gridTemplateColumns": "repeat(6, minmax(0, 1fr))",
                                 "gap": "12px", "alignItems": "center",
                                 "flexShrink": "0"}),
                    children=[
                        live_value("val-cpu", "CPU", "%", FEAT_COLORS[0]),
                        live_value("val-ram", "RAM", "%", FEAT_COLORS[1]),
                        live_value("val-net-rx", "Net RX", "KB/s", FEAT_COLORS[2]),
                        live_value("val-net-tx", "Net TX", "KB/s", FEAT_COLORS[3]),
                        live_value("val-disk-read", "Disk Read", "KB/s", FEAT_COLORS[4]),
                        live_value("val-disk-write", "Disk Write", "KB/s", FEAT_COLORS[5]),
                    ]),
                # ── Graph Panel ──────────────────────────────────────
                html.Div(
                    style=panel({"display": "flex", "flexDirection": "column",
                                 "overflow": "hidden", "flex": "1 1 auto",
                                 "minHeight": "320px"}),
                    children=[
                        html.Button(
                            [html.Span("Live Telemetry Feed",
                                       style={"fontSize": "10px", "fontWeight": "600",
                                              "letterSpacing": "1.5px",
                                              "textTransform": "uppercase"}),
                             html.Span("▾", id="graph-chev",
                                       style={"fontSize": "13px", "marginLeft": "6px",
                                              "transition": "transform .2s"})],
                            id="btn-graph-toggle",
                            style={"border": "none", "width": "100%", "textAlign": "left",
                                   "padding": "9px 14px", "cursor": "pointer",
                                   "fontFamily": "'Google Sans', sans-serif",
                                   "display": "flex", "alignItems": "center",
                                   "justifyContent": "space-between",
                                   "background": T["surface"], "color": T["muted"],
                                   "flexShrink": "0"},
                        ),
                        html.Div(id="graph-body",
                                 style={"height": GRAPH_HEIGHT, "minHeight": "320px",
                                        "padding": "0 10px 8px"}, children=[
                            dcc.Graph(id="live-graph",
                                      config={"displayModeBar": False},
                                      style={"height": GRAPH_HEIGHT, "minHeight": "320px"}),
                        ]),
                    ]),

                # ── Sliders + Controls ───────────────────────────────
                html.Div(style={"display": "grid",
                                "gridTemplateColumns": "1fr auto",
                                "gap": "8px", "flexShrink": "0"}, children=[

                    html.Div(
                        style=panel({"padding": "10px 16px"}),
                        children=[
                            html.Div(style={"display": "flex", "gap": "24px",
                                            "alignItems": "flex-start"}, children=[

                                html.Div(style={"flex": "1"}, children=[
                                    html.Div("Contamination Rate",
                                             style={"fontSize": "12px", "fontWeight": "500",
                                                    "color": T["text"], "marginBottom": "20px"}),
                                    dcc.Slider(id="slider-contam",
                                               min=0.01, max=0.10, step=0.01,
                                               value=DEFAULT_CONTAMINATION,
                                               tooltip={"placement": "bottom",
                                                        "always_visible": True},
                                               marks={round(v / 100, 2): {"label": f"{v/100:.2f}"}
                                                      for v in range(1, 11, 3)}),
                                ]),

                                html.Div(style={"flex": "1"}, children=[
                                    html.Div("Isolation Trees",
                                             style={"fontSize": "12px", "fontWeight": "500",
                                                    "color": T["text"], "marginBottom": "20px"}),
                                    dcc.Slider(id="slider-trees",
                                               min=100, max=400, step=50,
                                               value=DEFAULT_TREES,
                                               tooltip={"placement": "bottom",
                                                        "always_visible": True},
                                               marks={v: {"label": str(v)}
                                                      for v in range(100, 401, 100)}),
                                ]),
                            ]),
                        ]),

                    html.Div(
                        style=panel({"padding": "10px 16px", "display": "flex",
                                     "flexDirection": "column",
                                     "justifyContent": "space-between"}),
                        children=[
                            html.Div(style={"display": "flex", "gap": "7px",
                                            "alignItems": "center", "flexWrap": "nowrap"},
                                     children=[
                                ibtn("btn-start",       "▶",  "Start / Reset", T["green"]),
                                ibtn("btn-pause",       "⏸",  "Pause",         T["amber"]),
                                ibtn("btn-save",        "⬇",  "Save Model",    T["accent"]),
                                ibtn("btn-load",        "⬆",  "Load Model",    T["accent"]),
                            ]),
                            html.Div("Ready", id="action-feedback",
                                     style={"fontFamily": "'Google Sans Mono', monospace",
                                            "fontSize": "10px", "marginTop": "6px",
                                            "color": T["muted"]}),
                        ]),
                ]),
            ]),

        dcc.Interval(id="interval-component", interval=1000, n_intervals=0),
    ])


# ─────────────────────────────────────────────
#  6. GRAPH ACCORDION
# ─────────────────────────────────────────────
@app.callback(
    [Output("graph-body",  "style"),
     Output("graph-chev",  "children"),
     Output("graph-open",  "data")],
    Input("btn-graph-toggle", "n_clicks"),
    State("graph-open", "data"),
    prevent_initial_call=True,
)
def toggle_graph(_, is_open):
    now  = not is_open
    body = {"height": GRAPH_HEIGHT, "minHeight": "320px", "padding": "0 10px 8px"} if now \
           else {"display": "none"}
    return body, ("▾" if now else "▸"), now


# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
#  8. HARDWARE TELEMETRY
# ─────────────────────────────────────────────
def get_telemetry():
    curr_time = time.time()
    dt        = curr_time - STATE["prev_time"]
    cn, cd    = psutil.net_io_counters(), psutil.disk_io_counters()

    if dt > 0:
        # Directional net I/O (split RX / TX)
        net_rx  = (cn.bytes_recv - STATE["prev_net"].bytes_recv)  / dt / 1024
        net_tx  = (cn.bytes_sent - STATE["prev_net"].bytes_sent)  / dt / 1024
        # Directional disk I/O (split read / write)
        disk_read  = (cd.read_bytes  - STATE["prev_disk"].read_bytes)  / dt / 1024
        disk_write = (cd.write_bytes - STATE["prev_disk"].write_bytes) / dt / 1024
    else:
        net_rx = net_tx = disk_read = disk_write = 0.0

    STATE["prev_net"], STATE["prev_disk"], STATE["prev_time"] = cn, cd, curr_time

    # Composite totals used by display cards and IF feature engineering
    net_total  = net_rx + net_tx
    disk_total = disk_read + disk_write

    # Relational feature: near-zero for file copies, elevated for network attacks
    net_disk_ratio = net_total / max(disk_total, 1.0)

    # Read/write ratio: >1 means read-heavy (AV scan, backup restore, file copy);
    # <1 means write-heavy (ransomware, log flood, package install writing files).
    # Stored as read / max(write, 1) so it's always non-negative and computable.
    read_write_ratio = disk_read / max(disk_write, 1.0)

    per_core = psutil.cpu_percent(interval=0.1, percpu=True)
    avg_cpu  = sum(per_core) / len(per_core) if per_core else 0.0
    peak_cpu = max(per_core) if per_core else avg_cpu
    cpu      = max(avg_cpu, peak_cpu * 0.45, MIN_CPU_DISPLAY)
    CPU_BUFFER.append(cpu)
    cpu = sum(CPU_BUFFER) / len(CPU_BUFFER)

    # Rate-of-change (delta) features — attacks ramp sharply, legit activity builds gradually
    cpu_delta = cpu - STATE["prev_cpu"]
    net_delta = net_total - STATE["prev_net_total"]
    STATE["prev_cpu"]       = cpu
    STATE["prev_net_total"] = net_total

    mem = psutil.virtual_memory().percent
    try:
        gpus     = GPUtil.getGPUs()
        gpu_load = gpus[0].load * 100 if gpus else 0.0
    except Exception:
        gpu_load = 0.0

    return {
        "Time":             time.strftime("%H:%M:%S"),
        # Per-direction features used by the IF model
        "CPU_%":            cpu,
        "RAM_%":            mem,
        "GPU_%":            gpu_load,
        "Net_RX_KB":        net_rx,
        "Net_TX_KB":        net_tx,
        "Disk_Read_KB":     disk_read,
        "Disk_Write_KB":    disk_write,
        "Net_Disk_Ratio":   net_disk_ratio,
        "Read_Write_Ratio": read_write_ratio,
        "CPU_Delta":        cpu_delta,
        "Net_Delta":        net_delta,
        # Composite totals kept for display cards and legacy compatibility
        "Net_Total_KB":     net_total,
        "Disk_IO_KB":       disk_total,
        "Anomaly":          1,
    }


# ─────────────────────────────────────────────
#  9. CORE CALLBACK
# ─────────────────────────────────────────────
@app.callback(
    [
        Output("live-graph",       "figure"),
        Output("status-message",   "children"),
        Output("status-message",   "style"),
        Output("val-cpu",          "children"),
        Output("val-ram",          "children"),
        Output("val-net-rx",       "children"),
        Output("val-net-tx",       "children"),
        Output("val-disk-read",    "children"),
        Output("val-disk-write",   "children"),
        Output("calib-bar",        "style"),
        Output("calib-label",      "children"),
        Output("action-feedback",  "children"),
    ],
    [
        Input("interval-component", "n_intervals"),
        Input("btn-start",          "n_clicks"),
        Input("btn-pause",          "n_clicks"),
        Input("btn-save",           "n_clicks"),
        Input("btn-load",           "n_clicks"),
    ],
    [
        State("slider-contam", "value"),
        State("slider-trees",  "value"),
    ],
)
def update_dashboard(n, b_start, b_pause, b_save, b_load, contam_val, trees_val):
    global IF_MODEL, SCALER
    trig     = ctx.triggered_id
    feedback = "Ready"

    if trig == "btn-start":
        STATE.update({"is_running": True, "is_calibrated": False, "phase": "warmup",
                      "calib_count": 0, "valid_count": 0, "warmup_count": 0,
                      "alert_cooldown": 0,
                      "consecutive_anomalies": 0, "anomaly_evidence": 0.0,
                      "score_threshold": None, "train_score_threshold": None,
                      "last_score": None, "last_smoothed_score": None,
                      "model_profile": None})
        DATA_BUFFER.clear(); TRAIN_BUFFER.clear(); VALIDATION_BUFFER.clear(); CPU_BUFFER.clear(); SCORE_BUFFER.clear()
        IF_MODEL = IsolationForest(
            contamination="auto",
            n_estimators=int(trees_val or DEFAULT_TREES),
            random_state=42)  # max_samples is set dynamically at fit time (see calibration block)
        SCALER   = StandardScaler()
        feedback = f"Started - sensitivity {contam_val}, {int(trees_val or DEFAULT_TREES)} trees"

    elif trig == "btn-pause":
        STATE["is_running"] = False
        feedback = "Paused"

    elif trig == "btn-save":
        if STATE["is_calibrated"]:
            joblib.dump({"model": IF_MODEL,
                         "schema_version": MODEL_SCHEMA_VERSION,
                         "score_threshold": STATE["score_threshold"],
                         "train_score_threshold": STATE.get("train_score_threshold"),
                         "features": DETECT_FEATURES,
                         "model_profile": STATE.get("model_profile")},
                        MODEL_PATH, compress=3)
            joblib.dump(SCALER, SCALER_PATH, compress=3)
            feedback = "Model saved"
        else:
            feedback = "Calibrate first before saving"

    elif trig == "btn-load":
        if os.path.exists(MODEL_PATH) and os.path.exists(SCALER_PATH):
            try:
                IF_MODEL, SCALER, thr, profile, train_thr = load_saved_model()
                STATE.update({"is_calibrated": True, "is_running": True, "phase": "monitor",
                              "consecutive_anomalies": 0, "anomaly_evidence": 0.0,
                              "alert_cooldown": 0,
                              "score_threshold": thr, "train_score_threshold": train_thr,
                              "last_score": None, "last_smoothed_score": None,
                              "model_profile": profile})
                SCORE_BUFFER.clear()
                feedback = "Model loaded"
            except ValueError as e:
                feedback = str(e)
        else:
            feedback = "No saved model found"

    # ── Status / card defaults ────────────────────────────────────────
    s_txt  = "System idle"
    s_sty  = {"padding": "8px 16px", "borderRadius": "10px",
               "border": f"1px solid {T['border']}",
               "background": T["surface"], "boxShadow": T["shadow"],
               "fontSize": "12px", "fontWeight": "600",
               "letterSpacing": "1px", "textTransform": "uppercase",
               "whiteSpace": "nowrap", "display": "flex",
               "alignItems": "center", "color": T["muted"]}
    live_vals = ["0", "0", "0", "0", "0", "0"]
    c_pct   = 0
    c_lbl   = f"0 / {CALIBRATION_SAMPLES}"
    c_bar   = {"height": "100%", "width": "0%", "borderRadius": "999px",
               "background": T["accent"],
               "transition": "width .5s ease"}

    if STATE["is_running"]:
        nd    = get_telemetry()
        live_vals = [
            f"{nd['CPU_%']:.1f}",
            f"{nd['RAM_%']:.1f}",
            f"{nd['Net_RX_KB']:.1f}",
            f"{nd['Net_TX_KB']:.1f}",
            f"{nd['Disk_Read_KB']:.1f}",
            f"{nd['Disk_Write_KB']:.1f}",
        ]

        if not STATE["is_calibrated"]:
            phase = STATE.get("phase", "warmup")
            if phase == "warmup":
                if STATE["warmup_count"] < CALIBRATION_WARMUP_SAMPLES:
                    STATE["warmup_count"] += 1
                    c_pct = 0
                    c_lbl = f"Warm-up {STATE['warmup_count']} / {CALIBRATION_WARMUP_SAMPLES}"
                    s_txt = f"Stabilizing sensors - {STATE['warmup_count']} / {CALIBRATION_WARMUP_SAMPLES}"
                    s_sty.update({"background": f"{T['amber']}18",
                                  "borderColor": T["amber"], "color": T["amber"],
                                  "animation": "pulse-amber 2s infinite"})
                else:
                    STATE["phase"] = "train"
                    phase = "train"

            if phase == "train":
                DATA_BUFFER.append(nd)
                TRAIN_BUFFER.append(nd)
                STATE["calib_count"] += 1
                c_pct = int(STATE["calib_count"] / CALIBRATION_SAMPLES * 70)
                c_lbl = f"Train {STATE['calib_count']} / {CALIBRATION_SAMPLES}"
                s_txt = f"Collecting normal training baseline - {STATE['calib_count']} / {CALIBRATION_SAMPLES}"
                s_sty.update({"background": f"{T['amber']}18",
                              "borderColor": T["amber"], "color": T["amber"],
                              "animation": "pulse-amber 2s infinite"})
                if STATE["calib_count"] >= CALIBRATION_SAMPLES:
                    df_train = pd.DataFrame(list(TRAIN_BUFFER))
                    threshold_quantile = float(contam_val or DEFAULT_CONTAMINATION)
                    threshold, clean_count, profile = fit_isolation_forest_from_baseline(
                        df_train, threshold_quantile)
                    STATE["score_threshold"] = threshold
                    STATE["train_score_threshold"] = threshold
                    STATE["model_profile"] = profile
                    STATE["phase"] = "validate"
                    STATE["valid_count"] = 0
                    feedback = f"IF trained on {clean_count}/{len(df_train)} samples; validating normal baseline"

            elif phase == "validate":
                DATA_BUFFER.append(nd)
                VALIDATION_BUFFER.append(nd)
                STATE["valid_count"] += 1
                c_pct = 70 + int(STATE["valid_count"] / VALIDATION_SAMPLES * 30)
                c_lbl = f"Validate {STATE['valid_count']} / {VALIDATION_SAMPLES}"
                s_txt = f"Validating normal false-positive threshold - {STATE['valid_count']} / {VALIDATION_SAMPLES}"
                s_sty.update({"background": f"{T['amber']}18",
                              "borderColor": T["amber"], "color": T["amber"],
                              "animation": "pulse-amber 2s infinite"})
                if STATE["valid_count"] >= VALIDATION_SAMPLES:
                    baseline_rows = list(TRAIN_BUFFER) + list(VALIDATION_BUFFER)
                    threshold_quantile = float(contam_val or DEFAULT_CONTAMINATION)
                    threshold, clean_count, profile = fit_isolation_forest_from_baseline(
                        pd.DataFrame(baseline_rows), threshold_quantile)
                    final_threshold = smoothed_threshold_from_baseline(
                        baseline_rows, profile, threshold_quantile)
                    STATE["score_threshold"] = final_threshold
                    STATE["train_score_threshold"] = threshold
                    STATE["model_profile"] = profile
                    STATE["is_calibrated"] = True
                    STATE["phase"] = "monitor"
                    STATE["consecutive_anomalies"] = 0
                    STATE["anomaly_evidence"] = 0.0
                    STATE["last_score"] = None
                    STATE["last_smoothed_score"] = None
                    SCORE_BUFFER.clear()
                    DATA_BUFFER.clear()
                    for row in list(VALIDATION_BUFFER)[-LONG_ROLLING_MODEL_WINDOW:]:
                        DATA_BUFFER.append(row)
                    feedback = (
                        f"Calibrated on {clean_count}/{len(baseline_rows)} normal samples; "
                        f"threshold {final_threshold:.4f}"
                    )
        else:
            c_pct = 100
            c_lbl = "Calibrated"
            df_c  = pd.DataFrame(list(DATA_BUFFER) + [nd])
            current_features = prepare_model_frame(df_c, STATE.get("model_profile"))
            Xc    = SCALER.transform(current_features)
            score = float(IF_MODEL.score_samples(Xc)[-1])
            SCORE_BUFFER.append(score)
            smoothed_score = sum(SCORE_BUFFER) / len(SCORE_BUFFER)
            thr   = STATE.get("score_threshold")
            STATE["last_score"] = score
            STATE["last_smoothed_score"] = smoothed_score
            # Standalone IF decision on sustained IF score behavior. The model
            # remains the only detector; confirmation only prevents short idle
            # bursts from becoming an alert.
            if_flagged = thr is not None and smoothed_score <= thr

            if if_flagged:
                STATE["anomaly_evidence"] = min(
                    ANOMALY_CONFIRMATION,
                    STATE.get("anomaly_evidence", 0.0) + 1.0)
            else:
                STATE["anomaly_evidence"] = max(
                    0.0,
                    STATE.get("anomaly_evidence", 0.0) - ANOMALY_EVIDENCE_DECAY)
            STATE["consecutive_anomalies"] = int(STATE["anomaly_evidence"])
            confirmed = STATE["anomaly_evidence"] >= ANOMALY_CONFIRMATION
            nd["Anomaly"] = -1 if confirmed else 1
            nd["IF_Score"] = score
            nd["IF_Smoothed_Score"] = smoothed_score
            nd["IF_Threshold"] = thr
            nd["IF_Vote"] = -1 if if_flagged else 1
            nd["IF_Evidence"] = STATE["anomaly_evidence"]
            DATA_BUFFER.append(nd)
            if confirmed:
                STATE["alert_cooldown"] = 5

            margin = smoothed_score - thr if thr is not None else 0.0
            score_txt = (
                f"IF sustained score {smoothed_score:.4f} / threshold {thr:.4f} | "
                f"margin {margin:+.4f} | "
                f"evidence {STATE['anomaly_evidence']:.1f}/{ANOMALY_CONFIRMATION}"
            )
            if STATE["alert_cooldown"] > 0:
                s_txt = f"Anomaly confirmed | {score_txt}"
                s_sty.update({"background": f"{T['red']}12",
                              "borderColor": T["red"], "color": T["red"],
                              "animation": "pulse-red 1.5s infinite"})
                STATE["alert_cooldown"] -= 1
            else:
                if thr is not None:
                    s_txt = f"Host operations normal | {score_txt}"
                else:
                    s_txt = "Host operations normal"
                s_sty.update({"background": f"{T['green']}0F",
                              "borderColor": T["green"], "color": T["green"],
                              "animation": "pulse-green 2.5s infinite"})

    c_bar["width"] = f"{c_pct}%"

    # ── Build figure ──────────────────────────────────────────────────
    fig = go.Figure()
    if DATA_BUFFER:
        df_p    = pd.DataFrame(list(DATA_BUFFER))
        df_plot = df_p.copy()
        for col in PLOT_FEATURES:
            if col not in df_plot.columns:
                continue
            if col.endswith("_%"):
                df_plot[col] = df_plot[col].clip(0, 100)
            elif col.endswith("_Delta"):
                # Delta features can be negative; centre on 50 for display
                sc = max(float(df_plot[col].abs().quantile(0.95)), 1.0)
                df_plot[col] = (df_plot[col] / sc * 50 + 50).clip(0, 100)
            else:
                sc = max(float(df_plot[col].quantile(0.95)), 1.0)
                df_plot[col] = (df_plot[col] / sc * 100).clip(0, 100)

        for i, col in enumerate(PLOT_FEATURES):
            if col not in df_plot.columns:
                continue
            fig.add_trace(go.Scatter(
                x=list(range(len(df_p))), y=df_plot[col],
                mode="lines", name=col,
                line=dict(color=FEAT_COLORS[i], width=1.6),
                customdata=df_p[col],
                hovertemplate=(f"<b>{col}</b>  "
                               f"Relative: %{{y:.1f}}%  "
                               f"Raw: %{{customdata:.1f}}<extra></extra>"),
            ))

        if "Anomaly" in df_p.columns:
            anom = df_p[df_p["Anomaly"] == -1]
            if not anom.empty:
                for i, col in enumerate(PLOT_FEATURES):
                    if col not in df_plot.columns:
                        continue
                    fig.add_trace(go.Scatter(
                        x=list(anom.index), y=df_plot.loc[anom.index, col],
                        mode="markers",
                        marker=dict(color=T["red"], size=9, symbol="x",
                                    line=dict(width=2, color=T["red"])),
                        showlegend=False, hoverinfo="skip"))

    fig.update_layout(
        autosize=True,
        margin=dict(l=0, r=0, t=4, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="'Google Sans', sans-serif",
                  color=T["muted"], size=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02,
                    xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=10)),
        xaxis=dict(showgrid=True, gridcolor=T["grid"], zeroline=False,
                   tickfont=dict(color=T["muted"])),
        yaxis=dict(title="Relative (%)", range=[0, 105],
                   showgrid=True, gridcolor=T["grid"], zeroline=False,
                   tickfont=dict(color=T["muted"])),
        uirevision="constant",
        hovermode="x unified",
    )

    return (fig, s_txt, s_sty,
            live_vals[0], live_vals[1], live_vals[2],
            live_vals[3], live_vals[4], live_vals[5],
            c_bar, c_lbl, feedback)


# ─────────────────────────────────────────────
#  10. RUN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=False, dev_tools_hot_reload=False, use_reloader=False)
