import streamlit as st
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
import json
import os
import re

# ========================
# Page / runtime paths
# ========================
st.set_page_config(page_title="Quarter-ahead Market Cap Forecast", layout="centered")

APP_ROOT = Path(__file__).resolve().parents[1]
DATA_PREFIX  = "sf1_326_quarterly_eng_hybrid_demo_CUT_WITH_VIX_LAG_2024"

def _load_runtime_config():
    config_path = os.getenv("FYP_CONFIG", APP_ROOT / "config" / "config.json")
    config_path = Path(config_path)
    if not config_path.is_absolute():
        config_path = APP_ROOT / config_path
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        return json.load(f)

def _resolve_path(value):
    path = Path(value)
    return path if path.is_absolute() else APP_ROOT / path

CONFIG = _load_runtime_config()

TRAIN_CSV    = _resolve_path(os.getenv("FYP_TRAIN_CSV", CONFIG.get("train_csv", f"data/private/{DATA_PREFIX}_TRAIN.csv")))
SERVE_CSV    = _resolve_path(os.getenv("FYP_SERVE_CSV", CONFIG.get("serve_csv", f"data/private/{DATA_PREFIX}_SERVE.csv")))
BEST_WEIGHTS = _resolve_path(os.getenv("FYP_MODEL_CHECKPOINT", CONFIG.get("model_checkpoint", "models/ftt_plus_best.pt")))
TINFO_CSV    = _resolve_path(os.getenv("FYP_TICKER_INFO_CSV", CONFIG.get("ticker_info_csv", "data/private/ticker_info_us_enriched.csv")))
INFO_TXT     = _resolve_path(os.getenv("FYP_APP_INFO", CONFIG.get("app_info", "docs/APP_INFO.md")))

# ========================
# Model / feature params
# ========================
LAG_REGEX   = r"_lag(\d+)$"
TEMPORAL_K  = 3
FTT = dict(
    d_token=128, n_layers=4, n_heads=8, ffn_mult=2.0,
    dropout_token=0.05, dropout_attn=0.05, dropout_ffn=0.05, drop_path=0.05,
    ticker_emb_dim=24
)

# ========================
# Small CSS for nicer cards/badges
# ========================
st.markdown("""
<style>
.card {
  border: 1px solid rgba(250,250,250,0.12);
  border-radius: 14px;
  padding: 16px 18px;
  margin: 8px 0 4px 0;
  background: rgba(255,255,255,0.03);
}
.header-row { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; }
.ticker { font-weight: 700; font-size: 1.15rem; letter-spacing: 0.2px; }
.name { opacity: .85; }
.badge {
  font-size: .75rem; padding: 4px 8px; border-radius: 999px; font-weight: 700;
  border: 1px solid rgba(255,255,255,.15);
}
.badge.nasdaq { background: rgba(56,132,255,.15); }
.badge.nyse   { background: rgba(57,194,125,.15);  }
.subtle { opacity: .7; }
.kpi-row { display:flex; gap:16px; }
.kpi {
  padding: 12px; border-radius: 12px;
  background: rgba(255,255,255,0.04);
  border:1px solid rgba(255,255,255,0.08);
}
.kpi .label { font-size:.9rem; opacity:.75; }
.kpi .val   { font-size:1.35rem; font-weight:800; line-height:1.15; }

.kpi.big {                          /* use this for the main prediction */
  border-color: rgba(56,132,255,.35);
  background: rgba(56,132,255,.10);
}
.kpi.big .val { font-size:2.15rem; letter-spacing:.2px; }  /* <- big! */
.kpi.big .label { font-size:1.0rem; opacity:.9; }
.kpi.accent .val { font-size:1.75rem; }
</style>
""", unsafe_allow_html=True)


# ========================
# Utilities
# ========================
def safe_log(x, eps=1e-12):
    x = np.asarray(x, dtype=np.float64)
    return np.log(np.maximum(x, eps))

def safe_exp_clip(x_log, clip_abs=50.0):
    x = np.clip(x_log, -clip_abs, clip_abs).astype(np.float64)
    return np.exp(x)

def ensure_quarter_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "cal_q" not in df.columns or "q_idx" not in df.columns:
        if "cal_quarter" in df.columns:
            pi = pd.PeriodIndex(df["cal_quarter"], freq="Q")
        elif "calendardate" in df.columns:
            s = pd.to_datetime(df["calendardate"], errors="coerce")
            pi = s.dt.to_period("Q")
        else:
            raise RuntimeError("Cannot infer quarter columns (need cal_quarter or calendardate).")
        df["cal_q"] = pi.astype(str)
        df["q_idx"] = (pi.year * 4 + pi.quarter).astype(int)
    return df

_Q_RE = re.compile(r"^\s*(\d{4})[- ]?Q([1-4])\s*$")
def next_quarter_label(cal_q: str) -> str:
    s = str(cal_q)
    m = _Q_RE.match(s) or re.match(r"^\s*(\d{4})\s*Q?([1-4])\s*$", s, re.I)
    if not m:
        return "next quarter"
    y, q = int(m.group(1)), int(m.group(2))
    q += 1
    if q == 5:
        y += 1
        q = 1
    return f"{y}-Q{q}"

def to_arrow_safe(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ("ticker", "cal_quarter", "cal_q"):
        if col in df.columns:
            df[col] = df[col].astype("string")
    for col in df.columns:
        if df[col].dtype == "object":
            coerced = pd.to_numeric(df[col], errors="ignore")
            df[col] = coerced if coerced.dtype != "object" else df[col].astype("string")
    return df

def safe_load_state(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)

# ========================
# FTT+ model (same as trainer)
# ========================
class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0): super().__init__(); self.drop_prob = drop_prob
    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training: return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rt = keep + torch.rand(shape, dtype=x.dtype, device=x.device)
        rt.floor_()
        return x.div(keep) * rt

class FeatureTokenizer(nn.Module):
    def __init__(self, n_features, d_token):
        super().__init__()
        self.value_proj = nn.Linear(1, d_token, bias=True)
        self.col_emb    = nn.Embedding(n_features, d_token)
        nn.init.trunc_normal_(self.col_emb.weight, std=0.02)
    def forward(self, x_num):
        B, F = x_num.shape
        v = self.value_proj(x_num.unsqueeze(-1))
        idx = torch.arange(F, device=x_num.device).unsqueeze(0).expand(B, F)
        e = self.col_emb(idx)
        return v + e

class TransformerBlock(nn.Module):
    def __init__(self, d, n_heads, ffn_mult=2.0, attn_drop=0.0, ffn_drop=0.0, drop_path=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.attn  = nn.MultiheadAttention(d, n_heads, dropout=attn_drop, batch_first=True)
        self.dp1   = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(d)
        self.ffn   = nn.Sequential(
            nn.Linear(d, int(d*ffn_mult)), nn.GELU(), nn.Dropout(ffn_drop), nn.Linear(int(d*ffn_mult), d)
        )
        self.dp2   = DropPath(drop_path)
    def forward(self, x):
        h = self.norm1(x); a,_ = self.attn(h,h,h, need_weights=False)
        x = x + self.dp1(a)
        h = self.norm2(x)
        x = x + self.dp2(self.ffn(h))
        return x

class FTTransformerPlus(nn.Module):
    def __init__(self, n_features, n_tickers, d_token, n_layers, n_heads, ffn_mult,
                 dropout_token, dropout_attn, dropout_ffn, drop_path, ticker_emb_dim, temp_stat_dim):
        super().__init__()
        self.tok = FeatureTokenizer(n_features, d_token)
        self.tok_drop = nn.Dropout(dropout_token)
        self.cls = nn.Parameter(torch.zeros(1,1,d_token)); nn.init.trunc_normal_(self.cls, std=0.02)
        self.ticker_emb = nn.Embedding(n_tickers, ticker_emb_dim)
        self.ticker_proj= nn.Linear(ticker_emb_dim, d_token, bias=False)
        self.temp_proj  = nn.Linear(temp_stat_dim, d_token) if temp_stat_dim>0 else None
        self.blocks = nn.ModuleList([
            TransformerBlock(d_token, n_heads, ffn_mult, dropout_attn, dropout_ffn, drop_path)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_token)
        self.head = nn.Linear(d_token, 1)   # predicts dlog
    def forward(self, x_num, ticker_idx, temp_stats=None):
        B = x_num.size(0)
        feat_tokens = self.tok(x_num)                       # [B,F,d]
        t_tok = self.ticker_proj(self.ticker_emb(ticker_idx))  # [B,d]
        parts = [self.cls.expand(B,1,-1), t_tok.unsqueeze(1), feat_tokens]
        if (self.temp_proj is not None) and (temp_stats is not None):
            parts.append(self.temp_proj(temp_stats).unsqueeze(1))
        seq = self.tok_drop(torch.cat(parts, dim=1))        # [B,T,d]
        for blk in self.blocks: seq = blk(seq)
        cls_out = self.norm(seq[:,0,:])
        mu = self.head(cls_out).squeeze(-1)                 # [B]
        return mu

# ========================
# Temporal stats helpers
# ========================
def build_stem_groups(feature_cols, lag_regex=LAG_REGEX, K=TEMPORAL_K):
    pat = re.compile(lag_regex)
    groups = {}
    for c in feature_cols:
        m = pat.search(c)
        if m:
            lag = int(m.group(1))
            if lag <= K:
                stem = c[:m.start()]
                groups.setdefault(stem, []).append((lag, c))
    stems = sorted(groups.keys())
    stem_cols = {stem: [c for _, c in sorted(groups[stem])] for stem in stems}
    return stems, stem_cols

def build_temporal_stats_matrix(df, stems, stem_cols, K=TEMPORAL_K):
    S = len(stems)
    if S == 0:
        return np.zeros((len(df), 0), dtype=np.float32)
    stat_names = ["mean","last","slope","std","min","max","coverage","ewma2","qoq","z_last"]
    out = np.zeros((len(df), S*len(stat_names)), dtype=np.float32)
    x = np.arange(1, K+1).astype(np.float32)
    xz = (x - x.mean()) / (x.std() + 1e-8)
    col = 0
    for stem in stems:
        cols = stem_cols.get(stem, [])
        vals = np.full((len(df), K), np.nan, dtype=np.float32)
        for li, c in enumerate(cols[:K]):
            if c in df.columns:
                vals[:, li] = df[c].astype(np.float32).values
        mean = np.nanmean(vals, axis=1)
        last = vals[:, 0]
        stdv = np.nanstd(vals, axis=1)
        vmin = np.nanmin(vals, axis=1)
        vmax = np.nanmax(vals, axis=1)
        covg = np.mean(~np.isnan(vals), axis=1)
        mask = ~np.isnan(vals)
        xn = np.where(mask, xz, 0.0)
        vn = np.where(mask, vals, 0.0)
        num = np.sum(xn * (vn - np.nanmean(vals, axis=1, keepdims=True)), axis=1)
        den = np.sum(xn * xn, axis=1) + 1e-8
        slope = num / den
        w = np.array([0.5**(i-1) for i in range(1, K+1)], dtype=np.float32); w = w / (w.sum() + 1e-8)
        ewma2 = np.nansum(vals * w, axis=1)
        lag1 = vals[:, 0]
        lag2 = vals[:, 1] if vals.shape[1] > 1 else np.nan
        qoq = (lag1 - lag2) / (np.abs(lag2) + 1e-8)
        z_last = (last - mean) / (stdv + 1e-8)
        for arr in [mean,last,slope,stdv,vmin,vmax,covg,ewma2,qoq,z_last]:
            out[:, col] = np.nan_to_num(arr, nan=0.0); col += 1
    return out.astype(np.float32)

# ========================
# Cached loads
# ========================
@st.cache_data
def load_frames(train_csv: Path, serve_csv: Path):
    missing = [str(p) for p in (train_csv, serve_csv) if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Required CSV file(s) not found: "
            + ", ".join(missing)
            + ". Copy private model-ready files locally or set paths in config/config.json."
        )
    df_tr = pd.read_csv(train_csv, low_memory=False)
    df_sv = pd.read_csv(serve_csv, low_memory=False)
    if df_tr.empty or df_sv.empty:
        raise RuntimeError("TRAIN and SERVE CSV files must not be empty.")
    df_tr = ensure_quarter_cols(df_tr)
    df_sv = ensure_quarter_cols(df_sv)
    return df_tr, df_sv

@st.cache_data
def load_ticker_info(path: Path):
    if not path.exists():
        return None
    ti = pd.read_csv(path, low_memory=False)
    cols = {c.lower(): c for c in ti.columns}
    want = {"ticker","name","exchange","description"}
    ok = want.issubset(set(k.lower() for k in ti.columns))
    if not ok:
        return None
    ti = ti.rename(columns={cols["ticker"]:"ticker",
                            cols["name"]:"name",
                            cols["exchange"]:"exchange",
                            cols["description"]:"description"})
    ti["ticker"] = ti["ticker"].astype(str)
    return ti

try:
    df_tr, df_sv = load_frames(TRAIN_CSV, SERVE_CSV)
except Exception as e:
    st.error(f"Failed to load data: {e}")
    st.stop()

ti_df = load_ticker_info(TINFO_CSV)

# Feature list identical to training kept_features.
NON_FEATS = {"ticker","calendardate","cal_quarter","bucket",
             "y_log_mcap_t_plus1","y_dlog_mcap_t_plus1","mcap_t_raw","cal_q","q_idx"}
feat_cols = [c for c in df_tr.columns if c not in NON_FEATS and pd.api.types.is_numeric_dtype(df_tr[c])]
if "q_idx" in feat_cols:
    feat_cols.remove("q_idx")

# ticker vocab from TRAIN
ticks_train = df_tr["ticker"].astype(str).dropna().drop_duplicates().sort_values()
ticker2id = {t:i for i,t in enumerate(ticks_train)}
UNK_TID = len(ticker2id)
N_TICKERS = UNK_TID + 1

def map_tid(series: pd.Series) -> np.ndarray:
    return series.astype(str).map(lambda t: ticker2id.get(t, UNK_TID)).astype(np.int64).to_numpy()

# temporal stats token (like training)
STEMS, STEM_COLS = build_stem_groups(feat_cols, K=TEMPORAL_K)
mu_q = df_tr["q_idx"].mean()
sd_q = df_tr["q_idx"].std() + 1e-8

def add_timebits(df, core):
    qz = ((df["q_idx"].values.astype(np.float32) - mu_q) / sd_q).reshape(-1,1)
    pi = pd.PeriodIndex(df["cal_q"], freq="Q")
    qnum = pi.quarter.astype(int).values
    q_sin = np.sin(2*np.pi*qnum/4.0).astype(np.float32).reshape(-1,1)
    q_cos = np.cos(2*np.pi*qnum/4.0).astype(np.float32).reshape(-1,1)
    return np.hstack([core, qz, q_sin, q_cos]).astype(np.float32)

# SERVE arrays
needed = {"ticker","mcap_t_raw","cal_q","q_idx"}
if not needed.issubset(df_sv.columns):
    st.error(f"SERVE file missing required columns: {sorted(list(needed - set(df_sv.columns)))}")
    st.stop()
if "q_idx" not in df_tr.columns:
    st.error("TRAIN file missing required column: q_idx")
    st.stop()

X_sv = df_sv[feat_cols].astype(np.float32).to_numpy()
t_sv = map_tid(df_sv["ticker"])
core_sv = build_temporal_stats_matrix(df_sv, STEMS, STEM_COLS, K=TEMPORAL_K)
stat_sv = add_timebits(df_sv, core_sv)
base_log_sv = safe_log(df_sv["mcap_t_raw"].astype(np.float64).to_numpy()).astype(np.float32)
TEMP_STAT_DIM = int(stat_sv.shape[1])

# ========================
# Load model (cached)
# ========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@st.cache_resource
def load_model(n_features, n_tickers, temp_stat_dim, weights_path: Path, device_, unk_index: int):
    if not weights_path.exists():
        raise FileNotFoundError(f"Model weights not found: {weights_path}")
    model = FTTransformerPlus(
        n_features=n_features, n_tickers=n_tickers,
        d_token=FTT["d_token"], n_layers=FTT["n_layers"], n_heads=FTT["n_heads"], ffn_mult=FTT["ffn_mult"],
        dropout_token=FTT["dropout_token"], dropout_attn=FTT["dropout_attn"], dropout_ffn=FTT["dropout_ffn"],
        drop_path=FTT["drop_path"], ticker_emb_dim=FTT["ticker_emb_dim"], temp_stat_dim=temp_stat_dim
    ).to(device_)
    state = safe_load_state(weights_path, device_)
    model.load_state_dict(state, strict=True)
    model.eval()
    with torch.no_grad():
        if unk_index > 0:
            mean_t = model.ticker_emb.weight[:unk_index].mean(dim=0, keepdim=True)
            model.ticker_emb.weight[unk_index:unk_index+1].copy_(mean_t)
    return model

try:
    model = load_model(len(feat_cols), N_TICKERS, TEMP_STAT_DIM, BEST_WEIGHTS, device, UNK_TID)
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

@torch.no_grad()
def predict_batch(X, T, S, base_log):
    xb = torch.from_numpy(X).to(device)
    tb = torch.from_numpy(T).to(device)
    sv = torch.from_numpy(S).to(device)
    mu = model(xb, tb, sv).detach().cpu().numpy().astype(np.float64)  # dlog
    pred_log_t1 = base_log.astype(np.float64) + mu
    pred_usd_t1 = safe_exp_clip(pred_log_t1)
    return mu, pred_usd_t1

# Precompute predictions once
mu_dlog_all, pred_usd_all = predict_batch(X_sv, t_sv, stat_sv, base_log_sv)

# ========================
# Sidebar: single Info button
# ========================
if "show_info" not in st.session_state:
    st.session_state["show_info"] = False

if st.sidebar.button("App Info"):
    st.session_state["show_info"] = not st.session_state["show_info"]

if st.session_state["show_info"]:
    try:
        info_text = INFO_TXT.read_text(encoding="utf-8")
    except Exception:
        info_text = "_Application information file not found._"
    with st.expander("About this application", expanded=True):
        st.markdown(info_text)

# ========================
# Main UI
# ========================
st.title("Quarter-ahead Market Cap Forecast (FT-Transformer)")

tickers_avail = sorted(df_sv["ticker"].astype(str).unique().tolist())
sel = st.selectbox("Choose a ticker", tickers_avail, index=0)

# Helper to render company card without duplicating the company description.
def company_card(ticker: str, cal_q: str, pred_q: str):
    name, exch, desc = "N/A", "N/A", ""
    if ti_df is not None:
        row = ti_df.loc[ti_df["ticker"] == ticker]
        if len(row):
            name = str(row.iloc[0]["name"]) if pd.notna(row.iloc[0]["name"]) else "N/A"
            exch = (str(row.iloc[0]["exchange"]).upper()
                    if pd.notna(row.iloc[0]["exchange"]) else "N/A")
            desc = str(row.iloc[0]["description"]) if pd.notna(row.iloc[0]["description"]) else ""
    badge_cls = "nasdaq" if "NAS" in exch else ("nyse" if "NYS" in exch else "")

    # Card: header + quarter info ONLY (no description)
    st.markdown(
        f"""
<div class="card">
  <div class="header-row">
    <div class="ticker">{ticker}</div>
    <div class="name">{name}</div>
    <span class="badge {badge_cls}">{exch}</span>
  </div>
  <div class="subtle" style="margin-top:6px;">
    From <strong>{cal_q}</strong> -> predicts <strong>{pred_q}</strong>
  </div>
</div>
""",
        unsafe_allow_html=True
    )

    # Full description lives ONLY here to avoid duplication
    if desc:
        with st.expander("Read full company profile"):
            st.write(desc)

# select row & show card immediately
row_mask = (df_sv["ticker"].astype(str) == sel)
rows = df_sv.loc[row_mask].copy()
idxs = rows.index.to_numpy()

if len(idxs) == 0:
    st.warning("No SERVE row for that ticker.")
else:
    i = idxs[-1]
    cal_q = rows.loc[i, "cal_q"]
    pred_q = next_quarter_label(cal_q)

    company_card(sel, cal_q, pred_q)
    st.caption("Click **Predict** to compute the next-quarter market cap and Delta %.")

# Predict only on click
run = st.button("Predict")

if run and len(idxs) > 0:
    i = idxs[-1]
    base_usd = float(np.exp(base_log_sv[i]))
    pred_usd = float(pred_usd_all[i])
    dlog     = float(mu_dlog_all[i])
    dpct     = (np.exp(dlog) - 1.0) * 100.0

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown(
            '<div class="kpi"><div class="label">Base (current) market cap ($)</div>'
            f'<div class="val">{base_usd:,.0f}</div></div>',
            unsafe_allow_html=True
        )

    with c2:  # BIG one
        st.markdown(
            '<div class="kpi big"><div class="label">Predicted next quarter cap ($)</div>'
            f'<div class="val">{pred_usd:,.0f}</div></div>',
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            '<div class="kpi accent"><div class="label">Delta % (predicted)</div>'
            f'<div class="val">{dpct:+.2f}%</div></div>',
            unsafe_allow_html=True
        )
# ========================

st.markdown("---")
if st.button("Export all covered tickers' predictions as CSV"):
    out = df_sv[["ticker","cal_q","mcap_t_raw"]].copy()
    out["predicted_mcap_tplus1"] = pred_usd_all
    out["mu_dlog"] = mu_dlog_all
    out["delta_pct"] = (np.exp(out["mu_dlog"]) - 1.0) * 100.0
    csv = out.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download predictions_serve.csv",
        data=csv, file_name="predictions_serve.csv", mime="text/csv"
    )
