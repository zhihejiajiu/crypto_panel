# app.py
# -------------------------------------------------------------
# ETH/BTC 自动分析面板（中短线共振）
# 运行方式：
#   1) pip install -r requirements.txt
#   2) streamlit run app.py
# 功能：
#   - 从 Binance 公共接口拉取 BTCUSDT/ETHUSDT K线（现货或永续）
#   - 计算 RSI / MACD / ATR
#   - 基于枢轴点 + ATR 聚类的 自动支撑/压力带
#   - 显示资金费率与合约未平仓量(OI)趋势
#   - 给出候选交易计划（入场/止损/目标 & 预估盈亏比）
# -------------------------------------------------------------

import requests
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import AverageTrueRange

BINANCE_SPOT = "https://api.binance.com/api/v3/klines"
BINANCE_FUTS = "https://fapi.binance.com/fapi/v1/klines"
BINANCE_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"
BINANCE_OI = "https://fapi.binance.com/futures/data/openInterestHist"

def fetch_klines(symbol: str, interval: str = "1h", limit: int = 1000, futures: bool = True):
    base = BINANCE_FUTS if futures else BINANCE_SPOT
    params = {"symbol": symbol, "interval": interval, "limit": limit}
    r = requests.get(base, params=params, timeout=15)
    r.raise_for_status()
    data = r.json()
    cols = ["open_time","open","high","low","close","volume",
            "close_time","qav","trades","taker_base","taker_quote","ignore"]
    df = pd.DataFrame(data, columns=cols)
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df["close_time"] = pd.to_datetime(df["close_time"], unit="ms", utc=True)
    for c in ["open","high","low","close","volume"]:
        df[c] = df[c].astype(float)
    return df

def fetch_funding(symbol: str):
    params = {"symbol": symbol, "limit": 60}
    r = requests.get(BINANCE_FUNDING, params=params, timeout=15)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    df["fundingTime"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["fundingRate"] = df["fundingRate"].astype(float)
    return df

def fetch_open_interest(symbol: str):
    params = {"symbol": symbol, "period": "1h", "limit": 200}
    r = requests.get(BINANCE_OI, params=params, timeout=15)
    r.raise_for_status()
    df = pd.DataFrame(r.json())
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df["sumOpenInterest"] = df["sumOpenInterest"].astype(float)
    return df

def add_indicators(df: pd.DataFrame):
    rsi = RSIIndicator(close=df["close"], window=14)
    df["RSI"] = rsi.rsi()
    macd = MACD(close=df["close"], window_slow=26, window_fast=12, window_sign=9)
    df["MACD"] = macd.macd()
    df["MACD_SIGNAL"] = macd.macd_signal()
    atr = AverageTrueRange(high=df["high"], low=df["low"], close=df["close"], window=14)
    df["ATR"] = atr.average_true_range()
    return df

def pivot_points(df: pd.DataFrame, left: int = 3, right: int = 3):
    highs = []
    lows = []
    for i in range(left, len(df) - right):
        window = df.iloc[i-left:i+right+1]
        price = df.iloc[i]
        if price.high == window.high.max():
            highs.append((df.index[i], price.high))
        if price.low == window.low.min():
            lows.append((df.index[i], price.low))
    return highs, lows

def cluster_levels(levels, atr_val, tol_mult=0.8):
    if not levels:
        return []
    levels = sorted(levels, key=lambda x: x[1])
    clusters = [[levels[0]]]
    tol = max(atr_val, 1e-6) * tol_mult
    for t, p in levels[1:]:
        if abs(p - clusters[-1][-1][1]) <= tol:
            clusters[-1].append((t, p))
        else:
            clusters.append([(t, p)])
    zones = []
    for cl in clusters:
        prices = [p for _, p in cl]
        zones.append({
            "low": float(np.percentile(prices, 35)),
            "high": float(np.percentile(prices, 65)),
            "mid": float(np.mean(prices)),
            "touches": len(prices)
        })
    return zones

def build_zones(df: pd.DataFrame):
    atr_val = df["ATR"].iloc[-1]
    highs, lows = pivot_points(df)
    res_zones = cluster_levels(highs, atr_val)
    sup_zones = cluster_levels(lows, atr_val)
    res_zones = sorted(res_zones, key=lambda z: (z["touches"], z["mid"]), reverse=True)[:6]
    sup_zones = sorted(sup_zones, key=lambda z: (z["touches"], -z["mid"]), reverse=True)[:6]
    return sup_zones, res_zones

def rr_plan(df: pd.DataFrame, sup_zones, res_zones):
    last = df.iloc[-1]
    price = last.close
    atr = max(last.ATR, 1e-6)
    ideas = []
    for z in sup_zones:
        entry = z["high"]
        stop = z["low"] - 0.8 * atr
        higher = [rz for rz in res_zones if rz["mid"] > entry]
        target = sorted(higher, key=lambda x: x["mid"])[0]["mid"] if higher else entry + 2.2 * atr
        risk = abs(entry - stop)
        reward = abs(target - entry)
        rr = reward / risk if risk > 0 else np.nan
        ideas.append({"side":"LONG","entry":entry,"stop":stop,"target":target,"rr":rr})
    for z in res_zones:
        entry = z["low"]
        stop = z["high"] + 0.8 * atr
        lower = [sz for sz in sup_zones if sz["mid"] < entry]
        target = sorted(lower, key=lambda x: -x["mid"])[0]["mid"] if lower else entry - 2.2 * atr
        risk = abs(stop - entry)
        reward = abs(entry - target)
        rr = reward / risk if risk > 0 else np.nan
        ideas.append({"side":"SHORT","entry":entry,"stop":stop,"target":target,"rr":rr})
    ideas = [i for i in ideas if np.isfinite(i["rr"]) and i["rr"] > 0]
    ideas = sorted(ideas, key=lambda x: x["rr"], reverse=True)[:6]
    return ideas

st.set_page_config(page_title="中短线自动面板 | BTC/ETH", layout="wide")
st.title("BTC / ETH 中短线自动分析面板")

colA, colB, colC = st.columns([1.2,1,1])
with colA:
    market = st.selectbox("市场类型", ["永续合约(USDT)", "现货"], index=0)
with colB:
    symbol = st.selectbox("交易对", ["BTCUSDT","ETHUSDT"], index=1)
with colC:
    interval = st.selectbox("周期", ["15m","30m","1h","2h","4h"], index=2)

futures = market.startswith("永续")
df = fetch_klines(symbol, interval=interval, limit=1000, futures=futures)
df = add_indicators(df)
df.set_index("close_time", inplace=True)
sup_zones, res_zones = build_zones(df)

price_fig = go.Figure()
price_fig.add_candlestick(x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="K")
for z in sup_zones:
    price_fig.add_hrect(y0=z["low"], y1=z["high"], line_width=0, fillcolor="rgba(46,204,113,0.18)",
                        annotation_text=f"S({z['low']:.0f}-{z['high']:.0f})", annotation_position="right")
for z in res_zones:
    price_fig.add_hrect(y0=z["low"], y1=z["high"], line_width=0, fillcolor="rgba(231,76,60,0.18)",
                        annotation_text=f"R({z['low']:.0f}-{z['high']:.0f})", annotation_position="right")
price_fig.update_layout(height=520, margin=dict(l=20,r=20,t=40,b=20))
st.plotly_chart(price_fig, use_container_width=True)

last = df.iloc[-1]
col1, col2, col3, col4 = st.columns(4)
col1.metric("价格", f"{last.close:,.2f}")
col2.metric("RSI(14)", f"{last.RSI:.2f}")
col3.metric("MACD", f"{last.MACD:.2f}")
col4.metric("ATR", f"{last.ATR:.2f}")

if futures:
    fund = fetch_funding(symbol)
    oi = fetch_open_interest(symbol)
    if not fund.empty:
        fund_fig = go.Figure()
        fund_fig.add_scatter(x=fund["fundingTime"], y=fund["fundingRate"], mode="lines", name="Funding")
        fund_fig.update_layout(title="资金费率(8h)", height=260, margin=dict(l=20,r=20,t=40,b=20))
        st.plotly_chart(fund_fig, use_container_width=True)
    if not oi.empty:
        oi_fig = go.Figure()
        oi_fig.add_scatter(x=oi["timestamp"], y=oi["sumOpenInterest"], mode="lines", name="OI")
        oi_fig.update_layout(title="未平仓量(OI)", height=260, margin=dict(l=20,r=20,t=40,b=20))
        st.plotly_chart(oi_fig, use_container_width=True)

ideas = rr_plan(df, sup_zones, res_zones)
if ideas:
    st.subheader("候选交易计划（按盈亏比排序）")
    tbl = pd.DataFrame(ideas)
    tbl = tbl[["side","entry","stop","target","rr"]]
    tbl.columns = ["方向","入场","止损","目标","盈亏比"]
    st.dataframe(tbl, use_container_width=True)

st.caption("策略提示：优先等价格触碰支撑/压力带边缘 + RSI 背离/资金费率极值再行动。仅供参考，非投资建议。")
