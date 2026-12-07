"""시장 왜곡 포착기: 테마형 레버리지 ETF 괴리율 위험 탐지

네이버 증권 같은 모바일 종목 화면 구성: 상단 시세 → 탭(종합·괴리율·ETF 순위·통계).

실행:  streamlit run app.py
"""
from datetime import timedelta
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from scipy import stats

import core
from krx_api import get_key

st.set_page_config(page_title="시장 왜곡 포착기", layout="centered")

ETFS = {  # 분석 대상 3종 + 대조군
    "412570": "TIGER 2차전지TOP10레버리지",
    "488080": "TIGER 반도체TOP10레버리지",
    "0100K0": "KODEX K방산TOP10레버리지",
    "069500": "KODEX 200",
}
# 국내 시세 관례: 상승 빨강, 하락 파랑. 위험일 표시는 상승 빨강과 구분되게 한 단계 진한 빨강.
BRAND, BRAND_INK = "#F7C531", "#8A6A00"   # 포착증권 상징색(노랑)과 흰 바탕 위 글씨용 진한 금색
UP, DOWN, INK, SUB, LINE, RISK, NAVC = "#E5262B", "#1E5FD1", "#1A1A1A", "#7B8087", "#E8E9EB", "#B3121D", "#8E949B"
NAVG, WARN = "#14936B", "#E08A00"   # NAV 선(초록), 주의일(주황)
PERIODS = {"1개월": 31, "3개월": 91, "6개월": 182, "1년": 365, "전체": None}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700&display=swap');
.stApp {{ font-family: 'Noto Sans KR', sans-serif; background: #fff; }}
.stApp p, .stApp label, .stApp button p, .stApp input {{ font-family: 'Noto Sans KR', sans-serif; }}
.block-container {{ padding-top: 1.2rem; max-width: 640px; }}
header[data-testid="stHeader"] {{ display: none; }}
.num {{ font-variant-numeric: tabular-nums; }}
/* 상단 바 */
.top {{ display: flex; align-items: center; justify-content: space-between; padding: .2rem 0 .6rem; }}
.logo {{ font-size: 1.15rem; font-weight: 700; color: {INK}; letter-spacing: -.03em; }}
.logo i {{ display: inline-block; width: .62rem; height: .62rem; background: {BRAND}; border-radius: 2px; margin-right: .35rem; font-style: normal; }}
.svc {{ font-size: .8rem; color: {SUB}; }}
/* 종목 헤더 */
.hd {{ margin-top: .7rem; }}
.hd .nm {{ font-size: 1.2rem; font-weight: 700; color: {INK}; letter-spacing: -.02em; }}
.hd .meta {{ font-size: .8rem; color: {SUB}; margin-top: .1rem; }}
.chip {{ display: inline-block; font-size: .72rem; color: #555B62; background: #F2F3F5; border-radius: 3px; padding: .05rem .35rem; margin-left: .3rem; }}
.hd .px {{ font-size: 2rem; font-weight: 700; line-height: 1.2; margin-top: .4rem; letter-spacing: -.02em; }}
.hd .px small {{ font-size: 1rem; font-weight: 500; }}
.hd .ch {{ font-size: .95rem; font-weight: 500; }}
.strip {{ display: flex; gap: 1.1rem; font-size: .85rem; color: {SUB}; margin: .6rem 0 .2rem; flex-wrap: wrap; }}
.strip b {{ color: {INK}; font-weight: 700; margin-left: .25rem; }}
/* 탭 (밑줄형) */
.st-key-tab {{ width: 100% !important; border-bottom: 1px solid {LINE}; margin-top: .4rem; }}
.st-key-tab [role="radiogroup"] {{ gap: 0; flex-wrap: nowrap; }}
.st-key-tab button[data-variant="segmented_control"] {{ border: none !important; border-radius: 0 !important; background: transparent !important; box-shadow: none !important;
                      padding: .55rem .2rem !important; margin-right: 1.1rem; min-height: 0; border-bottom: 2px solid transparent !important; }}
.st-key-tab button[data-variant="segmented_control"] p {{ font-size: 1rem !important; color: {SUB} !important; font-weight: 500 !important; }}
.st-key-tab button[data-variant="segmented_control"][data-selected="true"] {{ border-bottom: 2px solid {INK} !important; background: transparent !important; }}
.st-key-tab button[data-variant="segmented_control"][data-selected="true"] p {{ color: {INK} !important; font-weight: 700 !important; }}
/* 기간·보기 칩 */
[data-testid="stButtonGroup"] button {{ min-height: 0; padding: .2rem .7rem; }}
button[data-variant="segmented_control"] {{ border-color: {LINE} !important; }}
button[data-variant="segmented_control"] p {{ font-size: .85rem; color: {SUB}; }}
button[data-variant="segmented_control"][data-selected="true"] {{ background: {INK} !important; border-color: {INK} !important; }}
button[data-variant="segmented_control"][data-selected="true"] p {{ color: #fff !important; font-weight: 700; font-size: .85rem; }}
/* 구역 */
.band {{ height: 8px; background: #F2F3F5; margin: 1.3rem -3rem 1.1rem; }}
@media (max-width: 640px) {{ .band {{ margin-left: -1rem; margin-right: -1rem; }} }}
.stMarkdown h3.sec, h3.sec {{ font-size: 1.1rem !important; font-weight: 700 !important; color: {INK} !important; margin: 0 0 .55rem !important; padding: 0 !important; letter-spacing: -.02em; }}
h3.sec small {{ font-size: .78rem; color: {SUB}; font-weight: 400; margin-left: .35rem; }}
/* 괴리율 진단 */
.diag .row1 {{ display: flex; align-items: center; gap: .5rem; }}
.diag .val {{ font-size: 1.6rem; font-weight: 700; }}
.badge {{ font-size: .75rem; font-weight: 700; padding: .12rem .45rem; border-radius: 3px; }}
.badge.ok {{ color: #2E7D4F; background: #E8F4EC; }}
.badge.risk {{ color: #fff; background: {RISK}; }}
.badge.cheap {{ color: {DOWN}; background: #E8EFFB; }}
.diag .say {{ font-size: .92rem; color: #3A3F45; margin-top: .3rem; line-height: 1.6; }}
.range {{ position: relative; height: 6px; background: #EEF0F2; border-radius: 3px; margin: 1.1rem 0 .35rem; }}
.range .bd {{ position: absolute; top: 0; bottom: 0; background: #CFD8E6; border-radius: 3px; }}
.range .dot {{ position: absolute; top: -5px; width: 16px; height: 16px; border-radius: 50%; border: 2px solid #fff;
               box-shadow: 0 0 0 1px {INK}; transform: translateX(-50%); }}
.range-lab {{ display: flex; justify-content: space-between; font-size: .75rem; color: {SUB}; }}
.tip {{ background: #FFF8DC; border-radius: 6px; padding: .65rem .8rem; font-size: .9rem; color: {INK}; margin-top: .8rem; line-height: 1.55; }}
.tip b {{ color: {BRAND_INK}; margin-right: .3rem; }}
/* 투자정보 격자 */
.grid {{ display: grid; grid-template-columns: 1fr 1fr; column-gap: 1.2rem; font-size: .88rem; }}
.grid div {{ display: flex; justify-content: space-between; padding: .5rem 0; border-bottom: 1px solid #F0F1F3; }}
.grid span {{ color: {SUB}; }}
.grid b {{ color: {INK}; font-weight: 500; text-align: right; }}
/* 목록·표 */
table.hist, table.info {{ border: none !important; width: 100%; border-collapse: collapse; }}
table.hist tr, table.info tr {{ border: none !important; background: transparent !important; }}
table.hist td, table.hist th, table.info td {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
table.hist {{ font-size: .88rem; }}
table.hist th {{ font-weight: 400; color: {SUB}; text-align: right; padding: .45rem 0; border-bottom: 1px solid {LINE} !important; font-size: .8rem; }}
table.hist th:first-child, table.hist td:first-child {{ text-align: left; }}
table.hist th + th, table.hist td + td {{ padding-left: .8rem !important; }}
table.hist td {{ text-align: right; padding: .55rem 0; border-bottom: 1px solid #F0F1F3 !important; }}
table.info {{ font-size: .9rem; }}
table.info td {{ padding: .6rem 0; border-bottom: 1px solid #F0F1F3 !important; }}
table.info td.k {{ color: {INK}; width: 52%; }}
table.info td.v {{ text-align: right; color: {INK}; font-weight: 500; }}
.sub2 {{ font-size: .78rem; color: {SUB}; font-weight: 400; margin-top: .15rem; }}
.rank a {{ display: flex; align-items: center; gap: .7rem; padding: .7rem 0; border-bottom: 1px solid #F0F1F3; text-decoration: none !important; color: {INK} !important; }}
.rank .no {{ width: 1.2rem; font-weight: 700; color: {INK}; font-size: .9rem; text-align: center; }}
.rank .nm {{ flex: 1; font-size: .93rem; line-height: 1.35; }}
.rank .nm small {{ display: block; color: {SUB}; font-size: .75rem; }}
.rank .rt {{ text-align: right; font-size: .93rem; font-weight: 700; }}
.rank .rt small {{ display: block; color: {SUB}; font-size: .75rem; font-weight: 400; }}
.say2 {{ font-size: .9rem; color: #3A3F45; margin: 0 0 .5rem; line-height: 1.6; }}
.note {{ font-size: .78rem; color: {SUB}; line-height: 1.6; margin-top: .5rem; }}
.calc {{ font-size: .92rem; color: #3A3F45; line-height: 1.55; padding-top: 1.85rem; }}
@media (max-width: 640px) {{ .calc {{ padding-top: 0; }} }}
.foot {{ font-size: .75rem; color: {SUB}; background: #F7F8FA; margin: 2rem -3rem 0; padding: 1rem 3rem; line-height: 1.6; }}
@media (max-width: 640px) {{ .foot {{ margin-left: -1rem; margin-right: -1rem; padding: 1rem; }} }}
[data-testid="stExpander"] details {{ border-color: {LINE}; }}
.hero {{ background: #FFF8DC; border-radius: 8px; padding: .85rem .95rem; margin-bottom: .8rem; line-height: 1.45; }}
.hero span {{ display: block; font-size: .82rem; color: {BRAND_INK}; font-weight: 500; }}
.hero b {{ font-size: 1.25rem; color: {INK}; }}
.hero em {{ display: block; font-style: normal; font-size: .82rem; color: {SUB}; margin-top: .1rem; }}
.lg {{ display: flex; flex-wrap: wrap; align-items: center; gap: .25rem .8rem; font-size: .78rem; color: {INK}; margin: .6rem 0 -.2rem; }}
.lg i {{ display: inline-block; width: 14px; height: 2px; margin-right: -.45rem; }}
.lg i.dash {{ height: 0; border-top: 2px dotted; }}
.lg i.dot {{ width: 8px; height: 8px; border-radius: 50%; }}
.lg i.ring {{ width: 6px; height: 6px; border-radius: 50%; border: 2px solid; background: #fff; }}
.lg i.box {{ width: 10px; height: 10px; border-radius: 2px; background: rgba(30,95,209,0.14); }}
.st-key-stepper [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap !important; gap: .4rem; }}
.st-key-stepper [data-testid="stColumn"] {{ min-width: 0 !important; width: auto !important; flex: 1 1 0 !important; }}
.st-key-stepper [data-testid="stColumn"]:nth-child(2) {{ flex: .55 1 0 !important; }}
.st-key-stepper button {{ padding: .35rem .3rem; }}
.st-key-stepper button p {{ font-size: .85rem; white-space: nowrap; }}
.stepn small {{ display: block; font-size: .68rem; color: {SUB}; font-weight: 400; }}
.stepn {{ text-align: center; font-size: .95rem; font-weight: 700; color: {INK}; padding-top: .1rem; line-height: 1.3; }}
.st-key-dummy {{}}
.dayc {{ border: 1px solid {LINE}; border-radius: 8px; padding: .85rem .95rem; }}
.dayc .d1 {{ display: flex; justify-content: space-between; align-items: baseline; font-size: 1rem; }}
.dayc .d1 b {{ font-size: 1.1rem; }}
.dayc .d2 {{ font-size: .85rem; color: #3A3F45; margin: .3rem 0 .7rem; line-height: 1.55; }}
.dayc .d3 {{ font-size: .8rem; color: {SUB}; margin-bottom: .2rem; }}
.sig {{ display: grid; grid-template-columns: auto auto 1fr; gap: .5rem; align-items: baseline; padding: .45rem 0; border-top: 1px solid #F0F1F3; font-size: .86rem; }}
.sig b {{ font-weight: 700; color: {INK}; white-space: nowrap; }}
.sig span:last-child {{ color: #3A3F45; }}
.stButton button {{ border-color: #E3B9BC; color: {RISK}; }}
.stButton button p {{ color: {RISK}; font-weight: 500; }}
[data-testid="stExpander"] summary p {{ font-size: .92rem; font-weight: 500; }}
.note-card {{ border: 1px solid {LINE}; border-top: 4px solid {BRAND}; border-radius: 4px; padding: .9rem 1rem 1rem; margin-top: .9rem; }}
.nc-top {{ display: flex; justify-content: space-between; font-size: .75rem; color: {SUB}; padding-bottom: .55rem; border-bottom: 1px solid #F0F1F3; }}
.nc-top span:first-child {{ font-weight: 700; color: {BRAND_INK}; }}
.nc-name {{ font-size: 1.2rem; font-weight: 700; color: {INK}; margin-top: .7rem; letter-spacing: -.02em; line-height: 1.3; }}
.nc-code {{ font-size: .78rem; color: {SUB}; }}
.nc-op {{ display: flex; align-items: center; justify-content: space-between; margin: .9rem 0 .5rem; }}
.nc-lab {{ font-size: .95rem; font-weight: 700; color: {INK}; }}
.nc-lab small {{ display: block; font-size: .72rem; color: {SUB}; font-weight: 400; }}
.stamp {{ font-size: 1.45rem; font-weight: 700; border: 2.5px solid; border-radius: 6px; padding: .15rem .8rem; letter-spacing: -.01em; transform: rotate(-3deg); }}
.nc-why {{ font-size: .93rem; color: #3A3F45; line-height: 1.6; }}
.nc-nums {{ display: grid; grid-template-columns: repeat(3, 1fr); margin: .9rem 0 .2rem; border-top: 1px solid #F0F1F3; border-bottom: 1px solid #F0F1F3; }}
.nc-nums div {{ padding: .6rem 0; text-align: center; }}
.nc-nums div + div {{ border-left: 1px solid #F0F1F3; }}
.nc-nums span {{ display: block; font-size: .75rem; color: {SUB}; }}
.nc-nums b {{ display: block; font-size: 1.05rem; color: {INK}; margin: .1rem 0; }}
.nc-nums small {{ display: block; font-size: .68rem; color: {SUB}; }}
.nc-won {{ font-size: .88rem; color: #3A3F45; margin-top: .6rem; }}
.after {{ border-radius: 4px; padding: .8rem 1rem; margin-top: .6rem; }}
.after.ok {{ background: #EEF4FD; }}
.after.bad {{ background: #FDEEEE; }}
.af-t {{ font-size: .78rem; color: {SUB}; }}
.af-b {{ font-size: 1.05rem; color: {INK}; margin: .15rem 0; }}
.af-s {{ font-size: .9rem; color: #3A3F45; }}
.rec {{ font-size: .9rem; color: #3A3F45; line-height: 1.6; margin-top: .9rem; padding: .7rem .9rem; background: #F7F8FA; border-radius: 4px; }}
.rec span {{ display: block; font-size: .78rem; color: {SUB}; margin-top: .2rem; }}
</style>
""", unsafe_allow_html=True)

BAND = '<div class="band"></div>'


def html(s):
    st.markdown(s, unsafe_allow_html=True)


# ---------------------------------------------------------------- 데이터
@st.cache_data(ttl=3600, show_spinner="최신 시세를 불러오는 중…")
def load(offline: bool, engine_version: int):
    df = core.load_cache()
    if offline:
        return df, None
    df, _, err = core.update_cache(df, get_key())
    return df, err


offline = st.query_params.get("offline") == "1"
raw, err = load(offline, core.ENGINE_VERSION)
NAMES = raw.sort_values("일자").groupby("종목코드")["종목명"].last()


@st.cache_data(show_spinner="전체 ETF를 훑는 중…")
def universe(last_day, engine_version: int):
    """전체 ETF에 위험일·원인 신호를 계산한다 (오늘의 위험 ETF 목록, 레버리지 vs 일반 비교용)."""
    sig = core.add_signals(raw)
    s = pd.concat([core.add_causes(t) for _, t in sig.groupby("종목코드")], ignore_index=True)
    s = s[s["일자"] > last_day - timedelta(days=365)].reset_index(drop=True)
    s = pd.concat([s, core.cause_flags_df(s).add_prefix("신호_")], axis=1)
    s["레버리지"] = s["종목명"].str.contains("레버리지|2X", regex=True)
    return s


def signals(code: str, window: int) -> pd.DataFrame:
    t = core.add_signals(raw[raw["종목코드"] == code], window=window).reset_index(drop=True)
    t = core.add_causes(t, window)
    t["전일대비"] = t["종가"].diff()
    t["이평"] = t["종가"].rolling(20, min_periods=20).mean()
    t["하한"] = t["기준평균"] - core.Z_TH * t["기준표준편차"]
    t["상한"] = t["기준평균"] + core.Z_TH * t["기준표준편차"]
    return t


def signed(v, unit="", d=2):
    if pd.isna(v):
        return "–"
    return f"{v:+,.{d}f}{unit}"


def color_of(v):
    return UP if v > 0 else DOWN if v < 0 else INK



def gap_chart(t, days, focus=None, h=430):
    """보고서식 2단 차트: 위 = 종가·NAV(위험일 띠·주의일), 아래 = 괴리율과 평소 범위. focus = 강조할 날."""
    risk, warn = t[t["위험일"]], t[t["주의일"]]
    span = (t["일자"].max() - t["일자"].min()).days
    bw = max(0.6, span / 160)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.58, 0.42], vertical_spacing=0.07,
                        subplot_titles=("종가와 NAV (원)", "괴리율과 평소 범위 (%)"))
    for d in risk["일자"]:
        fig.add_shape(type="rect", xref="x", yref="paper", x0=d - timedelta(days=bw), x1=d + timedelta(days=bw),
                      y0=0, y1=1, fillcolor=RISK, opacity=0.10, line_width=0, layer="below")
    if focus is not None:
        fig.add_shape(type="rect", xref="x", yref="paper", x0=focus - timedelta(days=bw * 1.6),
                      x1=focus + timedelta(days=bw * 1.6), y0=0, y1=1, fillcolor=RISK, opacity=0.22, line_width=0, layer="below")
        fig.add_annotation(x=focus, xref="x", yref="paper", y=1.0, text=f"{focus:%m.%d}", showarrow=False, yshift=10,
                           font=dict(color=RISK, size=11))
    fig.add_trace(go.Scatter(x=t["일자"], y=t["NAV"], name="NAV", line=dict(color=NAVG, width=1.3, dash="dot"),
                             hovertemplate="NAV %{y:,.0f}원<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=t["일자"], y=t["종가"], name="종가", line=dict(color=DOWN, width=1.8),
                             hovertemplate="종가 %{y:,.0f}원<extra></extra>"), 1, 1)
    fig.add_trace(go.Scatter(x=risk["일자"], y=risk["종가"], name="위험일", mode="markers",
                             marker=dict(color=RISK, size=9, line=dict(color="#fff", width=1.5)), hoverinfo="skip"), 1, 1)
    fig.add_trace(go.Scatter(x=warn["일자"], y=warn["종가"], name="주의일", mode="markers",
                             marker=dict(color="#fff", size=8, line=dict(color=WARN, width=2)), hoverinfo="skip"), 1, 1)
    # 아래: 괴리율
    fig.add_trace(go.Scatter(x=t["일자"], y=t["상한"], line=dict(width=0), hoverinfo="skip", showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=t["일자"], y=t["하한"], line=dict(width=0), fill="tonexty", fillcolor="rgba(30,95,209,0.10)",
                             name="평소 범위", customdata=t["상한"],
                             hovertemplate="평소 범위 %{y:+.2f}% ~ %{customdata:+.2f}%<extra></extra>"), 2, 1)
    fig.add_trace(go.Scatter(x=t["일자"], y=t["괴리율"], name="괴리율", line=dict(color=INK, width=1.4), showlegend=False,
                             hovertemplate="괴리율 %{y:+.2f}%<extra></extra>"), 2, 1)
    fig.add_trace(go.Scatter(x=risk["일자"], y=risk["괴리율"], mode="markers", showlegend=False,
                             marker=dict(color=RISK, size=8, line=dict(color="#fff", width=1.5)), hoverinfo="skip"), 2, 1)
    fig.add_trace(go.Scatter(x=warn["일자"], y=warn["괴리율"], mode="markers", showlegend=False,
                             marker=dict(color="#fff", size=7, line=dict(color=WARN, width=2)), hoverinfo="skip"), 2, 1)
    fig.add_hline(y=0, line_color="#C4C8CD", line_width=1, row=2, col=1)
    e = t.iloc[-1]
    fig.add_annotation(x=e["일자"], y=e["종가"], text=f"종가 {e['종가']:,.0f}", xanchor="left", showarrow=False,
                       xshift=4, yshift=8, font=dict(color=DOWN, size=11), row=1, col=1)
    fig.add_annotation(x=e["일자"], y=e["NAV"], text=f"NAV {e['NAV']:,.0f}", xanchor="left", showarrow=False,
                       xshift=4, yshift=-8, font=dict(color=NAVG, size=11), row=1, col=1)
    fig.add_annotation(x=e["일자"], y=e["괴리율"], text=f"{e['괴리율']:+.2f}%", xanchor="left", showarrow=False,
                       xshift=4, font=dict(color=INK, size=11), row=2, col=1)
    fig.update_layout(height=h, margin=dict(l=0, r=58, t=28, b=0), plot_bgcolor="white", paper_bgcolor="white",
                      hovermode="x unified", font=dict(family="Noto Sans KR, sans-serif", size=11, color=SUB),
                      showlegend=False)
    for a in fig.layout.annotations[:2]:
        a.update(x=0, xanchor="left", font=dict(size=11, color=SUB))
    fig.update_xaxes(showgrid=False, linecolor=LINE, tickformat="%m.%d" if days and days <= 182 else "%y.%m",
                     range=[t["일자"].min() - timedelta(days=bw), t["일자"].max() + timedelta(days=bw)])
    fig.update_yaxes(gridcolor="#F3F4F6", side="left", zeroline=False)
    fig.update_yaxes(tickformat=",", row=1, col=1)
    fig.update_yaxes(ticksuffix="%", row=2, col=1)
    html(f'<div class="lg"><i style="background:{DOWN}"></i>종가<i class="dash" style="border-color:{NAVG}"></i>NAV'
         f'<i class="dot" style="background:{RISK}"></i>위험일<i class="ring" style="border-color:{WARN}"></i>주의일'
         f'<i class="box"></i>평소 범위</div>')
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})




def gap_bars(t, focus=None, h=300):
    """괴리율 막대: 평소 상단(점선)을 넘은 날 = 빨강(하루 대기), 평소 하단 아래 = 파랑(싸게 살 기회), 나머지 = 회색."""
    t = t.copy()
    t["x"] = t["일자"].dt.strftime("%y.%m.%d")
    col = np.where(t["위험일"], RISK, np.where(t["괴리율"] < t["하한"], DOWN, "#C9CDD2"))
    fig = go.Figure()
    fig.add_trace(go.Bar(x=t["x"], y=t["괴리율"], marker=dict(color=col, line_width=0),
                         customdata=t["상한"], hovertemplate="%{x}  괴리율 %{y:+.2f}%<br>평소 상단 %{customdata:+.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=t["x"], y=t["상한"], mode="lines", line=dict(color=INK, width=1.2, dash="dot", shape="hv"),
                             hoverinfo="skip"))
    fig.add_hline(y=0, line_color="#8E949B", line_width=1)
    e = t.iloc[-1]
    fig.add_annotation(x=e["x"], y=e["상한"], text="평소 상단", xanchor="left", showarrow=False, xshift=6,
                       font=dict(color=INK, size=11))
    if focus is not None:
        f = t[t["일자"] == focus].iloc[0]
        fig.add_annotation(x=f["x"], y=f["괴리율"], text=f"{focus:%m.%d}  {f['괴리율']:+.2f}%", showarrow=True, arrowhead=0,
                           ax=0, ay=-26, font=dict(color=RISK, size=12), arrowcolor=RISK)
        nx = t[t["일자"] > focus].head(1)
        if len(nx):
            n = nx.iloc[0]
            fig.add_annotation(x=n["x"], y=n["괴리율"], text=f"다음 날 {n['괴리율']:+.2f}%", showarrow=True, arrowhead=0,
                               ax=34, ay=26 if n["괴리율"] >= 0 else 22, font=dict(color=INK, size=11), arrowcolor="#8E949B")
    fig.update_layout(height=h, margin=dict(l=0, r=62, t=30, b=0), plot_bgcolor="white", paper_bgcolor="white",
                      showlegend=False, bargap=0.25, hovermode="closest",
                      font=dict(family="Noto Sans KR, sans-serif", size=11, color=SUB))
    step = max(1, len(t) // 4)
    tv = list(t["x"].iloc[::step])
    fig.update_xaxes(type="category", showgrid=False, linecolor=LINE, ticks="", tickvals=tv, ticktext=[v[3:] for v in tv])
    fig.update_yaxes(gridcolor="#F1F2F4", ticksuffix="%", zeroline=False, side="left", nticks=5)
    html(f'<div class="lg"><i class="box" style="background:{RISK}"></i>하루 대기<i class="box" style="background:{DOWN}"></i>싸게 살 기회'
         f'<i class="box" style="background:#C9CDD2"></i>평소 수준<i class="dash" style="border-color:{INK}"></i>평소 상단</div>')
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ---------------------------------------------------------------- 상단 바 · 종목 검색
html('<div class="top"><span class="logo"><i></i>포착증권</span><span class="svc">ETF 괴리율 노트</span></div>')
codes = list(ETFS) + [c for c in NAMES.index if c not in ETFS]
if "code" not in st.session_state:
    st.session_state.code = "412570"
qp = st.query_params.get("code")
if qp in NAMES.index and st.session_state.get("qp_used") != qp:
    st.session_state.code = qp
    st.session_state.qp_used = qp
code = st.selectbox("종목 검색", codes, key="code", label_visibility="collapsed",
                    format_func=lambda c: f"{ETFS.get(c) or NAMES.get(c, c)}  {c}")
if st.query_params.get("code") != code:
    st.query_params["code"] = code
    st.session_state.qp_used = code
ETF_NAME = ETFS.get(code) or NAMES.get(code, code)
window = st.session_state.get("window", core.WINDOW)
t_all = signals(code, window)
t_all["주의일"] = (~t_all["위험일"]) & (t_all["괴리율"] > 0) & (t_all["Z"] > 1.5)
last_i = t_all.index[-1]
last_day = t_all["일자"].max()
yr = t_all[t_all["일자"] > last_day - timedelta(days=365)]
yr_risk = yr[yr["위험일"]]

# ---------------------------------------------------------------- 기준일 (오늘 또는 과거 위험일로 되돌려 보기)
day_opts = [last_i] + list(yr_risk.index[::-1])
pick = st.selectbox("기준일", day_opts, key=f"day_{code}_{window}", label_visibility="collapsed",
                    format_func=lambda i: (f"기준일  {t_all.at[i, '일자']:%Y.%m.%d}  (최근 장마감)" if i == last_i
                                           else f"과거 위험일로 되돌려 보기  {t_all.at[i, '일자']:%Y.%m.%d}"))
r = t_all.loc[pick]
past = pick != last_i
gap, lo, hi = r["괴리율"], r["하한"], r["상한"]
nav, px = r["NAV"], r["종가"]

if pd.isna(lo):
    op, oc, why = "판단 보류", SUB, "판정에 필요한 과거 데이터가 부족해요."
elif r["위험일"]:
    op, oc = "하루 대기", RISK
    why = f"실제 가치보다 {gap:.2f}% 비싸게 거래됐어요. 이 종목은 평소 {hi:+.2f}%까지만 비싸요."
elif gap < lo:
    op, oc = "싸게 살 기회", DOWN
    why = f"실제 가치보다 {abs(gap):.2f}% 싸게 거래됐어요. 평소보다 크게 싼 날이에요."
else:
    op, oc = "매수 가능", "#2E7D4F"
    why = f"가격이 실제 가치와 평소만큼만 달라요 ({gap:+.2f}%). 괴리율 때문에 미룰 이유는 없어요."
extra_won = 1_000_000 * gap / (100 + gap)
lev = " · 레버리지" if ("레버리지" in ETF_NAME or "2X" in ETF_NAME) else ""
src = "저장된 데이터" if offline or err else "KRX 공식 데이터"
html(f"""
<div class="note-card">
  <div class="nc-top"><span>포착증권 ETF 노트</span><span class="num">{r['일자']:%Y.%m.%d} 장마감</span></div>
  <div class="nc-name">{escape(ETF_NAME)}</div>
  <div class="nc-code">{code} · ETF{lev}</div>
  <div class="nc-op"><span class="nc-lab">투자의견<small>괴리율 기준</small></span>
    <span class="stamp" style="color:{oc};border-color:{oc}">{op}</span></div>
  <div class="nc-why">{why}</div>
  <div class="nc-nums num">
    <div><span>시장가격</span><b>{px:,.0f}원</b><small>거래소에서 산 값</small></div>
    <div><span>실제 가치</span><b>{nav:,.0f}원</b><small>담긴 주식의 값(NAV)</small></div>
    <div><span>괴리율</span><b style="color:{color_of(gap)}">{gap:+.2f}%</b><small>평소 {lo:+.1f} ~ {hi:+.1f}%</small></div>
  </div>
  <div class="nc-won">100만 원어치를 사면 실제 가치보다 <b style="color:{color_of(gap)}">{abs(extra_won):,.0f}원 {"더" if extra_won > 0 else "덜"}</b> 내는 셈이에요.</div>
</div>""".replace("평소 nan ~ nan%", "평소 범위 계산 전"))

# 과거로 되돌려 봤다면: 다음 날 결과
if past:
    pos = t_all.index.get_loc(pick)
    if pos + 1 < len(t_all):
        n = t_all.iloc[pos + 1]
        won_next = 1_000_000 * n["괴리율"] / (100 + n["괴리율"])
        saved = extra_won - won_next
        good = saved > 0
        html(f"""<div class="after {'ok' if good else 'bad'}">
<div class="af-t">다음 날 ({n['일자']:%m.%d}) 실제로는</div>
<div class="af-b">괴리율 {gap:+.2f}% → <b>{n['괴리율']:+.2f}%</b></div>
<div class="af-s">그날 사지 않고 다음 날 샀다면 100만 원당 <b>{abs(saved):,.0f}원 {"아꼈어요" if good else "더 냈어요"}</b>.</div></div>""")

# ---------------------------------------------------------------- 그래프
html('<div class="band"></div><h3 class="sec">매일의 괴리율</h3>'
     '<div class="say2">막대 하나가 하루예요. 점선(평소 상단)을 넘어 빨간 날이 \'하루 대기\' 의견이 나온 날이에요.</div>')
if past:
    pos = t_all.index.get_loc(pick)
    gap_bars(t_all.iloc[max(0, pos - 30): pos + 12], focus=r["일자"])
else:
    days = PERIODS[st.segmented_control("기간", ["1개월", "3개월", "6개월", "1년"], default="3개월", key="p1",
                                        label_visibility="collapsed") or "3개월"]
    gap_bars(t_all[t_all["일자"] > last_day - timedelta(days=days)])

# 이 종목 기록 한 줄
saves = -yr_risk["괴리변화1"].dropna()
if len(saves):
    up = len(saves) - int((saves > 0).sum())
    html(f'<div class="rec"><b>이 종목 성적표</b> 지난 1년 \'하루 대기\' 의견이 나온 날 {len(saves)}번 중 '
         f'<b>{(saves > 0).sum()}번</b>은 다음 날 괴리율이 줄어 더 싸게 살 수 있었어요'
         + (f', {up}번은 오히려 더 비싸졌어요' if up else '') + '.'
         '<span>오늘 의견을 얼마나 믿을지 보는 기록이에요. 위 메뉴에서 그날로 되돌려 볼 수 있어요.</span></div>')

# ---------------------------------------------------------------- 더 알아보기 (접어 둠)
html('<div class="band"></div>')
flags = core.cause_flags(r)
rows_c = [
    ("사려는 사람 쏠림", "매수 쏠림", f"가격이 실제 가치보다 {r['초과상승']:.1f}%p 더 올랐어요" if flags["매수 쏠림"] else "가격과 실제 가치가 비슷하게 움직였어요"),
    ("거래량", "거래량", f"평소의 {r['거래량배수']:.1f}배 거래됐어요" if flags["거래량"] else "평소 수준이에요"),
    ("가격 출렁임", "가격 변동 폭", f"하루 가격 폭이 평소의 {r['변동폭배수']:.1f}배였어요" if flags["가격 변동 폭"] else "평소 수준이에요"),
    ("LP 공급", "LP 설정", "괴리가 큰데 새 물량이 나오지 않았어요" if flags["LP 설정"] else "특이점 없어요"),
]
with st.expander(f"왜 이런 괴리가 생겼을까  ({sum(flags.values())}개 신호)"):
    html("".join(f'<div class="sig"><span class="badge {"risk" if flags[k] else "ok"}">{"신호" if flags[k] else "보통"}</span>'
                 f'<b>{nm}</b><span>{msg}</span></div>' for nm, k, msg in rows_c)
         + '<div class="note">KRX 일별 데이터로 잰 대리 지표예요. 함께 나타났다는 뜻이지 원인이라고 단정할 수는 없어요.</div>')

U = universe(raw["일자"].max(), core.ENGINE_VERSION)
d0 = U[(U["일자"] == U["일자"].max()) & (U["거래량"] > 0)]
risky = d0[d0["위험일"] & (d0["괴리율"] >= 0.5) & ~d0["NAV주도"]].sort_values("괴리율", ascending=False)
with st.expander(f"오늘 '하루 대기' 의견이 나온 다른 ETF  ({len(risky)}개)"):
    if risky.empty:
        html('<div class="note">오늘은 없어요.</div>')
    else:
        extra = "&offline=1" if offline else ""
        html('<div class="rank">' + "".join(
            f'<a href="?code={x["종목코드"]}{extra}" target="_self"><span class="no">{i}</span>'
            f'<span class="nm">{escape(x["종목명"])}<small>{x["종목코드"]}</small></span>'
            f'<span class="rt num" style="color:{RISK}">{x["괴리율"]:+.2f}%<small>괴리율</small></span></a>'
            for i, (_, x) in enumerate(risky.head(10).iterrows(), 1)) + '</div>'
             f'<div class="note">상장 ETF {int((U["일자"] == U["일자"].max()).sum()):,}개를 같은 기준으로 훑었어요. 누르면 그 종목 노트로 가요.</div>')

with st.expander("분석 근거와 판정 기준"):
    keys = ["매수 쏠림", "거래량", "가격 변동 폭", "LP 설정"]
    lab = {"매수 쏠림": "사려는 사람 쏠림", "거래량": "거래량", "가격 변동 폭": "가격 출렁임", "LP 설정": "LP 공급 부족"}
    normal = yr[~yr["위험일"] & yr["Z"].notna()]
    if len(yr_risk) >= 2:
        fl_r = pd.DataFrame([core.cause_flags(x) for _, x in yr_risk.iterrows()])
        fl_n = pd.DataFrame([core.cause_flags(x) for _, x in normal.iterrows()])
        body = ""
        for k in keys:
            a1, b1 = int(fl_r[k].sum()), int(len(fl_r) - fl_r[k].sum())
            a2, b2 = int(fl_n[k].sum()), int(len(fl_n) - fl_n[k].sum())
            p = stats.fisher_exact([[a1, b1], [a2, b2]], alternative="greater").pvalue
            body += (f'<tr><td>{lab[k]}</td><td class="num">{fl_r[k].mean() * 100:.0f}%</td>'
                     f'<td class="num">{fl_n[k].mean() * 100:.0f}%</td><td>{"있음" if p < 0.05 else "없음"}</td></tr>')
        html(f'<div class="say2"><b>이 종목 1년: 신호가 뜬 날의 비율</b></div>'
             f'<table class="hist"><tr><th>신호</th><th>위험일</th><th>평소</th><th>차이</th></tr>{body}</table>'
             '<div class="note">차이 = Fisher 정확검정 p &lt; 0.05.</div>')
    stat = {}
    for levv in (True, False):
        g = U[U["레버리지"] == levv]
        stat[levv] = (g["종목코드"].nunique(), int(g["위험일"].sum()), g.loc[g["위험일"], "괴리율"].mean())
    html(f'<div class="say2" style="margin-top:1rem"><b>전체 ETF 1년: 레버리지 vs 일반</b></div>'
         f'<table class="hist"><tr><th></th><th>레버리지 {stat[True][0]}개</th><th>일반 {stat[False][0]:,}개</th></tr>'
         f'<tr><td>위험일 평균 괴리율</td><td class="num">{stat[True][2]:+.2f}%</td><td class="num">{stat[False][2]:+.2f}%</td></tr></table>')
    st.slider("평소 범위를 정하는 기간 (거래일)", 10, 60, window, step=5, key="window_w",
              on_change=lambda: st.session_state.update(window=st.session_state.window_w))
    html('<div class="note">괴리율 = (시장가격 − NAV) ÷ NAV × 100. 평소 범위 = 직전 기간 괴리율 평균 ± 표준편차 2배. '
         '하루 대기 = 괴리율이 양수이면서 평소 범위 위쪽을 넘은 날(Z &gt; 2). '
         f'데이터: KRX 공식 Open API ETF 일별매매정보, {src}. 실시간 시세가 아닙니다.</div>')
if err:
    st.caption(err)

html('<div class="foot">포착증권은 ENG3510 인공지능을 위한 데이터 분석 수업 프로젝트를 위해 만든 가상 서비스이며, '
     '실제 증권사가 아닙니다. 투자의견은 괴리율만 본 참고 정보이며 투자 권유가 아닙니다.</div>')
