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
.lg {{ display: flex; flex-wrap: wrap; align-items: center; gap: .25rem .8rem; font-size: .78rem; color: {INK}; margin: .2rem 0 1rem; }}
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
[data-testid="stExpander"] summary p {{ font-size: .92rem; font-weight: 500; }}
.note-card {{ border: 1px solid {LINE}; border-top: 4px solid {BRAND}; border-radius: 4px; padding: .9rem 1rem 1rem; margin-top: .9rem; }}
.nc-top {{ display: flex; justify-content: space-between; font-size: .75rem; color: {SUB}; padding-bottom: .55rem; border-bottom: 1px solid #F0F1F3; }}
.nc-top span:first-child {{ font-weight: 700; color: {BRAND_INK}; }}
.nc-name {{ font-size: 1.2rem; font-weight: 700; color: {INK}; margin-top: .7rem; letter-spacing: -.02em; line-height: 1.3; }}
.nc-code {{ font-size: .78rem; color: {SUB}; }}
.nc-lab {{ font-size: .95rem; font-weight: 700; color: {INK}; }}
.nc-lab small {{ display: block; font-size: .72rem; color: {SUB}; font-weight: 400; }}
.stamp {{ font-size: 1.45rem; font-weight: 700; border: 2.5px solid; border-radius: 6px; padding: .15rem .8rem; letter-spacing: -.01em; transform: rotate(-3deg); }}
.nc-why {{ font-size: .93rem; color: #3A3F45; line-height: 1.6; }}
.nc-nums {{ display: grid; grid-template-columns: repeat(3, 1fr); margin: .9rem 0 .2rem; border-top: 1px solid #F0F1F3; border-bottom: 1px solid #F0F1F3; }}
.nc-nums div {{ padding: .6rem 0; text-align: center; }}
.nc-nums div + div {{ border-left: 1px solid #F0F1F3; }}
.nc-nums span {{ display: block; font-size: .75rem; color: {SUB}; }}
.nc-nums b {{ display: block; font-size: 1.1rem; color: {INK}; margin: .1rem 0; }}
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
.nc-head {{ display: flex; justify-content: space-between; align-items: center; gap: .8rem; margin-top: .75rem; }}
.nc-op {{ text-align: center; flex: none; }}
.nc-op small {{ display: block; font-size: .72rem; color: {SUB}; margin-top: .45rem; }}
.nc-sig {{ display: flex; flex-wrap: wrap; align-items: center; gap: .35rem; margin-top: .8rem; }}
.nc-sl {{ font-size: .75rem; color: {SUB}; margin-right: .2rem; }}
.cz {{ font-size: .75rem; color: #A3A9B1; border: 1px solid #E3E5E8; border-radius: 3px; padding: .1rem .4rem; }}
.cz.on {{ color: #fff; background: #13213B; border-color: #13213B; }}
.sec-row {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: .3rem; }}
.kpi {{ font-size: .8rem; color: {SUB}; }}
.kpi b {{ color: {INK}; }}
.fair {{ display: flex; align-items: baseline; gap: .5rem; flex-wrap: wrap; font-size: .9rem; margin-top: .2rem; }}
.fair span {{ color: {SUB}; }}
.fair b {{ font-size: 1.05rem; color: {INK}; }}
.fair em {{ font-style: normal; font-size: .78rem; color: {SUB}; }}
.fair.lim b {{ color: #2E7D4F; }}
.acct {{ margin-top: .7rem; padding: .7rem .8rem; border: 1px solid #E6E8EB; border-radius: 6px; font-size: .85rem; }}
.ac-h {{ display: flex; justify-content: space-between; }}
.ac-h span {{ color: {SUB}; }}
.ac-p {{ margin-top: .3rem; color: {SUB}; }}
.ac-o {{ margin-top: .45rem; border-top: 1px solid #EEF0F2; }}
.od {{ display: grid; grid-template-columns: 2.6rem 1fr 2.2rem 4.2rem 5rem; gap: .3rem; padding: .3rem 0; border-bottom: 1px solid #F3F4F6; }}
.od span:nth-child(n+4) {{ text-align: right; }}
.od .st {{ font-size: .72rem; color: #2E7D4F; }}
.od .st.wait {{ color: #E08A00; }}
.od span:nth-child(2) {{ overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}
.ac-e {{ margin-top: .3rem; color: {SUB}; font-size: .8rem; }}
.st-key-order [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap !important; align-items: flex-end; gap: .5rem; }}
.st-key-order [data-testid="stColumn"] {{ min-width: 0 !important; width: auto !important; flex: 1.5 1 0 !important; }}
.st-key-order [data-testid="stColumn"]:nth-child(n+2) {{ flex: 1 1 0 !important; }}
.st-key-sell button {{ background: {DOWN} !important; border-color: {DOWN} !important; height: 2.6rem; }}
.st-key-sell button p {{ color: #fff !important; font-weight: 700; font-size: 1rem; }}
.st-key-buy button {{ background: {RISK} !important; border-color: {RISK} !important; height: 2.6rem; }}
.st-key-buy button p {{ color: #fff !important; font-weight: 700; font-size: 1rem; }}
.dlg-w {{ font-size: 1.15rem; font-weight: 700; color: {RISK}; margin-bottom: .4rem; }}
.dlg-ok {{ font-size: 1.15rem; font-weight: 700; color: #2E7D4F; margin-bottom: .4rem; }}
.dlg-t {{ font-size: .95rem; line-height: 1.6; color: {INK}; }}
.dlg-f {{ background: #FFF8DC; border-radius: 4px; padding: .6rem .75rem; margin: .8rem 0 .4rem; font-size: .9rem; }}
</style>
""", unsafe_allow_html=True)

BAND = '<div class="band"></div>'


def html(s):
    st.markdown(s, unsafe_allow_html=True)


# ---------------------------------------------------------------- 데이터
@st.cache_data(ttl=3600, show_spinner="최신 시세를 불러오는 중…")
def load(engine_version: int):
    df = core.load_cache()
    df, _, err = core.update_cache(df, get_key())
    return df, err


raw, err = load(core.ENGINE_VERSION)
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



def price_chart(t, h=330):
    """시장가격·NAV 선 + 위험일(빨간 점·세로 띠) + 주의일(주황 동그라미), 오른쪽 끝에 마지막 값. 증권사 차트처럼 단순하게."""
    risk = t[t["위험일"]]
    warn = t[(~t["위험일"]) & (t["괴리율"] > 0) & (t["Z"] > 1.5)]
    fig = go.Figure()
    for d in risk["일자"]:
        fig.add_shape(type="rect", xref="x", yref="paper", x0=d - timedelta(days=1.2), x1=d + timedelta(days=1.2),
                      y0=0, y1=1, fillcolor=RISK, opacity=0.08, line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=t["일자"], y=t["NAV"], name="NAV", line=dict(color=NAVG, width=1.4),
                             hovertemplate="NAV %{y:,.0f}원<extra></extra>"))
    fig.add_trace(go.Scatter(x=t["일자"], y=t["종가"], name="시장가격", line=dict(color=DOWN, width=1.8),
                             customdata=t["괴리율"], hovertemplate="시장가격 %{y:,.0f}원 · 괴리율 %{customdata:+.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=risk["일자"], y=risk["종가"], mode="markers", name="고평가",
                             marker=dict(color=RISK, size=9, line=dict(color="#fff", width=1.5)), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=warn["일자"], y=warn["종가"], mode="markers", name="주의",
                             marker=dict(color="#fff", size=8, line=dict(color=WARN, width=1.8)), hoverinfo="skip"))
    e = t.iloc[-1]
    hi_lab = e["종가"] >= e["NAV"]
    fig.add_annotation(x=e["일자"], y=e["종가"], text=f"<b>시장가격 {e['종가']:,.0f}</b>", xanchor="left", showarrow=False,
                       xshift=4, yshift=8 if hi_lab else -8, font=dict(color=DOWN, size=11))
    fig.add_annotation(x=e["일자"], y=e["NAV"], text=f"<b>NAV {e['NAV']:,.0f}</b>", xanchor="left", showarrow=False,
                       xshift=4, yshift=-8 if hi_lab else 8, font=dict(color=NAVG, size=11))
    fig.update_layout(height=h, margin=dict(l=0, r=96, t=8, b=0), plot_bgcolor="white", paper_bgcolor="white",
                      showlegend=False, hovermode="x unified",
                      font=dict(family="Noto Sans KR, sans-serif", size=11, color=SUB))
    fig.update_xaxes(showgrid=False, showline=False, ticks="", tickformat="%-m월", dtick="M2",
                     range=[t["일자"].min() - timedelta(days=2), t["일자"].max() + timedelta(days=2)])
    fig.update_yaxes(gridcolor="#EEF0F3", tickformat=",", zeroline=False, nticks=5)
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    html(f'<div class="lg"><i style="background:{DOWN}"></i>시장가격<i style="background:{NAVG}"></i>NAV'
         f'<i class="dot" style="background:{RISK}"></i>고평가<i class="ring" style="border-color:{WARN}"></i>주의</div>')


# ---------------------------------------------------------------- 상단 바 · 종목 검색
html('<div class="top"><span class="logo"><i></i>포착증권</span><span class="svc">시장 왜곡 포착기</span></div>')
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

ETF_NAME = ETFS.get(code) or NAMES.get(code, code)
window = st.session_state.get("window", core.WINDOW)
t_all = signals(code, window)
r = t_all.iloc[-1]
last_day = r["일자"]
yr = t_all[t_all["일자"] > last_day - timedelta(days=365)]
yr_risk = yr[yr["위험일"]]
gap, lo, hi, nav, px = r["괴리율"], r["하한"], r["상한"], r["NAV"], r["종가"]

# ---------------------------------------------------------------- 의견 (증권 리포트식: 고평가·적정·저평가)
if pd.isna(lo):
    op, oc, act, why = "보류", SUB, "의견 없음", "판단에 필요한 데이터가 부족해요."
elif r["위험일"]:
    op, oc, act = "고평가", RISK, "단기 관망"
    why = f"실제 가치보다 {gap:.2f}% 비싸요. 평소 상단 {hi:+.2f}%를 넘었어요."
elif gap < lo:
    op, oc, act = "저평가", DOWN, "분할 매수 검토"
    why = f"실제 가치보다 {abs(gap):.2f}% 싸요. 평소 하단 {lo:+.2f}% 아래예요."
else:
    op, oc, act = "적정", "#2E7D4F", "괴리 부담 없음"
    why = f"괴리율 {gap:+.2f}%, 평소 범위({lo:+.1f} ~ {hi:+.1f}%) 안이에요."
flags = core.cause_flags(r)
sig_def = [("매수 쏠림", "매수 쏠림"), ("거래량 급증", "거래량"), ("가격 출렁임", "가격 변동 폭"), ("LP 공급 부족", "LP 설정")]
chips = "".join(f'<span class="cz{" on" if flags[k] else ""}">{nm}</span>' for nm, k in sig_def)
src = "저장된 데이터" if err else "KRX"
html(f"""
<div class="note-card">
  <div class="nc-top"><span>포착증권 ETF 노트</span><span class="num">{last_day:%Y.%m.%d} 장마감 · {src}</span></div>
  <div class="nc-head"><div><div class="nc-name">{escape(ETF_NAME)}</div><div class="nc-code">{code}</div></div>
    <div class="nc-op"><span class="stamp" style="color:{oc};border-color:{oc}">{op}</span><small>{act}</small></div></div>
  <div class="nc-why">{why}</div>
  <div class="nc-nums num">
    <div><span>시장가격</span><b>{px:,.0f}</b></div>
    <div><span>NAV</span><b>{nav:,.0f}</b></div>
    <div><span>괴리율</span><b style="color:{color_of(gap)}">{gap:+.2f}%</b></div>
  </div>
  <div class="nc-sig"><span class="nc-sl">괴리 신호</span>{chips}</div>
</div>""")

# ---------------------------------------------------------------- 주문 체크 (모의 주문 + 적정 매수가)
def tick_floor(v):
    u = 5 if v >= 2000 else 1          # ETF 호가 단위
    return int(v // u * u)


fair = tick_floor(nav * (1 + hi / 100)) if pd.notna(hi) else None
html('<div class="band"></div><h3 class="sec">주문 체크</h3>')
oa, ob, oc2 = st.container(key="order").columns([1.4, 1, 1])
amt = oa.number_input("주문 금액 (만 원)", min_value=1, max_value=100000, value=500, step=50, key="amt")
buy = ob.button("매수", type="primary", use_container_width=True, key="buy")
sell = oc2.button("매도", type="primary", use_container_width=True, key="sell")
extra = amt * 10000 * gap / (100 + gap)
if fair:
    ok = px <= fair
    html(f'<div class="fair num"><span>적정 매수가</span><b>{fair:,}원 이하</b>'
         f'<em>{"현재가가 적정 매수가 안이에요" if ok else f"현재가보다 {px - fair:,.0f}원 낮게 지정가 주문"}</em></div>')
lim = st.session_state.get("limit")
if lim and (lim["code"], lim["day"]) == (code, last_day):
    save = lim["amt"] * 10000 * (lim["px"] - lim["fair"]) / lim["px"]
    html(f'<div class="fair num lim"><span>지정가 주문(모의)</span><b>{lim["fair"]:,}원</b>'
         f'<em>{lim["amt"]:,}만 원어치를 지금 가격보다 약 {save:,.0f}원 덜 내고 사요</em></div>')

# 모의 계좌: 세션마다 1,000만 원으로 시작, 새로고침하면 처음으로 돌아감
SEED = 10_000_000
acct = st.session_state.setdefault("acct", {"cash": SEED, "orders": []})


def held(c):
    q = cost = 0
    for o in acct["orders"]:
        if o["code"] != c or o["state"] != "체결":
            continue
        if o["side"] == "매수":
            q, cost = q + o["qty"], cost + o["qty"] * o["price"]
        else:
            cost -= cost * o["qty"] / q if q else 0
            q -= o["qty"]
    return q, cost


def place(side, price, state="체결"):
    qty = int(amt * 10000 // price)
    if side == "매수":
        if qty < 1 or qty * price > acct["cash"]:
            return "모의 예수금이 부족해요."
        acct["cash"] -= qty * price
    else:
        qty = min(qty, held(code)[0])
        if qty < 1:
            return "모의 계좌에 이 ETF가 없어요. 먼저 매수해 보세요."
        acct["cash"] += qty * price
    acct["orders"].append({"code": code, "name": ETF_NAME, "side": side, "qty": qty, "price": int(price), "state": state})
    return f"모의 {side} {qty:,}주 {'접수' if state == '대기' else '체결'}. 실제 주문은 나가지 않아요."


q_now, c_now = held(code)
pl = q_now * nav - c_now
rows = "".join(
    f'<div class="od"><span class="st{" wait" if o["state"] == "대기" else ""}">{o["state"]}</span>'
    f'<span>{escape(o["name"])}</span><span style="color:{RISK if o["side"] == "매수" else DOWN}">{o["side"]}</span>'
    f'<span>{o["qty"]:,}주</span><span>{o["price"]:,}원</span></div>'
    for o in acct["orders"][::-1][:4])
html(f'<div class="acct num"><div class="ac-h"><span>모의 계좌</span><b>예수금 {acct["cash"]:,}원</b></div>'
     + (f'<div class="ac-p">보유 {q_now:,}주 · 실제 가치(NAV) 기준 평가손익 '
        f'<b style="color:{color_of(pl)}">{pl:+,.0f}원</b></div>' if q_now else "")
     + (f'<div class="ac-o">{rows}</div>' if rows else '<div class="ac-e">아직 주문이 없어요. 금액을 넣고 매수해 보세요.</div>')
     + '</div>')
if acct["orders"] and st.button("모의 계좌 처음으로", key="acct_reset"):
    st.session_state.acct = {"cash": SEED, "orders": []}
    st.session_state.pop("limit", None)
    st.rerun()


@st.dialog("주문 확인")
def confirm(side):
    if side == "매도":
        if pd.notna(lo) and gap < lo:
            html(f'<div class="dlg-w" style="color:{DOWN}">저평가 구간 매도 주의</div>'
                 f'<div class="dlg-t">괴리율이 <b>{gap:+.2f}%</b>예요. {amt:,}만 원어치를 지금 팔면 실제 가치보다 '
                 f'<b>약 {abs(extra):,.0f}원</b> 덜 받아요. 급하지 않다면 괴리가 줄어든 뒤 파는 게 유리해요.</div>')
        elif r["위험일"]:
            html(f'<div class="dlg-ok">고평가 구간 매도</div>'
                 f'<div class="dlg-t">괴리율이 <b>{gap:+.2f}%</b>예요. {amt:,}만 원어치를 지금 팔면 실제 가치보다 '
                 f'<b>약 {extra:,.0f}원</b> 더 받아요. 괴리는 보통 하루 만에 줄어서, 팔 계획이었다면 지금이 유리해요.</div>')
        else:
            html(f'<div class="dlg-ok">괴리 부담이 크지 않아요</div>'
                 f'<div class="dlg-t">괴리율 {gap:+.2f}%예요. 지금 팔아도 실제 가치와 큰 차이가 없어요.</div>')
        if st.button("매도", type="primary", use_container_width=True):
            st.session_state.toast = place("매도", px)
            st.rerun()
        return
    if r["위험일"]:
        html(f'<div class="dlg-w">고평가 구간 매수 주의</div>'
             f'<div class="dlg-t">{escape(ETF_NAME)}의 괴리율이 <b>{gap:+.2f}%</b>예요. '
             f'{amt:,}만 원을 지금 가격에 사면 실제 가치보다 <b>약 {extra:,.0f}원</b>을 더 내요.</div>'
             + (f'<div class="dlg-f num">적정 매수가 <b>{fair:,}원</b> 이하로 지정가 주문을 권해요.</div>' if fair else ""))
    else:
        html(f'<div class="dlg-ok">괴리 부담이 크지 않아요</div>'
             f'<div class="dlg-t">괴리율 {gap:+.2f}%, 평소 범위 안이에요. {amt:,}만 원 기준 차이는 약 {abs(extra):,.0f}원이에요.</div>')
    c1, c2 = st.columns(2)
    if c1.button("지정가로 바꾸기" if r["위험일"] else "취소", use_container_width=True):
        if r["위험일"] and fair:
            msg = place("매수", fair, "대기")
            if msg.startswith("모의 매수"):
                st.session_state.limit = {"code": code, "day": last_day, "fair": fair, "px": px, "amt": amt}
                msg = f"지정가 {fair:,}원으로 바꿨어요. " + msg
            st.session_state.toast = msg
        else:
            st.session_state.toast = "주문을 취소했어요."
        st.rerun()
    if c2.button("그래도 매수" if r["위험일"] else "매수", type="primary", use_container_width=True):
        st.session_state.toast = place("매수", px)
        st.rerun()


if buy:
    confirm("매수")
if sell:
    confirm("매도")
if "toast" in st.session_state:
    st.toast(st.session_state.pop("toast"))

# ---------------------------------------------------------------- 1년 차트
saves = -yr_risk["괴리변화1"].dropna()
hit = f'{(saves > 0).mean() * 100:.0f}%' if len(saves) else "–"
html(f'<div class="band"></div><div class="sec-row"><h3 class="sec">1년 차트</h3>'
     f'<span class="kpi">고평가 {len(yr_risk)}회 · 다음 날 괴리 축소 <b>{hit}</b></span></div>')
price_chart(yr)

# ---------------------------------------------------------------- 분석 근거 (접어 둠)
U = universe(raw["일자"].max(), core.ENGINE_VERSION)
with st.expander("분석 근거와 판정 기준"):
    keys = ["매수 쏠림", "거래량", "가격 변동 폭", "LP 설정"]
    lab = {"매수 쏠림": "매수 쏠림", "거래량": "거래량 급증", "가격 변동 폭": "가격 출렁임", "LP 설정": "LP 공급 부족"}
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
        html(f'<table class="hist"><tr><th>신호가 뜬 비율</th><th>고평가일</th><th>평소</th><th>차이</th></tr>{body}</table>')
    stat = {}
    for levv in (True, False):
        g = U[U["레버리지"] == levv]
        stat[levv] = (g["종목코드"].nunique(), g.loc[g["위험일"], "괴리율"].mean())
    html(f'<table class="hist" style="margin-top:.8rem"><tr><th>전체 ETF 1년</th><th>레버리지 {stat[True][0]}개</th>'
         f'<th>일반 {stat[False][0]:,}개</th></tr><tr><td>고평가일 평균 괴리율</td><td class="num">{stat[True][1]:+.2f}%</td>'
         f'<td class="num">{stat[False][1]:+.2f}%</td></tr></table>')
    st.slider("평소 범위를 정하는 기간 (거래일)", 10, 60, window, step=5, key="window_w",
              on_change=lambda: st.session_state.update(window=st.session_state.window_w))
    html('<div class="note">괴리율 = (시장가격 − NAV) ÷ NAV × 100<br>'
         '고평가 = 괴리율이 양수이면서 직전 기간 평균 + 표준편차 2배를 넘은 날 (Z &gt; 2)<br>'
         '매수 쏠림 = 가격 등락률 − NAV 등락률 ≥ 1%p · 거래량 급증 = 직전 평균의 1.5배 이상 · '
         '가격 출렁임 = 하루 고저폭이 직전 평균의 1.5배 이상 · LP 공급 부족 = 괴리 양수인데 상장좌수 증가 없음<br>'
         '데이터: KRX 공식 Open API ETF 일별매매정보 (장 마감 값, 실시간 아님)</div>')
if err:
    st.caption(err)

html('<div class="foot">포착증권은 ENG3510 인공지능을 위한 데이터 분석 수업 프로젝트를 위해 만든 가상 서비스이며, '
     '실제 증권사가 아닙니다. 의견은 괴리율만 본 참고 정보이며 투자 권유가 아닙니다.</div>')
