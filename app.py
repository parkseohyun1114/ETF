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
.lg i.box {{ width: 14px; height: 9px; background: rgba(30,95,209,0.14); }}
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


# ---------------------------------------------------------------- 상단 바 · 오늘 시장 · 종목 검색
html('<div class="top"><span class="logo"><i></i>포착증권</span><span class="svc">시장 왜곡 포착기</span></div>')
last_all = raw["일자"].max()
U = universe(last_all, core.ENGINE_VERSION)
n_all = int((U["일자"] == last_all).sum())
d0 = U[(U["일자"] == last_all) & (U["거래량"] > 0)]
risky = d0[d0["위험일"] & (d0["괴리율"] >= 0.5) & ~d0["NAV주도"]].sort_values("괴리율", ascending=False)
cheap = d0[(d0["Z"] < -core.Z_TH) & (d0["괴리율"] <= -0.5)].sort_values("괴리율")
with st.expander(f"오늘 시장  ·  비싸게 거래된 ETF {len(risky)}개  ·  싸게 {len(cheap)}개"):
    view = st.segmented_control("순위", ["비싸게 거래된 순", "싸게 거래된 순"], default="비싸게 거래된 순",
                                key="rank", label_visibility="collapsed") or "비싸게 거래된 순"
    hot = view.startswith("비싸")
    lst = risky if hot else cheap
    html(f'<div class="say2" style="margin-top:.4rem">{last_all:%m.%d} 상장 ETF {n_all:,}개 중 평소보다 크게 '
         + ('<b>비싸게</b>' if hot else '<b>싸게</b>') + ' 거래된 ETF예요. 누르면 그 종목으로 가요.</div>')
    if lst.empty:
        html('<div class="note">오늘은 해당하는 ETF가 없어요.</div>')
    else:
        extra = "&offline=1" if offline else ""
        rows = ""
        for i, (_, x) in enumerate(lst.head(10).iterrows(), 1):
            rows += (f'<a href="?code={x["종목코드"]}{extra}" target="_self"><span class="no">{i}</span>'
                     f'<span class="nm">{escape(x["종목명"])}<small>{x["종목코드"]} · 종가 {x["종가"]:,.0f}원</small></span>'
                     f'<span class="rt num" style="color:{color_of(x["괴리율"])}">{x["괴리율"]:+.2f}%<small>괴리율</small></span></a>')
        html(f'<div class="rank">{rows}</div>')
    html('<div class="note">거래가 없던 ETF와 괴리율이 ±0.5%보다 작은 ETF는 뺐어요. '
         + ('NAV가 갑자기 떨어져 생긴 괴리(분배금 추정)도 뺐어요.' if hot
            else '싸게 거래된 날은 분배금 전후처럼 이유가 있을 수 있어요.') + '</div>')

codes = list(ETFS) + [c for c in NAMES.index if c not in ETFS]
if "code" not in st.session_state:
    st.session_state.code = "412570"
qp = st.query_params.get("code")          # 오늘 시장 목록의 링크로 들어온 종목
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
now = t_all.iloc[-1]
last_day = t_all["일자"].max()
yr = t_all[t_all["일자"] > last_day - timedelta(days=365)]
yr_risk = yr[yr["위험일"]]
gap, lo, hi = now["괴리율"], now["하한"], now["상한"]
is_risk = bool(now["위험일"])
is_cheap = pd.notna(lo) and gap < lo

# ---------------------------------------------------------------- 종목 헤더 (현재가)
chg = now["전일대비"]
chg_pct = chg / (now["종가"] - chg) * 100 if pd.notna(chg) else np.nan
arrow = "▲" if chg > 0 else "▼" if chg < 0 else ""
src = "저장된 데이터" if offline or err else "KRX"
lev = '<span class="chip">레버리지</span>' if ("레버리지" in ETF_NAME or "2X" in ETF_NAME) else ""
state = ('<span class="badge risk">위험</span>' if is_risk else '<span class="badge cheap">할인</span>' if is_cheap
         else '<span class="badge ok">정상</span>' if pd.notna(lo) else "")
html(f"""
<div class="hd">
<div class="nm">{escape(ETF_NAME)}</div>
<div class="meta">{code}<span class="chip">ETF</span>{lev}</div>
<div class="px num" style="color:{color_of(chg)}">{now['종가']:,.0f}<small>원</small></div>
<div class="ch num" style="color:{color_of(chg)}">전일대비 {arrow} {abs(chg):,.0f} ({signed(chg_pct, '%')})</div>
<div class="strip num"><span>NAV<b>{now['NAV']:,.0f}</b></span>
<span>괴리율<b style="color:{color_of(gap)}">{gap:+.2f}%</b></span><span>판정 {state}</span></div>
<div class="meta">{now['일자']:%m.%d} 장마감 · {src} · 실시간 시세 아님</div>
</div>""")
if err:
    st.caption(err)

TABS = ["종합", "위험일 살펴보기", "더 보기"]
tab = st.segmented_control("메뉴", TABS, default="종합", key="tab", label_visibility="collapsed") or "종합"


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


LEGEND_NOTE = ('<div class="note" style="margin-top:0">빨간 띠·점 = 위험일(평소 범위를 크게 넘어 비싸게 거래된 날), '
               '주황 동그라미 = 주의일(위험일 직전 수준), 파란 띠 = 이 종목의 평소 괴리율 범위.</div>')

# ================================================================ 종합
if tab == "종합":
    if pd.isna(lo):
        say, tip = "판정에 필요한 과거 데이터가 부족해요.", "아직 판정할 데이터가 부족해요."
    elif is_risk:
        say = f"실제 가치(NAV)보다 <b>평소보다 크게 비싸게</b> 거래됐어요. 평소 괴리율은 {lo:+.2f}% ~ {hi:+.2f}%예요."
        tip = "급하지 않다면 하루 기다려 보세요. 이런 날은 다음 날 대부분 괴리가 줄었어요."
    elif is_cheap:
        say = f"실제 가치(NAV)보다 <b>평소보다 싸게</b> 거래됐어요. 평소 괴리율은 {lo:+.2f}% ~ {hi:+.2f}%예요."
        tip = "괴리율만 보면 사기에 나쁘지 않은 날이에요. 분배금 같은 이유가 있는지 함께 확인하세요."
    else:
        say = f"실제 가치(NAV)와 평소만큼만 차이 나요. 평소 괴리율 {lo:+.2f}% ~ {hi:+.2f}% 안이에요."
        tip = "괴리율 때문에 매수를 미룰 이유는 없어요."
    bar = ""
    if pd.notna(lo):
        a, b = min(lo, gap) - 0.5, max(hi, gap) + 0.5
        pos = lambda v: (v - a) / (b - a) * 100
        bar = (f'<div class="range"><div class="bd" style="left:{pos(lo):.1f}%;width:{pos(hi) - pos(lo):.1f}%"></div>'
               f'<div class="dot" style="left:{pos(gap):.1f}%;background:{RISK if is_risk else INK}"></div></div>'
               f'<div class="range-lab num"><span>평소 하단 {lo:+.2f}%</span><span>오늘 {gap:+.2f}%</span>'
               f'<span>평소 상단 {hi:+.2f}%</span></div>')
    html(f"""<div style="height:.9rem"></div><h3 class="sec">오늘의 괴리율 진단</h3><div class="diag">
<div class="row1"><span class="val num" style="color:{color_of(gap)}">{gap:+.2f}%</span>{state}</div>
<div class="say">{say}</div>{bar}<div class="tip"><b>조언</b>{tip}</div></div>""")
    with st.expander("NAV·괴리율이 뭐예요?"):
        html('<div class="say2"><b>시장가격</b>: 거래소에서 사람들이 이 ETF를 실제로 사고판 가격이에요. 여기서는 그날 종가예요.<br>'
             '<b>NAV(실제 가치)</b>: ETF가 담고 있는 주식·현금의 가치를 1주 기준으로 나눈 값이에요. '
             '운용사가 장 마감 후 그날 종가로 계산해 공시해요.<br>'
             '<b>괴리율</b>: (시장가격 − NAV) ÷ NAV × 100. NAV 10,000원인데 10,200원에 거래되면 +2%, 즉 200원 더 내고 사는 셈이에요.</div>')

    html(BAND)
    days = PERIODS[st.segmented_control("기간", list(PERIODS), default="6개월", key="p1",
                                        label_visibility="collapsed") or "6개월"]
    t = t_all if days is None else t_all[t_all["일자"] > last_day - timedelta(days=days)]
    gap_chart(t, days)
    html(LEGEND_NOTE)

    html(BAND)
    last_risk = t_all.loc[t_all["위험일"], "일자"].max()
    cells = [
        ("NAV", f"{now['NAV']:,.2f}"), ("괴리율", signed(gap, "%")),
        ("평소 범위", "–" if pd.isna(lo) else f"{lo:+.1f}~{hi:+.1f}%"), ("1년 위험일", f"{len(yr_risk)}일"),
        ("거래량", f"{now['거래량']:,.0f}"), ("최근 위험일", "없음" if pd.isna(last_risk) else f"{last_risk:%y.%m.%d}"),
    ]
    html('<h3 class="sec">투자정보</h3><div class="grid num">'
         + "".join(f"<div><span>{k}</span><b>{v}</b></div>" for k, v in cells) + "</div>")

    html(BAND + '<h3 class="sec">사기 전에 계산해 보기</h3>')
    ca, cb = st.columns([1, 1.4])
    amt = ca.number_input("살 금액 (만 원)", min_value=1, max_value=100000, value=100, step=10)
    won = amt * 10000 * gap / (100 + gap)
    cb.markdown(f'<div class="calc">{amt:,}만 원어치를 오늘 종가에 사면 실제 가치(NAV)보다 '
                f'<b style="color:{color_of(gap)}">약 {abs(won):,.0f}원 {"더 내요" if won > 0 else "덜 내요"}</b>.</div>',
                unsafe_allow_html=True)

# ================================================================ 위험일 살펴보기
elif tab == "위험일 살펴보기":
    rl = t_all[t_all["위험일"]].reset_index()
    html('<div style="height:.9rem"></div>')
    if rl.empty:
        html('<div class="note">이 종목은 위험일이 없었어요.</div>')
    else:
        saves = -yr_risk["괴리변화1"].dropna()
        if len(saves):
            html(f'<div class="hero"><span>최근 1년 위험일 {len(yr_risk)}번, 하루만 기다렸다면</span>'
                 f'<b>{len(saves)}번 중 {(saves > 0).sum()}번</b> 더 싸게 살 수 있었어요'
                 f'<em>평균 {saves.mean():.2f}%p 덜 냄</em></div>')
        kk = f"ri_{code}_{window}"
        st.session_state.setdefault(kk, len(rl) - 1)
        c1, c2, c3 = st.container(key="stepper").columns([1, .55, 1])
        if c1.button("◀ 이전 위험일", use_container_width=True, disabled=st.session_state[kk] <= 0):
            st.session_state[kk] -= 1
        if c3.button("다음 위험일 ▶", use_container_width=True, disabled=st.session_state[kk] >= len(rl) - 1):
            st.session_state[kk] += 1
        k = st.session_state[kk]
        c2.markdown(f'<div class="stepn num">{k + 1} / {len(rl)}<small>전체 위험일</small></div>', unsafe_allow_html=True)
        r = rl.iloc[k]
        pos_i = int(r["index"])
        seg = t_all.iloc[max(0, pos_i - 30): pos_i + 15]
        gap_chart(seg, 91, focus=r["일자"], h=380)

        nxt = r["괴리율"] + r["괴리변화1"] if pd.notna(r["괴리변화1"]) else np.nan
        flags = core.cause_flags(t_all.loc[pos_i])
        rows_c = [
            ("시장 수급", "매수 쏠림", f"가격이 NAV보다 {r['초과상승']:.1f}%p 더 올랐어요. 사려는 사람이 몰렸어요"
             if flags["매수 쏠림"] else "가격과 NAV가 비슷하게 움직였어요"),
            ("거래량", "거래량", f"평소의 {r['거래량배수']:.1f}배로 많이 거래됐어요" if flags["거래량"] else "평소 수준이에요"),
            ("호가 상황", "가격 변동 폭", f"하루 가격 폭이 평소의 {r['변동폭배수']:.1f}배라 호가가 얇았을 수 있어요"
             if flags["가격 변동 폭"] else "평소 수준이에요"),
            ("LP 활동", "LP 설정", "괴리가 큰데 새 주식을 공급하지 않았어요" if flags["LP 설정"] else "특이점 없어요"),
        ]
        sig = "".join(f'<div class="sig"><span class="badge {"risk" if flags[key] else "ok"}">{"신호" if flags[key] else "보통"}</span>'
                      f'<b>{name}</b><span>{msg}</span></div>' for name, key, msg in rows_c)
        res = ("–" if pd.isna(nxt) else
               f'다음 날 괴리율 <b>{nxt:+.2f}%</b>, 하루 기다렸다면 <b style="color:{DOWN if r["괴리변화1"] < 0 else UP}">'
               f'{-r["괴리변화1"]:+.2f}%p</b> {"덜" if r["괴리변화1"] < 0 else "더"} 냈어요.')
        html(f"""<div class="dayc"><div class="d1"><span class="num">{r['일자']:%Y.%m.%d}</span>
<b class="num" style="color:{RISK}">괴리율 {r['괴리율']:+.2f}%</b></div>
<div class="d2 num">평소 범위 {r['하한']:+.2f}% ~ {r['상한']:+.2f}% · {res}</div>
<div class="d3">이날 함께 나타난 신호</div>{sig}
<div class="note">KRX 일별 데이터에는 투자자별 매매와 호가창이 없어서 가격·NAV·고가·저가·상장좌수로 대신 쟀어요. 원인이라고 단정할 수는 없어요.</div></div>""")

        with st.expander(f"최근 1년 위험일 전체 표 ({len(yr_risk)}일)"):
            body = ""
            for _, x in yr_risk.iloc[::-1].iterrows():
                sv = -x["괴리변화1"]
                nx = x["괴리율"] + x["괴리변화1"]
                body += (f'<tr><td class="num">{x["일자"]:%Y.%m.%d}</td><td class="num" style="color:{RISK}">{x["괴리율"]:+.2f}%</td>'
                         f'<td class="num">{signed(nx, "%")}</td><td class="num">{"–" if pd.isna(sv) else f"{sv:+.2f}%p"}</td></tr>')
            html(f'<table class="hist"><tr><th>날짜</th><th>그날</th><th>다음 날</th><th>아낀 몫</th></tr>{body}</table>'
                 '<div class="note">아낀 몫 = 그날 괴리율 − 다음 날 괴리율.</div>')

# ================================================================ 더 보기
else:
    keys = ["매수 쏠림", "거래량", "가격 변동 폭", "LP 설정"]
    lab = {"매수 쏠림": "시장 수급", "거래량": "거래량", "가격 변동 폭": "호가 상황", "LP 설정": "LP 공급 부족"}
    normal = yr[~yr["위험일"] & yr["Z"].notna()]
    html(f'<h3 class="sec" style="margin-top:.9rem">위험일에 자주 나타난 신호<small>최근 1년 통계</small></h3>'
         '<div class="say2">\'위험일 살펴보기\'가 하루씩 본다면, 여기는 1년 치 위험일을 모아 평소와 비교해요.</div>')
    if len(yr_risk) < 2:
        html('<div class="note">위험일이 2일 이상 있어야 비교할 수 있어요.</div>')
    else:
        fl_r = pd.DataFrame([core.cause_flags(x) for _, x in yr_risk.iterrows()])
        fl_n = pd.DataFrame([core.cause_flags(x) for _, x in normal.iterrows()])
        body = ""
        for k in keys:
            a1, b1 = int(fl_r[k].sum()), int(len(fl_r) - fl_r[k].sum())
            a2, b2 = int(fl_n[k].sum()), int(len(fl_n) - fl_n[k].sum())
            p = stats.fisher_exact([[a1, b1], [a2, b2]], alternative="greater").pvalue
            body += (f'<tr><td>{lab[k]}</td><td class="num">{fl_r[k].mean() * 100:.0f}%</td>'
                     f'<td class="num">{fl_n[k].mean() * 100:.0f}%</td><td>{"있음" if p < 0.05 else "없음"}</td></tr>')
        html(f'<table class="hist"><tr><th>신호</th><th>위험일</th><th>평소</th><th>뚜렷한 차이</th></tr>{body}</table>'
             f'<div class="note">위험일 {len(yr_risk)}일과 평소 {len(normal)}일 중 신호가 뜬 날의 비율. '
             '뚜렷한 차이는 Fisher 정확검정 p &lt; 0.05일 때 "있음".</div>')

    html(BAND)
    stat = {}
    for levv in (True, False):
        g = U[U["레버리지"] == levv]
        rr, nn = g[g["위험일"]], g[~g["위험일"] & g["Z"].notna()]
        stat[levv] = (g["종목코드"].nunique(), len(rr), rr["괴리율"].mean(),
                      {k: (rr["신호_" + k].mean() * 100, nn["신호_" + k].mean() * 100) for k in keys})
    body = "".join(f'<tr><td>{lab[k]}</td><td class="num">{stat[True][3][k][0]:.0f}% / {stat[True][3][k][1]:.0f}%</td>'
                   f'<td class="num">{stat[False][3][k][0]:.0f}% / {stat[False][3][k][1]:.0f}%</td></tr>' for k in keys)
    html(f'<h3 class="sec">레버리지 ETF와 일반 ETF 비교<small>최근 1년 전체 ETF</small></h3>'
         f'<table class="hist"><tr><th>신호 (위험일 / 평소)</th><th>레버리지 {stat[True][0]}개</th>'
         f'<th>일반 {stat[False][0]:,}개</th></tr>{body}'
         f'<tr><td>위험일 평균 괴리율</td><td class="num">{stat[True][2]:+.2f}%</td>'
         f'<td class="num">{stat[False][2]:+.2f}%</td></tr></table>'
         f'<div class="note">레버리지 ETF 위험일 {stat[True][1]:,}일, 일반 ETF 위험일 {stat[False][1]:,}일.</div>')

    html(BAND + '<h3 class="sec">판정 기준</h3>')
    st.slider("평소 범위를 정하는 기간 (거래일)", 10, 60, window, step=5, key="window_w",
              on_change=lambda: st.session_state.update(window=st.session_state.window_w),
              help="짧으면 작은 변화에도 위험일이 많이 잡히고, 길면 서서히 커지는 괴리를 늦게 잡아요. 기본값은 20일이에요.")
    html('<div class="note">괴리율 = (종가 − NAV) ÷ NAV × 100<br>'
         '평소 범위 = 그날을 뺀 직전 기간 괴리율의 평균 ± 표준편차 2배<br>'
         '위험일 = 괴리율이 양수이면서 평소 범위 위쪽을 넘은 날 (Z &gt; 2), 주의일 = 괴리율 양수이면서 1.5 &lt; Z ≤ 2<br>'
         '원인 신호: 매수 쏠림 = 가격 등락률 − NAV 등락률 ≥ 1%p, 거래량 = 직전 평균의 1.5배 이상, '
         '호가 상황 = 하루 (고가 − 저가) ÷ 종가가 직전 평균의 1.5배 이상, '
         'LP 공급 부족 = 괴리율이 양수인데 그날과 다음 날 모두 상장좌수가 늘지 않음<br>'
         '데이터: KRX 공식 Open API ETF 일별매매정보. 휴장일 빈 행과 거래량 0인 날은 판정에서 뺐어요.<br>'
         '인터넷이 안 될 때는 주소 끝에 ?offline=1 을 붙이면 저장된 데이터로 열려요.</div>')

html('<div class="foot">포착증권은 ENG3510 인공지능을 위한 데이터 분석 수업 프로젝트를 위해 만든 가상 서비스이며, '
     '실제 증권사가 아닙니다. 투자 권유가 아니며, 데이터는 KRX 공식 Open API의 일별 장 마감 값입니다.</div>')
