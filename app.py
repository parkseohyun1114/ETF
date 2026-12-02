"""시장 왜곡 포착기: 테마형 레버리지 ETF 괴리율 위험 탐지

증권 앱의 종목 화면처럼, 한 종목의 현재가와 괴리율 상태를 먼저 보여 주고
그 아래에 차트, 투자 정보, 위험일 내역을 둔다.

실행:  streamlit run app.py
"""
from datetime import timedelta
from html import escape

import numpy as np
import pandas as pd
import plotly.graph_objects as go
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
UP, DOWN, INK, SUB, LINE, RISK, NAVC = "#E5262B", "#1E5FD1", "#1A1A1A", "#7B8087", "#E8E9EB", "#B3121D", "#8E949B"
PERIODS = {"3개월": 91, "6개월": 182, "1년": 365, "전체": None}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700&display=swap');
.stApp {{ font-family: 'Noto Sans KR', sans-serif; }}
.stApp p, .stApp label, .stApp button p, .stApp input {{ font-family: 'Noto Sans KR', sans-serif; }}
.block-container {{ padding-top: 2.6rem; max-width: 760px; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.num {{ font-variant-numeric: tabular-nums; }}
.name {{ font-size: 1.25rem; font-weight: 700; color: {INK}; margin: 0; }}
.code {{ font-size: .9rem; color: {SUB}; font-weight: 400; margin-left: .35rem; }}
.price {{ font-size: 2.3rem; font-weight: 700; line-height: 1.15; margin-top: .35rem; }}
.chg {{ font-size: 1rem; font-weight: 500; margin-left: .5rem; }}
.asof {{ font-size: .82rem; color: {SUB}; margin-top: .15rem; }}
.status {{ border-top: 1px solid {LINE}; border-bottom: 1px solid {LINE}; padding: .9rem 0 1rem; margin: .9rem 0 .4rem; }}
.status .row1 {{ display: flex; align-items: baseline; gap: .6rem; flex-wrap: wrap; }}
.status .lbl {{ font-size: .95rem; color: {INK}; font-weight: 500; }}
.status .val {{ font-size: 1.35rem; font-weight: 700; }}
.badge {{ font-size: .8rem; font-weight: 700; padding: .12rem .5rem; border-radius: 3px; }}
.badge.ok {{ color: #2E7D4F; background: #E8F4EC; }}
.badge.risk {{ color: #fff; background: {RISK}; }}
.status .say {{ font-size: .92rem; color: #3A3F45; margin-top: .35rem; line-height: 1.55; }}
.range {{ position: relative; height: 6px; background: #EEF0F2; border-radius: 3px; margin: 1.1rem 0 .3rem; }}
.range .band {{ position: absolute; top: 0; bottom: 0; background: #CFD8E6; border-radius: 3px; }}
.range .dot {{ position: absolute; top: -5px; width: 16px; height: 16px; border-radius: 50%; border: 2px solid #fff;
               box-shadow: 0 0 0 1px {INK}; transform: translateX(-50%); }}
.range-lab {{ display: flex; justify-content: space-between; font-size: .78rem; color: {SUB}; }}
h3.sec {{ font-size: 1.05rem; font-weight: 700; color: {INK}; margin: 1.6rem 0 .5rem; }}
table.info, table.hist {{ border: none !important; }}
table.info tr, table.hist tr {{ border: none !important; background: transparent !important; }}
table.info td, table.hist td, table.hist th {{ border-left: none !important; border-right: none !important; border-top: none !important; }}
table.hist th + th, table.hist td + td {{ padding-left: .8rem !important; }}
table.info {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
table.info td {{ padding: .55rem 0; border-bottom: 1px solid {LINE}; }}
table.info td.k {{ color: {SUB}; width: 45%; }}
table.info td.v {{ text-align: right; color: {INK}; font-weight: 500; }}
table.hist {{ width: 100%; border-collapse: collapse; font-size: .9rem; }}
table.hist th {{ font-weight: 500; color: {SUB}; text-align: right; padding: .45rem 0; border-bottom: 1px solid {INK}; }}
table.hist th:first-child, table.hist td:first-child {{ text-align: left; }}
table.hist td {{ text-align: right; padding: .5rem 0; border-bottom: 1px solid {LINE}; }}
.note {{ font-size: .8rem; color: {SUB}; line-height: 1.55; margin-top: .5rem; }}
</style>
""", unsafe_allow_html=True)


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


def signals(code: str, window: int) -> pd.DataFrame:
    t = core.add_signals(raw[raw["종목코드"] == code], window=window).reset_index(drop=True)
    t["전일대비"] = t["종가"].diff()
    t["거래량배수"] = t["거래량"] / t["거래량"].shift(1).rolling(window, min_periods=window).mean()
    t["지수변동"] = t["지수등락률"].abs() if "지수등락률" in t else np.nan
    t["하한"] = t["기준평균"] - core.Z_TH * t["기준표준편차"]
    t["상한"] = t["기준평균"] + core.Z_TH * t["기준표준편차"]
    return t


def signed(v, unit="", d=2):
    if pd.isna(v):
        return "–"
    return f"{v:+,.{d}f}{unit}"


def color_of(v):
    return UP if v > 0 else DOWN if v < 0 else INK


# ---------------------------------------------------------------- 종목 선택
code = st.selectbox("종목", list(ETFS), format_func=lambda c: f"{ETFS[c]} ({c})", label_visibility="collapsed")
window = st.session_state.get("window", core.WINDOW)
t_all = signals(code, window)
now = t_all.iloc[-1]

# ---------------------------------------------------------------- 현재가 (가장 먼저 보이는 곳)
chg = now["전일대비"]
chg_pct = chg / (now["종가"] - chg) * 100 if pd.notna(chg) else np.nan
arrow = "▲" if chg > 0 else "▼" if chg < 0 else ""
src = "저장된 데이터" if offline or err else "KRX 공식 데이터"
st.markdown(f"""
<div><span class="name">{escape(ETFS[code])}</span><span class="code">{code}</span></div>
<div class="price num" style="color:{color_of(chg)}">{now['종가']:,.0f}<span style="font-size:1.1rem">원</span>
<span class="chg num">{arrow} {abs(chg):,.0f} ({signed(chg_pct, '%')})</span></div>
<div class="asof">{now['일자']:%Y.%m.%d} 장 마감 기준, {src}. 실시간 시세가 아닙니다.</div>
""", unsafe_allow_html=True)
if err:
    st.caption(err)

# ---------------------------------------------------------------- 괴리율 상태 + 평소 범위 막대
gap, lo, hi = now["괴리율"], now["하한"], now["상한"]
is_risk = bool(now["위험일"])
if pd.isna(lo):
    say, badge = "판정에 필요한 과거 데이터가 부족해요.", ""
elif is_risk:
    say = (f"지금 가격이 실제 가치(NAV)보다 평소보다 크게 비싸요. 평소 괴리율은 {lo:+.2f}% ~ {hi:+.2f}%인데 "
           f"오늘은 {gap:+.2f}%예요. 지금 사면 그만큼 비싸게 사는 셈이에요.")
    badge = '<span class="badge risk">위험</span>'
else:
    say = (f"가격이 실제 가치(NAV)와 평소만큼만 차이 나요. 평소 괴리율 {lo:+.2f}% ~ {hi:+.2f}% 안에 있어요.")
    badge = '<span class="badge ok">정상</span>'

bar = ""
if pd.notna(lo):
    span_lo, span_hi = min(lo, gap) - 0.5, max(hi, gap) + 0.5
    pos = lambda v: (v - span_lo) / (span_hi - span_lo) * 100
    bar = f"""
<div class="range"><div class="band" style="left:{pos(lo):.1f}%;width:{pos(hi) - pos(lo):.1f}%"></div>
<div class="dot" style="left:{pos(gap):.1f}%;background:{RISK if is_risk else INK}"></div></div>
<div class="range-lab num"><span>평소 하단 {lo:+.2f}%</span><span>오늘 {gap:+.2f}%</span><span>평소 상단 {hi:+.2f}%</span></div>"""

st.markdown(f"""
<div class="status">
<div class="row1"><span class="lbl">괴리율</span><span class="val num" style="color:{color_of(gap)}">{gap:+.2f}%</span>{badge}</div>
<div class="say">{say}</div>{bar}
</div>""", unsafe_allow_html=True)

# ---------------------------------------------------------------- 차트
c1, c2 = st.columns([1, 1])
mode = c1.segmented_control("차트", ["가격", "괴리율"], default="가격", label_visibility="collapsed") or "가격"
period = c2.segmented_control("기간", list(PERIODS), default="1년", label_visibility="collapsed") or "1년"
days = PERIODS[period]
last_day = t_all["일자"].max()
t = t_all if days is None else t_all[t_all["일자"] > last_day - timedelta(days=days)]
risk = t[t["위험일"]]

fig = go.Figure()
if mode == "가격":
    fig.add_trace(go.Scatter(x=t["일자"], y=t["NAV"], name="NAV (실제 가치)",
                             line=dict(color=NAVC, width=1.5, dash="dot"), hovertemplate="NAV %{y:,.0f}원<extra></extra>"))
    fig.add_trace(go.Scatter(x=t["일자"], y=t["종가"], name="종가", line=dict(color=DOWN, width=2),
                             hovertemplate="종가 %{y:,.0f}원<extra></extra>"))
    fig.add_trace(go.Scatter(x=risk["일자"], y=risk["종가"], name="위험일", mode="markers",
                             marker=dict(color=RISK, size=9, line=dict(color="#fff", width=2)),
                             customdata=risk["괴리율"], hovertemplate="위험일 괴리율 %{customdata:+.2f}%<extra></extra>"))
    fig.update_yaxes(tickformat=",", ticksuffix="원")
else:
    fig.add_trace(go.Scatter(x=t["일자"], y=t["상한"], line=dict(width=0), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=t["일자"], y=t["하한"], line=dict(width=0), fill="tonexty",
                             fillcolor="rgba(30,95,209,0.10)", name="평소 범위", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=t["일자"], y=t["괴리율"], name="괴리율", line=dict(color=DOWN, width=1.6),
                             hovertemplate="괴리율 %{y:+.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=risk["일자"], y=risk["괴리율"], name="위험일", mode="markers",
                             marker=dict(color=RISK, size=9, line=dict(color="#fff", width=2)),
                             hovertemplate="위험일 %{y:+.2f}%<extra></extra>"))
    fig.add_hline(y=0, line_color="#C4C8CD", line_width=1)
    fig.update_yaxes(ticksuffix="%")
fig.update_layout(height=290, margin=dict(l=0, r=0, t=8, b=0), plot_bgcolor="white", paper_bgcolor="white",
                  hovermode="x unified", font=dict(family="Noto Sans KR, sans-serif", size=12, color=SUB),
                  legend=dict(orientation="h", y=1.1, x=0, font=dict(color=INK)))
fig.update_xaxes(showgrid=False, tickformat="%y.%m", linecolor=LINE)
fig.update_yaxes(gridcolor="#F0F1F3", side="right")
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
st.markdown(f'<div class="note">빨간 점은 괴리율이 평소 범위를 크게 넘은 위험일이에요. '
            f'이 기간에 {len(risk)}일 있었어요.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 투자 정보
yr = t_all[t_all["일자"] > last_day - timedelta(days=365)]
yr_risk = yr[yr["위험일"]]
last_risk = t_all.loc[t_all["위험일"], "일자"].max()
info = [
    ("NAV (실제 가치)", f"{now['NAV']:,.2f}원"),
    ("괴리율", signed(gap, "%")),
    ("평소 괴리율 범위", "–" if pd.isna(lo) else f"{lo:+.2f}% ~ {hi:+.2f}%"),
    ("최근 1년 위험일", f"{len(yr_risk)}일"),
    ("마지막 위험일", "없음" if pd.isna(last_risk) else f"{last_risk:%Y.%m.%d}"),
    ("거래량", f"{now['거래량']:,.0f}주" + ("" if pd.isna(now['거래량배수']) else f" (평소의 {now['거래량배수']:.1f}배)")),
    ("기초지수 등락률", signed(now.get("지수등락률", np.nan), "%")),
]
rows = "".join(f'<tr><td class="k">{k}</td><td class="v num">{v}</td></tr>' for k, v in info)
st.markdown(f'<h3 class="sec">투자 정보</h3><table class="info">{rows}</table>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 위험일 내역
st.markdown(f'<h3 class="sec">위험일 내역</h3>', unsafe_allow_html=True)
if yr_risk.empty:
    st.markdown('<div class="note">최근 1년 동안 위험일이 없었어요.</div>', unsafe_allow_html=True)
else:
    body = ""
    for _, r in yr_risk.iloc[::-1].iterrows():
        after = r["괴리변화5"]
        body += (f'<tr><td class="num">{r["일자"]:%Y.%m.%d}</td><td class="num">{r["종가"]:,.0f}</td>'
                 f'<td class="num" style="color:{RISK}">{r["괴리율"]:+.2f}%</td>'
                 f'<td class="num">{signed(r["괴리율"] + after, "%") if pd.notna(after) else "–"}</td></tr>')
    st.markdown(f'<table class="hist"><tr><th>날짜</th><th>종가</th><th>그날 괴리율</th><th>5일 뒤 괴리율</th></tr>{body}</table>'
                f'<div class="note">최근 1년. 대부분 며칠 안에 괴리율이 평소 수준으로 돌아왔어요. '
                f'위험일에 샀다면 그만큼 비싸게 산 셈이에요.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 더 보기 (분석)
with st.expander("위험일에는 무엇이 달랐나요?"):
    normal = yr[~yr["위험일"] & yr["Z"].notna()]

    def mean_cell(s, fmt):
        s = s.dropna()
        return fmt(s.mean()) if len(s) else "–"

    def sig(col):
        x, y = yr_risk[col].dropna(), normal[col].dropna()
        if len(x) < 2 or len(y) < 2:
            return "–"
        return "있음" if stats.mannwhitneyu(x, y).pvalue < 0.05 else "없음"

    items = [("거래량 (평소 대비)", "거래량배수", lambda v: f"{v:.2f}배"),
             ("기초지수 하루 변동 폭", "지수변동", lambda v: f"{v:.2f}%"),
             ("5일 뒤 괴리율 변화", "괴리변화5", lambda v: f"{v:+.2f}%p")]
    body = "".join(f'<tr><td>{lab}</td><td class="num">{mean_cell(yr_risk[c], f)}</td>'
                   f'<td class="num">{mean_cell(normal[c], f)}</td><td>{sig(c)}</td></tr>' for lab, c, f in items)
    st.markdown(f'<table class="hist"><tr><th>최근 1년 평균</th><th>위험일</th><th>평소</th><th>뚜렷한 차이</th></tr>{body}</table>'
                f'<div class="note">위험일 {len(yr_risk)}일과 평소 {len(normal)}일을 비교했어요. 뚜렷한 차이 "있음"은 '
                f'Mann-Whitney 검정 p &lt; 0.05라는 뜻이에요. 같은 날 함께 나타났다는 뜻일 뿐, 거래량이나 지수 변동이 '
                f'괴리의 원인이라고 단정할 수는 없어요.</div>', unsafe_allow_html=True)

with st.expander("판정 기준 바꾸기"):
    st.slider("평소 범위를 정하는 기간 (거래일)", 10, 60, core.WINDOW, step=5, key="window",
              help="짧으면 작은 변화에도 위험일이 많이 잡히고, 길면 서서히 커지는 괴리를 늦게 잡아요. 기본값은 20일이에요.")
    st.markdown(
        '<div class="note">괴리율 = (종가 − NAV) ÷ NAV × 100<br>'
        '평소 범위 = 그날을 뺀 직전 기간 괴리율의 평균 ± 표준편차 2배<br>'
        '위험일 = 괴리율이 양수이면서 평소 범위 위쪽을 넘은 날 (Z &gt; 2)<br>'
        '데이터: KRX 공식 Open API ETF 일별매매정보. 휴장일 빈 행과 거래량 0인 날은 판정에서 뺐어요.<br>'
        '인터넷이 안 될 때는 주소 끝에 ?offline=1 을 붙이면 저장된 데이터로 열려요.</div>', unsafe_allow_html=True)
