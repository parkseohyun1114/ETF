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
BRAND, BRAND_INK = "#F7C531", "#8A6A00"   # 포착증권 상징색(노랑)과 흰 바탕 위 글씨용 진한 금색
UP, DOWN, INK, SUB, LINE, RISK, NAVC = "#E5262B", "#1E5FD1", "#1A1A1A", "#7B8087", "#E8E9EB", "#B3121D", "#8E949B"
PERIODS = {"3개월": 91, "6개월": 182, "1년": 365, "전체": None}

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700&display=swap');
.stApp {{ font-family: 'Noto Sans KR', sans-serif; }}
.stApp p, .stApp label, .stApp button p, .stApp input {{ font-family: 'Noto Sans KR', sans-serif; }}
.block-container {{ padding-top: 2.4rem; max-width: 760px; }}
.brandbar {{ background: {BRAND}; border-radius: 6px; padding: .7rem 1rem; margin-bottom: .9rem;
             display: flex; align-items: baseline; justify-content: space-between; gap: .6rem; flex-wrap: wrap; }}
.brandbar .wm {{ font-size: 1.25rem; font-weight: 700; color: {INK}; letter-spacing: -.02em; }}
.brandbar .svc {{ font-size: .88rem; color: #3D3300; font-weight: 500; }}
[data-testid="stBaseButton-segmented_controlActive"] {{ background: {BRAND} !important; border-color: {BRAND} !important; }}
[data-testid="stBaseButton-segmented_controlActive"] p {{ color: {INK} !important; font-weight: 700; }}
h3.sec {{ border-left: 4px solid {BRAND}; padding-left: .5rem; }}
.foot {{ font-size: .75rem; color: {SUB}; border-top: 1px solid {LINE}; margin-top: 2rem; padding-top: .8rem; line-height: 1.6; }}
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
.sub2 {{ font-size: .8rem; color: {SUB}; font-weight: 400; margin-top: .15rem; }}
.say2 {{ font-size: .92rem; color: #3A3F45; margin: .2rem 0 .4rem; line-height: 1.55; }}
.note {{ font-size: .8rem; color: {SUB}; line-height: 1.55; margin-top: .5rem; }}
.advice {{ background: #FFF6D6; border-radius: 6px; padding: .75rem .9rem; font-size: .98rem; font-weight: 500; color: {INK}; margin: .6rem 0 .5rem; line-height: 1.55; }}
.advice .t {{ display: block; font-size: .78rem; font-weight: 700; color: {BRAND_INK}; margin-bottom: .15rem; }}
.calc {{ font-size: .92rem; color: #3A3F45; line-height: 1.55; padding-top: 1.85rem; }}
@media (max-width: 640px) {{ .calc {{ padding-top: 0; }} }}
.score {{ font-size: .88rem; color: #3A3F45; margin: .2rem 0 .8rem; }}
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


# ---------------------------------------------------------------- 종목 선택
st.markdown('<div class="brandbar"><span class="wm">포착증권</span><span class="svc">시장 왜곡 포착기</span></div>',
            unsafe_allow_html=True)
with st.expander("처음이세요? 괴리율이 뭔지 30초 설명"):
    st.markdown(
        '<div class="say2"><b>NAV</b>: ETF가 담고 있는 주식·채권의 실제 가치예요.<br>'
        '<b>괴리율</b>: 거래소 가격이 NAV보다 몇 % 비싼지(+) 싼지(−)예요. +2%면 2% 비싸게 사는 셈이에요.<br>'
        '<b>LP(유동성공급자)</b>: 가격이 NAV에서 멀어지지 않게 사고팔 물량을 내놓는 증권사예요.<br>'
        '<b>위험일</b>: 이 종목의 평소 괴리율 범위를 크게 넘어 비싸게 거래된 날이에요. 이런 날은 다음 날 대부분 괴리가 줄어들어요.</div>',
        unsafe_allow_html=True)
if "code" not in st.session_state:
    st.session_state.code = "412570"
if "goto" in st.session_state:          # 오늘의 위험 ETF 목록에서 누른 종목으로 이동
    st.session_state.code = st.session_state.pop("goto")
codes = list(ETFS) + [c for c in NAMES.index if c not in ETFS]
code = st.selectbox("종목", codes, key="code", label_visibility="collapsed",
                    format_func=lambda c: f"{ETFS.get(c) or NAMES.get(c, c)} ({c})")
ETF_NAME = ETFS.get(code) or NAMES.get(code, code)
window = st.session_state.get("window", core.WINDOW)
t_all = signals(code, window)
now = t_all.iloc[-1]

# ---------------------------------------------------------------- 현재가 (가장 먼저 보이는 곳)
chg = now["전일대비"]
chg_pct = chg / (now["종가"] - chg) * 100 if pd.notna(chg) else np.nan
arrow = "▲" if chg > 0 else "▼" if chg < 0 else ""
src = "저장된 데이터" if offline or err else "KRX 공식 데이터"
st.markdown(f"""
<div><span class="name">{escape(ETF_NAME)}</span><span class="code">{code}</span></div>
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

# ---------------------------------------------------------------- 오늘의 한 줄 조언 · 내 금액 계산 · 성적표
yr0 = t_all[t_all["일자"] > now["일자"] - timedelta(days=365)]
r0 = yr0[yr0["위험일"]].dropna(subset=["괴리변화1"])
if pd.isna(lo):
    advice = "아직 판정할 데이터가 부족해요."
elif is_risk:
    advice = "오늘은 평소보다 비싸게 거래되고 있어요. 급하지 않다면 하루 기다려 보세요."
elif gap < lo:
    advice = "오늘은 평소보다 싸게 거래되고 있어요. 괴리율만 보면 사기에 나쁘지 않은 날이에요."
else:
    advice = "평소 수준이에요. 괴리율 때문에 매수를 미룰 이유는 없어요."
st.markdown(f'<div class="advice"><span class="t">오늘의 한 줄 조언</span>{advice}</div>', unsafe_allow_html=True)
ca, cb = st.columns([1, 1.4])
amt = ca.number_input("살 금액 (만 원)", min_value=1, max_value=100000, value=100, step=10)
won = amt * 10000 * gap / (100 + gap)
cb.markdown(f'<div class="calc">{amt:,}만 원어치를 오늘 종가에 사면 실제 가치(NAV)보다 '
            f'<b style="color:{color_of(gap)}">약 {abs(won):,.0f}원 {"더 내요" if won > 0 else "덜 내요"}</b>.</div>',
            unsafe_allow_html=True)
if len(r0):
    k = int((r0["괴리변화1"] < 0).sum())
    st.markdown(f'<div class="score">이 종목 성적표: 최근 1년 위험일 <b>{len(r0)}번</b> 중 <b>{k}번</b>은 다음 날 더 싸졌어요 '
                f'(평균 {(-r0["괴리변화1"]).mean():.2f}%p).</div>', unsafe_allow_html=True)
else:
    st.markdown('<div class="score">이 종목 성적표: 최근 1년 동안 위험일이 없었어요.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- 차트
c1, c2 = st.columns([1, 1])
mode = c1.segmented_control("차트", ["가격", "괴리율"], default="가격", label_visibility="collapsed") or "가격"
period = c2.segmented_control("기간", list(PERIODS), default="3개월", label_visibility="collapsed") or "1년"
days = PERIODS[period]
last_day = t_all["일자"].max()
t = t_all if days is None else t_all[t_all["일자"] > last_day - timedelta(days=days)]
risk = t[t["위험일"]]

fig = go.Figure()
if mode == "가격":
    has_ohlc = {"시가", "고가", "저가"} <= set(t.columns) and t["시가"].notna().any()
    if has_ohlc:
        fig.add_trace(go.Candlestick(x=t["일자"], open=t["시가"], high=t["고가"], low=t["저가"], close=t["종가"],
                                     name="가격", increasing=dict(line=dict(color=UP, width=1), fillcolor=UP),
                                     decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN),
                                     hoverinfo="x+y"))
        top = risk["고가"] * 1.04
    else:
        fig.add_trace(go.Scatter(x=t["일자"], y=t["종가"], name="종가", line=dict(color=DOWN, width=2)))
        top = risk["종가"]
    fig.add_trace(go.Scatter(x=t["일자"], y=t["이평"], name="20일 이동평균", line=dict(color="#3FAE5A", width=1.3),
                             hovertemplate="20일 평균 %{y:,.0f}원<extra></extra>"))
    fig.add_trace(go.Scatter(x=t["일자"], y=t["NAV"], name="NAV", line=dict(color=NAVC, width=1.2, dash="dot"),
                             hovertemplate="NAV %{y:,.0f}원<extra></extra>"))
    fig.add_trace(go.Scatter(x=risk["일자"], y=top, name="위험일", mode="markers",
                             marker=dict(color=RISK, size=10, symbol="triangle-down", line=dict(color="#fff", width=1)),
                             customdata=risk["괴리율"], hovertemplate="위험일 괴리율 %{customdata:+.2f}%<extra></extra>"))
    fig.update_xaxes(rangeslider_visible=False, rangebreaks=[dict(bounds=["sat", "mon"])])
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
fig.update_layout(height=320, margin=dict(l=0, r=0, t=8, b=0), plot_bgcolor="white", paper_bgcolor="white",
                  hovermode="x unified", font=dict(family="Noto Sans KR, sans-serif", size=12, color=SUB),
                  legend=dict(orientation="h", y=1.1, x=0, font=dict(color=INK)))
fig.update_xaxes(showgrid=False, linecolor=LINE, tickformat="%m.%d" if days and days <= 182 else "%y.%m")
fig.update_yaxes(gridcolor="#F0F1F3", side="right")
st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
st.markdown(f'<div class="note">빨간 표시는 괴리율이 평소 범위를 크게 넘은 위험일이에요. '
            f'이 기간에 {len(risk)}일 있었어요.</div>', unsafe_allow_html=True)

# 최근 1년 범위 (아래 여러 곳에서 씀)
yr = t_all[t_all["일자"] > last_day - timedelta(days=365)]
yr_risk = yr[yr["위험일"]]

# ---------------------------------------------------------------- 투자 정보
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

# ---------------------------------------------------------------- 괴리율 원인 점검
st.markdown('<h3 class="sec">괴리율 원인 점검</h3>', unsafe_allow_html=True)
choices = [t_all.index[-1]] + list(yr_risk.index[::-1])
pick = st.selectbox("점검할 날", choices, label_visibility="collapsed",
                    format_func=lambda i: (f"오늘 ({t_all.at[i, '일자']:%Y.%m.%d})" if i == t_all.index[-1]
                                           else f"위험일 {t_all.at[i, '일자']:%Y.%m.%d}  괴리율 {t_all.at[i, '괴리율']:+.2f}%"))
r = t_all.loc[pick]
flags = core.cause_flags(r)


def lp_text(r):
    a, b = r["좌수변화"], r["좌수변화_다음날"]
    if pd.isna(a):
        return "–"
    s = f"상장좌수 오늘 {a:+.2f}%"
    if pd.notna(b):
        s += f", 다음 날 {b:+.2f}%"
    return s


rows_c = [
    ("시장 수급", "매수 쏠림",
     "–" if pd.isna(r["초과상승"]) else f"가격 {r['가격등락']:+.2f}%, NAV {r['NAV등락']:+.2f}%",
     (f"가격이 NAV보다 {r['초과상승']:.1f}%p 강했어요. 사려는 쪽이 몰렸다는 뜻이에요" if flags["매수 쏠림"]
      else "가격과 NAV가 비슷하게 움직였어요")),
    ("거래량", "거래량",
     "–" if pd.isna(r["거래량배수"]) else f"평소의 {r['거래량배수']:.1f}배",
     "평소보다 많이 거래됐어요" if flags["거래량"] else "평소 수준이에요"),
    ("호가 상황", "가격 변동 폭",
     "–" if pd.isna(r["변동폭배수"]) else f"하루 폭 {r['변동폭']:.1f}% (평소의 {r['변동폭배수']:.1f}배)",
     "호가가 얇았을 수 있어요" if flags["가격 변동 폭"] else "평소 수준이에요"),
    ("LP 활동", "LP 설정",
     lp_text(r),
     ("괴리가 높은데 새로 만든 주식이 없어요" if flags["LP 설정"]
      else "새 주식을 만들어 공급했어요" if (r["좌수변화"] > 0 or (pd.notna(r["좌수변화_다음날"]) and r["좌수변화_다음날"] > 0))
      else "괴리가 낮아 설정이 필요 없었어요")),
]
body = ""
for name, key, val, msg in rows_c:
    on = flags[key]
    pill = f'<span class="badge {"risk" if on else "ok"}">{"신호" if on else "보통"}</span>'
    body += (f'<tr><td class="k">{name}<div class="sub2">{msg}</div></td>'
             f'<td class="v num">{val}<div class="sub2">{pill}</div></td></tr>')
n_on = sum(flags.values())
lead = (f"이날 괴리율은 {r['괴리율']:+.2f}%로 "
        + ("위험일이었어요. " if r["위험일"] else "평소 범위 안이었어요. ")
        + (f"네 가지 중 {n_on}가지 신호가 함께 나타났어요." if n_on else "함께 나타난 신호는 없어요."))
st.markdown(f'<div class="say2">{lead}</div><table class="info">{body}</table>'
            '<div class="note">KRX 일별 데이터에는 투자자별 매매와 호가창이 없어서, 같은 날의 가격·NAV·고가·저가·'
            '상장좌수로 대신 쟀어요. 신호가 함께 나타났다는 뜻이지 원인이라고 단정할 수는 없어요.</div>',
            unsafe_allow_html=True)

# ---------------------------------------------------------------- 위험일 내역
st.markdown(f'<h3 class="sec">위험일 내역</h3>', unsafe_allow_html=True)
if yr_risk.empty:
    st.markdown('<div class="note">최근 1년 동안 위험일이 없었어요.</div>', unsafe_allow_html=True)
else:
    body = ""
    for _, r in yr_risk.iloc[::-1].iterrows():
        save = -r["괴리변화1"]          # 하루 기다렸다면 덜 낸 프리미엄(%p)
        nxt = r["괴리율"] + r["괴리변화1"]
        body += (f'<tr><td class="num">{r["일자"]:%Y.%m.%d}</td>'
                 f'<td class="num" style="color:{RISK}">{r["괴리율"]:+.2f}%</td>'
                 f'<td class="num">{signed(nxt, "%")}</td>'
                 f'<td class="num">{"–" if pd.isna(save) else f"{save:+.2f}%p"}</td></tr>')
    saves = -yr_risk["괴리변화1"].dropna()
    lead = (f'위험일에 바로 사지 않고 <b>하루만 기다렸다면</b> 평균 <b>{saves.mean():.2f}%p</b> 덜 비싸게 살 수 있었어요 '
            f'({len(saves)}번 중 {(saves > 0).sum()}번 더 쌌음).') if len(saves) else ""
    st.markdown(f'<div class="say2">{lead}</div>'
                f'<table class="hist"><tr><th>날짜</th><th>그날</th><th>다음 날</th><th>아낀 몫</th></tr>{body}</table>'
                f'<div class="note">최근 1년. 그날·다음 날은 괴리율, 아낀 몫은 하루 기다렸다면 프리미엄을 얼마나 덜 냈을지(그날 − 다음 날)예요. '
                f'그사이 시장 자체가 움직이는 효과는 NAV에 반영되므로 빼고 봤어요.</div>', unsafe_allow_html=True)

U = universe(last_day, core.ENGINE_VERSION)
keys = ["매수 쏠림", "거래량", "가격 변동 폭", "LP 설정"]
lab = {"매수 쏠림": "시장 수급", "거래량": "거래량", "가격 변동 폭": "호가 상황", "LP 설정": "LP 공급 부족"}

# ---------------------------------------------------------------- 오늘 전체 ETF 중 위험일
today = U[(U["일자"] == last_day) & U["위험일"] & (U["괴리율"] >= 0.5) & (U["거래량"] > 0)]
today = today[~today["NAV주도"]].sort_values("괴리율", ascending=False)
st.markdown(f'<h3 class="sec">오늘 위험일인 ETF</h3>', unsafe_allow_html=True)
n_all = int((U["일자"] == last_day).sum())
if today.empty:
    st.markdown(f'<div class="note">{last_day:%Y.%m.%d} 기준 {n_all:,}개 중 위험일인 ETF가 없어요.</div>',
                unsafe_allow_html=True)
else:
    st.markdown(f'<div class="say2">{last_day:%Y.%m.%d} 기준 {n_all:,}개 중 {len(today)}개예요. '
                '괴리율 0.5% 이상만 보여 줘요. 누르면 그 종목 화면으로 바뀌어요.</div>', unsafe_allow_html=True)
    for _, x in today.head(8).iterrows():
        sig_names = [lab[k] for k in keys if x["신호_" + k]]
        label = f"{x['종목명']}   괴리율 {x['괴리율']:+.2f}%" + (f"   신호: {', '.join(sig_names)}" if sig_names else "")
        if st.button(label, key=f"go_{x['종목코드']}", use_container_width=True):
            st.session_state.goto = x["종목코드"]
            st.rerun()

# ---------------------------------------------------------------- 오늘 싸게 거래되는 ETF (할인일)
cheap = U[(U["일자"] == last_day) & (U["Z"] < -core.Z_TH) & (U["괴리율"] <= -0.5) & (U["거래량"] > 0)].sort_values("괴리율")
st.markdown('<h3 class="sec">오늘 싸게 거래되는 ETF</h3>', unsafe_allow_html=True)
if cheap.empty:
    st.markdown(f'<div class="note">{last_day:%Y.%m.%d} 기준 평소보다 유난히 싸게 거래된 ETF가 없어요.</div>', unsafe_allow_html=True)
else:
    st.markdown(f'<div class="say2">위험일의 반대예요. 가격이 실제 가치보다 평소보다 크게 낮은 ETF {len(cheap)}개 (괴리율 −0.5% 이하). '
                '분배금 지급 전후처럼 이유가 있는 경우도 있으니 확인하고 보세요.</div>', unsafe_allow_html=True)
    for _, x in cheap.head(8).iterrows():
        if st.button(f"{x['종목명']}   괴리율 {x['괴리율']:+.2f}%", key=f"cheap_{x['종목코드']}", use_container_width=True):
            st.session_state.goto = x["종목코드"]
            st.rerun()

with st.expander("자세한 분석: 위험일 신호 통계와 레버리지 ETF 비교"):
    # ---------------------------------------------------------------- 원인 분석 (1년)
    normal = yr[~yr["위험일"] & yr["Z"].notna()]
    st.markdown('<h3 class="sec" style="margin-top:.6rem">최근 1년, 위험일엔 어떤 신호가 많았나</h3>', unsafe_allow_html=True)
    if len(yr_risk) < 2:
        st.markdown('<div class="note">위험일이 2일 이상 있어야 비교할 수 있어요.</div>', unsafe_allow_html=True)
    else:
        fl_r = pd.DataFrame([core.cause_flags(x) for _, x in yr_risk.iterrows()])
        fl_n = pd.DataFrame([core.cause_flags(x) for _, x in normal.iterrows()])
        mets = {"매수 쏠림": "초과상승", "거래량": "거래량배수", "가격 변동 폭": "변동폭배수", "LP 설정": "좌수변화"}
        labels = {"매수 쏠림": "시장 수급", "거래량": "거래량", "가격 변동 폭": "호가 상황", "LP 설정": "LP 공급 부족"}
        body = ""
        for k in mets:
            a1, b1 = int(fl_r[k].sum()), int(len(fl_r) - fl_r[k].sum())
            a2, b2 = int(fl_n[k].sum()), int(len(fl_n) - fl_n[k].sum())
            p = stats.fisher_exact([[a1, b1], [a2, b2]], alternative="greater").pvalue
            body += (f'<tr><td>{labels[k]}</td><td class="num">{fl_r[k].mean() * 100:.0f}%</td>'
                     f'<td class="num">{fl_n[k].mean() * 100:.0f}%</td>'
                     f'<td>{"있음" if p < 0.05 else "없음"}</td></tr>')
        st.markdown(f'<table class="hist"><tr><th>신호</th><th>위험일</th><th>평소</th><th>뚜렷한 차이</th></tr>{body}</table>'
                    f'<div class="note">위험일 {len(yr_risk)}일과 평소 {len(normal)}일 중 신호가 뜬 날의 비율이에요. '
                    '뚜렷한 차이는 위험일에 신호가 더 자주 떴는지 Fisher 정확검정으로 확인해 p &lt; 0.05일 때 "있음"이에요. '
                    '시장 수급 신호는 "괴리가 가격이 뛰어서 생겼나, NAV가 떨어져서 생겼나"를 가르는 것이라 '
                    '위험일에 높게 나오는 게 자연스러워요.</div>',
                    unsafe_allow_html=True)

    # ---------------------------------------------------------------- 레버리지 전체 vs 일반 ETF
    st.markdown('<h3 class="sec" style="margin-top:.6rem">레버리지 ETF 전체로 넓혀 보면</h3>', unsafe_allow_html=True)
    stat = {}
    for lev in (True, False):
        g = U[U["레버리지"] == lev]
        rr, nn = g[g["위험일"]], g[~g["위험일"] & g["Z"].notna()]
        stat[lev] = (g["종목코드"].nunique(), len(rr), rr["괴리율"].mean(), {k: (rr["신호_" + k].mean() * 100, nn["신호_" + k].mean() * 100) for k in keys})
    body = "".join(f'<tr><td>{lab[k]}</td><td class="num">{stat[True][3][k][0]:.0f}% / {stat[True][3][k][1]:.0f}%</td>'
                   f'<td class="num">{stat[False][3][k][0]:.0f}% / {stat[False][3][k][1]:.0f}%</td></tr>' for k in keys)
    st.markdown(f'<table class="hist"><tr><th>신호 (위험일 / 평소)</th><th>레버리지 {stat[True][0]}개</th>'
                f'<th>일반 {stat[False][0]:,}개</th></tr>{body}'
                f'<tr><td>위험일 평균 괴리율</td><td class="num">{stat[True][2]:+.2f}%</td>'
                f'<td class="num">{stat[False][2]:+.2f}%</td></tr></table>'
                f'<div class="note">최근 1년 상장 ETF 전체를 같은 기준으로 계산했어요. 레버리지 ETF의 위험일 {stat[True][1]:,}일, '
                f'일반 ETF의 위험일 {stat[False][1]:,}일이에요. 이름에 "레버리지"나 "2X"가 들어간 ETF를 레버리지로 묶었어요.</div>',
                unsafe_allow_html=True)


with st.expander("판정 기준 바꾸기"):
    st.slider("평소 범위를 정하는 기간 (거래일)", 10, 60, core.WINDOW, step=5, key="window",
              help="짧으면 작은 변화에도 위험일이 많이 잡히고, 길면 서서히 커지는 괴리를 늦게 잡아요. 기본값은 20일이에요.")
    st.markdown(
        '<div class="note">괴리율 = (종가 − NAV) ÷ NAV × 100<br>'
        '평소 범위 = 그날을 뺀 직전 기간 괴리율의 평균 ± 표준편차 2배<br>'
        '위험일 = 괴리율이 양수이면서 평소 범위 위쪽을 넘은 날 (Z &gt; 2)<br>'
        '원인 신호: 매수 쏠림 = 가격 등락률 − NAV 등락률 ≥ 1%p, 거래량 = 직전 평균의 1.5배 이상, '
        '호가 상황 = 하루 (고가 − 저가) ÷ 종가가 직전 평균의 1.5배 이상, '
        'LP 공급 부족 = 괴리율이 양수인데 그날과 다음 날 모두 상장좌수가 늘지 않음<br>'
        '데이터: KRX 공식 Open API ETF 일별매매정보. 휴장일 빈 행과 거래량 0인 날은 판정에서 뺐어요.<br>'
        '인터넷이 안 될 때는 주소 끝에 ?offline=1 을 붙이면 저장된 데이터로 열려요.</div>', unsafe_allow_html=True)

st.markdown('<div class="foot">포착증권은 ENG3510 인공지능을 위한 데이터 분석 수업 프로젝트를 위해 만든 가상 서비스이며, '
            '실제 증권사가 아닙니다. 투자 권유가 아니며, 데이터는 KRX 공식 Open API의 일별 장 마감 값입니다.</div>',
            unsafe_allow_html=True)
