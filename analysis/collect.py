"""이전 과제 재현용 4종 데이터를 KRX Open API로 다시 받는 스크립트.

저장소의 etf4_daily_20250925_20261118.csv는 같은 기간·종목을 이전 과제 때 받은 것이고,
이 스크립트는 etf4_daily_new.csv로 새로 저장한다(열 구성은 조금 다를 수 있음).

대상: TIGER 2차전지TOP10레버리지(412570), TIGER 반도체TOP10레버리지(488080),
      KODEX 방산TOP10레버리지(0100K0), 대조군 KODEX 200(069500)
방산은 이름이 바뀐 적이 있어 반드시 종목코드로 거른다.

실행: KRX_API_KEY를 넣은 뒤 python analysis/collect.py
"""
import os
import sys
import time
from datetime import date

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from krx_api import fetch_day, get_key, weekdays  # noqa: E402

CODES = ["412570", "488080", "0100K0", "069500"]
key = get_key()
parts = []
for d in weekdays(date(2025, 9, 25), date(2026, 11, 18)):
    df = fetch_day(d.strftime("%Y%m%d"), key)
    if df.empty:
        continue
    parts.append(df[df["종목코드"].isin(CODES)])
    time.sleep(0.15)
out = pd.concat(parts).sort_values(["종목명", "일자"])
out.to_csv(os.path.join(os.path.dirname(__file__), "etf4_daily_new.csv"), index=False, encoding="utf-8-sig")
print(out.groupby("종목명").size())
