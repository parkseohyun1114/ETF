"""보고서 4장 검증 다시 돌리기.

1) 원자료 대조: 저장된 KRX 원본 응답(data/check_snapshot.parquet)의 공시값과 다시 계산한 값 비교
2) 이전 과제 재현: 보고서 방식(2025-11-04~2026-11-03, 기간 안 데이터만)으로 위험일 수가 10·8·9일인지 확인

실행: python analysis/verify.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import core  # noqa: E402

pd.set_option("display.width", 200)
print("[1] 원자료 대조")
print(core.check_krx_fields(pd.read_parquet(core.SNAPSHOT)).to_string(index=False))
print("\n[2] 이전 과제 재현")
print(core.check_report(core.load_cache()).to_string(index=False))
