"""
치킨값 인상 적정성 판단 프로그램 - 응용 SW (CLI)

chicken_model.py가 저장한 모델을 불러와 3가지 기능을 제공한다.
    A. 적정 치킨 가격 계산
    B. 가격 인상 적정성 판정
    C. 원가 변동 시나리오 시뮬레이션

참고: 과제 예시 코드(github.com/cgsong0730/ds_and_ai, assignment/ex_auto_logistic_app.py)의
      모델 불러오기·입력값 검사 구조를 참고함.
"""

import math
from pathlib import Path

import joblib
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
MODEL_PATH = SCRIPT_DIR / "models" / "chicken_model.joblib"

COST_LABELS = {
    "chicken_meat_index": "닭고기 물가",
    "flour_index": "밀가루 물가",
    "oil_index": "식용유 물가",
    "agri_index": "농축수산물 물가",
    "min_wage": "최저임금",
    "usd_krw": "원/달러 환율",
    "feed_import_index": "사료곡물 수입물가",
    "ai_outbreaks": "조류독감 발생 건수",
}

# 실제 인상률과 원가 기반 적정 인상률의 차이(%p)에 따른 판정 기준
JUDGE_OK = 5.0
JUDGE_WARN = 10.0


# ---------------------------------------------------------------- 입력 도우미
def read_number(prompt, min_value=None, max_value=None, allow_blank=False, default=None):
    """올바른 숫자를 입력할 때까지 다시 묻는다."""
    while True:
        text = input(prompt).strip().replace(",", "")
        if text == "" and allow_blank:
            return default
        try:
            value = float(text)
        except ValueError:
            print("  숫자를 입력해 주세요.")
            continue
        if not math.isfinite(value):
            print("  올바른 숫자를 입력해 주세요.")
        elif min_value is not None and value < min_value:
            print(f"  {min_value:,} 이상으로 입력해 주세요.")
        elif max_value is not None and value > max_value:
            print(f"  {max_value:,} 이하로 입력해 주세요.")
        else:
            return value


def read_ym(prompt, data):
    """YYYY-MM 형식으로 데이터에 있는 연월을 입력받는다."""
    first, last = data["ym"].min(), data["ym"].max()
    while True:
        text = input(f"{prompt} ({first:%Y-%m} ~ {last:%Y-%m}): ").strip()
        try:
            ym = pd.to_datetime(text, format="%Y-%m")
        except ValueError:
            print("  2026-03처럼 YYYY-MM 형식으로 입력해 주세요.")
            continue
        row = data[data["ym"] == ym]
        if row.empty:
            print("  데이터 기간 안의 연월을 입력해 주세요.")
            continue
        return row.iloc[0]


# ---------------------------------------------------------------- 예측 도우미
def predict_row(bundle, row):
    """데이터 한 행(Series)의 입력 변수로 적정 치킨 지수를 예측한다."""
    X = pd.DataFrame([row[bundle["features"]].astype(float)])
    return float(bundle["model"].predict(X)[0])


def judge(diff):
    if diff <= JUDGE_OK:
        return "원가 범위 내 인상"
    if diff <= JUDGE_WARN:
        return "주의 - 원가보다 다소 큰 인상"
    return "원가로 설명되지 않는 인상"


# ---------------------------------------------------------------- 기능 A
def feature_fair_price(bundle):
    """A. 선택한 달의 원가로 예측한 적정 치킨 지수와 적정 가격을 계산한다."""
    data = bundle["data"]
    print("\n[기능 A] 적정 치킨 가격 계산")
    row = read_ym("조회할 연월", data)

    predicted = predict_row(bundle, row)
    actual = float(row["chicken_cpi"])
    gap = (actual - predicted) / predicted * 100

    print(f"\n  {row['ym']:%Y년 %m월} 기준")
    print(f"  - 원가 기반 적정 치킨 지수: {predicted:.2f}")
    print(f"  - 실제 치킨 지수:           {actual:.2f}")
    print(f"  - 실제가 적정보다 {gap:+.1f}%")

    price = read_number("\n  그 달에 산 치킨 가격(원)을 입력하면 적정 가격으로 환산합니다 (Enter: 건너뛰기): ",
                        min_value=1, max_value=1_000_000, allow_blank=True)
    if price is not None:
        fair_price = price * predicted / actual
        print(f"  → 원가 기준 적정 가격은 약 {fair_price:,.0f}원입니다. (실제 {price:,.0f}원)")


# ---------------------------------------------------------------- 기능 B
def feature_judge_increase(bundle):
    """B. 인상 전후 가격을 원가 기반 적정 인상률과 비교해 판정한다."""
    data = bundle["data"]
    print("\n[기능 B] 가격 인상 적정성 판정")
    before_price = read_number("인상 전 가격(원): ", min_value=1, max_value=1_000_000)
    after_price = read_number("인상 후 가격(원): ", min_value=1, max_value=1_000_000)
    before_row = read_ym("인상 전 가격을 받던 연월", data)
    after_row = read_ym("인상된 연월", data)
    if after_row["ym"] <= before_row["ym"]:
        print("  인상된 연월은 인상 전 연월보다 뒤여야 합니다.")
        return

    actual_rate = (after_price - before_price) / before_price * 100
    pred_before = predict_row(bundle, before_row)
    pred_after = predict_row(bundle, after_row)
    fair_rate = (pred_after - pred_before) / pred_before * 100
    diff = actual_rate - fair_rate

    print(f"\n  기간: {before_row['ym']:%Y-%m} → {after_row['ym']:%Y-%m}")
    print(f"  - 실제 인상률:           {actual_rate:+.1f}%")
    print(f"  - 원가 기반 적정 인상률: {fair_rate:+.1f}%")
    print(f"  - 차이:                  {diff:+.1f}%p")
    print(f"  ▶ 판정: {judge(diff)}")
    print(f"  (적정 인상률 기준 가격: {before_price * (1 + fair_rate / 100):,.0f}원)")
    print("  ※ 판정은 원가 요인만 고려한 참고 정보이며, 담합 여부를 증명하지 않습니다.")


# ---------------------------------------------------------------- 기능 C
def feature_scenario(bundle):
    """C. 원가 변동을 가정했을 때 적정 치킨 지수가 얼마나 변하는지 계산한다."""
    data = bundle["data"]
    base = data.iloc[-1]
    print("\n[기능 C] 원가 변동 시나리오 시뮬레이션")
    print(f"기준: 최신 데이터 {base['ym']:%Y년 %m월}")
    print("각 원가 요인의 변화율(%)을 입력하세요. 변화가 없으면 Enter.")

    scenario = base.copy()
    changed = []
    for col in bundle["cost_columns"]:
        if col == "ai_outbreaks":
            count = read_number(f"  {COST_LABELS[col]} (현재 {base[col]:.0f}건, Enter: 유지): ",
                                min_value=0, max_value=10_000, allow_blank=True)
            if count is not None:
                changed.append(f"{COST_LABELS[col]} {count:.0f}건")
                for name in [col] + [f"{col}_lag{l}" for l in bundle["lags"]]:
                    scenario[name] = count
            continue
        rate = read_number(f"  {COST_LABELS[col]} 변화율 %: ", min_value=-90, max_value=500,
                           allow_blank=True)
        if rate:
            changed.append(f"{COST_LABELS[col]} {rate:+.0f}%")
            # 변화가 몇 달간 이어졌다고 가정하고 시차 변수에도 같은 비율을 적용
            for name in [col] + [f"{col}_lag{l}" for l in bundle["lags"]]:
                scenario[name] = base[name] * (1 + rate / 100)

    if not changed:
        print("  입력한 변화가 없습니다.")
        return

    pred_base = predict_row(bundle, base)
    pred_new = predict_row(bundle, scenario)
    rate = (pred_new - pred_base) / pred_base * 100

    print(f"\n  시나리오: {', '.join(changed)}")
    print(f"  - 적정 치킨 지수: {pred_base:.2f} → {pred_new:.2f}")
    print(f"  ▶ 이 경우 적정 인상 폭은 약 {rate:+.1f}%입니다.")

    price = read_number("\n  현재 치킨 가격(원)을 입력하면 적정 가격을 계산합니다 (Enter: 건너뛰기): ",
                        min_value=1, max_value=1_000_000, allow_blank=True)
    if price is not None:
        print(f"  → {price:,.0f}원 → 약 {price * (1 + rate / 100):,.0f}원")


# ---------------------------------------------------------------- 메인
def main():
    if not MODEL_PATH.exists():
        raise SystemExit("모델 파일이 없습니다. 먼저 python chicken_model.py 를 실행하세요.")
    bundle = joblib.load(MODEL_PATH)
    data = bundle["data"]

    print("=" * 50)
    print("  치킨값 인상 적정성 판단 프로그램")
    print("=" * 50)
    print(f"모델: {bundle['model_name']} (테스트 R² {bundle['test_scores']['R2']:.3f})")
    print(f"데이터 기간: {data['ym'].min():%Y-%m} ~ {data['ym'].max():%Y-%m}")
    print("※ 통계청 '치킨' 소비자물가지수 기준이며, 개별 브랜드 가격과 다를 수 있습니다.")

    menu = {
        "1": ("적정 치킨 가격 계산", feature_fair_price),
        "2": ("가격 인상 적정성 판정", feature_judge_increase),
        "3": ("원가 변동 시나리오 시뮬레이션", feature_scenario),
    }
    while True:
        print("\n[메뉴]")
        for key, (label, _) in menu.items():
            print(f"  {key}. {label}")
        print("  0. 종료")
        choice = input("선택: ").strip()
        if choice == "0":
            print("프로그램을 종료합니다.")
            break
        if choice in menu:
            menu[choice][1](bundle)
        else:
            print("  0~3 중에서 선택해 주세요.")


if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print("\n입력이 취소되어 프로그램을 종료합니다.")
