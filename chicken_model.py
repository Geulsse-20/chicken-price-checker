"""
치킨값 인상 적정성 판단 프로그램 - 모델 생성 코드

원가 요인(닭고기·밀가루·식용유·농축수산물 물가, 최저임금, 환율 등)으로
'치킨' 소비자물가지수를 예측하는 회귀 모델을 만든다.

실행 순서
    1) data/chicken_data.csv 준비 (열 구성은 README.md 참고)
    2) python chicken_model.py  -> models/chicken_model.joblib 생성
    3) python chicken_app.py    -> 응용 SW 실행

참고: 과제 예시 코드(github.com/cgsong0730/ds_and_ai, assignment/ex_auto_logistic_model.py)의
      '모델 생성 / 응용 SW 분리' 구조를 참고함.
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
DATASET_PATH = SCRIPT_DIR / "data" / "chicken_data.csv"
MODEL_PATH = SCRIPT_DIR / "models" / "chicken_model.joblib"

TARGET = "chicken_cpi"  # 예측 대상: 치킨 소비자물가지수

# 원가 요인 후보 (입력 변수). CSV에 있는 열만 사용한다.
# ※ 외식 물가지수(dining_cpi)는 치킨이 포함된 지수라 원가 요인이 아니므로 입력에서 제외한다.
CANDIDATE_COLUMNS = [
    "chicken_meat_index",  # 닭고기 소비자물가지수 (생닭 원가 대용)
    "flour_index",         # 밀가루 소비자물가지수
    "oil_index",           # 식용유 소비자물가지수
    "agri_index",          # 농축수산물 소비자물가지수
    "min_wage",            # 최저임금 (원/시간)
    "usd_krw",             # 원/달러 환율 (월평균)
    "feed_import_index",   # 사료곡물 수입물가지수
    "ai_outbreaks",        # 조류독감 발생 건수
]
COST_COLUMNS = []  # load_data()에서 CSV에 있는 열로 채움

# 원가가 판매 가격에 반영되기까지 걸리는 시간을 고려한 시차(개월)
LAGS = [1, 2, 3]

TEST_RATIO = 0.2  # 20%를 테스트 데이터로 사용

# 트리 모델은 학습 범위를 벗어난 값을 예측하지 못해 '원가가 더 오르면?' 같은 시나리오(기능 C)에
# 약하다. 선형 모델의 R²가 0.8 이상이면 선형 모델을 최종 모델로 우선 선택한다.
PREFER_LINEAR = True


def load_data(path):
    """CSV를 읽고 연월 순으로 정렬한다."""
    if not path.exists():
        raise SystemExit(f"데이터 파일이 없습니다: {path}\nREADME.md의 열 구성을 참고해 준비하세요.")

    df = pd.read_csv(path, dtype={"ym": str})
    if "ym" not in df.columns or TARGET not in df.columns:
        raise SystemExit(f"CSV에 ym, {TARGET} 열이 꼭 있어야 합니다.")
    COST_COLUMNS[:] = [c for c in CANDIDATE_COLUMNS if c in df.columns]
    if not COST_COLUMNS:
        raise SystemExit(f"원가 요인 열이 하나도 없습니다. 후보: {CANDIDATE_COLUMNS}")
    print(f"사용할 원가 요인: {COST_COLUMNS}")
    required = ["ym", TARGET] + COST_COLUMNS

    df["ym"] = pd.to_datetime(df["ym"], format="%Y-%m")
    df = df.sort_values("ym").reset_index(drop=True)
    return df[required]


def preprocess(df):
    """결측치 보간, 숫자 변환, 시차 변수 생성."""
    df = df.copy()
    numeric = [TARGET] + COST_COLUMNS
    df[numeric] = df[numeric].apply(pd.to_numeric, errors="coerce")

    # 조류독감 미발생 달은 0, 나머지 결측치는 앞뒤 값으로 선형 보간
    if "ai_outbreaks" in df.columns:
        df["ai_outbreaks"] = df["ai_outbreaks"].fillna(0)
    df[numeric] = df[numeric].interpolate(limit_direction="both")

    # 시차 변수: 1~3개월 전 원가
    for col in COST_COLUMNS:
        for lag in LAGS:
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # 시차 때문에 생긴 맨 앞 행의 결측치 제거
    df = df.dropna().reset_index(drop=True)
    return df


def feature_columns():
    cols = list(COST_COLUMNS)
    for col in COST_COLUMNS:
        cols += [f"{col}_lag{lag}" for lag in LAGS]
    return cols


def split_data(df, features):
    """무작위 8:2 분할 (강의 예제와 같은 방식)."""
    return train_test_split(df[features], df[TARGET], test_size=TEST_RATIO, random_state=0)


def time_split(df, features):
    """추가 검증용: 섞지 않고 시간 순서대로 앞 80% 학습, 뒤 20% 테스트."""
    split = int(len(df) * (1 - TEST_RATIO))
    train, test = df.iloc[:split], df.iloc[split:]
    return train[features], test[features], train[TARGET], test[TARGET], train, test


def candidate_models():
    """비교할 알고리즘과 하이퍼파라미터 후보."""
    return {
        "LinearRegression": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1.0, 10.0, 100.0]}),
        "RandomForest": (
            RandomForestRegressor(random_state=0),
            {"model__n_estimators": [100, 300], "model__max_depth": [None, 5, 10]},
        ),
        "GradientBoosting": (
            GradientBoostingRegressor(random_state=0),
            {
                "model__n_estimators": [100, 300],
                "model__learning_rate": [0.05, 0.1],
                "model__max_depth": [2, 3],
            },
        ),
    }


def evaluate(y_true, y_pred):
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
    }


def main():
    print("=== 1. 데이터 불러오기 ===")
    raw = load_data(DATASET_PATH)
    print(f"원본 데이터: {len(raw)}행 × {raw.shape[1]}열")

    print("\n=== 2. 전처리 ===")
    df = preprocess(raw)
    features = feature_columns()
    print(f"전처리 후: {len(df)}행, 입력 변수 {len(features)}개")

    print("\n[탐색] 치킨 지수와 각 원가 요인의 상관계수")
    print(df[[TARGET] + COST_COLUMNS].corr()[TARGET].drop(TARGET).round(3).to_string())

    print("\n=== 3. 학습/테스트 분할 (무작위 8:2) ===")
    X_train, X_test, y_train, y_test = split_data(df, features)
    print(f"학습 {len(X_train)}개월, 테스트 {len(X_test)}개월")

    print("\n=== 4. 알고리즘 비교 및 튜닝 ===")
    cv = KFold(n_splits=5, shuffle=True, random_state=0)
    results = {}
    for name, (estimator, grid) in candidate_models().items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="r2")
        search.fit(X_train, y_train)
        scores = evaluate(y_test, search.predict(X_test))
        results[name] = (search.best_estimator_, search.best_params_, scores)
        print(f"{name:17s} R²={scores['R2']:.3f}  MAE={scores['MAE']:.2f}  RMSE={scores['RMSE']:.2f}  "
              f"best={search.best_params_}")

    best_name = max(results, key=lambda n: results[n][2]["R2"])
    if PREFER_LINEAR:
        linear = [n for n in ("LinearRegression", "Ridge") if results[n][2]["R2"] >= 0.8]
        if linear and best_name not in linear:
            print(f"(R² 최고는 {best_name}이지만, 시나리오 예측을 위해 선형 모델을 우선 선택)")
            best_name = max(linear, key=lambda n: results[n][2]["R2"])
    best_model, best_params, best_scores = results[best_name]
    print(f"\n최종 선택: {best_name} (테스트 R² = {best_scores['R2']:.3f})")
    if best_scores["R2"] < 0.8:
        print("※ R²가 0.8 미만입니다. 변수 추가, 기간 조정, 하이퍼파라미터 범위 변경을 검토하세요.")

    # 추가 검증: 과거로 학습해 최근 기간을 맞힐 수 있는지 (시간순 분할)
    print("\n[추가 검증] 시간순 분할 - 과거 80%로 학습, 최근 20% 예측")
    Xa, Xb, ya, yb, train, test = time_split(df, features)
    check = clone(best_model).fit(Xa, ya)
    pred = check.predict(Xb)
    print(f"테스트 기간 {test['ym'].min():%Y-%m} ~ {test['ym'].max():%Y-%m}: "
          f"R²={r2_score(yb, pred):.3f}, MAE={mean_absolute_error(yb, pred):.2f}, "
          f"실제-예측 평균={(yb - pred).mean():+.2f}")
    print("(실제-예측 평균이 양수면 최근 치킨값이 과거 원가 관계로 예측한 수준보다 높다는 뜻)")

    # 최종 모델은 전체 기간으로 다시 학습해 최신 데이터까지 반영
    best_model.fit(df[features], df[TARGET])

    # 변수 영향 확인 (선형 모델은 계수, 트리 모델은 중요도)
    model = best_model.named_steps["model"]
    if hasattr(model, "coef_"):
        importance = pd.Series(model.coef_, index=features)
        label = "표준화 계수"
    else:
        importance = pd.Series(model.feature_importances_, index=features)
        label = "특성 중요도"
    top = importance.reindex(importance.abs().sort_values(ascending=False).index).head(10)
    print(f"\n[{label} 상위 10개]")
    print(top.round(3).to_string())

    print("\n=== 5. 모델 저장 ===")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": best_model,
        "model_name": best_name,
        "best_params": best_params,
        "test_scores": best_scores,
        "features": features,
        "cost_columns": COST_COLUMNS,
        "lags": LAGS,
        "data": df,  # 응용 SW에서 연월별 조회·비교에 사용
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    main()
