# chicken-price-checker

치킨값 인상이 원가 변동으로 설명되는 범위인지 확인하는 CLI 프로그램입니다.
(데이터과학과인공지능 개인 과제: 데이터 기반 예측 모델 및 서비스 개발하기)

## 실행 방법

```bash
pip install -r requirements.txt
python chicken_model.py   # 모델 학습 → models/chicken_model.joblib 저장
python chicken_app.py     # 응용 SW 실행
```

## 기능

1. **적정 치킨 가격 계산**: 선택한 달의 원가로 예측한 적정 치킨 지수와 적정 가격
2. **가격 인상 적정성 판정**: 인상 전후 가격을 원가 기반 적정 인상률과 비교해 판정
3. **원가 변동 시나리오 시뮬레이션**: 환율·식용유 등의 변화를 가정한 적정 인상 폭

## 데이터 (data/chicken_data.csv)

월별 데이터(2015-01 ~ 2026-11), 한 행 = 한 달. 물가지수는 전국, 2020=100 기준.

| 열 이름 | 내용 | 출처 |
| --- | --- | --- |
| ym | 연월 (YYYY-MM) | |
| chicken_cpi | 치킨 소비자물가지수 (예측 대상) | KOSIS 품목별 소비자물가지수 |
| chicken_meat_index | 닭고기 소비자물가지수 | KOSIS 품목별 소비자물가지수 |
| flour_index | 밀가루 소비자물가지수 | KOSIS 품목별 소비자물가지수 |
| oil_index | 식용유 소비자물가지수 | KOSIS 품목별 소비자물가지수 |
| agri_index | 농축수산물 소비자물가지수 | KOSIS 품목별 소비자물가지수 |
| min_wage | 최저임금 (원/시간, 연도별) | 최저임금위원회·고용노동부 고시 |
| dining_cpi | 외식 물가지수 (비교용, 모델 입력에는 미사용) | KOSIS 품목별 소비자물가지수 |

선택 열(CSV에 추가하면 자동으로 입력 변수에 포함): `usd_krw`(원/달러 환율, 한국은행 ECOS),
`feed_import_index`(사료곡물 수입물가지수, 한국은행 ECOS), `ai_outbreaks`(조류독감 발생 건수, 농림축산식품부)

## 참고

- 모델 생성 코드와 응용 SW를 분리하는 구조는 강의 예제 코드
  [cgsong0730/ds_and_ai](https://github.com/cgsong0730/ds_and_ai) (assignment/ex_auto_logistic_model.py, ex_auto_logistic_app.py)를 참고했습니다.
- 판정 결과는 원가 요인만 고려한 참고 정보이며, 담합 여부를 증명하지 않습니다.
