# TuJi AI Trading System - 설정 가이드

## 시스템 구조

이 시스템은 FastAPI와 Flask가 통합된 AI 기반 백테스트 시스템입니다.

- **FastAPI**: 주 서버, AI API 및 백테스트 API 제공
- **Flask**: 웹 UI 제공 (백테스트 실행 및 결과 조회)
- **SQLite**: 백테스트 결과 저장

## 설치 및 실행

### 1. 의존성 설치

```bash
pip install -r requirements.txt
```

### 2. 환경변수 설정

`.env` 파일을 생성하고 다음 내용을 추가하세요:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 3. 서버 실행

**통합 서버 실행 (권장):**

```bash
python run_server.py
```

이 명령으로 FastAPI와 Flask가 함께 실행됩니다.

**또는 uvicorn으로 직접 실행:**

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 4. 접속

- **Flask UI**: http://127.0.0.1:8000/
- **FastAPI 문서**: http://127.0.0.1:8000/docs
- **백테스트 API**: http://127.0.0.1:8000/api/backtest/health

## API 사용법

### 1. 주식 데이터 초기화

먼저 FastAPI의 `/ai/init` 엔드포인트를 통해 주식 데이터를 초기화해야 합니다.

```bash
curl -X POST "http://127.0.0.1:8000/ai/init" \
  -H "Content-Type: application/json" \
  -d '{
    "roomId": 1,
    "ohlcv": {
      "open": [100, 102, 101, ...],
      "high": [105, 107, 106, ...],
      "low": [99, 100, 99, ...],
      "close": [103, 104, 102, ...],
      "volume": [1000000, 1200000, 1100000, ...]
    }
  }'
```

### 2. 백테스트 실행

Flask UI에서 실행하거나, API를 직접 호출할 수 있습니다.

**Flask UI 사용:**

1. http://127.0.0.1:8000/ 접속
2. Room ID 선택
3. 트레이딩 전략 프롬프트 입력
4. "백테스트 실행" 클릭

**API 직접 호출 (백엔드에서):**

Flask의 `/run_backtest` 엔드포인트는 POST form 제출을 받습니다.

### 3. 백테스트 결과 조회

**FastAPI 엔드포인트 사용:**

```bash
# 모든 백테스트 결과 조회
curl "http://127.0.0.1:8000/api/backtest/runs"

# 특정 백테스트 결과 조회
curl "http://127.0.0.1:8000/api/backtest/runs/1"

# 특정 room의 백테스트 결과 조회
curl "http://127.0.0.1:8000/api/backtest/room/1"

# 프롬프트로 검색
curl -X POST "http://127.0.0.1:8000/api/backtest/search" \
  -H "Content-Type: application/json" \
  -d '{
    "prompt_text": "RSI가 30 이하일 때 매수",
    "room_id": 1,
    "skip": 0,
    "limit": 10
  }'

# 유사한 프롬프트 검색
curl "http://127.0.0.1:8000/api/backtest/prompt/similar?prompt=RSI&room_id=1"
```

**Flask UI 사용:**

1. http://127.0.0.1:8000/history 접속
2. Room ID로 필터링
3. 결과 클릭하여 상세 정보 확인

## 주요 기능

### 1. 프롬프트 기반 백테스트 저장

- 모든 백테스트 결과는 프롬프트와 함께 SQLite DB에 저장됩니다
- Room ID별로 관리되어 여러 데이터셋에 대한 백테스트가 가능합니다

### 2. 프롬프트 검색 및 재사용

- **자동 완성**: 프롬프트 입력 시 유사한 이전 프롬프트를 추천합니다
- **히스토리 조회**: Room별로 이전 프롬프트와 결과를 확인할 수 있습니다
- **원클릭 재사용**: 이전 프롬프트를 클릭하여 바로 재사용할 수 있습니다

### 3. 백테스트 결과 관리

- 수익률, 거래 횟수, 최종 포트폴리오 가치 등을 저장합니다
- 모든 매수/매도 액션을 JSON 형태로 저장하여 나중에 분석 가능합니다
- Room ID별로 필터링하여 결과를 조회할 수 있습니다

## 데이터베이스 스키마

### backtest_runs 테이블

| 컬럼명 | 타입 | 설명 |
|--------|------|------|
| id | Integer | Primary Key |
| created_at | DateTime | 백테스트 실행 시각 |
| room_id | Integer | Room ID (데이터셋 식별자) |
| prompt_text | Text | 트레이딩 전략 프롬프트 |
| total_return_pct | Float | 총 수익률 (%) |
| final_portfolio_value | Float | 최종 포트폴리오 가치 |
| num_trades | Integer | 거래 횟수 |
| actions_json | Text | 매수/매도 액션 JSON |

**인덱스:**
- `id` (Primary Key)
- `created_at` (단일 인덱스)
- `room_id` (단일 인덱스)
- `(room_id, created_at)` (복합 인덱스)

## 트러블슈팅

### FastAPI와 Flask 연동 문제

**증상**: Flask UI에 접속되지 않거나 API가 응답하지 않음

**해결책**:
1. `run_server.py`를 사용하여 서버를 실행하세요
2. Flask 앱을 직접 실행하지 마세요 (`backtest_app/app.py`의 `if __name__ == '__main__'` 부분은 개발용입니다)
3. FastAPI가 주 서버이며, Flask는 root path (`/`)에 마운트됩니다
4. FastAPI 라우터 (`/ai/*`, `/api/*`)가 우선순위를 가집니다

### 데이터 파일 없음 오류

**증상**: "선택한 Room ID에 데이터 파일이 없습니다"

**해결책**:
1. 먼저 `/ai/init` 엔드포인트를 통해 데이터를 초기화하세요
2. `data_store` 디렉토리에 `room_{id}.pkl` 파일이 생성되었는지 확인하세요

### DB 초기화 오류

**증상**: SQLAlchemy 관련 오류

**해결책**:
1. `backtests.db` 파일을 삭제하세요
2. 서버를 재시작하면 DB가 자동으로 재생성됩니다

## 개발 가이드

### 새로운 API 엔드포인트 추가

1. `app/api/v1/` 디렉토리에 새 라우터 파일 생성
2. `app/main.py`에서 라우터 import 및 등록
3. 필요한 경우 `app/schemas/`에 Pydantic 모델 추가

### DB 스키마 수정

1. `app/db/backtest.py`에서 모델 수정
2. `backtests.db` 파일 삭제 (개발 환경)
3. 서버 재시작하여 새 스키마로 DB 재생성

### Flask 템플릿 수정

- `backtest_app/templates/` 디렉토리의 HTML 파일 수정
- Bootstrap 5를 사용하여 스타일링
- AJAX를 통해 Flask 또는 FastAPI 엔드포인트 호출

## 참고사항

- AI 모델은 Ollama (로컬) 또는 OpenAI API를 사용합니다
- 프롬프트 난이도에 따라 3단계 전략이 자동으로 선택됩니다:
  - Level 0: 순수 LSTM 모델
  - Level 1: 하이브리드 (DSL + LSTM)
  - Level 2: 규칙 기반 DSL
- 기술적 지표는 자동으로 계산됩니다 (RSI, MACD, Bollinger Bands, MOM, CCI)
