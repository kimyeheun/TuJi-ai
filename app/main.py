from fastapi import FastAPI
from app.api.v1 import stock, backtest
from fastapi.middleware.wsgi import WSGIMiddleware
from backtest_app.app import app as flask_app

app = FastAPI(
    title="TuJi AI Trading System",
    description="AI-powered stock trading backtest system",
    version="1.0.0"
)

# FastAPI 라우터를 먼저 등록 (우선순위 높음)
app.include_router(stock.router)
app.include_router(backtest.router)

# Flask UI를 root path에 마운트 (FastAPI 라우터 이후에 처리됨)
app.mount("/", WSGIMiddleware(flask_app))
