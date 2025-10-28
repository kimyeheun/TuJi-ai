"""
TuJi AI Trading System - Server Runner

FastAPI와 Flask가 통합된 백테스트 시스템을 실행합니다.
"""
import uvicorn
from app.main import app
from app.db.init_db import init_db
from utils.mylog import logger

if __name__ == "__main__":
    # DB 초기화
    logger.print("Initializing database...")
    init_db()
    logger.print("Database initialized successfully!")

    # FastAPI + Flask 서버 시작
    logger.print("Starting TuJi AI Trading System...")
    logger.print("FastAPI endpoints: http://127.0.0.1:8000/docs")
    logger.print("Flask UI: http://127.0.0.1:8000/")
    logger.print("Backtest API: http://127.0.0.1:8000/api/backtest/health")

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
