from sqlalchemy.orm import Session

from app.db.backtest import BacktestRun
from app.db.init_db import SessionLocal

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_backtest_run(db: Session, room_id: int, prompt: str, results: dict, actions: list) -> BacktestRun:
    import json

    db_run = BacktestRun(
        room_id=room_id,
        prompt_text=prompt,
        total_return_pct=results.get('total_return_pct'),
        final_portfolio_value=results.get('final_portfolio_value'),
        num_trades=results.get('num_trades'),
        actions_json=json.dumps(actions)
    )
    db.add(db_run)
    db.commit()
    db.refresh(db_run)
    return db_run

def get_all_backtest_runs(db: Session, skip: int = 0, limit: int = 100):
    return db.query(BacktestRun).order_by(BacktestRun.created_at.desc()).offset(skip).limit(limit).all()

def get_backtest_run(db: Session, run_id: int):
    return db.query(BacktestRun).filter(BacktestRun.id == run_id).first()
