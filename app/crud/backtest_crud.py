from typing import Optional, List
from sqlalchemy.orm import Session
from sqlalchemy import or_, and_

from app.db.backtest import BacktestRun
from app.db.init_db import SessionLocal


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def create_backtest_run(db: Session, room_id: int, prompt: str, results: dict, actions: list) -> BacktestRun:
    """백테스트 실행 결과를 DB에 저장"""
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


def get_all_backtest_runs(db: Session, skip: int = 0, limit: int = 100) -> List[BacktestRun]:
    """모든 백테스트 실행 결과 조회"""
    return db.query(BacktestRun).order_by(BacktestRun.created_at.desc()).offset(skip).limit(limit).all()


def get_backtest_run(db: Session, run_id: int) -> Optional[BacktestRun]:
    """특정 백테스트 실행 결과 조회"""
    return db.query(BacktestRun).filter(BacktestRun.id == run_id).first()


def get_runs_by_room(db: Session, room_id: int, skip: int = 0, limit: int = 100) -> List[BacktestRun]:
    """특정 room의 모든 백테스트 실행 결과 조회"""
    return (
        db.query(BacktestRun)
        .filter(BacktestRun.room_id == room_id)
        .order_by(BacktestRun.created_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )


def search_by_prompt(
    db: Session,
    prompt_text: str,
    room_id: Optional[int] = None,
    skip: int = 0,
    limit: int = 100
) -> List[BacktestRun]:
    """프롬프트 텍스트로 백테스트 결과 검색 (정확히 일치)"""
    query = db.query(BacktestRun).filter(BacktestRun.prompt_text == prompt_text)

    if room_id is not None:
        query = query.filter(BacktestRun.room_id == room_id)

    return query.order_by(BacktestRun.created_at.desc()).offset(skip).limit(limit).all()


def get_similar_prompts(
    db: Session,
    prompt_text: str,
    room_id: Optional[int] = None,
    limit: int = 10
) -> List[BacktestRun]:
    """유사한 프롬프트의 백테스트 결과 조회 (부분 일치)"""
    # 프롬프트 텍스트를 포함하는 결과 검색
    query = db.query(BacktestRun).filter(BacktestRun.prompt_text.contains(prompt_text))

    if room_id is not None:
        query = query.filter(BacktestRun.room_id == room_id)

    return query.order_by(BacktestRun.created_at.desc()).limit(limit).all()


def get_latest_by_prompt(db: Session, prompt_text: str, room_id: int) -> Optional[BacktestRun]:
    """특정 프롬프트의 가장 최근 백테스트 결과 조회"""
    return (
        db.query(BacktestRun)
        .filter(
            and_(
                BacktestRun.prompt_text == prompt_text,
                BacktestRun.room_id == room_id
            )
        )
        .order_by(BacktestRun.created_at.desc())
        .first()
    )
