from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.crud import backtest_crud
from app.db.init_db import SessionLocal
from app.schemas.backtest import (
    BacktestRunResponse,
    BacktestRunListResponse,
    BacktestSearchRequest
)

router = APIRouter()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/api/backtest/health")
def health_check():
    """백테스트 API 상태 확인"""
    return {"status": "ok", "service": "backtest"}


@router.get("/api/backtest/runs", response_model=BacktestRunListResponse)
def get_all_runs(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """모든 백테스트 실행 결과 조회"""
    runs = backtest_crud.get_all_backtest_runs(db, skip=skip, limit=limit)
    return BacktestRunListResponse(runs=runs, total=len(runs))


@router.get("/api/backtest/runs/{run_id}", response_model=BacktestRunResponse)
def get_run(run_id: int, db: Session = Depends(get_db)):
    """특정 백테스트 실행 결과 조회"""
    run = backtest_crud.get_backtest_run(db, run_id)
    if not run:
        raise HTTPException(status_code=404, detail="Backtest run not found")
    return run


@router.post("/api/backtest/search", response_model=BacktestRunListResponse)
def search_runs_by_prompt(
    request: BacktestSearchRequest,
    db: Session = Depends(get_db)
):
    """프롬프트로 백테스트 결과 검색"""
    runs = backtest_crud.search_by_prompt(
        db,
        prompt_text=request.prompt_text,
        room_id=request.room_id,
        skip=request.skip,
        limit=request.limit
    )
    return BacktestRunListResponse(runs=runs, total=len(runs))


@router.get("/api/backtest/room/{room_id}", response_model=BacktestRunListResponse)
def get_runs_by_room(
    room_id: int,
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db)
):
    """특정 room의 백테스트 결과 조회"""
    runs = backtest_crud.get_runs_by_room(db, room_id, skip=skip, limit=limit)
    return BacktestRunListResponse(runs=runs, total=len(runs))


@router.get("/api/backtest/prompt/similar", response_model=BacktestRunListResponse)
def get_similar_prompts(
    prompt: str,
    room_id: Optional[int] = None,
    limit: int = 10,
    db: Session = Depends(get_db)
):
    """유사한 프롬프트의 백테스트 결과 조회"""
    runs = backtest_crud.get_similar_prompts(
        db,
        prompt_text=prompt,
        room_id=room_id,
        limit=limit
    )
    return BacktestRunListResponse(runs=runs, total=len(runs))
