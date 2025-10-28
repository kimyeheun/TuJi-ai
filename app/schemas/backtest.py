from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, Field


class BacktestRunResponse(BaseModel):
    """백테스트 실행 결과 응답 모델"""
    id: int
    created_at: datetime
    room_id: int
    prompt_text: str
    total_return_pct: Optional[float] = None
    final_portfolio_value: Optional[float] = None
    num_trades: Optional[int] = None
    actions_json: Optional[str] = None

    class Config:
        from_attributes = True


class BacktestRunListResponse(BaseModel):
    """백테스트 실행 결과 리스트 응답 모델"""
    runs: List[BacktestRunResponse]
    total: int


class BacktestSearchRequest(BaseModel):
    """백테스트 검색 요청 모델"""
    prompt_text: str = Field(..., description="검색할 프롬프트 텍스트")
    room_id: Optional[int] = Field(None, description="특정 room으로 필터링")
    skip: int = Field(0, ge=0, description="건너뛸 결과 수")
    limit: int = Field(100, ge=1, le=1000, description="최대 결과 수")
