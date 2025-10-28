from datetime import datetime, timezone

from sqlalchemy import Column, Integer, Float, DateTime, Text, Index

from app.db.init_db import Base


class BacktestRun(Base):
    __tablename__ = "backtest_runs"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.now(timezone.utc), index=True)
    room_id = Column(Integer, index=True)
    prompt_text = Column(Text, nullable=False)

    total_return_pct = Column(Float)
    final_portfolio_value = Column(Float)
    num_trades = Column(Integer)

    actions_json = Column(Text)

    # 복합 인덱스: room_id와 created_at을 함께 검색하는 경우 최적화
    __table_args__ = (
        Index('idx_room_created', 'room_id', 'created_at'),
    )
