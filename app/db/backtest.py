from datetime import datetime, timezone

from sqlalchemy import Column, Integer, Float, DateTime, Text

from app.db.init_db import Base


class BacktestRun(Base):
    __tablename__ = "backtest_runs"

    id = Column(Integer, primary_key=True, index=True)
    created_at = Column(DateTime, default=datetime.now(timezone.utc))
    room_id = Column(Integer)
    prompt_text = Column(Text, nullable=False)

    total_return_pct = Column(Float)
    final_portfolio_value = Column(Float)
    num_trades = Column(Integer)

    actions_json = Column(Text)
