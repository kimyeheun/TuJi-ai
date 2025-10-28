from pydantic import BaseModel
from typing import List

'''
    처음 받아 오는 주식 데이터 
'''
class OHLCV(BaseModel):
    open: List[float]
    high: List[float]
    low: List[float]
    close: List[float]
    volume: List[float]

class StockInitRequest(BaseModel):
    roomId: int
    ohlcv: OHLCV

class StockInitResponse(BaseModel):
    result: str = "ok"

