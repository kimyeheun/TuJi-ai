from pydantic import BaseModel, Field
from typing import List, Literal

'''
    게임 안에서 사용되는 AI 응답 양식 
'''
class Difficulty(BaseModel):
    label: Literal[0, 1, 2] = Field(description="분류된 난이도 라벨 (0, 1, 또는 2)")

class Propensity(BaseModel):
    buy: float = Field(description="매수 비율 (0.0 ~ 1.0)", default=0.0)
    sell: float = Field(description="매도 비율 (0.0 ~ 1.0)", default=0.0)

class Indicators(BaseModel):
    indicators: List[str] = Field(description="추출된 지표 문자열 리스트", default=[])
