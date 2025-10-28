from pydantic import BaseModel
from typing import List

'''
    유저 프롬프트 
'''
class UserPrompt(BaseModel):
    userId: int
    prompt: str

class PromptRequest(BaseModel):
    roomId: int
    prompts: List[UserPrompt]

class ActionResult(BaseModel):
    userId: int
    buy: float
    sell: float
    action: List[int]

class PromptResponse(BaseModel):
    results: List[ActionResult]

