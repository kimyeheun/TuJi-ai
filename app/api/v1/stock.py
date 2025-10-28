import glob
import os
from time import time

import pandas as pd
from dotenv import load_dotenv
from fastapi import APIRouter
from openai import AsyncOpenAI

from ai.get_data_from_prompt import classify_difficulty, get_propensity
from ai.strategies_by_level import prompt_bifurcation
from app.schemas.prompt import PromptResponse, PromptRequest, ActionResult
from app.schemas.stock import StockInitRequest, StockInitResponse
from app.store import get_store_path, DATA_STORE_DIR
# 지표 계산
from utils.calc_indicator import add_technical_indicators
from utils.mylog import logger

load_dotenv()

router = APIRouter()
client = AsyncOpenAI(
    api_key=os.getenv('OPENAI_API_KEY'),
    base_url="https://gms.ssafy.io/gmsapi/api.openai.com/v1")

@router.get("/ai/good")
def alright():
    return {"ok": True}

@router.post("/ai/init", response_model=StockInitResponse)
async def stock_init(request: StockInitRequest):
    room_id = request.roomId

    store_path = get_store_path(room_id)
    if os.path.exists(store_path):
        logger.print(f"{room_id}'s Storages : new user enter (from file)")
        return StockInitResponse(result="ok")

    # 보조 지표 계산 후 저장.
    df = pd.DataFrame({
        "Open": request.ohlcv.open,
        "High": request.ohlcv.high,
        "Low": request.ohlcv.low,
        "Close": request.ohlcv.close,
        "Volume": request.ohlcv.volume,
    })
    df = add_technical_indicators(df)

    # 계산된 지표를 roomId 별로 저장
    try:
        df.to_pickle(store_path)
        logger.print(f"{room_id}'s Storage created at {store_path}")
    except Exception as e:
        logger.exception(f"Failed to save DataFrame to {store_path}: {e}")
        return StockInitResponse(result="error: failed to save data")

    logger.print(f"{room_id}'s Storage created")
    return StockInitResponse(result="ok")


@router.post("/ai/prompt", response_model=PromptResponse)
async def stock_prompt(request: PromptRequest):
    room_id = request.roomId
    stock_df = get_store_path(room_id)
    results = []

    user_id = request.prompts[0].userId
    prompt = request.prompts[0].prompt

    start = time()
    buy, sell = await get_propensity(prompt)
    difficulty = await classify_difficulty(prompt)
    end = time()

    logger.print(f"{user_id}'s Prompt - buy: {buy}, sell: {sell}, level: {difficulty}")
    logger.print(f"Delay for prompt : {end - start}")

    start = time()
    actions = await prompt_bifurcation(difficulty, prompt, stock_df, client)
    end = time()
    logger.print(f"Delay for actions : {end - start}")
    logger.print(f"{user_id}'s Actions : {str(actions)}")

    results.append(ActionResult(userId=user_id, buy=buy, sell=sell, action=actions))
    return PromptResponse(results=results)


@router.get("/ai/data")
async def get_data():
    file_list = glob.glob(os.path.join(DATA_STORE_DIR, "*.pkl"))
    return {"available_data_files": file_list}