import asyncio

from flask import Flask, render_template, request, redirect, url_for, g
import os
import glob
import pandas as pd
from ai.get_data_from_prompt import classify_difficulty
from ai.strategies_by_level import prompt_bifurcation
from app.api.v1.stock import client
from app.crud.backtest_crud import (
    create_backtest_run,
    get_backtest_run,
    get_all_backtest_runs,
    get_runs_by_room,
    search_by_prompt,
    get_similar_prompts,
    get_latest_by_prompt
)
from app.db.init_db import SessionLocal, init_db
from app.service.backtest import run_simple_backtest
from app.store import STOCK_DATA_STORE
from utils.mylog import logger
from app.store import get_store_path, DATA_STORE_DIR

# DB 초기화
init_db()

app = Flask(__name__)


# 각 요청 전에 DB 세션 생성
@app.before_request
def before_request():
    g.db = SessionLocal()


# 각 요청 후에 DB 세션 닫기
@app.teardown_request
def teardown_request(exception):
    db = g.get('db', None)
    if db is not None:
        db.close()


async def run_ai_logic(difficulty, prompt, stock_df, client_instance):
    actions = await prompt_bifurcation(difficulty, prompt, stock_df, client_instance)
    return actions

@app.route('/')
def index():
    available_rooms = []
    try:
        file_paths = glob.glob(os.path.join(DATA_STORE_DIR, "room_*.pkl"))

        for path in file_paths:
            filename = os.path.basename(path)
            room_id_str = filename.replace("room_", "").replace(".pkl", "")
            if room_id_str.isdigit():
                available_rooms.append(int(room_id_str))
        available_rooms.sort()
    except Exception as e:
        logger.exception(f"Error reading data_store directory: {e}")

    return render_template('index.html', available_rooms=available_rooms)


@app.route('/run_backtest', methods=['POST'])
def run_backtest_route():
    prompt = request.form['prompt']
    room_id = int(request.form['room_id'])

    logger.print(f"백테스트 시작: Room {room_id}, Prompt: {prompt}")

    store_path = get_store_path(room_id)
    if not os.path.exists(store_path):
        return "선택한 Room ID에 데이터 파일이 없습니다. FastAPI /ai/init 엔드포인트를 먼저 호출하세요.", 400

    try:
        stock_df = pd.read_pickle(store_path)
    except Exception as e:
        logger.exception(f"Failed to load DataFrame from {store_path}: {e}")
        return f"데이터 파일 로드 중 오류 발생: {e}", 500

    try:
        # 비동기 함수 실행 (Flask에서 async/await를 직접 호출)
        difficulty = asyncio.run(classify_difficulty(prompt))
        actions = asyncio.run(run_ai_logic(difficulty, prompt, stock_df, client))

        # 백테스트 엔진 실행
        results = run_simple_backtest(stock_df, actions)

        # DB에 결과 저장
        db_run = create_backtest_run(g.db, room_id=room_id, prompt=prompt, results=results, actions=actions)

        logger.print(f"백테스트 완료 (ID: {db_run.id}): Return {results.get('total_return_pct')}%")

        # 결과 페이지로 리디렉션
        return redirect(url_for('show_result', run_id=db_run.id))

    except Exception as e:
        logger.exception(f"백테스트 실행 중 오류 발생: {e}")
        return f"오류 발생: {e}", 500


@app.route('/result/<int:run_id>')
def show_result(run_id):
    run = get_backtest_run(g.db, run_id)
    if not run:
        return "결과를 찾을 수 없습니다.", 404

    # TODO: actions_json을 파싱하여 차트 데이터 생성
    # (여기서는 간단히 결과만 표시)
    return render_template('result.html', run=run)


@app.route('/history')
def history():
    room_id = request.args.get('room_id', type=int)
    if room_id:
        runs = get_runs_by_room(g.db, room_id)
    else:
        runs = get_all_backtest_runs(g.db)
    return render_template('history.html', runs=runs, selected_room=room_id)


@app.route('/api/prompts/search')
def search_prompts():
    """프롬프트 검색 API (AJAX용)"""
    query = request.args.get('q', '')
    room_id = request.args.get('room_id', type=int)

    if not query:
        return {"results": []}

    similar_runs = get_similar_prompts(g.db, query, room_id, limit=5)

    results = []
    seen_prompts = set()
    for run in similar_runs:
        if run.prompt_text not in seen_prompts:
            seen_prompts.add(run.prompt_text)
            results.append({
                "prompt": run.prompt_text,
                "run_id": run.id,
                "room_id": run.room_id,
                "return_pct": run.total_return_pct,
                "created_at": run.created_at.strftime("%Y-%m-%d %H:%M")
            })

    return {"results": results}


@app.route('/api/prompts/history/<int:room_id>')
def get_room_prompts(room_id):
    """특정 room의 프롬프트 히스토리 API"""
    runs = get_runs_by_room(g.db, room_id, limit=20)

    results = []
    seen_prompts = set()
    for run in runs:
        if run.prompt_text not in seen_prompts:
            seen_prompts.add(run.prompt_text)
            results.append({
                "prompt": run.prompt_text,
                "run_id": run.id,
                "return_pct": run.total_return_pct,
                "num_trades": run.num_trades,
                "created_at": run.created_at.strftime("%Y-%m-%d %H:%M")
            })

    return {"prompts": results}


if __name__ == '__main__':
    # 참고: 이 Flask 앱을 실행하기 전에
    # FastAPI 앱 (uvicorn app.main:app)을 실행하여 /ai/init을 통해
    # STOCK_DATA_STORE에 데이터를 채워야 합니다.
    logger.print("Flask 백테스트 UI 시작. http://127.0.0.1:5000")
    app.run(debug=True, port=5000)