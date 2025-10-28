from fastapi import FastAPI
from app.api.v1 import stock
from fastapi.middleware.wsgi import WSGIMiddleware
from backtest_app.app import app as flask_app

app = FastAPI()
app.include_router(stock.router)
app.mount("/", WSGIMiddleware(flask_app))
