import os

DATA_STORE_DIR = "data_store"

if not os.path.exists(DATA_STORE_DIR):
    os.makedirs(DATA_STORE_DIR)

def get_store_path(room_id: int) -> str:
    return os.path.join(DATA_STORE_DIR, f"room_{room_id}.pkl")


# store.py
STOCK_DATA_STORE = {}   # roomId 별로 저장할 수 있음

# action 데이터
ACTIONS_STORE = {} # roomId의 userId 별로 저장할 수 있음
