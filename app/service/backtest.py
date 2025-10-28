import pandas as pd


def run_simple_backtest(stock_df: pd.DataFrame, actions: list, initial_cash=1000000):
    if 'Close' not in stock_df.columns:
        raise ValueError("stock_df에 'Close' 컬럼이 없습니다.")

    cash = initial_cash
    shares = 0.0
    num_trades = 0
    position = 0

    for i in range(len(stock_df)):
        action = actions[i]
        price = stock_df['Close'].iloc[i]

        if pd.isna(price):
            continue

        if action == 1 and position == 0:
            shares_to_buy = cash / price
            shares += shares_to_buy
            cash = 0
            position = 1
            num_trades += 1
        elif action == 2 and position == 1:
            cash_from_sale = shares * price
            cash += cash_from_sale
            shares = 0
            position = 0
            num_trades += 1

    # 백테스트 종료 시점의 포트폴리오 가치 계산
    if shares > 0:
        final_portfolio_value = shares * stock_df['Close'].iloc[-1]
    else:
        final_portfolio_value = cash

    total_return_pct = ((final_portfolio_value - initial_cash) / initial_cash) * 100

    return {
        "initial_cash": initial_cash,
        "final_portfolio_value": round(final_portfolio_value, 2),
        "total_return_pct": round(total_return_pct, 2),
        "num_trades": num_trades
    }
