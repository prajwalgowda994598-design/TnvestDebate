import yfinance as yf

tickers = ['RELIANCE.NS', 'TCS.NS', 'HDFCBANK.NS', 'INFY.NS', 'ICICIBANK.NS', 'HINDUNILVR.NS', 'SBIN.NS', 'BAJFINANCE.NS', 'LT.NS', 'ITC.NS']

for t in tickers:
    try:
        hist = yf.Ticker(t).history(period='5d', auto_adjust=True)
        if hist.empty:
            print(f'{t}: EMPTY')
        else:
            print(f'{t}: OK - last price {hist["Close"].iloc[-1]:.2f}')
    except Exception as e:
        print(f'{t}: ERROR - {e}')