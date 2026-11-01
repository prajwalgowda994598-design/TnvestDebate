import yfinance as yf

t = 'HDFCBANK.NS'
try:
    hist = yf.Ticker(t).history(period='5d', auto_adjust=True)
    if hist.empty:
        print(f'{t}: EMPTY')
    else:
        print(f'{t}: OK - last price {hist["Close"].iloc[-1]:.2f}')
except Exception as e:
    print(f'{t}: ERROR - {e}')