import yfinance as yf
import pandas as pd
import datetime

def get_stock_data(ticker, start, end):
    data = yf.download(ticker, start=start, end=end)
    return data

def get_option_chain(ticker):
    stock = yf.Ticker(ticker)
    expiries = stock.options
    options = []
    for exp in expiries:
        chain = stock.option_chain(exp)
        calls = chain.calls
        calls['type'] = 'call'
        puts = chain.puts
        puts['type'] = 'put'
        calls['expiry'] = exp
        puts['expiry'] = exp
        options.append(calls)
        options.append(puts)
    df = pd.concat(options, ignore_index=True)
    return df

def current_stock_price(ticker):
    stock = yf.Ticker(ticker)
    return stock.history(period="1d")['Close'][-1]
