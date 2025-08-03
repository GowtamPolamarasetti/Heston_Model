import datetime
import numpy as np

def year_fraction(date1, date2):
    # date1 earlier, date2 later, both as datetime.date
    delta = date2 - date1
    return delta.days / 365.25

def option_data_from_df(df, S0, today, max_options=30):
    options = []
    count = 0
    for idx, row in df.iterrows():
        # Ensure we avoid zero bid/ask prices and only ATM/near-ATM options
        if row['bid'] == 0.0 and row['ask'] == 0.0:
            continue
        K = float(row['strike'])
        option_type = row['type']
        expiry = row['expiry']
        T = year_fraction(today, datetime.datetime.strptime(expiry, '%Y-%m-%d').date())
        mid = (row['bid'] + row['ask']) / 2
        # Only accept positive, non-NaN prices
        if mid <= 0 or np.isnan(mid):
            continue
        # Only consider options not too far from ATM
        if abs(K/S0 - 1) > 0.15:
            continue
        options.append({'K': K, 'T': T, 'type': option_type, 'market_price': mid})
        count += 1
        if count >= max_options:
            break
    return options
