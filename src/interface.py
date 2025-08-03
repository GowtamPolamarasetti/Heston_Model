import pyfiglet
import datetime
import numpy as np
from . import data_loader
from . import calibration
from . import utils
from . import heston

def main():
    print(pyfiglet.figlet_format("HESTON PRICER", font="slant"))
    ticker = input("Enter stock ticker (e.g. AAPL): ").strip().upper()
    today = datetime.datetime.now().date()
    S0 = data_loader.current_stock_price(ticker)
    r = 0.015  # Approximate risk-free rate, or you can fetch the latest
    print(f"Current {ticker} price: {S0:.2f}")

    print("Fetching option chain...")
    df = data_loader.get_option_chain(ticker)
    opt_data = utils.option_data_from_df(df, S0, today)
    if len(opt_data) == 0:
        print("No suitable options found for calibration.")
        return
    print(f"{len(opt_data)} options loaded for calibration.")

    print("Calibrating Heston parameters (may take 1-2 minutes)...")
    params = calibration.calibrate_heston(S0, r, opt_data)
    print("Calibrated params:")
    print(f"kappa={params[0]:.4f}, theta={params[1]:.4f}, sigma={params[2]:.4f}, rho={params[3]:.4f}, v0={params[4]:.4f}")

    while True:
        try:
            strike = float(input("Enter option strike: "))
            ttm_days = int(input("Enter time to expiration (days): "))
            option_type = input("Type (call/put): ").strip().lower()
            if option_type not in ("call", "put"):
                print("Invalid option type.")
                continue
            ttm = ttm_days / 365.25
            price = heston.heston_price(S0, strike, ttm, r, *params, option_type=option_type)
            print(f"Heston Model {option_type} price: ${price:.2f}")
        except Exception as e:
            print(f"Error: {e}")

        cont = input("Another pricing? (y/n): ").strip().lower()
        if cont != "y":
            break
    print("Goodbye!")
