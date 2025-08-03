import streamlit as st
import numpy as np
import plotly.graph_objs as go
import datetime
import pandas as pd

from src import data_loader, calibration, utils, heston

st.set_page_config(layout="wide")
st.title("🌈 Heston Model Option Pricer & Visualizer")

def get_live_data_and_sigma(ticker):
    S0 = data_loader.current_stock_price(ticker)
    # Historical estimate of vol for info (yfinance)
    hist = data_loader.get_stock_data(ticker, 
                                      (datetime.date.today()-datetime.timedelta(days=370)).isoformat(),
                                      datetime.date.today().isoformat())
    hist["Return"] = hist["Close"].pct_change()
    sigma = float(np.std(hist["Return"]) * np.sqrt(252))
    return S0, sigma, hist

with st.sidebar:
    st.header("⚙️ Settings")
    ticker = st.selectbox("Choose Ticker", ['AAPL', 'MSFT', 'GOOGL', 'TSLA', 'AMZN', 'NFLX','SPY'])
    r = st.number_input("Risk-Free Rate (r)", min_value=0.0, max_value=0.2, value=0.015, step=0.001, format="%.3f")
    n_options = st.slider("Calibration: #Market Options", 8, 35, 18)
    st.caption("Calibrate fits Heston parameters to live option smile.")
    calibrate = st.button("Fetch & Calibrate")

if calibrate:
    try:
        S0, est_sigma, hist = get_live_data_and_sigma(ticker)
        st.success(f"Live {ticker} spot: ${S0:.2f} | Implied σ~: {est_sigma:.2%}")
        df_opt = data_loader.get_option_chain(ticker)
        today = datetime.datetime.now().date()
        opt_data = utils.option_data_from_df(df_opt, S0, today, max_options=n_options)
        if len(opt_data) < 3:
            st.error("Not enough liquid market options loaded. Try another ticker or increase # options.")
            st.stop()
        st.info(f"{len(opt_data)} options loaded for calibration.")
        params = calibration.calibrate_heston(S0, r, opt_data)
        kappa, theta, sigma, rho, v0 = params
        st.write("Calibrated Heston Parameters:")
        st.json({
            "kappa": float(f"{kappa:.4f}"),
            "theta": float(f"{theta:.4f}"),
            "sigma": float(f"{sigma:.4f}"),
            "rho": float(f"{rho:.4f}"),
            "v0": float(f"{v0:.4f}")
        })

        
        st.header("Single Option Pricer")
        K = st.number_input("Strike", min_value=10.0, max_value=2*S0, value=float(f"{S0:.2f}"))
        T = st.number_input("Time to Maturity (years)", min_value=0.01, max_value=2.0, value=0.1, step=0.01, format="%.2f")
        option_type = st.selectbox("Type", ["call", "put"])
        price = heston.heston_price(S0, K, T, r, kappa, theta, sigma, rho, v0, option_type=option_type)
        st.success(f"Heston model {option_type} price: **${price:.4f}**")

       
        tabs = st.tabs(["Smile Calibration", "Price Surface", "CSV Download"])

        with tabs[0]:
            st.subheader("Market Smile vs Heston Model (Calibration Set)")
            market_K = np.array([o["K"] for o in opt_data])
            market_P = np.array([o["market_price"] for o in opt_data])
            model_P = np.array([
                heston.heston_price(S0, o["K"], o["T"], r, kappa, theta, sigma, rho, v0, option_type=o["type"])
                for o in opt_data
            ])
            fig1 = go.Figure()
            fig1.add_trace(go.Scatter(x=market_K, y=market_P, mode='markers', name="Market"))
            fig1.add_trace(go.Scatter(x=market_K, y=model_P, mode='markers', name="Heston Model"))
            fig1.update_layout(title=f"Model vs Market Prices (Smile @ {today})", xaxis_title="Strike", yaxis_title="Price")
            st.plotly_chart(fig1, use_container_width=True)

        with tabs[1]:
            st.subheader("3D Surface: Call Price vs Strike and Vol-of-Vol (σ)")
            K_grid, sigma_grid = np.meshgrid(
                np.linspace(0.8*S0, 1.2*S0, 32), np.linspace(0.1, 0.8, 32))
            Z = np.array([
                [heston.heston_price(S0, K_, T, r, kappa, theta, s_, rho, v0, option_type='call')
                 for K_ in K_grid[0]] for s_ in sigma_grid[:, 0]
            ])
            surface = go.Surface(z=Z, x=K_grid, y=sigma_grid, colorscale='Viridis')
            fig2 = go.Figure(data=[surface])
            fig2.update_layout(
                title="Call Price Surface (varying Strike & σ)",
                scene=dict(xaxis_title="Strike", yaxis_title="Sigma", zaxis_title="Call Price"))
            st.plotly_chart(fig2, use_container_width=True)

        with tabs[2]:
            # Prepare data for CSV
            output_data = {
                "Spot Price (S)": [S0],
                "Strike Price (K)": [K],
                "Risk-Free Rate (r)": [r],
                "Time to Maturity (T)": [T],
                "kappa": [kappa], "theta": [theta], "sigma": [sigma], "rho": [rho], "v0": [v0],
                "Option Type": [option_type],
                "Price": [price],
            }
            df = pd.DataFrame(output_data)
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Results as CSV",
                data=csv,
                file_name="heston_option_result.csv",
                mime="text/csv",
            )
    except Exception as e:
        st.error(f"Error: {e}")

else:
    st.info("Press Calibrate to fetch live market data and fit the Heston model.")

st.caption("Powered by Streamlit and the Heston model. 💡")

if __name__ == "__main__":
    pass  # Required for Streamlit
