import numpy as np
from scipy.optimize import minimize
from .heston import heston_price

def calibration_loss(params, S0, r, options):
    kappa, theta, sigma, rho, v0 = params
    total_error = 0.0
    for opt in options:
        K, T, option_type, market_price = opt['K'], opt['T'], opt['type'], opt['market_price']
        try:
            model_price = heston_price(S0, K, T, r, kappa, theta, sigma, rho, v0, option_type=option_type)
        except Exception:
            continue
        total_error += (model_price - market_price)**2
    return total_error

def calibrate_heston(S0, r, options):
    init = [2.0, 0.02, 0.2, -0.5, 0.04]
    bounds = [(0.01, 10), (0.001, 2), (0.01, 2), (-0.99, 0.99), (0.001, 2)]
    result = minimize(calibration_loss, init, args=(S0, r, options), bounds=bounds, method='L-BFGS-B', options={'maxiter':100})
    return result.x
