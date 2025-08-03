import numpy as np
from scipy.integrate import quad

def heston_cf(phi, S0, K, T, r, kappa, theta, sigma, rho, v0, lambda_=0, Pnum=1):
    x = np.log(S0)
    a = kappa * theta
    u = 0.5 if Pnum==1 else -0.5
    b = kappa + lambda_ - rho * sigma if Pnum==1 else kappa + lambda_
    d = np.sqrt((rho*sigma*1j*phi - b)**2 - sigma**2*(2*u*1j*phi - phi**2))
    g = (b - rho*sigma*1j*phi + d) / (b - rho*sigma*1j*phi - d)
    exp1 = 1j*phi*(x + r*T)
    exp2 = a/sigma**2 * ((b - rho*sigma*1j*phi + d)*T - 2*np.log((1 - g*np.exp(d*T))/(1 - g)))
    exp3 = v0/sigma**2 * (b - rho*sigma*1j*phi + d)*(1 - np.exp(d*T))/(1 - g*np.exp(d*T))
    return np.exp(exp1 + exp2 - exp3)

def integrand(phi, S0, K, T, r, kappa, theta, sigma, rho, v0, Pnum):
    cf = heston_cf(phi, S0, K, T, r, kappa, theta, sigma, rho, v0, Pnum=Pnum)
    numerator = np.exp(-1j*phi*np.log(K)) * cf
    return np.real(numerator / (1j*phi))

def heston_price(S0, K, T, r, kappa, theta, sigma, rho, v0, option_type='call'):
    P1 = 0.5 + (1/np.pi) * quad(lambda phi: integrand(phi, S0, K, T, r, kappa, theta, sigma, rho, v0, Pnum=1), 0, 100)[0]
    P2 = 0.5 + (1/np.pi) * quad(lambda phi: integrand(phi, S0, K, T, r, kappa, theta, sigma, rho, v0, Pnum=2), 0, 100)[0]
    call = S0*P1 - K*np.exp(-r*T)*P2
    if option_type=='call':
        return call
    else: # put
        put = call + K*np.exp(-r*T) - S0
        return put
