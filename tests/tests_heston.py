import unittest
from src.heston import heston_price

class TestHeston(unittest.TestCase):
    def test_heston_call(self):
        price = heston_price(
            S0=100, K=100, T=1, r=0.01,
            kappa=2, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04,
            option_type='call'
        )
        self.assertGreater(price, 0)

    def test_heston_put(self):
        price = heston_price(
            S0=100, K=110, T=1, r=0.01,
            kappa=2, theta=0.04, sigma=0.3, rho=-0.7, v0=0.04,
            option_type='put'
        )
        self.assertGreater(price, 0)

if __name__ == '__main__':
    unittest.main()
