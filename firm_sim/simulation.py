# %%
import torch

# %%
class MonteCarloSimulations:
    def __init__(self, params_dict, seed, logger=None):
        self.params = params_dict
        self.results = []
        self.logger = logger or print
        self.seed = seed

    def initialize(self):


        J = self.params["J"]
        torch.manual_seed(self.seed)

        omega_0 = torch.normal(mean=0.0, std=self.params["std_w0"], size=(J,))
        K_0 = torch.normal(mean=1.0, std=self.params["std_K0"], size=(J,))

        return omega_0, K_0

    def exogenous_data(self):

        T = self.params["T"]
        burnin = 2 * T
        J = self.params["J"]

        omega_0, K_0 = self.initialize()

        omega = torch.zeros((J, burnin + T))
        K = torch.zeros((J, burnin+T))
        I = torch.zeros((J,burnin+T))

        for t in range(burnin + T):
            if t == 0:
                omega[:, t] = omega_0
                K[:,t] = K_0
                I[:,t] = torch.exp( self.params['zeta']*omega[:,t]+(1-self.params['zeta'])*torch.log(K[:,t]))
            else:
                K[:,t] = K[:,t-1]+I[:,t-1]
                productivity_shock = torch.normal(mean=0.0, std=self.params["std_ew"], size=(J,))
                omega[:, t] = self.params["g_0"] + self.params["g_1"] * omega[:, t - 1] + productivity_shock
                I[:,t] = torch.exp( self.params['zeta']*omega[:,t]+(1-self.params['zeta'])*torch.log(K[:,t])  )

        P_L = self.params['Pbar_L']*torch.exp(torch.normal(mean=0.0, std = self.params['std_PL'], size = (J, burnin+T)))

        P_M = self.params['Pbar_M']*torch.exp(torch.normal(mean=0.0, std = self.params['std_PM'], size = (J, burnin+T)))

        start = -self.params['T']
        return omega[:, start:], I[:, start:], K[:, start:], P_L[:, start:], P_M[:, start:]

    def endogenous_data(self):

        omega, I, K, P_L, P_M = self.exogenous_data()
