# %%
import torch
from src.firm_sim.steps import single_product_q, solve_all_bargaining, solve_all_bargaining_network
from src.firm_sim.network import buyer_supplier_network
# %%
class SingleProductSimulations:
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
        burnin = 10 * T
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

        T = self.params['T']
        J = self.params["J"]
        eta = self.params['eta']
        alpha_K = self.params['alpha_K']
        alpha_M = self.params['alpha_M']
        alpha_L = self.params['alpha_L']
        gamma = (self.params['sigma'] - 1) /  self.params['sigma']

        omega, I, K, P_L, P_M = self.exogenous_data()

        assert omega.shape == (J, T), f"omega shape {omega.shape}, expected ({J}, {T})"
        assert I.shape == (J, T), f"I shape {I.shape}, expected ({J}, {T})"
        assert K.shape == (J, T), f"K shape {K.shape}, expected ({J}, {T})"
        assert P_L.shape == (J, T), f"P_L shape {P_L.shape}, expected ({J}, {T})"
        assert P_M.shape == (J, T), f"P_M shape {P_M.shape}, expected ({J}, {T})"
        #print(K[0,:])

        P_t = torch.ones((T))
        Q_t = torch.ones((T))

        P_t_np = P_t.numpy()
        Q_t_np = Q_t.numpy()
        P_M_np = P_M.numpy()
        P_L_np = P_L.numpy()
        omega_np = omega.numpy()
        K_np = K.numpy()

        Q_np = single_product_q(P_t_np, P_M_np, P_L_np, omega_np, K_np,
                           eta, alpha_K, alpha_M, alpha_L, gamma, Q_t_np)

        Q = torch.from_numpy(Q_np).float()

        assert Q.shape == (J, T), f"Q shape {Q.shape}, expected ({J}, {T})"

        ratio = (alpha_M * P_L) / (alpha_L * P_M)

        # CES denominator
        denom = alpha_M + alpha_L * ratio ** (gamma / (1 - gamma))
        denom = denom ** (1 / gamma)

        # Materials M
        inner = (torch.exp(-omega) * Q) ** gamma - alpha_K * K ** gamma
        inner = torch.clamp(inner, min=1e-8)  # Avoid negative roots
        M = (inner ** (1 / gamma)) / denom

        # Labor L
        L = (ratio ** (1 / (1 - gamma))) * M

        # Prices P
        P = (Q / Q_t) ** (1 / eta) * P_t  # shape (J, T)

        # Revenue R
        R = P * Q * torch.exp(
            torch.normal(mean=0.0, std=self.params["std_u"], size=(J, T))
        )

        assert M.shape == (J, T), f"M shape {M.shape}, expected ({J}, {T})"
        assert L.shape == (J, T), f"L shape {L.shape}, expected ({J}, {T})"
        assert P.shape == (J, T), f"P shape {P.shape}, expected ({J}, {T})"
        assert R.shape == (J, T), f"R shape {R.shape}, expected ({J}, {T})"

        return R, Q, M, L, P, omega, I, K, P_L, P_M

    def run(self):
      R, Q, M, L, P, omega, I, K, P_L, P_M =  self.endogenous_data()
      return R, Q, M, L, P, omega, I, K, P_L, P_M
# %%

class MultiProductSimulations:
    def __init__(self, params_dict, seed, logger=None):
        self.params = params_dict
        self.results = []
        self.logger = logger or print
        self.seed = seed

    def initialize(self):


        J = self.params["J"]
        NP = self.params["NP"]
        torch.manual_seed(self.seed)

        omega_0B = torch.normal(mean=0.0, std=self.params["std_w0"], size=(J,))
        omega_0S = torch.normal(mean=0.0, std=self.params["std_w0"], size=(NP,))
        K_0 = torch.normal(mean=1.0, std=self.params["std_K0"], size=(J,))

        return omega_0B, omega_0S, K_0

    def exogenous_data(self):

        T = self.params["T"]
        burnin = 10 * T
        J = self.params["J"]
        NP = self.params["NP"]
        omega_0B, omega_0S, K_0 = self.initialize()

        omega_B = torch.zeros((J, burnin + T))
        omega_S = torch.zeros((NP, burnin + T))
        K = torch.zeros((J, burnin+T))
        I = torch.zeros((J,burnin+T))
        beta = 0.3 + 0.4*torch.rand((J,))
        for t in range(burnin + T):
            if t == 0:
                omega_B[:, t] = omega_0B
                omega_S[:, t] = omega_0S
                K[:,t] = K_0
                I[:,t] = torch.exp( self.params['zeta']*omega_B[:,t]+(1-self.params['zeta'])*torch.log(K[:,t]))
            else:
                K[:,t] = K[:,t-1]+I[:,t-1]
                productivity_shock_B = torch.normal(mean=0.0, std=self.params["std_ew"], size=(J,))
                omega_B[:, t] = self.params["g_0"] + self.params["g_1"] * omega_B[:, t - 1] + productivity_shock_B

                productivity_shock_S = torch.normal(mean=0.0, std=self.params["std_ew"], size=(NP,))
                omega_S[:, t] = self.params["g_0"] + self.params["g_1"] * omega_S[:, t - 1] + productivity_shock_S

                I[:,t] = torch.exp( self.params['zeta']*omega_B[:,t]+(1-self.params['zeta'])*torch.log(K[:,t])  )

        P_L = self.params['Pbar_L']*torch.exp(torch.normal(mean=0.0, std = self.params['std_PL'], size = (J, burnin+T)))

        P_M = self.params['Pbar_M']*torch.exp(torch.normal(mean=0.0, std = self.params['std_PM'], size = (J, burnin+T)))

        start = -self.params['T']
        return omega_B[:, start:], I[:, start:], K[:, start:], P_L[:, start:], P_M[:, start:],omega_S[:, start:], beta

    def endogenous_data(self):

        T = self.params['T']
        J = self.params["J"]
        eta = self.params['eta']
        NP = self.params['NP']
        gamma = (self.params['sigma'] - 1) /  self.params['sigma']
        delta = self.params['delta']
        omega_B, I, K, P_L, P_M, omega_S, beta = self.exogenous_data()

        assert omega_B.shape == (J, T), f"omega shape {omega_B.shape}, expected ({J}, {T})"
        assert I.shape == (J, T), f"I shape {I.shape}, expected ({J}, {T})"
        assert K.shape == (J, T), f"K shape {K.shape}, expected ({J}, {T})"
        assert P_L.shape == (J, T), f"P_L shape {P_L.shape}, expected ({J}, {T})"
        assert P_M.shape == (J, T), f"P_M shape {P_M.shape}, expected ({J}, {T})"
        #print(K[0,:])

        P_t = torch.ones((T))
        Q_t = torch.ones((T))

        P_t_np = P_t.numpy()
        Q_t_np = Q_t.numpy()
        beta_np = beta.numpy()
        P_L_np = P_L.numpy()
        omega_B_np = omega_B.numpy()
        omega_S_np = omega_S.numpy()
        K_np = K.numpy()

        print(omega_S_np.shape)
        P_M_np, M_np, Q_np, L_np = solve_all_bargaining(P_t_np, P_L_np, omega_B_np, K_np,omega_S_np,
                           eta, gamma, Q_t_np, beta_np, delta)

        Q = torch.from_numpy(Q_np).float()
        L = torch.from_numpy(L_np).float()
        M = torch.from_numpy(M_np).float()
        P_M_np = torch.from_numpy(P_M_np).float()



        # Prices P
        P = ((Q / Q_t) ** (1 / eta)) * P_t  # shape (J, T)

        # Revenue R
        R = P * Q * torch.exp(
            torch.normal(mean=0.0, std=self.params["std_u"], size=(J, T))
        )

        assert M.shape == (J, T,NP), f"M shape {M.shape}, expected ({J}, {T}, {NP})"
        assert L.shape == (J, T), f"L shape {L.shape}, expected ({J}, {T})"
        assert P.shape == (J, T), f"P shape {P.shape}, expected ({J}, {T})"
        assert R.shape == (J, T), f"R shape {R.shape}, expected ({J}, {T})"

        return R, Q, M, L, P, omega_B, omega_S, I, K, P_L, P_M

    def run(self):
      R, Q, M, L, P, omega_B, omega_S, I, K, P_L, P_M =  self.endogenous_data()
      return R, Q, M, L, P, omega_B, omega_S, I, K, P_L, P_M

class MultiProductNetworkSimulations:
    def __init__(self, params_dict, seed, logger=None):
        self.params = params_dict
        self.results = []
        self.logger = logger or print
        self.seed = seed

    def initialize(self):


        J = self.params["J"]
        NP = self.params["NP"]
        S = self.params["S"]
        torch.manual_seed(self.seed)

        Network = torch.zeros(NP, S, J)
        for j in range(NP):
            Network[j,:] = torch.tensor(buyer_supplier_network(j, J, S, self.seed))

        omega_0B = torch.normal(mean=0.0, std=self.params["std_w0"], size=(J,))
        omega_0S = torch.normal(mean=0.0, std=self.params["std_w0"], size=(NP, S))
        K_0 = torch.normal(mean=1.0, std=self.params["std_K0"], size=(J,))

        return omega_0B, omega_0S, K_0, Network

    def exogenous_data(self):

        T = self.params["T"]
        burnin = 10 * T
        J = self.params["J"]
        NP = self.params["NP"]
        S = self.params["S"]
        omega_0B, omega_0S, K_0, Network = self.initialize()

        omega_B = torch.zeros((J, burnin + T))
        omega_S = torch.zeros((NP, S, burnin + T))
        K = torch.zeros((J, burnin+T))
        I = torch.zeros((J,burnin+T))
        beta = 0.3 + 0.4*torch.rand((J,))
        for t in range(burnin + T):
            if t == 0:
                omega_B[:, t] = omega_0B
                omega_S[:,:, t] = omega_0S
                K[:,t] = K_0
                I[:,t] = torch.exp( self.params['zeta']*omega_B[:,t]+(1-self.params['zeta'])*torch.log(K[:,t]))
            else:
                K[:,t] = K[:,t-1]+I[:,t-1]
                productivity_shock_B = torch.normal(mean=0.0, std=self.params["std_ew"], size=(J,))
                omega_B[:, t] = self.params["g_0"] + self.params["g_1"] * omega_B[:, t - 1] + productivity_shock_B

                productivity_shock_S = torch.normal(mean=0.0, std=self.params["std_ew"], size=(NP,S))
                omega_S[:,:, t] = self.params["g_0"] + self.params["g_1"] * omega_S[:,:, t - 1] + productivity_shock_S

                I[:,t] = torch.exp( self.params['zeta']*omega_B[:,t]+(1-self.params['zeta'])*torch.log(K[:,t])  )

        P_L = self.params['Pbar_L']*torch.exp(torch.normal(mean=0.0, std = self.params['std_PL'], size = (J, burnin+T)))

        P_M = self.params['Pbar_M']*torch.exp(torch.normal(mean=0.0, std = self.params['std_PM'], size = (J, burnin+T)))

        start = -self.params['T']
        return omega_B[:, start:], I[:, start:], K[:, start:], P_L[:, start:], P_M[:, start:],omega_S[:,:, start:], beta, Network

    def endogenous_data(self):

        T = self.params['T']
        J = self.params["J"]
        eta = self.params['eta']
        NP = self.params['NP']
        S = self.params["S"]
        gamma = (self.params['sigma'] - 1) /  self.params['sigma']
        delta = self.params['delta']
        omega_B, I, K, P_L, P_M, omega_S, beta, Network = self.exogenous_data()

        assert omega_B.shape == (J, T), f"omega shape {omega_B.shape}, expected ({J}, {T})"
        assert omega_S.shape == (NP, S, T), f"omega shape {omega_S.shape}, expected ({NP},{S}, {T})"
        assert I.shape == (J, T), f"I shape {I.shape}, expected ({J}, {T})"
        assert K.shape == (J, T), f"K shape {K.shape}, expected ({J}, {T})"
        assert P_L.shape == (J, T), f"P_L shape {P_L.shape}, expected ({J}, {T})"
        assert P_M.shape == (J, T), f"P_M shape {P_M.shape}, expected ({J}, {T})"
        #print(K[0,:])

        P_t = torch.ones((T))
        Q_t = torch.ones((T))

        P_t_np = P_t.numpy()
        Q_t_np = Q_t.numpy()
        beta_np = beta.numpy()
        P_L_np = P_L.numpy()
        omega_B_np = omega_B.numpy()
        omega_S_np = omega_S.numpy()
        K_np = K.numpy()
        Network_np = Network.numpy()
        #print(omega_S_np.shape)
        P_M_np, M_np, Q_np, L_np, P_S_np = solve_all_bargaining_network(P_t_np, P_L_np, omega_B_np, K_np,omega_S_np,
                           eta, gamma, Q_t_np, beta_np, delta, Network_np)



        Q = torch.from_numpy(Q_np).float()
        L = torch.from_numpy(L_np).float()
        M = torch.from_numpy(M_np).float()
        P_M = torch.from_numpy(P_M_np).float()
        P_S = torch.from_numpy(P_S_np).float()


        # Prices P
        P = ((Q / Q_t) ** (1 / eta)) * P_t  # shape (J, T)

        # Revenue R
        R = P * Q * torch.exp(
            torch.normal(mean=0.0, std=self.params["std_u"], size=(J, T))
        )

        assert M.shape == (J, T,NP), f"M shape {M.shape}, expected ({J}, {T}, {NP})"
        assert L.shape == (J, T), f"L shape {L.shape}, expected ({J}, {T})"
        assert P.shape == (J, T), f"P shape {P.shape}, expected ({J}, {T})"
        assert R.shape == (J, T), f"R shape {R.shape}, expected ({J}, {T})"
        assert P_S.shape == (NP, T, S), f"R shape {P_S.shape}, expected ({NP}, {T}, {S})"

        return R, Q, M, L, P, omega_B, omega_S, I, K, P_L, P_M, Network, P_S, beta

    def run(self):
      R, Q, M, L, P, omega_B, omega_S, I, K, P_L, P_M, Network, P_S, beta =  self.endogenous_data()
      return R, Q, M, L, P, omega_B, omega_S, I, K, P_L, P_M, Network, P_S, beta
