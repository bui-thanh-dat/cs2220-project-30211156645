import numpy as np


class PipelineNetworkModel:
    def __init__(self):
        self.D = 0.25
        self.L_seg = 1200.0
        self.eps = 0.000045
        self.eps_over_D = self.eps / self.D

        self.rho = 865.0
        self.g = 9.81

        self.Re_min = 4_000.0
        self.Re_max = 5_000_000.0
        self.n_internal_nodes = 8
        self.P_inlet = 4.5e6
        self.P_outlet = 1.2e6
        self.T_min = 275.0
        self.T_max = 355.0
        self.v0 = 2.2

    def pipe_area(self, D=None):
        d_val = self.D if D is None else D
        return 0.25 * np.pi * (d_val ** 2)

    def haaland_friction_factor(self, Re, eps_over_D=None):
        rel_roughness = self.eps_over_D if eps_over_D is None else eps_over_D
        term = (rel_roughness / 3.7) ** 1.11 + (6.9 / Re)
        inv_sqrt_f = -1.8 * np.log10(term)
        return 1.0 / (inv_sqrt_f ** 2)

    def colebrook_residual(self, f, Re, eps_over_D=None):
        rel_roughness = self.eps_over_D if eps_over_D is None else eps_over_D
        sqrt_f = np.sqrt(f)
        inside_log = (rel_roughness / 3.7) + (2.51 / (Re * sqrt_f))
        return (1.0 / sqrt_f) + 2.0 * np.log10(inside_log)

    def colebrook_derivative(self, f, Re, eps_over_D=None):
        rel_roughness = self.eps_over_D if eps_over_D is None else eps_over_D
        sqrt_f = np.sqrt(f)
        f_3_2 = f ** 1.5
        u = (rel_roughness / 3.7) + (2.51 / (Re * sqrt_f))
        du_df = -0.5 * (2.51 / Re) / f_3_2
        return (-0.5 / f_3_2) + (2.0 / (np.log(10.0) * u)) * du_df

    def true_viscosity(self, T):
        return 0.042 * np.exp(2150.0 / T) + 0.35 * np.cos((T - 300.0) / 18.0)

    def head_loss_velocity(self, v, f, L=None, D=None):
        l_val = self.L_seg if L is None else L
        d_val = self.D if D is None else D
        return f * (l_val / d_val) * (v ** 2) / (2.0 * self.g)

    def pressure_drop_flowrate(self, Q, f, L=None, D=None):
        l_val = self.L_seg if L is None else L
        d_val = self.D if D is None else D
        return (8.0 * f * l_val * self.rho * (Q ** 2)) / ((np.pi ** 2) * (d_val ** 5))