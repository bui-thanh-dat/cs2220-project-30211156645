import numpy as np


class DifferentiationAnalyzer:
    def __init__(self, model):
        self.model = model
        self.mu_ref = float(model.true_viscosity(298.0)) * 1e-3

    def head_loss_dynamic_f(self, v):
        re = self.model.rho * v * self.model.D / self.mu_ref
        f = self.model.haaland_friction_factor(re)
        return self.model.head_loss_velocity(v, f)

    def exact_head_loss_derivative(self, v):
        A = (self.model.eps_over_D / 3.7) ** 1.11
        k_re = 6.9 * self.mu_ref / (self.model.rho * self.model.D)
        u = A + k_re / v
        du_dv = -k_re / (v ** 2)
        w = -1.8 * np.log10(u)
        dw_dv = -(1.8 / np.log(10.0)) * (du_dv / u)
        f = 1.0 / (w ** 2)
        df_dv = -2.0 * (w ** -3) * dw_dv
        c = self.model.L_seg / (2.0 * self.model.g * self.model.D)
        return float(c * (df_dv * (v ** 2) + 2.0 * f * v))

    def forward_diff(self, func, x, h):
        return (func(x + h) - func(x)) / h

    def backward_diff(self, func, x, h):
        return (func(x) - func(x - h)) / h

    def central_diff(self, func, x, h):
        return (func(x + h) - func(x - h)) / (2.0 * h)

    def central_diff_4th(self, func, x, h):
        return (-func(x + 2.0 * h) + 8.0 * func(x + h) - 8.0 * func(x - h) + func(x - 2.0 * h)) / (12.0 * h)

    def compute_pressure_drop_sensitivities(self):
        area = self.model.pipe_area()
        q0 = area * self.model.v0
        d0 = self.model.D
        re0 = self.model.rho * self.model.v0 * d0 / self.mu_ref
        f0 = float(self.model.haaland_friction_factor(re0))

        dp_q = lambda q: self.model.pressure_drop_flowrate(q, f0, D=d0)
        dp_d = lambda d: self.model.pressure_drop_flowrate(q0, f0, D=d)

        exact_dq = (16.0 * f0 * self.model.L_seg * self.model.rho * q0) / ((np.pi ** 2) * (d0 ** 5))
        exact_dd = -(40.0 * f0 * self.model.L_seg * self.model.rho * (q0 ** 2)) / ((np.pi ** 2) * (d0 ** 6))

        hq = 1e-6 * q0
        hd = 1e-6 * d0

        rows = []
        for name, func, x0, h, exact in [
            ("d(DeltaP)/dQ (Pa / (m^3/s))", dp_q, q0, hq, exact_dq),
            ("d(DeltaP)/dD (Pa / m)", dp_d, d0, hd, exact_dd),
        ]:
            fwd = float(self.forward_diff(func, x0, h))
            bwd = float(self.backward_diff(func, x0, h))
            cen = float(self.central_diff(func, x0, h))
            cen4 = float(self.central_diff_4th(func, x0, h))
            rows.append({
                "parameter": name,
                "operating_point": float(x0),
                "step_h": float(h),
                "exact_analytical": float(exact),
                "forward_diff": fwd,
                "forward_rel_err": abs(fwd - exact) / abs(exact),
                "backward_diff": bwd,
                "backward_rel_err": abs(bwd - exact) / abs(exact),
                "central_diff": cen,
                "central_rel_err": abs(cen - exact) / abs(exact),
                "central_4th_diff": cen4,
                "central_4th_rel_err": abs(cen4 - exact) / abs(exact),
            })
        return rows

    def run_step_size_sweep(self, v0=None, n_steps=60):
        v_eval = self.model.v0 if v0 is None else float(v0)
        exact_deriv = self.exact_head_loss_derivative(v_eval)
        h_values = np.logspace(-12, -1, n_steps)

        fwd_err = np.zeros_like(h_values)
        bwd_err = np.zeros_like(h_values)
        cen_err = np.zeros_like(h_values)

        for i, h in enumerate(h_values):
            fwd_err[i] = abs(self.forward_diff(self.head_loss_dynamic_f, v_eval, h) - exact_deriv)
            bwd_err[i] = abs(self.backward_diff(self.head_loss_dynamic_f, v_eval, h) - exact_deriv)
            cen_err[i] = abs(self.central_diff(self.head_loss_dynamic_f, v_eval, h) - exact_deriv)

        idx_fwd_opt = int(np.argmin(fwd_err))
        idx_cen_opt = int(np.argmin(cen_err))

        eps_mach = np.finfo(float).eps
        h_star_fwd_theory = float(np.sqrt(eps_mach) * v_eval)
        h_star_cen_theory = float((eps_mach ** (1.0 / 3.0)) * v_eval)

        mask_trunc = h_values >= 1e-3
        mask_round_fwd = (h_values <= 1e-9) & (fwd_err > 0)
        mask_round_cen = (h_values <= 1e-8) & (cen_err > 0)

        trunc_fwd_slope = float(np.polyfit(np.log10(h_values[mask_trunc]), np.log10(fwd_err[mask_trunc]), 1)[0])
        trunc_cen_slope = float(np.polyfit(np.log10(h_values[mask_trunc]), np.log10(cen_err[mask_trunc]), 1)[0])
        round_fwd_slope = float(np.polyfit(np.log10(h_values[mask_round_fwd]), np.log10(fwd_err[mask_round_fwd]), 1)[0])
        round_cen_slope = float(np.polyfit(np.log10(h_values[mask_round_cen]), np.log10(cen_err[mask_round_cen]), 1)[0])

        summary = {
            "v0": v_eval,
            "exact_derivative": exact_deriv,
            "h_star_fwd_theory": h_star_fwd_theory,
            "h_star_fwd_observed": float(h_values[idx_fwd_opt]),
            "min_err_fwd": float(fwd_err[idx_fwd_opt]),
            "h_star_cen_theory": h_star_cen_theory,
            "h_star_cen_observed": float(h_values[idx_cen_opt]),
            "min_err_cen": float(cen_err[idx_cen_opt]),
            "trunc_slope_fwd": trunc_fwd_slope,
            "trunc_slope_cen": trunc_cen_slope,
            "round_slope_fwd": round_fwd_slope,
            "round_slope_cen": round_cen_slope,
        }

        sweep_data = {
            "h_values": h_values,
            "fwd_err": fwd_err,
            "bwd_err": bwd_err,
            "cen_err": cen_err,
        }
        return summary, sweep_data

    def evaluate_taylor_approximations(self, v0=None, v_range=(0.5, 4.0), n_pts=200):
        v_center = self.model.v0 if v0 is None else float(v0)
        f0 = self.head_loss_dynamic_f(v_center)
        df1 = self.exact_head_loss_derivative(v_center)

        h2 = 1e-4
        df2 = (
            self.head_loss_dynamic_f(v_center + h2)
            - 2.0 * f0
            + self.head_loss_dynamic_f(v_center - h2)
        ) / (h2 ** 2)

        h3 = 1e-3
        df3 = (
            self.head_loss_dynamic_f(v_center + 2.0 * h3)
            - 2.0 * self.head_loss_dynamic_f(v_center + h3)
            + 2.0 * self.head_loss_dynamic_f(v_center - h3)
            - self.head_loss_dynamic_f(v_center - 2.0 * h3)
        ) / (2.0 * (h3 ** 3))

        v_grid = np.linspace(v_range[0], v_range[1], n_pts)
        dv = v_grid - v_center
        hf_true = self.head_loss_dynamic_f(v_grid)

        t1 = f0 + df1 * dv
        t2 = t1 + 0.5 * df2 * (dv ** 2)
        t3 = t2 + (1.0 / 6.0) * df3 * (dv ** 3)

        return {
            "v_center": v_center,
            "derivatives": {"f0": float(f0), "df1": float(df1), "df2": float(df2), "df3": float(df3)},
            "v_grid": v_grid,
            "hf_true": hf_true,
            "taylor_1": t1,
            "taylor_2": t2,
            "taylor_3": t3,
            "err_1": np.abs(hf_true - t1),
            "err_2": np.abs(hf_true - t2),
            "err_3": np.abs(hf_true - t3),
        }