import numpy as np


class ViscosityInterpolatorSuite:
    def __init__(self, model):
        self.model = model

    def uniform_nodes(self, degree, a=None, b=None):
        t_min = self.model.T_min if a is None else float(a)
        t_max = self.model.T_max if b is None else float(b)
        return np.linspace(t_min, t_max, degree + 1)

    def chebyshev_nodes(self, degree, a=None, b=None):
        t_min = self.model.T_min if a is None else float(a)
        t_max = self.model.T_max if b is None else float(b)
        n_pts = degree + 1
        k = np.arange(n_pts)
        cheb_std = np.cos((2.0 * k + 1.0) * np.pi / (2.0 * n_pts))
        nodes = 0.5 * (t_min + t_max) + 0.5 * (t_max - t_min) * cheb_std
        return np.sort(nodes)

    def lagrange_interpolate(self, x_nodes, y_nodes, x_eval):
        scalar_input = np.isscalar(x_eval)
        x_arr = np.atleast_1d(np.asarray(x_eval, dtype=float))
        n = len(x_nodes)
        result = np.zeros_like(x_arr, dtype=float)

        for i in range(n):
            basis = np.ones_like(x_arr, dtype=float)
            for j in range(n):
                if i != j:
                    basis *= (x_arr - x_nodes[j]) / (x_nodes[i] - x_nodes[j])
            result += y_nodes[i] * basis

        return float(result[0]) if scalar_input else result

    def newton_divided_differences(self, x_nodes, y_nodes):
        n = len(x_nodes)
        dd = np.zeros((n, n), dtype=float)
        dd[:, 0] = y_nodes

        for j in range(1, n):
            for i in range(n - j):
                dd[i, j] = (dd[i + 1, j - 1] - dd[i, j - 1]) / (x_nodes[i + j] - x_nodes[i])

        return dd[0, :]

    def newton_interpolate(self, x_nodes, y_nodes, x_eval):
        scalar_input = np.isscalar(x_eval)
        x_arr = np.atleast_1d(np.asarray(x_eval, dtype=float))
        coeffs = self.newton_divided_differences(x_nodes, y_nodes)
        result = np.full_like(x_arr, coeffs[-1], dtype=float)

        for k in range(len(coeffs) - 2, -1, -1):
            result = result * (x_arr - x_nodes[k]) + coeffs[k]

        return float(result[0]) if scalar_input else result

    def compute_error_metrics(self, T_eval, y_true, y_pred):
        abs_err = np.abs(y_true - y_pred)
        max_err = float(np.max(abs_err))
        rms_err = float(np.sqrt(np.mean(abs_err ** 2)))

        span = self.model.T_max - self.model.T_min
        edge_mask = (T_eval <= self.model.T_min + 0.15 * span) | (T_eval >= self.model.T_max - 0.15 * span)
        edge_max_err = float(np.max(abs_err[edge_mask]))

        return {
            "max_error": max_err,
            "rms_error": rms_err,
            "edge_max_err": edge_max_err,
        }

    def run_degree_study(self, degrees=(4, 7, 11), n_eval=500):
        T_eval = np.linspace(self.model.T_min, self.model.T_max, n_eval)
        y_true = self.model.true_viscosity(T_eval)

        summary_rows = []
        curves = {"T_eval": T_eval, "y_true": y_true}

        for deg in degrees:
            t_uni = self.uniform_nodes(deg)
            y_uni = self.model.true_viscosity(t_uni)
            pred_lag_uni = self.lagrange_interpolate(t_uni, y_uni, T_eval)
            pred_new_uni = self.newton_interpolate(t_uni, y_uni, T_eval)
            uni_metrics = self.compute_error_metrics(T_eval, y_true, pred_new_uni)

            t_cheb = self.chebyshev_nodes(deg)
            y_cheb = self.model.true_viscosity(t_cheb)
            pred_lag_cheb = self.lagrange_interpolate(t_cheb, y_cheb, T_eval)
            pred_new_cheb = self.newton_interpolate(t_cheb, y_cheb, T_eval)
            cheb_metrics = self.compute_error_metrics(T_eval, y_true, pred_new_cheb)

            reduction_factor = uni_metrics["max_error"] / cheb_metrics["max_error"]

            summary_rows.append({
                "degree": int(deg),
                "num_nodes": int(deg + 1),
                "uniform_max_err": uni_metrics["max_error"],
                "uniform_rms_err": uni_metrics["rms_error"],
                "uniform_edge_err": uni_metrics["edge_max_err"],
                "chebyshev_max_err": cheb_metrics["max_error"],
                "chebyshev_rms_err": cheb_metrics["rms_error"],
                "chebyshev_edge_err": cheb_metrics["edge_max_err"],
                "chebyshev_reduction_factor": float(reduction_factor),
                "lagrange_vs_newton_max_diff": float(np.max(np.abs(pred_lag_cheb - pred_new_cheb))),
            })

            curves[f"deg_{deg}"] = {
                "t_uni": t_uni,
                "y_uni": y_uni,
                "pred_uni": pred_new_uni,
                "t_cheb": t_cheb,
                "y_cheb": y_cheb,
                "pred_cheb": pred_new_cheb,
            }

        return summary_rows, curves