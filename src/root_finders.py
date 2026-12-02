import numpy as np


class RootFinderSuite:
    def __init__(self, model):
        self.model = model

    def bisection(self, Re, eps_over_D=None, a=0.008, b=0.08, tol=1e-12, max_iter=1000):
        fa = self.model.colebrook_residual(a, Re, eps_over_D)
        fb = self.model.colebrook_residual(b, Re, eps_over_D)
        if fa * fb > 0:
            raise ValueError("Bracket [a, b] does not contain a sign change.")

        history = []
        mid = 0.5 * (a + b)
        for _ in range(max_iter):
            mid = 0.5 * (a + b)
            history.append(mid)
            fmid = self.model.colebrook_residual(mid, Re, eps_over_D)
            if abs(fmid) < tol or 0.5 * (b - a) < tol:
                break
            if fa * fmid < 0:
                b = mid
                fb = fmid
            else:
                a = mid
                fa = fmid

        return float(mid), len(history), np.array(history, dtype=float)

    def fixed_point(self, Re, eps_over_D=None, f0=0.02, tol=1e-12, max_iter=1000):
        rel_roughness = self.model.eps_over_D if eps_over_D is None else eps_over_D
        f_curr = float(f0)
        history = [f_curr]

        for _ in range(max_iter):
            rhs = -2.0 * np.log10((rel_roughness / 3.7) + (2.51 / (Re * np.sqrt(f_curr))))
            f_next = 1.0 / (rhs ** 2)
            history.append(f_next)
            g_val = self.model.colebrook_residual(f_next, Re, rel_roughness)
            if abs(g_val) < tol and abs(f_next - f_curr) < tol:
                f_curr = f_next
                break
            f_curr = f_next

        return float(f_curr), len(history) - 1, np.array(history, dtype=float)

    def secant(self, Re, eps_over_D=None, f0=0.015, f1=0.035, tol=1e-12, max_iter=1000):
        x0 = float(f0)
        x1 = float(f1)
        g0 = self.model.colebrook_residual(x0, Re, eps_over_D)
        g1 = self.model.colebrook_residual(x1, Re, eps_over_D)
        history = [x0, x1]

        for _ in range(max_iter):
            denom = g1 - g0
            if abs(denom) < 1e-18:
                break
            x2 = x1 - g1 * (x1 - x0) / denom
            if x2 <= 1e-6:
                x2 = 1e-6
            history.append(x2)
            g2 = self.model.colebrook_residual(x2, Re, eps_over_D)
            if abs(g2) < tol and abs(x2 - x1) < tol:
                x1 = x2
                break
            x0, g0 = x1, g1
            x1, g1 = x2, g2

        return float(x1), len(history) - 2, np.array(history, dtype=float)

    def newton_raphson(self, Re, eps_over_D=None, f0=None, tol=1e-12, max_iter=1000):
        if f0 is None:
            f_curr = float(self.model.haaland_friction_factor(Re, eps_over_D))
        else:
            f_curr = float(f0)

        history = [f_curr]
        for _ in range(max_iter):
            g_val = self.model.colebrook_residual(f_curr, Re, eps_over_D)
            dg_val = self.model.colebrook_derivative(f_curr, Re, eps_over_D)
            if abs(dg_val) < 1e-18:
                break
            f_next = f_curr - g_val / dg_val
            if f_next <= 1e-6:
                f_next = 1e-6
            history.append(f_next)
            g_next = self.model.colebrook_residual(f_next, Re, eps_over_D)
            if abs(g_next) < tol and abs(f_next - f_curr) < tol:
                f_curr = f_next
                break
            f_curr = f_next

        return float(f_curr), len(history) - 1, np.array(history, dtype=float)

    def estimate_convergence_order(self, history, f_star=None):
        ref = history[-1] if f_star is None else f_star
        errors = np.abs(history - ref)
        errors = errors[errors > 1e-15]
        if len(errors) < 3:
            return np.nan

        orders = []
        for k in range(1, len(errors) - 1):
            r1 = errors[k + 1] / errors[k]
            r0 = errors[k] / errors[k - 1]
            if r1 > 0 and r0 > 0 and abs(np.log(r0)) > 1e-12:
                orders.append(np.log(r1) / np.log(r0))

        if not orders:
            return np.nan
        return float(np.median(orders[-3:]))

    def run_regime_sweep(self, re_values=None, roughness_ratios=None):
        if re_values is None:
            re_values = np.array([4e3, 1e4, 3e4, 1e5, 3e5, 1e6, 2.5e6, 5e6], dtype=float)
        if roughness_ratios is None:
            roughness_ratios = [1e-5, self.model.eps_over_D, 1e-3]

        records = []
        for eps_d in roughness_ratios:
            for re in re_values:
                f_haaland = float(self.model.haaland_friction_factor(re, eps_d))
                f_bis, it_bis, hist_bis = self.bisection(re, eps_d)
                f_fp, it_fp, hist_fp = self.fixed_point(re, eps_d)
                f_sec, it_sec, hist_sec = self.secant(re, eps_d)
                f_nr, it_nr, hist_nr = self.newton_raphson(re, eps_d)

                rel_err_haaland_pct = abs(f_nr - f_haaland) / f_nr * 100.0
                records.append({
                    "eps_over_D": float(eps_d),
                    "Re": float(re),
                    "f_colebrook": f_nr,
                    "f_haaland": f_haaland,
                    "haaland_rel_err_pct": rel_err_haaland_pct,
                    "residual_nr": abs(self.model.colebrook_residual(f_nr, re, eps_d)),
                    "bisection_iters": it_bis,
                    "fixed_point_iters": it_fp,
                    "secant_iters": it_sec,
                    "newton_iters": it_nr,
                    "order_bisection": self.estimate_convergence_order(hist_bis, f_nr),
                    "order_fixed_point": self.estimate_convergence_order(hist_fp, f_nr),
                    "order_secant": self.estimate_convergence_order(hist_sec, f_nr),
                    "order_newton": self.estimate_convergence_order(hist_nr, f_nr),
                })
        return records