import time
import numpy as np


class HydraulicNetworkBuilder:
    def __init__(self, model):
        self.model = model
        area = model.pipe_area()
        q0 = area * model.v0
        nu_ref = 5.7e-5
        re0 = model.v0 * model.D / nu_ref
        f0 = model.haaland_friction_factor(re0)
        dp0 = model.pressure_drop_flowrate(q0, f0)
        self.g0 = q0 / dp0

    def _assemble_system(self, n_nodes, internal_edges, boundary_edges, demands):
        A = np.zeros((n_nodes, n_nodes), dtype=float)
        b = -np.array(demands, dtype=float)

        for u, v, mult in internal_edges:
            g_uv = mult * self.g0
            A[u, u] += g_uv
            A[v, v] += g_uv
            A[u, v] -= g_uv
            A[v, u] -= g_uv

        for node, p_fixed, mult in boundary_edges:
            g_nb = mult * self.g0
            A[node, node] += g_nb
            b[node] += g_nb * p_fixed

        return A, b

    def build_8_node_network(self):
        n_nodes = self.model.n_internal_nodes
        p_in = self.model.P_inlet
        p_out = self.model.P_outlet

        internal_edges = [
            (0, 1, 1.00),
            (0, 2, 1.30),
            (1, 3, 1.20),
            (2, 3, 0.90),
            (2, 4, 1.25),
            (3, 5, 1.15),
            (4, 5, 0.95),
            (4, 6, 1.20),
            (5, 7, 1.30),
            (6, 7, 1.05),
        ]

        boundary_edges = [
            (0, p_in, 1.40),
            (1, p_in, 1.20),
            (6, p_out, 1.30),
            (7, p_out, 1.40),
        ]

        demands = [0.008, 0.006, 0.010, 0.007, 0.009, 0.008, 0.006, 0.005]
        A, b = self._assemble_system(n_nodes, internal_edges, boundary_edges, demands)

        meta = {
            "n_nodes": n_nodes,
            "internal_edges": internal_edges,
            "boundary_edges": boundary_edges,
            "demands": np.array(demands, dtype=float),
        }
        return A, b, meta

    def build_24_node_network(self):
        rows, cols = 4, 6
        n_nodes = rows * cols
        p_in = self.model.P_inlet
        p_out = self.model.P_outlet

        internal_edges = []
        for r in range(rows):
            for c in range(cols):
                u = r * cols + c
                if c + 1 < cols:
                    v = r * cols + (c + 1)
                    mult = 1.20 + 0.05 * (r % 2)
                    internal_edges.append((u, v, mult))
                if r + 1 < rows:
                    v = (r + 1) * cols + c
                    mult = 0.95 + 0.05 * (c % 2)
                    internal_edges.append((u, v, mult))

        boundary_edges = []
        for r in range(rows):
            left_node = r * cols
            right_node = r * cols + (cols - 1)
            boundary_edges.append((left_node, p_in, 1.35))
            boundary_edges.append((right_node, p_out, 1.35))

        demands = [0.003] * n_nodes
        A, b = self._assemble_system(n_nodes, internal_edges, boundary_edges, demands)

        meta = {
            "n_nodes": n_nodes,
            "internal_edges": internal_edges,
            "boundary_edges": boundary_edges,
            "demands": np.array(demands, dtype=float),
        }
        return A, b, meta

    def compute_mass_balance_residuals(self, P, meta):
        n_nodes = meta["n_nodes"]
        net_flow = np.zeros(n_nodes, dtype=float)

        for u, v, mult in meta["internal_edges"]:
            g_uv = mult * self.g0
            q_uv = g_uv * (P[u] - P[v])
            net_flow[u] -= q_uv
            net_flow[v] += q_uv

        for node, p_fixed, mult in meta["boundary_edges"]:
            g_nb = mult * self.g0
            q_in = g_nb * (p_fixed - P[node])
            net_flow[node] += q_in

        residuals = np.abs(net_flow - meta["demands"])
        return residuals

    def analyze_matrix(self, A):
        n = A.shape[0]
        diag = np.abs(np.diag(A))
        off_diag_sum = np.sum(np.abs(A), axis=1) - diag
        weakly_dominant = bool(np.all(diag >= off_diag_sum))
        strictly_dominant_rows = int(np.sum(diag > off_diag_sum))
        cond_2 = float(np.linalg.cond(A, 2))
        return {
            "size": n,
            "is_diagonally_dominant": weakly_dominant,
            "strictly_dominant_rows": strictly_dominant_rows,
            "cond_2": cond_2,
        }


class LinearSolverSuite:
    def gaussian_elimination(self, A, b):
        t0 = time.perf_counter()
        n = len(b)
        M = A.astype(float).copy()
        rhs = b.astype(float).copy()

        for k in range(n - 1):
            pivot_row = k + int(np.argmax(np.abs(M[k:, k])))
            if pivot_row != k:
                M[[k, pivot_row]] = M[[pivot_row, k]]
                rhs[[k, pivot_row]] = rhs[[pivot_row, k]]

            for i in range(k + 1, n):
                factor = M[i, k] / M[k, k]
                M[i, k:] -= factor * M[k, k:]
                rhs[i] -= factor * rhs[k]

        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (rhs[i] - np.dot(M[i, i + 1:], x[i + 1:])) / M[i, i]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return x, elapsed_ms

    def lu_factorization(self, A, b):
        t0 = time.perf_counter()
        n = len(b)
        U = A.astype(float).copy()
        L = np.eye(n, dtype=float)
        P = np.eye(n, dtype=float)

        for k in range(n - 1):
            pivot_row = k + int(np.argmax(np.abs(U[k:, k])))
            if pivot_row != k:
                U[[k, pivot_row]] = U[[pivot_row, k]]
                P[[k, pivot_row]] = P[[pivot_row, k]]
                if k > 0:
                    L[[k, pivot_row], :k] = L[[pivot_row, k], :k]

            for i in range(k + 1, n):
                factor = U[i, k] / U[k, k]
                L[i, k] = factor
                U[i, k:] -= factor * U[k, k:]

        pb = P @ b.astype(float)
        y = np.zeros(n, dtype=float)
        for i in range(n):
            y[i] = pb[i] - np.dot(L[i, :i], y[:i])

        x = np.zeros(n, dtype=float)
        for i in range(n - 1, -1, -1):
            x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return x, elapsed_ms

    def jacobi(self, A, b, tol=1e-12, max_iter=10000):
        t0 = time.perf_counter()
        n = len(b)
        A_f = A.astype(float)
        b_f = b.astype(float)
        D = np.diag(A_f)
        R = A_f - np.diagflat(D)

        x = np.full(n, np.mean(b_f / D), dtype=float)
        b_norm = np.linalg.norm(b_f)
        if b_norm == 0.0:
            b_norm = 1.0

        residuals = []
        for _ in range(max_iter):
            x_new = (b_f - R @ x) / D
            res_norm = float(np.linalg.norm(A_f @ x_new - b_f))
            residuals.append(res_norm)
            x = x_new
            if res_norm / b_norm < tol:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return x, len(residuals), np.array(residuals), elapsed_ms

    def gauss_seidel(self, A, b, tol=1e-12, max_iter=10000):
        t0 = time.perf_counter()
        n = len(b)
        A_f = A.astype(float)
        b_f = b.astype(float)

        x = np.full(n, np.mean(b_f / np.diag(A_f)), dtype=float)
        b_norm = np.linalg.norm(b_f)
        if b_norm == 0.0:
            b_norm = 1.0

        residuals = []
        for _ in range(max_iter):
            for i in range(n):
                s1 = np.dot(A_f[i, :i], x[:i])
                s2 = np.dot(A_f[i, i + 1:], x[i + 1:])
                x[i] = (b_f[i] - s1 - s2) / A_f[i, i]
            res_norm = float(np.linalg.norm(A_f @ x - b_f))
            residuals.append(res_norm)
            if res_norm / b_norm < tol:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return x, len(residuals), np.array(residuals), elapsed_ms

    def sor(self, A, b, omega=1.35, tol=1e-12, max_iter=10000):
        t0 = time.perf_counter()
        n = len(b)
        A_f = A.astype(float)
        b_f = b.astype(float)

        x = np.full(n, np.mean(b_f / np.diag(A_f)), dtype=float)
        b_norm = np.linalg.norm(b_f)
        if b_norm == 0.0:
            b_norm = 1.0

        residuals = []
        for _ in range(max_iter):
            for i in range(n):
                s1 = np.dot(A_f[i, :i], x[:i])
                s2 = np.dot(A_f[i, i + 1:], x[i + 1:])
                x_gs = (b_f[i] - s1 - s2) / A_f[i, i]
                x[i] = (1.0 - omega) * x[i] + omega * x_gs
            res_norm = float(np.linalg.norm(A_f @ x - b_f))
            residuals.append(res_norm)
            if res_norm / b_norm < tol:
                break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return x, len(residuals), np.array(residuals), elapsed_ms

    def sweep_sor_omega(self, A, b, omegas=None, tol=1e-12, max_iter=10000):
        if omegas is None:
            omegas = np.round(np.linspace(1.0, 1.9, 19), 2)
        results = []
        for w in omegas:
            _, iters, res_hist, elapsed_ms = self.sor(A, b, omega=float(w), tol=tol, max_iter=max_iter)
            results.append({
                "omega": float(w),
                "iterations": iters,
                "final_residual": float(res_hist[-1]),
                "runtime_ms": elapsed_ms,
            })
        return results