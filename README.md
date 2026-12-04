# CS 2220 Final Project (PRJ-02): Pipeline Network Hydraulics & Nonlinear Darcy-Weisbach Friction Modeling

- **Student:** Bùi Thành Đạt (`30211156645`)
- **Course:** CS 2220 — Numerical Methods in Computing (`TROY-CS 2220 A`)
- **Domain:** Petroleum & Geosystems Engineering

## Overview
This repository implements a modular, object-oriented numerical hydraulics engine from scratch in Python/NumPy to simulate steady-state medium crude oil transport across an 8-junction gathering pipeline network (and an extended 24-node grid). Core numerical workstreams include:
1. **Linear Systems (`src/linear_solvers.py`):** Custom Gaussian elimination with partial pivoting, LU factorization, Jacobi, Gauss-Seidel, and Successive Over-Relaxation (SOR) solvers for Kirchhoff mass-balance conductance networks ($A \cdot P = b$).
2. **Nonlinear Root Finding (`src/root_finders.py`):** Bisection, Fixed-Point iteration, Secant, and Newton-Raphson solvers for the implicit Colebrook-White Darcy friction factor equation across $Re \in [4 \times 10^3, 5 \times 10^6]$.
3. **Polynomial Interpolation (`src/interpolation.py`):** Lagrange and Newton divided-difference interpolation of temperature-dependent crude oil dynamic viscosity $\mu(T)$ on uniform vs. Chebyshev nodes ($n = 4, 7, 11$).
4. **Numerical Differentiation & Taylor Error Analysis (`src/differentiation.py`):** Forward, backward, and central finite differences for pressure-drop sensitivities, IEEE-754 floating-point step-size U-curve sweep, and Taylor series approximations around $v_0 = 2.2\text{ m/s}$.

## Repository Structure
```text
cs2220-project-30211156645/
├── README.md
├── requirements.txt
├── src/
│   ├── model.py               # Physical parameters & governing equations
│   ├── linear_solvers.py      # Direct & iterative linear solvers
│   ├── root_finders.py        # Colebrook-White nonlinear root finders
│   ├── interpolation.py       # Lagrange, Newton & Chebyshev interpolation
│   └── differentiation.py     # Finite differences, h-sweep & Taylor series
├── notebooks/
│   └── main_analysis.ipynb    # Executed end-to-end analysis notebook
├── data/                      # Generated Pandas CSV summary tables
├── figures/                   # 6 Matplotlib PNGs (300 DPI) + Bokeh HTML dashboard
└── report/
    └── 02_30211156645_Bui_Thanh_Dat_Final_Report.docx
