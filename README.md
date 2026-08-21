This is a project created for my connivence and just to check the capacity and capability of Gemini's Antigravity.
This Project was completely made using AI (Except me discussing with it how to make the App and what I need in the software ))specifically Antigravity after various trials and prompting to converge to this project

# 🔩 Beam Deflection Calculator

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B.svg)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Interactive beam deflection calculator built with **Streamlit & Plotly**. Solves Euler–Bernoulli beam theory via finite-difference method for cantilever, simply supported, fixed-fixed & propped cantilever configurations. Supports 7 cross-sections, 16 materials, 4 load types, parallel beams, parameter sweeps, support comparison & real-time unit switching.

---

## ✨ Features

| Category | Details |
|----------|---------|
| **Cross-Sections** | Rectangular, Circular, Hollow Circular, I-Section, T-Section, L-Section (Angle), Custom |
| **Materials** | 16 built-in (Steel, Aluminium, Copper, Titanium, CFRP, GFRP, Nylon, etc.) + Custom E |
| **Support Configs** | Cantilever, Simply Supported, Fixed-Fixed, Propped Cantilever, Custom (any combination) |
| **Load Types** | Point Load, UDL, Triangular Load, Applied Moment — stackable |
| **Parallel Beams** | Equal load sharing for n identical beams |
| **Solver** | 500-node finite-difference with ghost-node boundary conditions |
| **Output** | Deflection, slope, bending moment (BMD), shear force (SFD), reactions, max stress |
| **Interactive** | Real-time sliders for load, length, and section dimensions |
| **Parameter Sweep** | Sweep any input (P, L, b, h, d, n) and plot any output |
| **Comparison** | Compare support configs, cross-sections, or parallel beam counts |
| **Units** | SI (m, N, Pa) · mm-N-MPa · m-kN-GPa — live switching |
| **Equations** | Full derivation panel with governing equations for each support type |
| **Validation** | 8 analytical test cases, all < 0.5% error |

---

## 🚀 Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the app

```bash
streamlit run app.py
```

The app opens at [http://localhost:8501](http://localhost:8501).

---

## 📁 Project Structure

```
App/
├── app.py                    # Streamlit dashboard (main entry point)
├── requirements.txt          # Python dependencies
├── modules/
│   ├── __init__.py
│   ├── cross_sections.py     # 7 section geometry classes
│   ├── materials.py          # 16-material database
│   ├── loads.py              # PointLoad, UDL, TriangularLoad, AppliedMoment
│   ├── supports.py           # Boundary condition enums & helpers
│   ├── solver.py             # Finite-difference beam solver
│   ├── unit_conversion.py    # SI / mm-N-MPa / m-kN-GPa conversion
│   ├── validation.py         # Input sanity checks
│   ├── parameter_sweep.py    # Parametric sweep engine
│   ├── comparison.py         # Multi-config & cross-section comparison
│   └── plotting.py           # Plotly figure builders
└── tests/
    ├── __init__.py
    └── test_validation.py    # 8 analytical validation cases
```

---

## 🧪 Validation

Run the test suite to verify solver accuracy against closed-form solutions:

```bash
cd App
python tests/test_validation.py
```

**Results (all PASS):**

| Test Case | Exact Formula | Error |
|-----------|--------------|-------|
| Cantilever + end load | δ = PL³/3EI | 0.000% |
| Cantilever + UDL | δ = wL⁴/8EI | 0.000% |
| Simply Supported + centre load | δ = PL³/48EI | 0.000% |
| Simply Supported + arbitrary load | Textbook formula | 0.000% |
| Simply Supported + UDL | δ = 5wL⁴/384EI | 0.000% |
| Fixed-Fixed + centre load | δ = PL³/192EI | 0.002% |
| Fixed-Fixed + UDL | δ = wL⁴/384EI | 0.002% |
| Propped cantilever + UDL | R_A, R_B equilibrium | 0.001% |

---

## 🛠️ Tech Stack

- **[Streamlit](https://streamlit.io)** — Interactive web dashboard
- **[Plotly](https://plotly.com/python/)** — Interactive engineering diagrams
- **[NumPy](https://numpy.org)** / **[SciPy](https://scipy.org)** — Numerical computation
- **[Pandas](https://pandas.pydata.org)** — Data handling for sweeps & comparisons

---

## 📐 Theory

The solver implements the **Euler–Bernoulli beam equation**:

$$EI \frac{d^4 w}{dx^4} = q(x)$$

Discretized using **central finite differences** on N+1 uniformly spaced nodes with **ghost-node elimination** for boundary conditions:

| BC Type | Conditions | Ghost-Node Relation |
|---------|-----------|-------------------|
| Fixed | w = 0, w' = 0 | w₋₁ = w₁ |
| Pin/Roller | w = 0, w'' = 0 | w₋₁ = −w₁ |
| Free | w'' = 0, w''' = 0 | Algebraic elimination |

Sign conventions: **w** positive downward, **M = −EI·w''** (sagging positive), **V = −EI·w'''** (upward on left face positive).

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 👨‍🔬 Author

Built for mechanical engineering students and researchers working on beam analysis and structural design.
