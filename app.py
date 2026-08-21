"""
app.py
======
Beam Deflection Calculator — Interactive Engineering Dashboard
Built with Streamlit + Plotly.

Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import copy, sys, os

# ── Page configuration (must be first Streamlit call) ─────────────────────────
st.set_page_config(
    page_title="Beam Deflection Calculator",
    page_icon="🔩",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Path setup ─────────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))
from modules.cross_sections import (
    RectangularSection, CircularSection, HollowCircularSection,
    ISection, TSection, LSection, CustomSection, SECTION_TYPES,
)
from modules.materials import material_names, get_E, get_rho, get_note
from modules.loads import PointLoad, UDL, TriangularLoad, AppliedMoment, total_resultant
from modules.supports import (
    EndCondition, SupportConfig, get_bcs, is_stable, degree_of_indeterminacy,
    ALL_CONFIGS,
)
from modules.solver import solve_beam, BeamResult
from modules.validation import validate_all, check_deflection_limit
from modules.parameter_sweep import run_sweep
from modules.comparison import (
    compare_support_configs, compare_sections, parallel_beam_table,
)
from modules.plotting import (
    beam_diagram_fig, engineering_diagrams_fig, deflection_fig,
    sweep_fig, comparison_fig, parallel_beam_fig,
)
from modules.unit_conversion import (
    AVAILABLE_SYSTEMS, convert, fmt, sym as unit_sym, scale as unit_scale,
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Overall font */
html, body, [class*="css"] { font-family: 'Segoe UI', Arial, sans-serif; }

/* Metric cards */
.metric-card {
    background: #f8f9fa;
    border-left: 4px solid #4a90d9;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 4px 0;
}
.metric-card.warn { border-left-color: #f39c12; }
.metric-card.danger { border-left-color: #e74c3c; }
.metric-card.good { border-left-color: #27ae60; }

.metric-label { font-size: 0.78rem; color: #666; margin-bottom: 2px; }
.metric-value { font-size: 1.35rem; font-weight: 700; color: #1a1a2e; }
.metric-sub   { font-size: 0.72rem; color: #888; }

/* Section headers */
.section-header {
    font-size: 0.85rem; font-weight: 700; color: #4a90d9;
    text-transform: uppercase; letter-spacing: 0.08em;
    border-bottom: 1px solid #e0e0e0; padding-bottom: 4px; margin: 8px 0 6px 0;
}

/* Load tag */
.load-tag {
    display: inline-block; background: #e8f4fd; border: 1px solid #b3d7f0;
    border-radius: 12px; padding: 2px 10px; margin: 2px;
    font-size: 0.8rem; color: #2471a3;
}

/* Warning / Error boxes */
.warn-box { background:#fff3cd; border:1px solid #f0ad4e;
            border-radius:5px; padding:8px 12px; margin:4px 0; font-size:0.83rem; }
.error-box { background:#f8d7da; border:1px solid #f5c6cb;
             border-radius:5px; padding:8px 12px; margin:4px 0; font-size:0.83rem; }

/* Support config button selection */
.stRadio > div { flex-direction: row; flex-wrap: wrap; gap: 6px; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Session state initialisation
# ═══════════════════════════════════════════════════════════════════════════════
_DEFAULTS = dict(
    section_type="Rectangular",
    b=0.05, h=0.10,             # Rectangular [m]
    d=0.05,                     # Circular [m]
    D=0.06, d_inner=0.04,       # Hollow circular [m]
    H_I=0.20, bf=0.10, tf=0.01, tw=0.006,   # I-section [m]
    H_T=0.15, bf_T=0.10, tf_T=0.012, tw_T=0.008,  # T-section
    b1_L=0.10, b2_L=0.10, t_L=0.008,        # L-section
    custom_I=1e-6, custom_A=1e-4, custom_ymax=0.05,  # Custom
    material="Steel (Structural A36)",
    E_custom=200e9,
    n_parallel=1,
    load_share="Equal (1/n each)",
    support_config="Simply Supported (Pin-Roller)",
    custom_left="Pin", custom_right="Roller",
    L=2.0,                     # beam length [m]
    loads=[],                  # list of load dicts
    unit_system="SI (m, N, Pa)",
    result=None,
    calc_error=None,
    sweep_param="P",
    sweep_start=100.0,
    sweep_end=10000.0,
    sweep_n=25,
    sweep_output="delta_max",
    compare_configs=[],
    compare_sections_flag=False,
    n_points=500,
)

for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ═══════════════════════════════════════════════════════════════════════════════
# Helper: build current CrossSection object from session state
# ═══════════════════════════════════════════════════════════════════════════════
def build_section():
    t = st.session_state.section_type
    try:
        if t == "Rectangular":
            return RectangularSection(st.session_state.b, st.session_state.h)
        elif t == "Circular (Solid)":
            return CircularSection(st.session_state.d)
        elif t == "Hollow Circular (Pipe)":
            return HollowCircularSection(st.session_state.D,
                                         st.session_state.d_inner)
        elif t == "I-Section":
            return ISection(st.session_state.H_I, st.session_state.bf,
                            st.session_state.tf, st.session_state.tw)
        elif t == "T-Section":
            return TSection(st.session_state.H_T, st.session_state.bf_T,
                            st.session_state.tf_T, st.session_state.tw_T)
        elif t == "L-Section (Angle)":
            return LSection(st.session_state.b1_L, st.session_state.b2_L,
                            st.session_state.t_L)
        elif t == "Custom":
            return CustomSection(st.session_state.custom_I,
                                 st.session_state.custom_A,
                                 st.session_state.custom_ymax)
    except Exception:
        return RectangularSection(0.05, 0.10)


def build_loads_list():
    """Convert session state load dicts to load objects."""
    result = []
    for ld in st.session_state.loads:
        try:
            t = ld["type"]
            if t == "Point Load":
                result.append(PointLoad(ld["P"], ld["x"]))
            elif t == "UDL":
                result.append(UDL(ld["w"], ld["x1"], ld["x2"]))
            elif t == "Triangular Load":
                result.append(TriangularLoad(ld["w1"], ld["w2"],
                                             ld["x1"], ld["x2"]))
            elif t == "Applied Moment":
                result.append(AppliedMoment(ld["M"], ld["x"]))
        except Exception:
            pass
    return result


def get_bcs_from_state():
    cfg_name = st.session_state.support_config
    # Find matching SupportConfig
    for sc in SupportConfig:
        if sc.value == cfg_name:
            if sc == SupportConfig.CUSTOM:
                left = EndCondition[st.session_state.custom_left.upper()]
                right = EndCondition[st.session_state.custom_right.upper()]
                return left, right
            return get_bcs(sc)
    return EndCondition.PIN, EndCondition.ROLLER


def get_EI():
    section = build_section()
    mat = st.session_state.material
    if mat == "Custom":
        E = st.session_state.E_custom
    else:
        E = get_E(mat)
    return E * section.I, E, section.I


def run_calculation():
    """Run the beam solver with current session state parameters."""
    section = build_section()
    loads   = build_loads_list()
    left_bc, right_bc = get_bcs_from_state()
    EI, E, I = get_EI()
    L  = st.session_state.L
    n  = st.session_state.n_parallel

    issues = validate_all(L, EI, E, I, section, loads, left_bc, right_bc, n)
    errors = [m for lv, m in issues if lv == "error"]
    if errors:
        st.session_state.result = None
        st.session_state.calc_error = errors
        return

    try:
        res = solve_beam(
            L=L, EI=EI, loads=loads,
            left_bc=left_bc, right_bc=right_bc,
            section_ymax=section.ymax,
            section_I=section.I,
            n_parallel=n,
            n_points=st.session_state.n_points,
        )
        # Post-solve deflection warning
        warn = check_deflection_limit(res.delta_max, L)
        if warn:
            issues.append(warn)

        st.session_state.result = res
        st.session_state.calc_error = None
        st.session_state.validation_issues = issues
    except Exception as ex:
        st.session_state.result = None
        st.session_state.calc_error = [str(ex)]


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — step-by-step inputs
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🔩 Beam Calculator")
    st.markdown("---")

    # ── Unit system (always visible) ───────────────────────────────────────────
    st.selectbox("Unit system", AVAILABLE_SYSTEMS,
                 key="unit_system",
                 help="All displayed values update to the selected unit system.")

    # ── Step 1: Cross-section ──────────────────────────────────────────────────
    st.markdown('<div class="section-header">① Cross-Section</div>',
                unsafe_allow_html=True)
    st.selectbox("Section type", list(SECTION_TYPES.keys()),
                 key="section_type")

    st.markdown("**Dimensions**")
    us = st.session_state.unit_system
    l_sym = unit_sym("length", us)
    l_sc  = unit_scale("length", us)   # SI → display
    l_inv = 1.0 / l_sc                 # display → SI

    def dim_input(label, key, default_m, min_m=0.001):
        """Number input that shows in display units, stores in SI."""
        disp_val = st.session_state.get(key, default_m) * l_sc
        disp_min = min_m * l_sc
        v = st.number_input(
            f"{label} [{l_sym}]",
            min_value=float(disp_min),
            value=float(disp_val),
            format="%.4f",
            key=f"_disp_{key}",
        )
        st.session_state[key] = v * l_inv

    t = st.session_state.section_type
    if t == "Rectangular":
        dim_input("Width b", "b", 0.05)
        dim_input("Height h", "h", 0.10)
    elif t == "Circular (Solid)":
        dim_input("Diameter d", "d", 0.05)
    elif t == "Hollow Circular (Pipe)":
        dim_input("Outer diameter D", "D", 0.06)
        dim_input("Inner diameter d", "d_inner", 0.04)
    elif t == "I-Section":
        dim_input("Overall height H", "H_I", 0.20)
        dim_input("Flange width bf", "bf", 0.10)
        dim_input("Flange thickness tf", "tf", 0.010)
        dim_input("Web thickness tw", "tw", 0.006)
    elif t == "T-Section":
        dim_input("Overall height H", "H_T", 0.15)
        dim_input("Flange width bf", "bf_T", 0.10)
        dim_input("Flange thickness tf", "tf_T", 0.012)
        dim_input("Web thickness tw", "tw_T", 0.008)
    elif t == "L-Section (Angle)":
        dim_input("Horizontal leg b1", "b1_L", 0.10)
        dim_input("Vertical leg b2", "b2_L", 0.10)
        dim_input("Thickness t", "t_L", 0.008)
    elif t == "Custom":
        I_sym = unit_sym("I", us)
        I_sc  = unit_scale("I", us)
        v_I = st.number_input(f"I [{I_sym}]",
                              value=float(st.session_state.custom_I * I_sc),
                              format="%.6g",
                              min_value=1e-30,
                              key="ni_custom_I")
        st.session_state.custom_I = v_I / I_sc

        A_sym = unit_sym("A", us)
        A_sc  = unit_scale("A", us)
        v_A = st.number_input(f"A [{A_sym}]",
                              value=float(st.session_state.custom_A * A_sc),
                              format="%.6g", min_value=1e-30,
                              key="ni_custom_A")
        st.session_state.custom_A = v_A / A_sc

        v_ym = st.number_input(f"ymax [{l_sym}]",
                               value=float(st.session_state.custom_ymax * l_sc),
                               format="%.4f", min_value=0.0,
                               key="ni_custom_ymax")
        st.session_state.custom_ymax = v_ym * l_inv

    # Show computed I
    sec = build_section()
    sec_I_disp, I_sym2 = convert(sec.I, "I", us)
    sec_A_disp, A_sym2 = convert(sec.A, "A", us)
    st.success(f"I = {sec_I_disp:.4g} {I_sym2} | A = {sec_A_disp:.4g} {A_sym2} | ymax = {sec.ymax*l_sc:.4g} {l_sym}")

    # ── Step 2: Material ───────────────────────────────────────────────────────
    st.markdown('<div class="section-header">② Material</div>',
                unsafe_allow_html=True)
    mat_list = material_names()
    st.selectbox("Material", mat_list, key="material")

    E_sym = unit_sym("E", us)
    E_sc  = unit_scale("E", us)
    if st.session_state.material == "Custom":
        v_E = st.number_input(f"Young's modulus E [{E_sym}]",
                              value=float(st.session_state.E_custom * E_sc),
                              min_value=0.001, format="%.4g",
                              key="ni_E_custom")
        st.session_state.E_custom = v_E / E_sc
        E_display = v_E
    else:
        E_SI = get_E(st.session_state.material)
        E_display = E_SI * E_sc
        st.info(f"E = {E_display:.4g} {E_sym}   ({get_note(st.session_state.material)})")

    # ── Step 3: Parallel beams ─────────────────────────────────────────────────
    st.markdown('<div class="section-header">③ Parallel Beams</div>',
                unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns([1, 2, 1])
    with col_a:
        if st.button("−", key="n_minus"):
            st.session_state.n_parallel = max(1, st.session_state.n_parallel - 1)
    with col_b:
        st.markdown(f"<div style='text-align:center;font-size:1.4rem;font-weight:700;padding:4px'>"
                    f"n = {st.session_state.n_parallel}</div>", unsafe_allow_html=True)
    with col_c:
        if st.button("+", key="n_plus"):
            st.session_state.n_parallel += 1

    st.caption("Equal load sharing assumed: each beam carries P/n.")

    # ── Step 4: Support configuration ─────────────────────────────────────────
    st.markdown('<div class="section-header">④ Support Configuration</div>',
                unsafe_allow_html=True)

    config_names = [sc.value for sc in SupportConfig]
    st.radio("Support", config_names, key="support_config",
             label_visibility="collapsed")

    if st.session_state.support_config == "Custom":
        ec_names = [e.value for e in EndCondition]
        cL = st.selectbox("Left end", ec_names, key="custom_left")
        cR = st.selectbox("Right end", ec_names, key="custom_right")

    # Stability check preview
    lb, rb = get_bcs_from_state()
    if not is_stable(lb, rb):
        st.error("⚠️ This support combination is unstable (mechanism).")
    else:
        dof = degree_of_indeterminacy(lb, rb)
        tag = "Statically determinate" if dof == 0 else f"{dof}× Indeterminate"
        st.caption(tag + f" | {lb.value}–{rb.value}")

    # ── Step 5: Beam length ────────────────────────────────────────────────────
    st.markdown('<div class="section-header">⑤ Beam Length</div>',
                unsafe_allow_html=True)
    L_disp = st.number_input(f"Length L [{l_sym}]",
                              value=float(st.session_state.L * l_sc),
                              min_value=float(0.01 * l_sc),
                              format="%.4f",
                              key="ni_beam_L")
    st.session_state.L = L_disp * l_inv

    # ── Step 6: Loads ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">⑥ Loads</div>',
                unsafe_allow_html=True)

    load_type = st.selectbox("Load type",
                             ["Point Load", "UDL", "Triangular Load",
                              "Applied Moment"],
                             key="load_type_select")

    f_sym = unit_sym("force", us)
    f_sc  = unit_scale("force", us)
    f_inv = 1.0 / f_sc
    udl_sym = unit_sym("udl", us)
    udl_sc  = unit_scale("udl", us)
    m_sym = unit_sym("moment", us)
    m_sc  = unit_scale("moment", us)

    L_SI = st.session_state.L

    new_load = None
    if load_type == "Point Load":
        P_in = st.number_input(f"Load P [{f_sym}]", value=1000.0*f_sc,
                               format="%.4g", key="ni_P_in")
        x_in_pct = st.slider("Position x (% of L)", 0.0, 100.0, 50.0,
                             step=0.5, key="sl_x_in_pct")
        x_in_m = x_in_pct / 100.0 * L_SI
        st.caption(f"x = {x_in_m*l_sc:.4g} {l_sym}")
        new_load = {"type": "Point Load", "P": P_in * f_inv,
                    "x": x_in_m}

    elif load_type == "UDL":
        w_in = st.number_input(f"Intensity w [{udl_sym}]", value=1000.0*udl_sc,
                               format="%.4g", key="ni_w_in")
        x1_pct = st.slider("Start x1 (%)", 0.0, 100.0, 0.0, step=0.5, key="sl_x1_udl")
        x2_pct = st.slider("End   x2 (%)", 0.0, 100.0, 100.0, step=0.5, key="sl_x2_udl")
        new_load = {"type": "UDL",
                    "w": w_in / udl_sc,
                    "x1": x1_pct/100*L_SI, "x2": x2_pct/100*L_SI}

    elif load_type == "Triangular Load":
        w1_in = st.number_input(f"Intensity at start w1 [{udl_sym}]",
                                value=0.0, format="%.4g", key="ni_w1_in")
        w2_in = st.number_input(f"Intensity at end w2 [{udl_sym}]",
                                value=1000.0*udl_sc, format="%.4g", key="ni_w2_in")
        x1_pct = st.slider("Start x1 (%)", 0.0, 100.0, 0.0, step=0.5, key="sl_x1_tri")
        x2_pct = st.slider("End   x2 (%)", 0.0, 100.0, 100.0, step=0.5, key="sl_x2_tri")
        new_load = {"type": "Triangular Load",
                    "w1": w1_in/udl_sc, "w2": w2_in/udl_sc,
                    "x1": x1_pct/100*L_SI, "x2": x2_pct/100*L_SI}

    elif load_type == "Applied Moment":
        M_in = st.number_input(f"Moment M [{m_sym}]",
                               value=1000.0*m_sc, format="%.4g", key="ni_M_in")
        x_pct = st.slider("Position x (%)", 0.0, 100.0, 50.0, step=0.5, key="sl_x_mom")
        new_load = {"type": "Applied Moment",
                    "M": M_in / m_sc,
                    "x": x_pct/100*L_SI}

    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕ Add Load", use_container_width=True):
            if new_load:
                st.session_state.loads.append(new_load)
    with col2:
        if st.button("🗑️ Clear All", use_container_width=True):
            st.session_state.loads = []

    # Current loads list
    if st.session_state.loads:
        st.markdown("**Applied loads:**")
        for i, ld in enumerate(st.session_state.loads):
            t2 = ld["type"]
            if t2 == "Point Load":
                tag = f"P={ld['P']*f_sc:.3g} {f_sym} @ {ld['x']*l_sc:.3g} {l_sym}"
            elif t2 == "UDL":
                tag = f"w={ld['w']*udl_sc:.3g} {udl_sym} [{ld['x1']*l_sc:.3g}–{ld['x2']*l_sc:.3g}]"
            elif t2 == "Triangular Load":
                tag = f"Tri {ld['w1']*udl_sc:.3g}→{ld['w2']*udl_sc:.3g} {udl_sym}"
            elif t2 == "Applied Moment":
                tag = f"M={ld['M']*m_sc:.3g} {m_sym} @ {ld['x']*l_sc:.3g} {l_sym}"
            else:
                tag = str(ld)
            c1, c2 = st.columns([5, 1])
            c1.markdown(f'<span class="load-tag">{tag}</span>',
                        unsafe_allow_html=True)
            if c2.button("✕", key=f"rm_{i}"):
                st.session_state.loads.pop(i)
                st.rerun()

    st.markdown("---")

    # ── Calculate button ───────────────────────────────────────────────────────
    calc_clicked = st.button("⚡ CALCULATE", use_container_width=True,
                              type="primary")
    if calc_clicked:
        run_calculation()

    # Advanced
    with st.expander("⚙️ Solver settings"):
        st.slider("FD nodes (accuracy)", 100, 2000, key="n_points", step=100)
        st.caption("More nodes = higher accuracy, slower.")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("# 🔩 Beam Deflection Calculator")
st.markdown("*Euler-Bernoulli Beam Theory — Interactive Engineering Dashboard*")

# Show validation messages
if st.session_state.calc_error:
    for e in st.session_state.calc_error:
        st.markdown(f'<div class="error-box">❌ {e}</div>', unsafe_allow_html=True)

if hasattr(st.session_state, "validation_issues"):
    for lv, msg in st.session_state.validation_issues:
        if lv == "warning":
            st.markdown(f'<div class="warn-box">⚠️ {msg}</div>', unsafe_allow_html=True)

# Tabs
tab_results, tab_plots, tab_sweep, tab_compare, tab_equations = st.tabs([
    "📊 Results", "📈 Diagrams", "🔄 Parameter Sweep",
    "⚖️ Compare", "📐 Equations",
])


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1: Results
# ─────────────────────────────────────────────────────────────────────────────
with tab_results:
    res: BeamResult = st.session_state.result
    us = st.session_state.unit_system

    if res is None:
        st.info("Configure inputs in the sidebar and click ⚡ CALCULATE.")
        # Show beam schematic even without results
        lb, rb = get_bcs_from_state()
        loads_obj = build_loads_list()
        fig_sch = beam_diagram_fig(st.session_state.L, lb, rb, loads_obj,
                                   result=None, unit_system=us)
        st.plotly_chart(fig_sch, use_container_width=True)
    else:
        # ── Key result cards ──────────────────────────────────────────────────
        st.markdown("### Key Results")
        c1, c2, c3, c4 = st.columns(4)

        def metric_card(col, label, value_str, sub="", style=""):
            col.markdown(
                f'<div class="metric-card {style}">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value_str}</div>'
                f'<div class="metric-sub">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        metric_card(c1, "Max Deflection δ_max",
                    fmt(res.delta_max, "deflection", us),
                    f"at x = {fmt(res.x_delta_max,'length',us)}", "danger")

        metric_card(c2, "Max Bending Moment M_max",
                    fmt(res.M_max, "moment", us),
                    f"at x = {fmt(res.x_M_max,'length',us)}", "warn")

        metric_card(c3, "Max Bending Stress σ_max",
                    fmt(res.sigma_max, "stress", us) if res.sigma_max > 0 else "—",
                    "at extreme fibre", "")

        EI_val, E_val, I_val = get_EI()
        n = st.session_state.n_parallel
        k_total = res.stiffness_single * n
        metric_card(c4, f"System Stiffness (n={n})",
                    fmt(k_total, "stiffness", us),
                    f"Single beam k = {fmt(res.stiffness_single,'stiffness',us)}",
                    "good")

        c5, c6, c7, c8 = st.columns(4)
        metric_card(c5, "Reaction R_A (left)",
                    fmt(res.R_A, "force", us),
                    "upward positive")

        metric_card(c6, "Reaction R_B (right)",
                    fmt(res.R_B, "force", us),
                    "upward positive")

        lb, rb = get_bcs_from_state()
        if lb == EndCondition.FIXED:
            metric_card(c7, "Fixed-end Moment M_A",
                        fmt(res.M_A, "moment", us), "left end")
        else:
            metric_card(c7, "Fixed-end Moment M_A", "—", "not applicable")

        if rb == EndCondition.FIXED:
            metric_card(c8, "Fixed-end Moment M_B",
                        fmt(res.M_B, "moment", us), "right end")
        else:
            metric_card(c8, "Total Load",
                        fmt(total_resultant(build_loads_list(), st.session_state.L),
                            "force", us), "resultant")

        st.markdown("---")

        # ── Beam schematic ────────────────────────────────────────────────────
        st.markdown("### Beam Schematic")
        loads_obj = build_loads_list()
        fig_sch = beam_diagram_fig(st.session_state.L, lb, rb, loads_obj,
                                   result=res, unit_system=us)
        st.plotly_chart(fig_sch, use_container_width=True)

        # ── Deflection plot ───────────────────────────────────────────────────
        st.markdown("### Deflection Profile")
        fig_defl = deflection_fig(res, us)
        st.plotly_chart(fig_defl, use_container_width=True)

        # ── Interactive parameter sliders ─────────────────────────────────────
        st.markdown("### 🎛️ Interactive Parameter Adjustment")
        st.caption("Adjust any parameter below — results update automatically.")

        with st.expander("Adjust Load, Length, Position", expanded=True):
            col_sl1, col_sl2 = st.columns(2)

            with col_sl1:
                # Load adjustment (for point loads only, simplification)
                loads_raw = st.session_state.loads
                if loads_raw:
                    for i, ld in enumerate(loads_raw):
                        t3 = ld["type"]
                        if t3 == "Point Load":
                            new_P = st.slider(
                                f"Load #{i+1}: P [{unit_sym('force',us)}]",
                                min_value=0.0,
                                max_value=float(ld["P"] * 3 * unit_scale("force",us) + 100),
                                value=float(ld["P"] * unit_scale("force",us)),
                                key=f"sl_P_{i}",
                            )
                            st.session_state.loads[i]["P"] = new_P / unit_scale("force",us)
                            new_x_pct = st.slider(
                                f"Load #{i+1}: position (% of L)",
                                0.0, 100.0,
                                float(ld["x"] / st.session_state.L * 100),
                                key=f"sl_x_{i}",
                            )
                            st.session_state.loads[i]["x"] = new_x_pct / 100 * st.session_state.L
                        elif t3 == "UDL":
                            new_w = st.slider(
                                f"Load #{i+1}: w [{unit_sym('udl',us)}]",
                                min_value=0.0,
                                max_value=float(ld["w"] * 3 * unit_scale("udl",us) + 10),
                                value=float(ld["w"] * unit_scale("udl",us)),
                                key=f"sl_w_{i}",
                            )
                            st.session_state.loads[i]["w"] = new_w / unit_scale("udl",us)

            with col_sl2:
                L_new = st.slider(
                    f"Beam length L [{unit_sym('length',us)}]",
                    min_value=float(0.1 * unit_scale("length",us)),
                    max_value=float(st.session_state.L * 3 * unit_scale("length",us) + 1),
                    value=float(st.session_state.L * unit_scale("length",us)),
                    key="sl_L",
                )
                st.session_state.L = L_new / unit_scale("length",us)

                n_new = st.slider("Number of beams n",
                                  min_value=1, max_value=20,
                                  value=st.session_state.n_parallel,
                                  key="sl_n")
                st.session_state.n_parallel = n_new

            # Auto-recalculate on slider change
            if st.session_state.get("_last_state") != str(st.session_state.loads) + str(st.session_state.L) + str(st.session_state.n_parallel):
                st.session_state["_last_state"] = str(st.session_state.loads) + str(st.session_state.L) + str(st.session_state.n_parallel)
                run_calculation()

        # ── Section dimension sliders ─────────────────────────────────────────
        with st.expander("Adjust Cross-Section Dimensions"):
            t = st.session_state.section_type
            changed = False
            if t == "Rectangular":
                nb = st.slider(f"b [{l_sym}]",
                               0.005*l_sc, 0.5*l_sc,
                               float(st.session_state.b * l_sc), key="sl_b")
                nh = st.slider(f"h [{l_sym}]",
                               0.005*l_sc, 0.5*l_sc,
                               float(st.session_state.h * l_sc), key="sl_h")
                if abs(nb/l_sc - st.session_state.b) > 1e-9 or abs(nh/l_sc - st.session_state.h) > 1e-9:
                    st.session_state.b = nb / l_sc
                    st.session_state.h = nh / l_sc
                    changed = True
            elif t == "Circular (Solid)":
                nd = st.slider(f"d [{l_sym}]", 0.005*l_sc, 0.5*l_sc,
                               float(st.session_state.d * l_sc), key="sl_d")
                if abs(nd/l_sc - st.session_state.d) > 1e-9:
                    st.session_state.d = nd / l_sc
                    changed = True
            elif t == "I-Section":
                nH = st.slider(f"H [{l_sym}]", 0.05*l_sc, 1.0*l_sc,
                               float(st.session_state.H_I * l_sc), key="sl_H_I")
                nbf = st.slider(f"bf [{l_sym}]", 0.02*l_sc, 0.5*l_sc,
                                float(st.session_state.bf * l_sc), key="sl_bf")
                if abs(nH/l_sc - st.session_state.H_I) > 1e-9 or abs(nbf/l_sc - st.session_state.bf) > 1e-9:
                    st.session_state.H_I = nH / l_sc
                    st.session_state.bf = nbf / l_sc
                    changed = True

            if changed:
                run_calculation()
                st.rerun()

        # ── Solver info ───────────────────────────────────────────────────────
        st.caption(f"🔧 {res.solver_method}")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2: Engineering Diagrams
# ─────────────────────────────────────────────────────────────────────────────
with tab_plots:
    res = st.session_state.result
    us = st.session_state.unit_system
    if res is None:
        st.info("Run a calculation first.")
    else:
        st.markdown("### Engineering Diagrams")
        fig_eng = engineering_diagrams_fig(res, us)
        st.plotly_chart(fig_eng, use_container_width=True)

        # Tabular data download
        st.markdown("#### Data Table")
        l_sc2 = unit_scale("length", us)
        d_sc2 = unit_scale("deflection", us)
        m_sc2 = unit_scale("moment", us)
        f_sc2 = unit_scale("force", us)

        df_data = pd.DataFrame({
            f"x [{unit_sym('length',us)}]":      res.x * l_sc2,
            f"δ [{unit_sym('deflection',us)}]":   res.w * d_sc2,
            f"θ [deg]":                           np.degrees(res.theta),
            f"M [{unit_sym('moment',us)}]":        res.M * m_sc2,
            f"V [{unit_sym('force',us)}]":         res.V * f_sc2,
        })
        st.dataframe(df_data.style.format("{:.5g}"), height=300)
        st.download_button(
            "📥 Download CSV",
            data=df_data.to_csv(index=False),
            file_name="beam_results.csv",
            mime="text/csv",
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3: Parameter Sweep
# ─────────────────────────────────────────────────────────────────────────────
with tab_sweep:
    st.markdown("### Parameter Sweep")
    st.caption("Sweep one parameter over a range and observe the effect on beam response.")

    us = st.session_state.unit_system

    SWEEP_PARAMS = {
        "Point load P":         ("P",        "force"),
        "UDL intensity w":      ("w_udl",    "udl"),
        "Load position x (%)":  ("x_load",   "length"),
        "Beam length L":        ("L",        "length"),
        "Young's modulus E":    ("E",        "E"),
        "No. of parallel beams":("n_parallel",""),
        "Width b (Rect)":       ("b",        "length"),
        "Height h (Rect)":      ("h",        "length"),
        "Diameter d (Circ)":    ("d",        "length"),
    }
    SWEEP_OUTPUTS = {
        "Max deflection δ_max":     ("delta_max",  "deflection"),
        "Max bending moment M_max": ("M_max",      "moment"),
        "Max bending stress σ_max": ("sigma_max",  "stress"),
        "System stiffness k":       ("stiffness",  "stiffness"),
        "Left reaction R_A":        ("R_A",        "force"),
        "Right reaction R_B":       ("R_B",        "force"),
    }

    sw_col1, sw_col2 = st.columns(2)
    with sw_col1:
        sw_x_label = st.selectbox("Sweep parameter (X-axis)",
                                  list(SWEEP_PARAMS.keys()), key="sw_x_sel")
        sw_param, sw_qty_x = SWEEP_PARAMS[sw_x_label]

        if sw_qty_x:
            x_sc = unit_scale(sw_qty_x, us) if sw_qty_x else 1.0
            x_sym2 = unit_sym(sw_qty_x, us) if sw_qty_x else ""
        else:
            x_sc = 1.0; x_sym2 = ""

        sw_start_d = st.number_input(f"Start [{x_sym2}]", value=100.0*x_sc if sw_qty_x else 1.0,
                                     format="%.4g", key="ni_sw_start")
        sw_end_d   = st.number_input(f"End   [{x_sym2}]", value=10000.0*x_sc if sw_qty_x else 10.0,
                                     format="%.4g", key="ni_sw_end")
        sw_n       = st.slider("Number of points", 5, 100, 30, key="sl_sw_n")

    with sw_col2:
        sw_y_label = st.selectbox("Output (Y-axis)", list(SWEEP_OUTPUTS.keys()),
                                  key="sw_y_sel")
        sw_out_col, sw_qty_y = SWEEP_OUTPUTS[sw_y_label]
        y_sc  = unit_scale(sw_qty_y, us)
        y_sym2 = unit_sym(sw_qty_y, us)

    if st.button("▶ Run Sweep", type="primary"):
        # Build base params
        sec = build_section()
        EI_v, E_v, I_v = get_EI()
        lb2, rb2 = get_bcs_from_state()
        loads_obj = build_loads_list()

        base = dict(
            L=st.session_state.L,
            E=E_v, EI=EI_v,
            section=sec, section_I=sec.I, section_ymax=sec.ymax,
            loads=loads_obj,
            left_bc=lb2, right_bc=rb2,
            n_parallel=st.session_state.n_parallel,
            n_points=min(st.session_state.n_points, 300),
        )

        inv_x = 1.0 / x_sc if x_sc > 0 else 1.0
        sw_range = np.linspace(sw_start_d * inv_x, sw_end_d * inv_x, int(sw_n))

        with st.spinner("Running sweep..."):
            df_sw = run_sweep(base, sw_param, sw_range)

        if df_sw.empty:
            st.warning("No valid results in sweep range.")
        else:
            # Scale for display
            df_plot = df_sw.copy()
            df_plot["sweep_value"] = df_plot["sweep_value"] * x_sc
            df_plot[sw_out_col]    = df_plot[sw_out_col]    * y_sc

            fig_sw = sweep_fig(
                df_plot, "sweep_value", sw_out_col,
                x_label=f"{sw_x_label} [{x_sym2}]",
                y_label=f"{sw_y_label} [{y_sym2}]",
                title=f"{sw_y_label} vs {sw_x_label}",
            )
            st.plotly_chart(fig_sw, use_container_width=True)
            st.dataframe(df_plot[[  "sweep_value", sw_out_col]].style.format("{:.5g}"),
                         height=250)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 4: Compare
# ─────────────────────────────────────────────────────────────────────────────
with tab_compare:
    st.markdown("### Compare Beam Configurations")
    us = st.session_state.unit_system

    compare_mode = st.radio("Compare mode",
                            ["Support configurations", "Cross-sections",
                             "Parallel beams"], horizontal=True,
                            key="cmp_mode_radio")

    if compare_mode == "Support configurations":
        st.caption("Compare Cantilever, Simply Supported, Fixed-Fixed, Propped Cantilever "
                   "under the same load/section.")
        cmp_param_label = st.selectbox(
            "Sweep X-axis",
            ["Point load P", "Beam length L", "Load position x (%)"],
            key="cmp_x",
        )
        cmp_param_map = {
            "Point load P":        ("P",        "force"),
            "Beam length L":       ("L",        "length"),
            "Load position x (%)":(  "x_load", "length"),
        }
        cmp_p, cmp_qty = cmp_param_map[cmp_param_label]
        cmp_x_sc  = unit_scale(cmp_qty, us)
        cmp_x_sym = unit_sym(cmp_qty, us)

        cmp_start = st.number_input(f"Start [{cmp_x_sym}]", value=100.0*cmp_x_sc, format="%.4g", key="ni_cmp_start")
        cmp_end   = st.number_input(f"End   [{cmp_x_sym}]", value=10000.0*cmp_x_sc, format="%.4g", key="ni_cmp_end")
        cmp_n_pts = st.slider("Points", 10, 80, 30, key="cmp_n")

        cmp_y_label = st.selectbox("Y-axis output",
                                   ["Max deflection δ_max",
                                    "Max bending moment M_max",
                                    "System stiffness k"],
                                   key="cmp_y")
        cmp_y_map = {
            "Max deflection δ_max":     ("delta_max",  "deflection"),
            "Max bending moment M_max": ("M_max",      "moment"),
            "System stiffness k":       ("stiffness",  "stiffness"),
        }
        cmp_y_col, cmp_y_qty = cmp_y_map[cmp_y_label]
        cmp_y_sc  = unit_scale(cmp_y_qty, us)
        cmp_y_sym = unit_sym(cmp_y_qty, us)

        configs_to_compare = [
            SupportConfig.CANTILEVER,
            SupportConfig.SIMPLY_SUPPORTED,
            SupportConfig.FIXED_FIXED,
            SupportConfig.PROPPED_CANTILEVER,
        ]

        if st.button("⚖️ Run Comparison", type="primary"):
            sec = build_section()
            EI_v, E_v, I_v = get_EI()
            loads_obj = build_loads_list()
            base = dict(
                L=st.session_state.L, E=E_v, EI=EI_v,
                section=sec, section_I=sec.I, section_ymax=sec.ymax,
                loads=loads_obj,
                left_bc=EndCondition.PIN, right_bc=EndCondition.ROLLER,
                n_parallel=st.session_state.n_parallel,
                n_points=200, P_max=cmp_end / cmp_x_sc,
            )
            sweep_range = np.linspace(cmp_start / cmp_x_sc,
                                      cmp_end / cmp_x_sc, cmp_n_pts)
            with st.spinner("Comparing..."):
                df_cmp = compare_support_configs(base, configs_to_compare,
                                                 cmp_p, sweep_range)

            if df_cmp.empty:
                st.warning("No results.")
            else:
                df_cmp["sweep_value"] *= cmp_x_sc
                df_cmp[cmp_y_col]     *= cmp_y_sc
                fig_cmp = comparison_fig(
                    df_cmp, "config", "sweep_value", cmp_y_col,
                    x_label=f"{cmp_param_label} [{cmp_x_sym}]",
                    y_label=f"{cmp_y_label} [{cmp_y_sym}]",
                    title="Support Configuration Comparison",
                )
                st.plotly_chart(fig_cmp, use_container_width=True)

    elif compare_mode == "Cross-sections":
        st.caption("Compare deflection for different section shapes at the same I-equivalent area.")
        EI_v, E_v, I_v = get_EI()
        L_v = st.session_state.L

        # Build reference sections
        sec_options = [
            RectangularSection(0.05, 0.10),
            CircularSection(0.06),
            HollowCircularSection(0.08, 0.06),
            ISection(0.20, 0.10, 0.010, 0.006),
        ]

        cmp_x_sc2  = unit_scale("force", us)
        cmp_x_sym2 = unit_sym("force", us)
        cmp_y_sc2  = unit_scale("deflection", us)
        cmp_y_sym2 = unit_sym("deflection", us)

        P_max_disp = st.number_input(f"Max load P [{cmp_x_sym2}]",
                                     value=10000.0*cmp_x_sc2, format="%.4g",
                                     key="ni_cmp_P_max")

        if st.button("⚖️ Compare Cross-Sections", type="primary"):
            loads_obj = build_loads_list()
            lb3, rb3 = get_bcs_from_state()
            base = dict(
                L=L_v, E=E_v, EI=E_v * sec_options[0].I,
                section=sec_options[0], section_I=sec_options[0].I,
                section_ymax=sec_options[0].ymax,
                loads=loads_obj, left_bc=lb3, right_bc=rb3,
                n_parallel=st.session_state.n_parallel,
                n_points=200, P_max=P_max_disp / cmp_x_sc2,
            )
            sweep_range = np.linspace(0, P_max_disp / cmp_x_sc2, 30)
            with st.spinner("Comparing sections..."):
                df_sec = compare_sections(base, sec_options, "P", sweep_range)

            if df_sec.empty:
                st.warning("No results.")
            else:
                df_sec["sweep_value"] *= cmp_x_sc2
                df_sec["delta_max"]   *= cmp_y_sc2
                fig_sec = comparison_fig(
                    df_sec, "section_label", "sweep_value", "delta_max",
                    x_label=f"Load P [{cmp_x_sym2}]",
                    y_label=f"Max Deflection [{cmp_y_sym2}]",
                    title="Cross-Section Comparison",
                )
                st.plotly_chart(fig_sec, use_container_width=True)

    elif compare_mode == "Parallel beams":
        st.caption("See how increasing the number of parallel beams reduces deflection and increases stiffness.")

        n_max = st.slider("Max n", 2, 30, 10, key="sl_n_max")

        if st.button("▶ Run Parallel Beam Analysis", type="primary"):
            sec = build_section()
            EI_v2, E_v2, I_v2 = get_EI()
            lb4, rb4 = get_bcs_from_state()
            loads_obj = build_loads_list()
            base = dict(
                L=st.session_state.L, EI=EI_v2,
                section=sec, section_I=sec.I, section_ymax=sec.ymax,
                loads=loads_obj, left_bc=lb4, right_bc=rb4,
                n_points=200,
            )
            n_vals = list(range(1, n_max + 1))
            with st.spinner("Calculating..."):
                df_par = parallel_beam_table(base, n_values=n_vals)

            if df_par.empty:
                st.warning("No results.")
            else:
                fig_par = parallel_beam_fig(df_par, us)
                st.plotly_chart(fig_par, use_container_width=True)

                # Table
                d_sc3 = unit_scale("deflection", us)
                k_sc3 = unit_scale("stiffness", us)
                df_disp = df_par.copy()
                df_disp["delta_max"]        *= d_sc3
                df_disp["stiffness_single"] *= k_sc3
                df_disp["stiffness_total"]  *= k_sc3
                df_disp.columns = [
                    "n", f"δ_max [{unit_sym('deflection',us)}]",
                    f"k_single [{unit_sym('stiffness',us)}]",
                    f"k_total [{unit_sym('stiffness',us)}]",
                    "M_max", "σ_max",
                ]
                st.dataframe(df_disp[df_disp.columns[:4]].style.format("{:.5g}"),
                             height=250)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 5: Equations
# ─────────────────────────────────────────────────────────────────────────────
with tab_equations:
    st.markdown("### Governing Equations")
    st.caption("Analytical expressions for standard beam-loading combinations. "
               "The solver uses the finite-difference method for all cases.")

    cfg_name = st.session_state.support_config
    sec_name = st.session_state.section_type
    us = st.session_state.unit_system

    # Current section I
    sec = build_section()
    EI_v, E_v, I_v = get_EI()
    L_v = st.session_state.L
    n_v = st.session_state.n_parallel

    st.markdown("#### General Beam Theory")
    st.latex(r"EI\frac{d^4 w}{dx^4} = q(x)")
    st.markdown("""
| Symbol | Meaning |
|--------|---------|
| $w(x)$ | Deflection (positive downward) |
| $EI$   | Flexural rigidity |
| $q(x)$ | Distributed load intensity (positive downward) |
| $M = -EI\\,w''$ | Bending moment (sagging positive) |
| $V = -EI\\,w'''$ | Shear force |
""")

    st.markdown("---")
    st.markdown("#### Selected Configuration Equations")

    if "Cantilever" in cfg_name:
        st.markdown("**Cantilever beam (Fixed–Free)**")
        with st.expander("End point load P"):
            st.latex(r"\delta(x) = \frac{P}{6EI}\left(3Lx^2 - x^3\right)")
            st.latex(r"\delta_{\max} = \frac{PL^3}{3EI} \quad \text{at } x=L")
            st.latex(r"k = \frac{P}{\delta_{\max}} = \frac{3EI}{L^3}")
            if EI_v > 0 and L_v > 0:
                k_exact = 3*EI_v / L_v**3
                st.info(f"For your beam: k = {fmt(k_exact, 'stiffness', us)}")

        with st.expander("Full UDL (w N/m)"):
            st.latex(r"\delta_{\max} = \frac{wL^4}{8EI} \quad \text{at } x=L")

        with st.expander("Point load at arbitrary position a"):
            st.latex(r"\delta_{\max} \approx \frac{Pa^2(3L-a)}{6EI}")

    elif "Simply Supported" in cfg_name:
        st.markdown("**Simply Supported beam (Pin–Roller)**")
        with st.expander("Centre point load P"):
            st.latex(r"\delta_{\max} = \frac{PL^3}{48EI} \quad \text{at } x=L/2")
            st.latex(r"k = \frac{48EI}{L^3}")
            if EI_v > 0 and L_v > 0:
                k_exact = 48*EI_v / L_v**3
                st.info(f"For your beam: k = {fmt(k_exact, 'stiffness', us)}")

        with st.expander("Full UDL (w N/m)"):
            st.latex(r"\delta_{\max} = \frac{5wL^4}{384EI} \quad \text{at } x=L/2")

        with st.expander("Point load P at position a from left"):
            st.latex(r"\delta(x\leq a) = \frac{Pbx}{6LEI}(L^2-b^2-x^2)")
            st.latex(r"b = L - a")

    elif "Fixed-Fixed" in cfg_name or "Fixed\u2013Fixed" in cfg_name:
        st.markdown("**Fixed-Fixed beam**  *(1× statically indeterminate — numerical solution used)*")
        with st.expander("Centre point load P"):
            st.latex(r"\delta_{\max} = \frac{PL^3}{192EI} \quad \text{at } x=L/2")
            if EI_v > 0 and L_v > 0:
                k_exact = 192*EI_v / L_v**3
                st.info(f"For your beam: k = {fmt(k_exact, 'stiffness', us)}")

        with st.expander("Full UDL (w N/m)"):
            st.latex(r"\delta_{\max} = \frac{wL^4}{384EI} \quad \text{at } x=L/2")

    elif "Propped" in cfg_name:
        st.markdown("**Propped Cantilever (Fixed–Roller)**  *(1× statically indeterminate — numerical solution used)*")
        with st.expander("End point load P (at roller end)"):
            st.latex(r"R_B = \frac{3P}{8}, \quad R_A = \frac{5P}{8}")
            st.latex(r"\delta_{\max} \approx \frac{PL^3}{48EI} \text{ (approx, at } x\approx 0.577L)")

        with st.expander("Full UDL (w N/m)"):
            st.latex(r"\delta_{\max} \approx \frac{wL^4}{185EI} \text{ (approx, at } x\approx 0.579L)")

    st.markdown("---")
    st.markdown("#### Parallel Beam System")
    st.latex(r"k_{\text{total}} = n \cdot k_{\text{single}}")
    st.latex(r"\delta_{\text{system}} = \frac{\delta_{\text{single}}}{n} \quad \text{(equal load sharing)}")

    st.markdown("#### Section Properties")
    sec_eqs = {
        "Rectangular": r"I = \frac{bh^3}{12}, \quad A = bh, \quad y_{\max} = h/2",
        "Circular (Solid)": r"I = \frac{\pi d^4}{64}, \quad A = \frac{\pi d^2}{4}",
        "Hollow Circular (Pipe)": r"I = \frac{\pi(D^4-d^4)}{64}, \quad A = \frac{\pi(D^2-d^2)}{4}",
        "I-Section": r"I = \frac{b_f H^3}{12} - 2\cdot\frac{(b_f-t_w)/2 \cdot h_w^3}{12}",
    }
    if sec_name in sec_eqs:
        st.latex(sec_eqs[sec_name])

    st.markdown("#### Bending Stress")
    st.latex(r"\sigma_{\max} = \frac{M_{\max} \cdot y_{\max}}{I}")

    st.markdown("---")
    st.markdown("#### Solver Details")
    st.info(
        "**Finite-difference solver (ghost-node method)**\n\n"
        "The 4th-order beam equation is discretised at N+1 evenly spaced "
        "nodes. Ghost nodes at i=−1,−2 and i=N+1,N+2 are algebraically "
        "eliminated using the boundary conditions at each end. This produces "
        "a (N+1)×(N+1) banded linear system solved by numpy.linalg.solve.\n\n"
        "Accuracy: < 0.5% relative error for N ≥ 300 nodes, validated against "
        "8 analytical benchmark cases."
    )

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#aaa;font-size:0.78rem'>"
    "Beam Deflection Calculator | Euler-Bernoulli Beam Theory | "
    "Finite-Difference Solver | Built with Streamlit + Plotly"
    "</div>",
    unsafe_allow_html=True,
)
