import numpy as np
import pandas as pd
import streamlit as st
from unittest.mock import patch

import b_diff          # angel's code
import integration     # prem's code

# Used streamlit for a simple website in Python.

st.set_page_config(page_title="Numerical Calculus", layout="wide")
st.title("Numerical Differentiation & Integration")
st.caption("Enter a table of data, then differentiate or integrate it.")

#  Data table (shared by both tabs) 
st.sidebar.header("Data table")
default = pd.DataFrame({"x": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
                        "f(x)": [0.0, 0.25, 1.0, 2.25, 4.0, 6.25, 9.0]})
df = st.sidebar.data_editor(default, num_rows="dynamic", width='stretch')
df = df.dropna().sort_values("x").reset_index(drop=True)
x = df["x"].to_numpy(dtype=float)
f = df["f(x)"].to_numpy(dtype=float)

if len(x) < 2:
    st.warning("Enter at least 2 data points in the sidebar.")
    st.stop()

st.line_chart(df.set_index("x"))

tab_d, tab_i = st.tabs(["Differentiation", "Integration"])

# ---------------- Differentiation ----------------
with tab_d:
    c1, c2 = st.columns(2)
    x0 = c1.number_input("Point x0", value=float(x[len(x) // 2]), format="%.6f") #finds mid element
    h = c2.number_input("Step h", value=0.5, min_value=1e-9, format="%.6f")

    method = st.radio("Formula",
                      ["2-point Forward Difference",
                       "3-point Forward Difference",
                       "3-point Centered Difference"], horizontal=True)
    flag = ["2-point Forward Difference",
            "3-point Forward Difference",
            "3-point Centered Difference"].index(method) + 1

    interp_name = st.radio("Interpolation for missing f values (Lagrange)",
                           ["Quadratic", "Cubic"], horizontal=True)
    interp = 1 if interp_name == "Quadratic" else 2

    if st.button("Compute derivative", type="primary"):
        try:
            # b_diff.Derivative asks for x0 via input(); feed it the value from the UI
            with patch("builtins.input", return_value=str(x0)):
                d = b_diff.Derivative(x, f, h, flag, interp)
            st.success(f"f'({x0:g}) ≈ {d:.6f}")
        except Exception as e:
            st.error(str(e))

# ---------------- Integration ----------------
with tab_i:
    steps = np.diff(x)
    uniform = np.allclose(steps, steps[0])
    h_int = float(steps[0])
    if uniform:
        st.write(f"Uniform spacing detected: h = {h_int:g}")
    else:
        st.error("Trapezoidal and Simpson (as written) need evenly spaced x-values.")

    imethod = st.radio("Method", ["Trapezoidal", "Simpson 1/3"], horizontal=True)

    if st.button("Compute integral", type="primary", disabled=not uniform):
        if imethod == "Simpson 1/3" and len(x) % 2 == 0:
            st.error("Simpson needs an odd number of points (an even number of intervals).")
        else:
            fn = integration.Trapezoidal if imethod == "Trapezoidal" else integration.Simpson
            val = fn(h_int, (x, f))
            st.success(f"∫ f(dx) from {x[0]:g} to {x[-1]:g} ≈ {val:.6f}")
