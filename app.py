import numpy as np
import pandas as pd
import streamlit as st
from unittest.mock import patch

import b_diff          # angel's code
import integration     # prem's code

# Used streamlit for a simple website in Python.

st.set_page_config(page_title="Project 4 Website", layout="wide")
st.title("Numerical Differentiation & Integration")
st.caption("Project by Prem Rohilla, Moses Hernandez, and Angel Baez.")

#  Data table (shared by both tabs) 
st.sidebar.header("Data table")
#Use dataframe by default to store function y = x^2.
default = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                        "f(x)": [1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0]})
df = st.sidebar.data_editor(default, num_rows="dynamic", width='stretch')
df = df.dropna().sort_values("x").reset_index(drop=True)
x = df["x"].to_numpy(dtype=float)
f = df["f(x)"].to_numpy(dtype=float)

if len(x) < 2:
    st.warning("Enter at least 2 data points in the sidebar.")
    st.stop()

st.line_chart(df.set_index("x")) # create chart

tab_d, tab_i = st.tabs(["Differentiation", "Integration"]) #create tabs to separate projects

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

    interp_name = st.radio("Choose your Lagrange Interpolation:",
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
    h = st.number_input("Step h", value=0.5, min_value=1e-9, format="%.6f", key="integration_h")
    A_range = st.number_input("Integral Start:", value=x[0], format="%.6f", key="start_range")
    B_range = st.number_input("Integral End:", value=x[-1], min_value=1e-1, format="%.6f", key="end_range")
    needed_values = np.arange(A_range,B_range+h,h)
    missing = ~np.isin(needed_values,x)
    interp_name_v = st.radio("Choose your lagrange Interpolation:",
                           ["Quadratic", "Cubic"], horizontal=True)
    interp_v = 2 if interp_name_v == "Quadratic" else 3
    new_f = np.concat((f,[integration.check_lagrange(i,x,f,interp_v)[1] for i in np.compress(missing,needed_values)]))
    new_x = np.concat((x,needed_values[missing]))
    indices = np.argsort(new_x) # proper order
    new_missing = np.isin(new_x[indices],needed_values) # Checks if each element is apparent in new_missing.
    print(repr(h),repr(x),repr(f),missing,new_missing,needed_values,new_x[indices],new_f[indices])
    # breakpoint()
    imethod = st.radio("Method", ["Trapezoidal", "Simpson 1/3"], horizontal=True)

    if st.button("Compute integral", type="primary"):
        if imethod == "Simpson 1/3" and len(needed_values) % 2 == 0:
            st.error("Simpson needs an odd number of points (an even number of intervals).")
        else:
            fn = integration.Trapezoidal if imethod == "Trapezoidal" else integration.Simpson
            val = fn(h, (new_x[indices][new_missing], new_f[indices][new_missing]))
            st.success(f"∫ f(dx) from {A_range:g} to {B_range:g} ≈ {val:.6f}")
