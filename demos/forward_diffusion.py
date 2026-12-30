"""Interactive demo of the forward diffusion process on one-dimensional distributions.

The interface is in Romanian.

Usage:
    pip install streamlit scipy matplotlib
    streamlit run demos/forward_diffusion.py
"""

import time

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from scipy.stats import gaussian_kde

st.set_page_config(page_title="Simulare difuzie", layout="wide")

# Session state
if "t" not in st.session_state:
    st.session_state.t = 0
if "running" not in st.session_state:
    st.session_state.running = False

st.title("Simularea procesului direct de difuzie")

# Sidebar controls
st.sidebar.header("Controale simulare")

DISTRIBUTIONS = {
    "Uniformă": "uniform",
    "Amestec din două gaussiene": "two_gaussians",
    "Amestec din trei gaussiene": "three_gaussians",
    "Laplace": "laplace",
    "Normală standard": "standard_normal",
}

dist_type = st.sidebar.selectbox(
    "Distribuția inițială",
    list(DISTRIBUTIONS)
)

n_samples = st.sidebar.slider("Număr de eșantioane", 500, 10000, 3000, 100)
T = st.sidebar.slider("Număr total de pași T", 10, 300, 100, 10)

beta_start = st.sidebar.slider("Beta inițial", 0.0001, 0.02, 0.0001, 0.0001, format="%.4f")
beta_end = st.sidebar.slider("Beta final", 0.001, 0.1, 0.02, 0.001, format="%.3f")

frame_delay = st.sidebar.slider("Întârziere animație (secunde)", 0.01, 0.50, 0.08, 0.01)
seed = st.sidebar.number_input("Seed aleator", 0, 100000, 42)


# Helper functions
def sample_distribution(name, n):
    if name == "uniform":
        return np.random.uniform(-3, 3, n)

    elif name == "two_gaussians":
        mask = np.random.rand(n) < 0.5
        x = np.empty(n)
        x[mask] = np.random.normal(-2, 0.6, mask.sum())
        x[~mask] = np.random.normal(2, 0.6, (~mask).sum())
        return x

    elif name == "three_gaussians":
        choices = np.random.choice([0, 1, 2], size=n, p=[0.3, 0.4, 0.3])
        x = np.empty(n)
        x[choices == 0] = np.random.normal(-3, 0.5, (choices == 0).sum())
        x[choices == 1] = np.random.normal(0, 0.7, (choices == 1).sum())
        x[choices == 2] = np.random.normal(3, 0.5, (choices == 2).sum())
        return x

    elif name == "laplace":
        return np.random.laplace(0, 1, n)

    elif name == "standard_normal":
        return np.random.normal(0, 1, n)

    return np.random.normal(0, 1, n)


def linear_beta_schedule(T, beta1, betaT):
    return np.linspace(beta1, betaT, T)


def get_alpha_bar(betas, t):
    if t == 0:
        return 1.0
    alphas = 1.0 - betas
    return np.prod(alphas[:t])


def diffuse(x0, alpha_bar):
    eps = np.random.normal(0, 1, size=x0.shape)
    xt = np.sqrt(alpha_bar) * x0 + np.sqrt(1 - alpha_bar) * eps
    return xt


def kde(data, grid):
    return gaussian_kde(data)(grid)


# Deterministic base samples
np.random.seed(seed)
x0 = sample_distribution(DISTRIBUTIONS[dist_type], n_samples)
betas = linear_beta_schedule(T, beta_start, beta_end)

# Buttons
colb1, colb2, colb3, colb4 = st.columns(4)

with colb1:
    if st.button("Pornește"):
        st.session_state.running = True

with colb2:
    if st.button("Pauză"):
        st.session_state.running = False

with colb3:
    if st.button("Resetează"):
        st.session_state.running = False
        st.session_state.t = 0

with colb4:
    if st.button("Pas +1"):
        if st.session_state.t < T:
            st.session_state.t += 1

# Current timestep
t = st.session_state.t
alpha_bar_t = get_alpha_bar(betas, t)

# fix noise per frame for smoother visual consistency
np.random.seed(seed + t)
xt = diffuse(x0, alpha_bar_t)

# Metrics
m1, m2, m3 = st.columns(3)
m1.metric("Pas curent", f"{t} / {T}")
m2.metric("sqrt(alpha_bar_t)", f"{np.sqrt(alpha_bar_t):.4f}")
m3.metric("sqrt(1 - alpha_bar_t)", f"{np.sqrt(1 - alpha_bar_t):.4f}")

progress = t / T if T > 0 else 0
st.progress(progress)

st.latex(r"x_t = \sqrt{\bar{\alpha}_t}x_0 + \sqrt{1-\bar{\alpha}_t}\epsilon")

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

x_min = min(x0.min(), xt.min(), -6)
x_max = max(x0.max(), xt.max(), 6)
grid = np.linspace(x_min, x_max, 500)

axes[0].hist(x0, bins=60, density=True, alpha=0.5, label="Original $x_0$")
axes[0].hist(xt, bins=60, density=True, alpha=0.5, label="Cu zgomot $x_t$")
axes[0].set_title("Evoluția histogramei")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(grid, kde(x0, grid), label="Original $x_0$")
axes[1].plot(grid, kde(xt, grid), label="Cu zgomot $x_t$")
axes[1].set_title("Evoluția densității")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

st.pyplot(fig)

# Explanation
st.write(
    f"""
La pasul **t = {t}**:

- coeficientul componentei de semnal = **{np.sqrt(alpha_bar_t):.4f}**
- coeficientul componentei de zgomot = **{np.sqrt(1 - alpha_bar_t):.4f}**

Pe măsură ce simularea rulează, distribuția inițială este distrusă treptat,
iar eșantioanele tind spre o formă asemănătoare unei distribuții Gaussiene.
"""
)

# Auto-play
if st.session_state.running:
    if st.session_state.t < T:
        time.sleep(frame_delay)
        st.session_state.t += 1
        st.rerun()
    else:
        st.session_state.running = False
