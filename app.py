"""
Simulasi Penyebaran COVID-19 di Jepang — Model SIR dengan Runge-Kutta Orde 4 (RK4)
TA-10 Praktikum Pemodelan dan Simulasi

Angga Al Frizzy H · NIM 301240053
RK4 dan Euler diimplementasikan manual (tanpa scipy.integrate).
"""
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

st.set_page_config(page_title="SIR · RK4 · COVID-19 Jepang", layout="wide")

# ───────────────────────────── Palet (monokrom + satu aksen) ─────────────────────────────
INK, MUTED, LINE, SOFT, ACCENT = "#1D1D1F", "#6E6E73", "#D2D2D7", "#F5F5F7", "#0071E3"

# ───────────────────────────── Gaya (CSS) ─────────────────────────────
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp {{
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", Inter, "Helvetica Neue", Arial, sans-serif;
    color: {INK};
    -webkit-font-smoothing: antialiased;
}}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1120px; padding-top: 3.2rem; padding-bottom: 4rem; }}

.eyebrow {{ font-size: 0.8rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {ACCENT}; margin-bottom: .4rem; }}
.hero-title {{ font-size: 3rem; line-height: 1.07; font-weight: 700; letter-spacing: -0.03em; margin: 0 0 .6rem 0; }}
.hero-sub {{ font-size: 1.2rem; line-height: 1.45; color: {MUTED}; max-width: 46rem; margin-bottom: 2.2rem; }}

.cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin: 0 0 1.8rem 0; }}
.card {{ background: {SOFT}; border-radius: 18px; padding: 20px 22px; }}
.card .lbl {{ font-size: .78rem; font-weight: 500; color: {MUTED}; margin-bottom: 10px; }}
.card .val {{ font-size: 2rem; font-weight: 600; letter-spacing: -0.02em; line-height: 1.1; }}
.card .sub {{ font-size: .8rem; color: {MUTED}; margin-top: 6px; }}
@media (max-width: 900px) {{ .cards {{ grid-template-columns: repeat(2, 1fr); }} .hero-title {{ font-size: 2.2rem; }} }}

section[data-testid="stSidebar"] {{ background: {SOFT}; border-right: none; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 2rem; }}
.side-h {{ font-size: .72rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase; color: {MUTED}; margin: 1.4rem 0 .2rem 0; }}

.stButton > button {{ border-radius: 980px; border: none; background: {ACCENT}; color: #fff; font-weight: 500; padding: .45rem 1.1rem; }}
.stButton > button:hover {{ background: #0077ED; color: #fff; }}

.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid {LINE}; }}
.stTabs [data-baseweb="tab"] {{ height: 44px; font-weight: 500; color: {MUTED}; }}
.stTabs [aria-selected="true"] {{ color: {INK}; }}

.note {{ background: {SOFT}; border-radius: 14px; padding: 16px 20px; color: {INK}; font-size: .95rem; line-height: 1.55; }}
.foot {{ color: {MUTED}; font-size: .8rem; margin-top: 3rem; }}
h3 {{ letter-spacing: -0.02em; font-weight: 600; }}
</style>
""",
    unsafe_allow_html=True,
)


# ───────────────────────────── Util ─────────────────────────────
def fmt(x, dec=0):
    """Format angka gaya Indonesia: 1.234,5"""
    s = f"{x:,.{dec}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


@st.cache_data
def load_data():
    df = pd.read_csv(Path(__file__).parent / "dataset.csv", parse_dates=["Date"])
    df["R_total"] = df["Recovered"] + df["Deaths"]  # R = Removed (sembuh + meninggal)
    return df  # I = kolom Active


# ───────────────────────────── Inti: Metode Euler (manual) ─────────────────────────────
def sir_turunan(S, I, R, beta, gamma, N):
    """Ruas kanan sistem PDB SIR: (dS/dt, dI/dt, dR/dt)."""
    dS = -beta * S * I / N
    dI = beta * S * I / N - gamma * I
    dR = gamma * I
    return dS, dI, dR


def euler_sir(S0, I0, R0, beta, gamma, N, h, durasi):
    """Metode Euler: y_{n+1} = y_n + h * f(t_n, y_n). Tanpa library solver."""
    n = int(round(durasi / h))
    t, S, I, R = [0.0], [S0], [I0], [R0]
    for k in range(n):
        dS, dI, dR = sir_turunan(S[k], I[k], R[k], beta, gamma, N)
        S.append(S[k] + h * dS)
        I.append(I[k] + h * dI)
        R.append(R[k] + h * dR)
        t.append(t[k] + h)
    return np.array(t), np.array(S), np.array(I), np.array(R)


def rk4_sir(S0, I0, R0, beta, gamma, N, h, durasi):
    """Runge-Kutta orde 4 manual: y_{n+1} = y_n + (k1 + 2k2 + 2k3 + k4)/6, dengan k = h * f(...)."""
    n = int(round(durasi / h))
    y = np.array([S0, I0, R0], dtype=float)
    f = lambda v: np.array(sir_turunan(v[0], v[1], v[2], beta, gamma, N))
    t, Y = [0.0], [y.copy()]
    for _ in range(n):
        k1 = h * f(y)
        k2 = h * f(y + k1 / 2)
        k3 = h * f(y + k2 / 2)
        k4 = h * f(y + k3)
        y = y + (k1 + 2 * k2 + 2 * k3 + k4) / 6
        t.append(t[-1] + h)
        Y.append(y.copy())
    Y = np.array(Y)
    return np.array(t), Y[:, 0], Y[:, 1], Y[:, 2]


SOLVER = {"RK4": rk4_sir, "Euler": euler_sir}


def infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari, metode="RK4"):
    """Jalankan solver lalu ambil I pada hari bulat (sejajar dengan data harian)."""
    t, _, I, _ = SOLVER[metode](N - I0 - R0, I0, R0, beta, gamma, N, h, hari[-1])
    return np.interp(hari, t, I)


@st.cache_data(show_spinner=False)
def analisis_step_size(I0, R0, beta, gamma, N, n_hari):
    """Error Euler dan RK4 berbagai h terhadap solusi referensi (RK4 h=0,01)."""
    hari = np.arange(n_hari)
    ref = infeksi_pada_hari(I0, R0, beta, gamma, N, 0.01, hari, "RK4")
    baris = []
    for h in [2.0, 1.0, 0.5, 0.25, 0.1]:
        e = infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari, "Euler")
        r = infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari, "RK4")
        baris.append((h, float(np.mean(np.abs(e - ref))), float(np.mean(np.abs(r - ref)))))
    return pd.DataFrame(baris, columns=["h", "MAE Euler", "MAE RK4"])


# ───────────────────────────── Data & pengaturan ─────────────────────────────
df = load_data()
JENDELA = {
    "Gelombang 1 · 22 Mar – 25 Mei": ("2020-03-22", "2020-05-25"),
    "Gelombang 1 + surut · 22 Mar – 29 Jun": ("2020-03-22", "2020-06-29"),
    "Dari awal data · 22 Jan – 25 Mei (I₀=2)": ("2020-01-22", "2020-05-25"),
    "Seluruh periode · 22 Jan – 27 Jul": ("2020-01-22", "2020-07-27"),
}
DEFAULT = {"beta": 0.570, "gamma": 0.460, "N": 550_000, "h": 1.0}  # hasil kalibrasi RK4 (notebook, best_params.json)
H_OPSI = [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0]

for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)


def reset_parameter():
    for k, v in DEFAULT.items():
        st.session_state[k] = v


# ───────────────────────────── Sidebar ─────────────────────────────
with st.sidebar:
    st.markdown("### Parameter")
    st.markdown('<div class="side-h">Model</div>', unsafe_allow_html=True)
    beta = st.slider("β · laju penularan (per hari)", 0.05, 1.50, step=0.005, key="beta")
    gamma = st.slider("γ · laju removal (per hari)", 0.01, 1.00, step=0.005, key="gamma")
    N = st.slider("N · populasi efektif", 10_000, 2_000_000, step=10_000, key="N")

    st.markdown('<div class="side-h">Numerik</div>', unsafe_allow_html=True)
    metode = st.radio("Metode numerik", ["RK4", "Euler"], horizontal=True)
    bandingkan = st.checkbox("Tampilkan Euler sebagai pembanding", value=True, disabled=(metode == "Euler"))
    h = st.select_slider("h · step size (hari)", options=H_OPSI, key="h")

    st.markdown('<div class="side-h">Data</div>', unsafe_allow_html=True)
    nama_jendela = st.selectbox("Jendela kalibrasi", list(JENDELA.keys()), label_visibility="collapsed")
    proyeksi = st.slider("Proyeksi setelah data (hari)", 0, 90, 0, step=5)

    st.markdown("&nbsp;", unsafe_allow_html=True)
    st.button("Kembalikan ke parameter terbaik", on_click=reset_parameter)

# ───────────────────────────── Hitung ─────────────────────────────
mulai, akhir = (pd.Timestamp(x) for x in JENDELA[nama_jendela])
w = df[(df["Date"] >= mulai) & (df["Date"] <= akhir)].reset_index(drop=True)
I_data = w["Active"].values.astype(float)
I0, R0 = float(w["Active"].iloc[0]), float(w["R_total"].iloc[0])
hari_w = np.arange(len(w))

I_sim_w = infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari_w, metode)
err = I_sim_w - I_data
mse = float(np.mean(err**2))
rmse = mse**0.5
persen = rmse / I_data.max() * 100

n_total = (df["Date"].max() - mulai).days + 1 + proyeksi
hari_all = np.arange(n_total)
I_sim_all = infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari_all, metode)
I_euler_all = infeksi_pada_hari(I0, R0, beta, gamma, N, h, hari_all, "Euler")
tgl_all = mulai + pd.to_timedelta(hari_all, unit="D")
n_data = (df["Date"].max() - mulai).days + 1
R0_dasar = beta / gamma

# ───────────────────────────── Hero ─────────────────────────────
st.markdown(
    """
<div class="eyebrow">Pemodelan dan Simulasi · TA-10</div>
<div class="hero-title">COVID-19 di Jepang,<br>disimulasikan.</div>
<div class="hero-sub">Model SIR yang diselesaikan dengan Runge-Kutta orde 4 (RK4). Geser parameter di panel kiri
dan lihat bagaimana kurva simulasi mengikuti data harian 2020.</div>
""",
    unsafe_allow_html=True,
)


def card(label, value, sub):
    return f'<div class="card"><div class="lbl">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>'


status = "Epidemi menyebar" if R0_dasar > 1 else "Epidemi mereda"
st.markdown(
    '<div class="cards">'
    + card("Mean Squared Error", fmt(mse), "pada jendela kalibrasi")
    + card("RMSE", fmt(rmse), f"{fmt(persen, 1)}% dari puncak data")
    + card("R₀ = β / γ", fmt(R0_dasar, 2), status)
    + card("Puncak simulasi", fmt(I_sim_all[:n_data].max()), f"data: {fmt(df['Active'].max())} kasus")
    + "</div>",
    unsafe_allow_html=True,
)


# ───────────────────────────── Grafik ─────────────────────────────
def gaya_sumbu(ax):
    ax.set_facecolor("white")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(LINE)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.grid(axis="y", color="#EBEBEF", linewidth=0.8)
    ax.set_axisbelow(True)


def grafik_utama():
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=160)
    gaya_sumbu(ax)
    ax.axvspan(mulai, akhir, color=SOFT, zorder=0)
    ax.plot(df["Date"], df["Active"], color=INK, linewidth=2.0, label="Data asli (kasus aktif)", zorder=3)
    ax.plot(tgl_all[:n_data], I_sim_all[:n_data], color=ACCENT, linewidth=2.2, label=f"Simulasi {metode}", zorder=4)
    if metode == "RK4" and bandingkan:
        ax.plot(tgl_all[:n_data], I_euler_all[:n_data], color=MUTED, linewidth=1.5, linestyle="--",
                label="Euler (pembanding)", zorder=3)
    if proyeksi:
        ax.plot(tgl_all[n_data - 1:], I_sim_all[n_data - 1:], color=ACCENT, linewidth=2.2,
                linestyle=(0, (1, 2)), label="Proyeksi", zorder=4)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.text(mulai + (akhir - mulai) / 2, ax.get_ylim()[1] * 0.025, "jendela kalibrasi",
            ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.legend(loc="upper left", frameon=False, fontsize=9.5, labelcolor=INK)
    fig.tight_layout()
    return fig


def grafik_step(tabel):
    fig, ax = plt.subplots(figsize=(6.2, 3.8), dpi=160)
    gaya_sumbu(ax)
    ax.loglog(tabel["h"], tabel["MAE Euler"], color=MUTED, marker="o", markersize=6, linewidth=2.0, label="Euler")
    ax.loglog(tabel["h"], tabel["MAE RK4"], color=ACCENT, marker="o", markersize=6, linewidth=2.2, label="RK4")
    ax.set_xlabel("step size h (hari)", color=MUTED, fontsize=9.5)
    ax.set_ylabel("MAE vs referensi (kasus)", color=MUTED, fontsize=9.5)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    return fig


fig = grafik_utama()
st.pyplot(fig, width="stretch")
plt.close(fig)

# ───────────────────────────── Tab ─────────────────────────────
tab1, tab2, tab3 = st.tabs(["Analisis step size", "Model dan metode", "Data"])

with tab1:
    st.markdown("### Euler vs RK4: seberapa akurat pada step size yang sama")
    st.markdown(
        '<div class="note">SIR tidak punya solusi analitik sederhana, sehingga solusi referensi dibuat dengan '
        "RK4 berstep sangat kecil (h = 0,01). Error Euler dan RK4 dihitung terhadap referensi itu memakai parameter "
        "yang sedang dipilih.</div>",
        unsafe_allow_html=True,
    )
    tabel = analisis_step_size(I0, R0, beta, gamma, N, len(w))
    c1, c2 = st.columns([1.15, 1], gap="large")
    with c1:
        f2 = grafik_step(tabel)
        st.pyplot(f2, width="stretch")
        plt.close(f2)
    with c2:
        tampil = tabel.copy()
        tampil["h"] = tampil["h"].map(lambda x: fmt(x, 2))
        tampil["MAE Euler"] = tampil["MAE Euler"].map(lambda x: fmt(x, 3))
        tampil["MAE RK4"] = tampil["MAE RK4"].map(lambda x: fmt(x, 4))
        st.dataframe(tampil, hide_index=True, width="stretch")
        st.caption("Euler (orde-1): error turun sebanding h. RK4 (orde-4): error turun sebanding h⁴, jauh lebih cepat.")

with tab2:
    st.markdown("### Model SIR")
    st.latex(r"\frac{dS}{dt}=-\beta\frac{SI}{N}\qquad \frac{dI}{dt}=\beta\frac{SI}{N}-\gamma I\qquad \frac{dR}{dt}=\gamma I")
    st.markdown("### Runge-Kutta orde 4 (RK4)")
    st.latex(r"k_1=hf(t_n,y_n),\;k_2=hf(t_n+\tfrac h2,y_n+\tfrac{k_1}{2}),\;k_3=hf(t_n+\tfrac h2,y_n+\tfrac{k_2}{2}),\;k_4=hf(t_n+h,y_n+k_3)")
    st.latex(r"y_{n+1}=y_n+\tfrac16\,(k_1+2k_2+2k_3+k_4)")
    st.markdown("Pembanding: Euler, y(n+1) = y(n) + h · f(t(n), y(n)).")
    st.markdown(
        '<div class="note"><b>Pemetaan data.</b> I = kolom <i>Active</i>, R = <i>Recovered + Deaths</i>, '
        "S = N − I − R. Kondisi awal diambil dari baris pertama jendela kalibrasi.<br><br>"
        "<b>Keterbatasan.</b> Jepang mengalami dua gelombang pada 2020, sedangkan SIR dasar hanya menghasilkan satu "
        "puncak. Karena itu kalibrasi difokuskan pada gelombang pertama, dan lonjakan Juli tidak tertangkap model. "
        "Nilai γ dan N adalah parameter efektif, bukan nilai klinis.</div>",
        unsafe_allow_html=True,
    )

with tab3:
    st.markdown("### Data jendela kalibrasi")
    st.dataframe(
        w[["Date", "Confirmed", "Recovered", "Deaths", "Active"]].assign(Date=w["Date"].dt.date),
        hide_index=True, width="stretch", height=360,
    )
    st.caption("Sumber: Kaggle · imdevskp/corona-virus-report, difilter untuk Jepang.")

st.markdown('<div class="foot">Angga Al Frizzy H · 301240053 · Praktikum Pemodelan dan Simulasi</div>', unsafe_allow_html=True)
