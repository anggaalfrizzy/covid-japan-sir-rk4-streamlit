# Simulasi COVID-19 di Jepang · Model SIR dengan Runge-Kutta Orde 4 (RK4)

Aplikasi web (Streamlit) + notebook untuk **TA-10 · Praktikum Pemodelan dan Simulasi**.
RK4 dan Euler diimplementasikan **manual** (tanpa `scipy.integrate`). `scipy.optimize` hanya dipakai untuk tuning parameter.

**Angga Al Frizzy H** · NIM 301240053 · Universitas Bale Bandung

## Isi
```
TA10_RK4_COVID_Jepang.ipynb   # data, RK4 manual, tuning, overlay, RMSE, interpretasi
app.py                        # aplikasi Streamlit (RK4 + pembanding Euler)
dataset.csv                   # Kaggle imdevskp/corona-virus-report, difilter Jepang
best_params.json              # hasil tuning (β, γ, N, RMSE)
requirements.txt
.streamlit/config.toml
```

## Model & data
```
dS/dt = -β·S·I/N,  dI/dt = β·S·I/N - γ·I,  dR/dt = γ·I
```
I = `Active`, R = `Recovered + Deaths`, S = N − I − R. Jendela kalibrasi: 22 Mar – 25 Mei 2020 (gelombang 1).

## Menjalankan
```bash
pip install -r requirements.txt
streamlit run app.py
```
Notebook membutuhkan tambahan `scipy` dan `jupyter` (`pip install scipy jupyter`).

## Deploy (Streamlit Community Cloud)
Push folder ini ke GitHub, buka share.streamlit.io → *Create app* → pilih repo, branch, dan `app.py`.

## Keterbatasan
SIR dasar hanya menghasilkan satu puncak sehingga gelombang kedua (Juli 2020) tidak tertangkap. β, γ, N adalah parameter efektif; N tidak teridentifikasi kuat dari data kasus aktif.
