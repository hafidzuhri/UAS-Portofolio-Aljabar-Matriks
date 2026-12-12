import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.linalg as la
import scipy.sparse as sp
import streamlit as st
import sympy as sp_sym

st.set_page_config(
    page_title="Dashboard SPL Aliran Air Pipa (4x4)",
    layout="wide",
)

st.title("Dashboard Solusi SPL: Aliran Air pada Jaringan Pipa Cincin (4x4)")
st.markdown(
    "Pemodelan keseimbangan aliran air pada titik **A, B, C, D** dengan debit "
    "pipa $q_1$ (A→B), $q_2$ (B→C), $q_3$ (C→D), dan $q_4$ (D→A)."
)

# ==========================================
# MATRIKS & VEKTOR STUDI KASUS PIPA AIR
# ==========================================
A = np.array(
    [
        [1.0, 0.0, 0.0, -1.0],  # Titik A: q1 - q4 = 50
        [-1.0, 1.0, 0.0, 0.0],  # Titik B: -q1 + q2 = 0
        [0.0, -1.0, 1.0, 0.0],  # Titik C: -q2 + q3 = -20
        [0.0, 0.0, -1.0, 1.0],  # Titik D: -q3 + q4 = -30
    ],
    dtype=float,
)
b = np.array([50.0, 0.0, -20.0, -30.0], dtype=float)
b_inc = np.array([50.0, 0.0, -20.0, -20.0], dtype=float)

A_sym = sp_sym.Matrix(A).applyfunc(sp_sym.nsimplify)
b_sym = sp_sym.Matrix(b).applyfunc(sp_sym.nsimplify)
Ab_sym = A_sym.row_join(b_sym)

nama_titik = ["A", "B", "C", "D"]
nama_q = ["q1", "q2", "q3", "q4"]


def basis_df(vecs, kolom, index):
  """Ubah daftar vektor sympy menjadi tabel angka (satu vektor per kolom)."""
  M = np.hstack([np.array(v, dtype=float).reshape(-1, 1) for v in vecs])
  return pd.DataFrame(M, columns=kolom, index=index)


# ==========================================
# SIDEBAR: RINGKASAN MODEL & PARAMETER t
# ==========================================
st.sidebar.header("Kontrol Simulasi Aliran")
t_param = st.sidebar.slider(
    "Parameter sirkulasi bebas t (rentang valid: 0 ≤ t ≤ 50):",
    min_value=-40.0,
    max_value=60.0,
    value=0.0,
    step=0.5,
)

q_simulasi = np.array(
    [50.0 + t_param, 50.0 + t_param, 30.0 + t_param, t_param]
)
valid_fisik = (0.0 <= t_param <= 50.0) and np.all(q_simulasi >= 0)

st.sidebar.markdown("**Vektor Debit $q(t)$:**")
st.sidebar.write(
    pd.DataFrame(
        {
            "Ruas": ["q1 (A→B)", "q2 (B→C)", "q3 (C→D)", "q4 (D→A)"],
            "Debit": np.round(q_simulasi, 2),
        }
    )
)
if valid_fisik:
  st.sidebar.success("Dalam rentang fisik valid (0 ≤ t ≤ 50, semua q ≥ 0).")
else:
  st.sidebar.warning(
      "Di luar rentang [0, 50]: ada debit negatif/arah berbalik atau kapasitas > 100."
  )

# Tampilkan matriks A dan b di bagian atas
c_top1, c_top2 = st.columns([2, 1])
with c_top1:
  st.markdown("**Matriks Koefisien $A$ (4x4):**")
  st.dataframe(
      pd.DataFrame(A, columns=["q1", "q2", "q3", "q4"], index=["A", "B", "C", "D"]),
  )
with c_top2:
  st.markdown("**Vektor Pasokan $b$:**")
  st.dataframe(
      pd.DataFrame(b, columns=["b"], index=["A", "B", "C", "D"]),
  )

# ==========================================
# 7 TAB SESUAI TABEL 1 PANDUAN PORTOFOLIO
# ==========================================
tabs = st.tabs([
    "1. Dependensi & Basis",
    "2. Konsistensi & Null Space",
    "3. Ortogonal & Norma Min",
    "4. Least Squares & Residual",
    "5. Eigen & Diagonalisasi",
    "6. Transformasi Linier",
    "7. LU, SVD & Sparsitas",
])

# --- TAB 1 ---
with tabs[0]:
  st.subheader("1. Dependensi Linier, Rank, Basis Ruang Kolom, dan Dimensi")
  rank_A = A_sym.rank()
  rref_A, pivots_A = A_sym.rref()
  col_basis = A_sym.columnspace()

  c1, c2, c3 = st.columns(3)
  c1.metric("Rank(A)", rank_A)
  c2.metric("Dimensi Col(A)", len(col_basis))
  c3.metric("Jumlah Kolom", A.shape[1])
  if rank_A < A.shape[1]:
    st.info(f"Kolom A **bergantung linier** (rank {rank_A} < {A.shape[1]} kolom).")
  else:
    st.info("Kolom A **bebas linier**.")

  st.markdown("**Bentuk Eselon Baris Tereduksi (RREF) dari $A$:**")
  st.code(sp_sym.pretty(rref_A))
  st.write(f"**Kolom pivot:** {[i + 1 for i in pivots_A]} (kolom ke-4 bebas)")
  st.write("**Relasi kolom:** $a_1 + a_2 + a_3 + a_4 = 0$")
  st.markdown("**Basis ruang kolom Col(A)** (kolom pivot, satu vektor per kolom):")
  st.dataframe(basis_df(col_basis, [f"a{i + 1}" for i in pivots_A], nama_titik))

# --- TAB 2 ---
with tabs[1]:
  st.subheader("2. Konsistensi, Basis Ruang Null, Solusi Umum & Rentang $t$")
  rank_Ab = Ab_sym.rank()
  null_basis = A_sym.nullspace()
  status = "Konsisten" if rank_A == rank_Ab else "Tidak konsisten"
  st.write(f"**Rank(A) = {rank_A}** dan **Rank([A | b]) = {rank_Ab}** → **{status}**.")

  st.latex(
      r"q = \begin{bmatrix} 50 \\ 50 \\ 30 \\ 0 \end{bmatrix} + t \begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}"
  )
  st.markdown("**Basis ruang null N(A):**")
  st.dataframe(basis_df(null_basis, [f"n{i + 1}" for i in range(len(null_basis))], nama_q))
  st.info(
      "**Makna fisik ruang null:** Aliran sirkulasi tertutup searah jarum jam "
      "sebesar $t$ pada keempat pipa tanpa mengubah selisih masuk-keluar di "
      "setiap simpul. Syarat aliran searah ($q_4 = t \\ge 0$) dan batas kapasitas "
      "pipa ($q_1 = 50 + t \\le 100$) menghasilkan rentang valid **$0 \\le t \\le 50$**."
  )

  # Grafik debit terhadap parameter t
  t_grid = np.linspace(0, 50, 100)
  fig, ax = plt.subplots(figsize=(7, 3.5))
  ax.plot(t_grid, 50 + t_grid, label="q1 = 50 + t")
  ax.plot(t_grid, 50 + t_grid, "--", label="q2 = 50 + t")
  ax.plot(t_grid, 30 + t_grid, label="q3 = 30 + t")
  ax.plot(t_grid, t_grid, label="q4 = t")
  ax.axvline(t_param, color="red", linestyle=":", label=f"t terpilih = {t_param}")
  ax.set_xlabel("Parameter t")
  ax.set_ylabel("Debit aliran")
  ax.set_title("Variasi Debit Tiap Pipa pada Rentang 0 ≤ t ≤ 50")
  ax.grid(alpha=0.3)
  ax.legend()
  st.pyplot(fig)

# --- TAB 3 ---
with tabs[2]:
  st.subheader("3. Vektor Tegak Lurus Baris A & Solusi Norma Terkecil")
  n_vec = np.array(null_basis[0], dtype=float).flatten()
  x_min = np.linalg.pinv(A) @ b
  st.write("**Vektor ruang null $n$:**", n_vec)
  st.write("**Hasil kali titik tiap baris $A$ dengan $n$ ($A \\cdot n$):**", A @ n_vec)
  st.write("**Solusi norma minimum $x_{\\min} = A^+ b$:**", np.round(x_min, 4))
  st.metric("Norma Euclidean $\\|x_{\\min}\\|_2$", f"{np.linalg.norm(x_min):.4f}")
  st.caption(
      "Secara fisik, $t = -32.5$ menghasilkan aliran negatif pada $q_3$ dan $q_4$; "
      "untuk aliran satu arah murni digunakan $t = 0 \\Rightarrow q = (50, 50, 30, 0)^T$."
  )

# --- TAB 4 ---
with tabs[3]:
  st.subheader("4. Data Tidak Konsisten, Kuadrat Terkecil & Residual")
  st.write("**Vektor $b'$ yang diubah (pemakaian di D dari -30 menjadi -20):**", b_inc)
  x_ls, _, _, _ = np.linalg.lstsq(A, b_inc, rcond=None)
  res_vec = b_inc - (A @ x_ls)
  st.write("**Solusi kuadrat terkecil norma minimum $x_{LS}$:**", np.round(x_ls, 4))
  st.write("**Vektor residual $r = b' - A x_{LS}$:**", np.round(res_vec, 4))
  st.metric("Norma Residual $\\|r\\|_2$", f"{np.linalg.norm(res_vec):.4f}")
  st.write("**Cek ortogonalitas $A^T r$:**", np.round(A.T @ res_vec, 10))

# --- TAB 5 ---
with tabs[4]:
  st.subheader("5. Nilai Eigen, Vektor Eigen & Diagonalisasi")
  evals, evecs = np.linalg.eig(A)
  def fmt_c(z):
    z = complex(z)
    re, im = round(z.real, 4) + 0.0, round(z.imag, 4) + 0.0
    return f"{re}" if im == 0 else f"{re} {'+' if im > 0 else '-'} {abs(im)}i"

  df_eig = pd.DataFrame(
      {
          "Eigenvalue (λ)": [fmt_c(v) for v in evals],
          "Eigenvector (kolom)": [
              "(" + ", ".join(fmt_c(z) for z in evecs[:, i]) + ")" for i in range(4)
          ],
      }
  )
  st.dataframe(df_eig)
  st.caption(
      "Hasil analitis: λ = 0, 2, 1+i, 1−i. Vektor eigen dari NumPy sudah dinormalkan "
      "(panjang 1), jadi skalanya berbeda dari (1, 1, 1, 1) dkk. di laporan."
  )
  D = np.diag(evals)
  P_inv = np.linalg.inv(evecs)
  st.write(
      "**Verifikasi rekonstruksi $P D P^{-1} \\approx A$:**",
      np.allclose(evecs @ D @ P_inv, A),
  )

# --- TAB 6 ---
with tabs[5]:
  st.subheader("6. Transformasi Linier $T(q) = Aq$ & Teorema Rank-Nullity")
  st.write(
      f"**Rank(T) + Nullity(T) = {rank_A} + {len(null_basis)} = {rank_A + len(null_basis)}**"
  )
  st.latex(r"\text{Dimensi ruang asal } \mathbb{R}^4 = 4")
  st.markdown("**Kernel $T = N(A)$** (basis, satu vektor per kolom):")
  st.dataframe(basis_df(null_basis, [f"n{i + 1}" for i in range(len(null_basis))], nama_q))
  st.markdown(
      "**Range $T = Col(A)$** (basis): semua $y$ dengan $y_1+y_2+y_3+y_4 = 0$"
  )
  st.dataframe(basis_df(col_basis, [f"a{i + 1}" for i in pivots_A], nama_titik))
  st.write(f"**Jumlah $b$ = {b.sum():.1f}** → $b$ berada di Range $T$ (sistem konsisten).")
  st.write("**$T(1, 1, 1, 1)$:**", A @ np.ones(4))
  st.write("**$T(50, 50, 30, 0)$:**", A @ np.array([50.0, 50.0, 30.0, 0.0]))
# --- TAB 7 ---
with tabs[6]:
  st.subheader("7. Dekomposisi LU, Nilai Singular, Pseudoinvers & Sparsitas")
  P_lu, L_lu, U_lu = la.lu(A)
  c_lu1, c_lu2 = st.columns(2)
  with c_lu1:
    st.markdown("**Matriks $L$:**")
    st.dataframe(pd.DataFrame(np.round(L_lu, 4)))
  with c_lu2:
    st.markdown("**Matriks $U$ (perhatikan $U_{4,4} = 0$ sebagai pivot nol):**")
    st.dataframe(pd.DataFrame(np.round(U_lu, 4)))

  _, S_svd, _ = np.linalg.svd(A)
  st.write("**Nilai singular $\\sigma$:**", np.round(S_svd, 4))
  st.markdown("**Pseudoinvers $A^+$:**")
  st.dataframe(pd.DataFrame(np.round(np.linalg.pinv(A), 4)))

  nnz = int(np.count_nonzero(A))
  A_csr = sp.csr_matrix(A)
  csr_bytes = A_csr.data.nbytes + A_csr.indices.nbytes + A_csr.indptr.nbytes
  st.info(
      f"Elemen tak nol (NNZ): **{nnz}/16** (kepadatan 50%) | "
      f"Memori Dense: **{A.nbytes} byte** | Memori CSR: **{csr_bytes} byte**."
  )
  nnz_L = int(np.count_nonzero(np.tril(L_lu, -1)))
  nnz_U = int(np.count_nonzero(U_lu))
  pola_lu = (np.tril(L_lu, -1) != 0) | (U_lu != 0)
  fill_baru = int(np.sum(pola_lu & (A == 0)))
  jadi_nol = int(np.sum((A != 0) & ~pola_lu))
  st.info(
      f"LU: entri tak nol L (di bawah diagonal) = {nnz_L}, U = {nnz_U}, total {nnz_L + nnz_U} "
      f"dibanding A = {nnz}. Fill-in: {fill_baru} entri baru, {jadi_nol} entri A menjadi 0 "
      f"(bersih {nnz_L + nnz_U - nnz:+d})."
  )
