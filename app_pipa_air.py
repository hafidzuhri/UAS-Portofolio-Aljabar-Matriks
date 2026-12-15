import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

st.set_page_config(page_title="Dashboard SPL Aliran Air Pipa (4x4)", layout="wide")

st.title("Dashboard Solusi SPL: Aliran Air pada Jaringan Pipa Cincin (4x4)")
st.markdown(
    "Pemodelan keseimbangan aliran air pada titik **A, B, C, D** dengan debit pipa "
    "$q_1$ (A→B), $q_2$ (B→C), $q_3$ (C→D), dan $q_4$ (D→A). "
    "Dashboard ini menampilkan **hasil akhir** tiap tugas untuk memeriksa pengerjaan manual di laporan."
)


# Data
A = np.array([[1, 0, 0, -1], [-1, 1, 0, 0], [0, -1, 1, 0], [0, 0, -1, 1]], dtype=float)
b = np.array([50.0, 0.0, -20.0, -30.0])
b_inc = np.array([50.0, 0.0, -20.0, -20.0])  # data D diubah: -30 -> -20
titik = ["A", "B", "C", "D"]
nama_q = ["q1", "q2", "q3", "q4"]



# Fungsi Bantu
def f_num(x):
  x = float(x)
  if abs(x - round(x)) < 1e-9:
    return str(int(round(x)))
  return f"{x:.4f}".rstrip("0").rstrip(".")


def f_cplx(z):
  z = complex(z)
  re, im = round(z.real, 6) + 0.0, round(z.imag, 6) + 0.0
  if im == 0:
    return f_num(re)
  teks = ("" if abs(im) == 1 else f_num(abs(im))) + "i"
  if re == 0:
    return ("-" if im < 0 else "") + teks
  return f"{f_num(re)}{'-' if im < 0 else '+'}{teks}"


def tabel(M, kolom=None, index=None, cplx=False):
  fmt = f_cplx if cplx else f_num
  M = np.atleast_2d(np.array(M))
  return pd.DataFrame([[fmt(v) for v in r] for r in M], columns=kolom, index=index)


def vek(v):
  return "(" + ", ".join(f_num(x) for x in v) + ")"


def lu_tanpa_pivot(M):
  L, U = np.eye(len(M)), M.astype(float).copy()
  for k in range(len(M) - 1):
    if abs(U[k, k]) < 1e-12:
      continue
    for i in range(k + 1, len(M)):
      L[i, k] = U[i, k] / U[k, k]
      U[i, :] -= L[i, k] * U[k, :]
  return L, U


def rref_aug(rhs):
  """OBE pada [A | rhs]: B2+B1, B3+B2, B4+B3 (sama seperti di kertas)."""
  M = np.hstack([A, rhs.reshape(-1, 1)])
  for i in (1, 2, 3):
    M[i] = M[i] + M[i - 1]
  return M


rank_A = int(np.linalg.matrix_rank(A))
rank_Ab = int(np.linalg.matrix_rank(np.hstack([A, b.reshape(-1, 1)])))
nullitas = 4 - rank_A
n_vec = np.ones(4)


# Sidebar
st.sidebar.header("Kontrol Simulasi Aliran")
t_param = st.sidebar.slider(
    "Parameter sirkulasi bebas t (rentang valid: 0 ≤ t ≤ 50):",
    min_value=-40.0, max_value=60.0, value=0.0, step=0.5,
)
q_sim = np.array([50 + t_param, 50 + t_param, 30 + t_param, t_param])
st.sidebar.markdown("**Debit $q(t) = (50,50,30,0) + t\\,(1,1,1,1)$:**")
st.sidebar.dataframe(
    pd.DataFrame({"Ruas": ["q1 (A→B)", "q2 (B→C)", "q3 (C→D)", "q4 (D→A)"],
                  "Debit": [f_num(v) for v in q_sim]}),
    hide_index=True,
)
st.sidebar.caption(f"Cek $A\\,q(t) = b$: {'benar' if np.allclose(A @ q_sim, b) else 'salah'}")
if 0 <= t_param <= 50:
  st.sidebar.success("Dalam rentang fisik valid (0 ≤ t ≤ 50, semua q ≥ 0).")
else:
  st.sidebar.warning("Di luar rentang [0, 50]: ada debit negatif (arah berbalik) atau q1 melebihi kapasitas 100.")

c_top1, c_top2 = st.columns([2, 1])
with c_top1:
  st.markdown("**Matriks koefisien $A$ (4x4):**")
  st.dataframe(tabel(A, nama_q, titik))
with c_top2:
  st.markdown("**Vektor pasokan $b$:**")
  st.dataframe(tabel(b.reshape(-1, 1), ["b"], titik))

tabs = st.tabs([
    "1. Dependensi & Basis", "2. Konsistensi & Null Space", "3. Ortogonal & Norma Min",
    "4. Least Squares & Residual", "5. Eigen & Diagonalisasi", "6. Transformasi Linier",
    "7. LU, SVD & Sparsitas",
])


# Tab 1
with tabs[0]:
  st.subheader("1. Dependensi Linier, Rank, Basis Ruang Kolom, dan Dimensi")
  R = rref_aug(b)
  piv = [int(np.nonzero(np.abs(r[:4]) > 1e-9)[0][0]) for r in R if np.any(np.abs(r[:4]) > 1e-9)]
  c1, c2, c3 = st.columns(3)
  c1.metric("Rank(A)", rank_A)
  c2.metric("Dimensi ruang kolom", rank_A)
  c3.metric("Jumlah kolom", 4)
  st.info(f"Kolom A **bergantung linier** (rank {rank_A} < 4 kolom). Kolom pivot: "
          f"{[i + 1 for i in piv]}; kolom $q_4$ tanpa pivot.")
  st.markdown("**Bentuk eselon baris tereduksi $[A \\mid b]$:**")
  st.dataframe(tabel(R, nama_q + ["b"], titik))
  st.write("**Relasi kolom:** $q_1 + q_2 + q_3 + q_4 = 0$ (cek:",
           vek(A.sum(axis=1)), ")")
  st.markdown("**Basis ruang kolom** $\\{q_1, q_2, q_3\\}$ (kolom pivot):")
  st.dataframe(tabel(A[:, piv], [f"q{i + 1}" for i in piv], titik))


# Tab 2
with tabs[1]:
  st.subheader("2. Konsistensi, Basis Ruang Null, Solusi Umum & Rentang $t$")
  st.write(f"**Rank(A) = {rank_A}**, **Rank([A | b]) = {rank_Ab}** → "
           f"**{'KONSISTEN' if rank_A == rank_Ab else 'TIDAK KONSISTEN'}**.")
  st.markdown("**Basis ruang null N(A):**")
  st.dataframe(tabel(n_vec.reshape(-1, 1), ["n1"], nama_q))
  st.latex(r"q = \begin{bmatrix} 50 \\ 50 \\ 30 \\ 0 \end{bmatrix} + t \begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}")
  st.info("**Makna fisik:** air berputar di cincin dengan debit sama $t$ di keempat pipa; "
          "selisih masuk–keluar tiap titik tidak berubah.")
  st.success("**Rentang $t$ yang masuk akal:** $q_4 = t \\ge 0$ dan $q_1 = 50 + t \\le 100$ "
             "(kapasitas 100 L/menit) → **$0 \\le t \\le 50$**.")


# Tab 3
with tabs[2]:
  st.subheader("3. Vektor Tegak Lurus Baris A & Solusi Norma Terkecil")
  st.write("**Vektor tegak lurus semua baris $A$:** $n = (1,1,1,1)$. "
           "Hasil kali titik tiap baris dengan $n$:", vek(A @ n_vec))
  t_min = -(50 + 50 + 30) / 4
  x_min = np.array([50 + t_min, 50 + t_min, 30 + t_min, t_min])
  norma = float(np.linalg.norm(x_min))
  st.write(f"**Syarat $x \\cdot n = 0$:** $130 + 4t = 0$ → $t = {f_num(t_min)}$.")
  st.write("**Solusi norma minimum $x_{\\min}$:**", vek(x_min))
  st.metric("Norma $\\|x_{\\min}\\|_2 = \\sqrt{1675}$", f"{norma:.4f}")
  st.write("**Cek $A x_{\\min} = b$:**", bool(np.allclose(A @ x_min, b)),
           "| **sama dengan $A^+ b$ (NumPy):**", bool(np.allclose(np.linalg.pinv(A) @ b, x_min)))
  st.caption("Solusi ini punya $q_3, q_4 < 0$ (aliran berbalik), sehingga secara fisik dipakai "
             "$t = 0$ → $q = (50, 50, 30, 0)^T$.")


# Tab 4
with tabs[3]:
  st.subheader("4. Data Tidak Konsisten, Kuadrat Terkecil & Residual")
  rank_inc = int(np.linalg.matrix_rank(np.hstack([A, b_inc.reshape(-1, 1)])))
  st.write(f"**Data diubah:** pemakaian di D dari −30 menjadi −20 → $b' = $ {vek(b_inc)} "
           f"(jumlah = {f_num(b_inc.sum())} ≠ 0).")
  st.write(f"Rank(A) = {rank_A}, Rank([A | b']) = {rank_inc} → **tidak konsisten**.")
  c4a, c4b = st.columns([3, 1])
  with c4a:
    st.markdown("**$A^T A$:**")
    st.dataframe(tabel(A.T @ A, nama_q, nama_q))
  with c4b:
    st.markdown("**$A^T b'$:**")
    st.dataframe(tabel((A.T @ b_inc).reshape(-1, 1), ["Aᵀb'"], nama_q))
  x_ls = np.linalg.lstsq(A, b_inc, rcond=None)[0]
  r = b_inc - A @ x_ls
  st.latex(r"x_{LS}(s) = \begin{bmatrix} 47{,}5 \\ 45 \\ 22{,}5 \\ 0 \end{bmatrix} + s \begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}")
  st.write("**$x_{LS}$ norma minimum ($s = -28{,}75$):**", vek(x_ls))
  st.write("**$A x_{LS}$:**", vek(A @ x_ls))
  st.write("**Residual $r = b' - A x_{LS}$:**", vek(r))
  st.metric("Norma residual $\\|r\\|_2$", f"{np.linalg.norm(r):.4f}")
  st.write("**Cek $A^T r = 0$:**", vek(A.T @ r))


# Tab 5
with tabs[4]:
  st.subheader("5. Nilai Eigen, Vektor Eigen & Diagonalisasi")
  st.latex(r"\det(\lambda I - A) = (\lambda-1)^4 - 1 = 0 \;\Rightarrow\; \lambda = 2,\; 0,\; 1+i,\; 1-i")
  lam = np.array([2, 0, 1 + 1j, 1 - 1j], dtype=complex)
  P = np.array([[-1, 1, 1j, -1j], [1, 1, -1, -1], [-1, 1, -1j, 1j], [1, 1, 1, 1]], dtype=complex)
  ok = [np.linalg.norm(A @ P[:, k] - lam[k] * P[:, k]) < 1e-9 for k in range(4)]
  st.dataframe(pd.DataFrame({
      "Nilai eigen λ": [f_cplx(v) for v in lam],
      "Vektor eigen v": ["(" + ", ".join(f_cplx(z) for z in P[:, k]) + ")" for k in range(4)],
      "Cek A·v = λ·v": ["benar" if o else "salah" for o in ok],
  }, index=["λ₁, v₁", "λ₂, v₂", "λ₃, v₃", "λ₄, v₄"]))
  P_inv = np.linalg.inv(P)
  c5a, c5b, c5c = st.columns(3)
  with c5a:
    st.markdown("**$P = [v_1\\,v_2\\,v_3\\,v_4]$:**")
    st.dataframe(tabel(P, ["v1", "v2", "v3", "v4"], titik, cplx=True))
  with c5b:
    st.markdown("**$4\\,P^{-1}$** ($P^{-1} = \\tfrac14 \\times$ tabel):")
    st.dataframe(tabel(4 * P_inv, nama_q, ["v1", "v2", "v3", "v4"], cplx=True))
  with c5c:
    st.markdown("**$D = P^{-1} A P$:**")
    st.dataframe(tabel(P_inv @ A @ P, ["λ₁", "λ₂", "λ₃", "λ₄"], titik, cplx=True))
  st.write("**Verifikasi $P^{-1}AP = D = \\text{diag}(2, 0, 1+i, 1-i)$:**",
           bool(np.allclose(P_inv @ A @ P, np.diag(lam))))
  st.caption("Vektor eigen diambil dengan $x_4 = 1$ (tidak dinormalkan), sama seperti di laporan.")


# Tab 6
with tabs[5]:
  st.subheader("6. Transformasi Linier $T(q) = Aq$ & Teorema Rank-Nullity")
  st.latex(r"T(q) = \begin{bmatrix} q_1 - q_4 \\ -q_1 + q_2 \\ -q_2 + q_3 \\ -q_3 + q_4 \end{bmatrix}")
  st.markdown("**Kernel** $= \\text{Span}\\{(1,1,1,1)\\}$, nullity = " + str(nullitas))
  st.markdown("**Range** $= \\text{Span}\\{a_1, a_2, a_3\\} = \\{\\,y : y_1+y_2+y_3+y_4 = 0\\,\\}$. Basis:")
  st.dataframe(tabel(A[:, :3], ["a1", "a2", "a3"], titik))
  st.latex(rf"\text{{Rank}} + \text{{Nullity}} = {rank_A} + {nullitas} = {rank_A + nullitas} = n = 4")
  st.write(f"**$T(1,1,1,1)$ =** {vek(A @ n_vec)} (anggota kernel). "
           f"**$T(50,50,30,0)$ =** {vek(A @ np.array([50.0, 50.0, 30.0, 0.0]))} = $b$. "
           f"**Jumlah $b$ =** {f_num(b.sum())} → $b$ di Range $T$.")


# Tab 7
with tabs[6]:
  st.subheader("7. Dekomposisi LU, Nilai Singular, Pseudoinvers & Sparsitas")
  L_lu, U_lu = lu_tanpa_pivot(A)
  c7a, c7b = st.columns(2)
  with c7a:
    st.markdown("**$L$:**")
    st.dataframe(tabel(L_lu))
  with c7b:
    st.markdown("**$U$:**")
    st.dataframe(tabel(U_lu))
  pv = np.diag(U_lu)
  st.write("**Pivot $U$:** " + ", ".join(f_num(p) for p in pv)
           + f" → **pivot nol di $u_{{44}}$**, $\\det(A) = {f_num(np.prod(pv))}$. "
           + "Cek $A = LU$: " + str(bool(np.allclose(L_lu @ U_lu, A))))

  eig_AtA = np.sort(np.linalg.eigvalsh(A.T @ A))[::-1]
  sigma = np.sqrt(np.clip(eig_AtA, 0, None))
  st.markdown("**Nilai singular** $\\sigma = \\sqrt{\\lambda(A^TA)}$ (akar nilai eigen $A^TA$, bukan nilai eigen $A$):")
  st.dataframe(pd.DataFrame({
      "λ(AᵀA)": [f_num(v) for v in eig_AtA],
      "σ (bentuk akar)": ["2", "√2", "√2", "0"],
      "σ (desimal)": [f"{s:.4f}" for s in sigma],
  }, index=["σ₁", "σ₂", "σ₃", "σ₄"]))
  mod_lam = np.sort(np.abs(lam))[::-1]
  st.caption("Nilai singular sama dengan |λ| dari tab 5 ($|1\\pm i| = \\sqrt{2}$) karena $A$ matriks normal "
             f"($AA^T = A^TA$: {bool(np.allclose(A @ A.T, A.T @ A))}; cek |λ| = σ: {bool(np.allclose(mod_lam, sigma))}).")

  A_plus = np.linalg.pinv(A)
  st.markdown("**$8\\,A^+$** ($A^+ = \\tfrac18 \\times$ tabel):")
  st.dataframe(tabel(8 * A_plus, nama_q, titik))
  st.write("**$A^+ b$ =**", vek(A_plus @ b), "(sama dengan $x_{\\min}$ tab 3)")

  nnz = int(np.count_nonzero(A))
  csr = sp.csr_matrix(A)
  csr_bytes = csr.data.nbytes + csr.indices.nbytes + csr.indptr.nbytes
  st.info(f"**Sparsitas:** elemen nol {A.size - nnz}/{A.size} = {100 * (A.size - nnz) / A.size:.0f}% | "
          f"memori penuh **{A.size * 8} byte** | CSR **{csr_bytes} byte** "
          f"(hemat {A.size * 8 - csr_bytes} byte).")
  nL, nU = int(np.count_nonzero(np.tril(L_lu, -1))), int(np.count_nonzero(U_lu))
  pola = (np.tril(L_lu, -1) != 0) | (U_lu != 0)
  st.info(f"**Setelah LU:** tak nol $L$ = {nL}, $U$ = {nU}, total {nL + nU} dibanding $A$ = {nnz}. "
          f"Fill-in: {int(np.sum(pola & (A == 0)))} entri baru, "
          f"{int(np.sum((A != 0) & ~pola))} entri $A$ menjadi 0 (bersih {nL + nU - nnz:+d}).")
