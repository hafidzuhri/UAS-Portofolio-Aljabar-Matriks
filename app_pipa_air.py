import numpy as np
import pandas as pd
import scipy.sparse as sp
import streamlit as st

st.set_page_config(
    page_title="Dashboard SPL Aliran Air Pipa (4x4)",
    layout="wide",
)

st.title("Dashboard Solusi SPL: Aliran Air pada Jaringan Pipa Cincin (4x4)")
st.markdown(
    "Pemodelan keseimbangan aliran air pada titik **A, B, C, D** dengan debit "
    "pipa $q_1$ (A→B), $q_2$ (B→C), $q_3$ (C→D), dan $q_4$ (D→A). "
    "Setiap tab mengikuti langkah pengerjaan manual di laporan, lalu hasilnya "
    "dicocokkan dengan hitungan NumPy."
)

# ==========================================
# DATA STUDI KASUS
# ==========================================
A = np.array(
    [
        [1.0, 0.0, 0.0, -1.0],  # Titik A:  q1 - q4 = 50
        [-1.0, 1.0, 0.0, 0.0],  # Titik B: -q1 + q2 = 0
        [0.0, -1.0, 1.0, 0.0],  # Titik C: -q2 + q3 = -20
        [0.0, 0.0, -1.0, 1.0],  # Titik D: -q3 + q4 = -30
    ]
)
b = np.array([50.0, 0.0, -20.0, -30.0])
b_inc = np.array([50.0, 0.0, -20.0, -20.0])  # data D diubah: -30 -> -20

nama_titik = ["A", "B", "C", "D"]
nama_q = ["q1", "q2", "q3", "q4"]
n_vec = np.ones(4)  # basis ruang null (1,1,1,1)


# ==========================================
# FUNGSI BANTU
# ==========================================
def f_num(x):
  """Tampilkan angka tanpa '.0' yang tidak perlu."""
  x = float(x)
  if abs(x - round(x)) < 1e-9:
    return str(int(round(x)))
  return f"{x:.4f}".rstrip("0").rstrip(".")


def f_cplx(z):
  """Tampilkan bilangan kompleks seperti di kertas: 1+i, -i, 1-i, 2."""
  z = complex(z)
  re, im = round(z.real, 6) + 0.0, round(z.imag, 6) + 0.0
  if im == 0:
    return f_num(re)
  im_txt = "" if abs(im) == 1 else f_num(abs(im))
  im_txt = f"{im_txt}i"
  if re == 0:
    return ("-" if im < 0 else "") + im_txt
  return f"{f_num(re)}{'-' if im < 0 else '+'}{im_txt}"


def tabel(M, kolom=None, index=None, cplx=False):
  """Matriks -> tabel teks rapi (tanpa 0.0 / 1.0)."""
  M = np.atleast_2d(np.array(M))
  fmt = f_cplx if cplx else f_num
  data = [[fmt(v) for v in row] for row in M]
  return pd.DataFrame(data, columns=kolom, index=index)


def tampil_vektor(v):
  return "(" + ", ".join(f_num(x) for x in v) + ")"


def lu_tanpa_pivot(M):
  """LU Doolittle tanpa pertukaran baris (sama seperti pengerjaan manual)."""
  n = M.shape[0]
  L, U = np.eye(n), M.astype(float).copy()
  for k in range(n - 1):
    if abs(U[k, k]) < 1e-12:
      continue
    for i in range(k + 1, n):
      L[i, k] = U[i, k] / U[k, k]
      U[i, :] -= L[i, k] * U[k, :]
  return L, U


def langkah_obe(rhs):
  """OBE pada [A | rhs]: B2+B1, B3+B2, B4+B3 (sama seperti di kertas)."""
  M = np.hstack([A, rhs.reshape(-1, 1)])
  hasil = [("Matriks awal [A | b]", M.copy())]
  for baris, label in [(1, "B2 + B1"), (2, "B3 + B2"), (3, "B4 + B3")]:
    M[baris] = M[baris] + M[baris - 1]
    hasil.append((f"Setelah {label}", M.copy()))
  return hasil


kol_aug = nama_q + ["b"]

rank_A = int(np.linalg.matrix_rank(A))
rank_Ab = int(np.linalg.matrix_rank(np.hstack([A, b.reshape(-1, 1)])))
nullitas = A.shape[1] - rank_A

# ==========================================
# SIDEBAR: PARAMETER t
# ==========================================
st.sidebar.header("Kontrol Simulasi Aliran")
t_param = st.sidebar.slider(
    "Parameter sirkulasi bebas t (rentang valid: 0 ≤ t ≤ 50):",
    min_value=-40.0,
    max_value=60.0,
    value=0.0,
    step=0.5,
)

q_simulasi = np.array([50.0 + t_param, 50.0 + t_param, 30.0 + t_param, t_param])
valid_fisik = (0.0 <= t_param <= 50.0) and np.all(q_simulasi >= 0)

st.sidebar.markdown("**Vektor debit $q(t) = (50,50,30,0) + t\\,(1,1,1,1)$:**")
st.sidebar.dataframe(
    pd.DataFrame(
        {
            "Ruas": ["q1 (A→B)", "q2 (B→C)", "q3 (C→D)", "q4 (D→A)"],
            "Debit": [f_num(v) for v in q_simulasi],
        }
    ),
    hide_index=True,
)
st.sidebar.caption(
    f"Cek $A\\,q(t) = b$: {'benar' if np.allclose(A @ q_simulasi, b) else 'salah'}"
)
if valid_fisik:
  st.sidebar.success("Dalam rentang fisik valid (0 ≤ t ≤ 50, semua q ≥ 0).")
else:
  st.sidebar.warning(
      "Di luar rentang [0, 50]: ada debit negatif (arah berbalik) atau debit q1 melebihi kapasitas 100."
  )

# Matriks A dan b di bagian atas
c_top1, c_top2 = st.columns([2, 1])
with c_top1:
  st.markdown("**Matriks koefisien $A$ (4x4):**")
  st.dataframe(tabel(A, nama_q, nama_titik))
with c_top2:
  st.markdown("**Vektor pasokan $b$:**")
  st.dataframe(tabel(b.reshape(-1, 1), ["b"], nama_titik))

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

# ------------------------------------------
# TAB 1
# ------------------------------------------
with tabs[0]:
  st.subheader("1. Dependensi Linier, Rank, Basis Ruang Kolom, dan Dimensi")
  langkah = langkah_obe(b)
  rref_Ab = langkah[-1][1]
  piv_kol = [int(np.nonzero(np.abs(r[:4]) > 1e-9)[0][0]) for r in rref_Ab if np.any(np.abs(r[:4]) > 1e-9)]

  c1, c2, c3 = st.columns(3)
  c1.metric("Rank(A)", rank_A)
  c2.metric("Dimensi ruang kolom", rank_A)
  c3.metric("Jumlah kolom", A.shape[1])
  if rank_A < A.shape[1]:
    st.info(
        f"Kolom A **bergantung linier**: rank {rank_A} lebih kecil dari jumlah kolom "
        f"{A.shape[1]}, jadi ada 1 kolom yang tidak punya pivot."
    )

  st.markdown("**Langkah OBE pada $[A \\mid b]$** (sama dengan pengerjaan manual):")
  for judul, M in langkah:
    with st.expander(judul, expanded=(judul.startswith("Setelah B4"))):
      st.dataframe(tabel(M, kol_aug, nama_titik))
  st.write(
      f"**Kolom pivot:** {[i + 1 for i in piv_kol]} (kolom $q_1, q_2, q_3$). "
      "Kolom $q_4$ tidak punya pivot → variabel bebas → kolom A bergantung linier."
  )

  st.markdown("**Relasi kolom** (jumlah keempat kolom A adalah vektor nol):")
  st.latex(
      r"q_1+q_2+q_3+q_4="
      r"\begin{bmatrix}1\\-1\\0\\0\end{bmatrix}+"
      r"\begin{bmatrix}0\\1\\-1\\0\end{bmatrix}+"
      r"\begin{bmatrix}0\\0\\1\\-1\end{bmatrix}+"
      r"\begin{bmatrix}-1\\0\\0\\1\end{bmatrix}="
      r"\begin{bmatrix}0\\0\\0\\0\end{bmatrix}"
  )
  st.caption(
      "Di sini $q_1 \\dots q_4$ berarti kolom ke-1 sampai ke-4 dari $A$ "
      "(sesuai pemberian nama pada kertas)."
  )
  st.markdown(
      f"**Rank(A) = banyak pivot = {rank_A}**, "
      f"**dimensi ruang kolom = {rank_A}**."
  )
  st.markdown("**Basis ruang kolom Col(A)** = kolom pivot $\\{q_1, q_2, q_3\\}$:")
  st.dataframe(tabel(A[:, piv_kol], [f"q{i + 1}" for i in piv_kol], nama_titik))

# ------------------------------------------
# TAB 2
# ------------------------------------------
with tabs[1]:
  st.subheader("2. Konsistensi, Basis Ruang Null, Solusi Umum & Rentang $t$")
  status = "KONSISTEN" if rank_A == rank_Ab else "TIDAK KONSISTEN"
  st.write(
      f"**Syarat konsistensi:** Rank(A) = Rank([A | b]).  "
      f"Hasil: {rank_A} = {rank_Ab} → **{status}**."
  )
  st.markdown("**Bentuk akhir OBE $[A \\mid b]$** (baris ke-4 semuanya nol, jadi tidak ada kontradiksi):")
  st.dataframe(tabel(rref_Ab, kol_aug, nama_titik))

  st.markdown(
      "**Parameter bebas:** $q_4$, dimisalkan $t$. Dari baris 1–3: "
      "$q_1 = q_4 + 50,\\; q_2 = q_4 + 50,\\; q_3 = q_4 + 30$."
  )
  st.markdown("**Basis ruang null N(A)** (dari $A\\,n = 0$ → $q_1=q_2=q_3=q_4=t$):")
  st.dataframe(tabel(n_vec.reshape(-1, 1), ["n1"], nama_q))
  st.markdown("**Solusi umum:**")
  st.latex(
      r"q = \begin{bmatrix} 50 \\ 50 \\ 30 \\ 0 \end{bmatrix} + t \begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}"
  )
  st.info(
      "**Makna fisik ruang null:** air berputar mengelilingi cincin dengan debit sama "
      "($t$) di keempat pipa. Selisih masuk–keluar di setiap titik tidak berubah, "
      "jadi pasokan dan pemakaian tetap terpenuhi."
  )
  st.success(
      "**Rentang $t$ yang masuk akal:** $q_4 = t \\ge 0$ (tidak ada aliran negatif) dan "
      "$q_1 = 50 + t \\le 100$ (kapasitas pipa 100 L/menit) → **$0 \\le t \\le 50$**."
  )

# ------------------------------------------
# TAB 3
# ------------------------------------------
with tabs[2]:
  st.subheader("3. Vektor Tegak Lurus Baris A & Solusi Norma Terkecil")
  st.markdown(
      "**a) Vektor tegak lurus semua baris $A$.** Vektor yang tegak lurus semua baris $A$ "
      "adalah vektor ruang null: $n = (1,1,1,1)^T$. Buktinya, hasil kali titik tiap baris dengan $n$ sama dengan 0:"
  )
  bukti = []
  for i, nm in enumerate(nama_titik):
    suku = " + ".join(f"({f_num(a)})(1)" for a in A[i])
    bukti.append({"Baris": f"B{i + 1} (titik {nm})", "Perkalian": suku, "Hasil": f_num(A[i] @ n_vec)})
  st.dataframe(pd.DataFrame(bukti), hide_index=True)

  st.markdown(
      "**b) Solusi norma terkecil.** Solusi umum: $x = (50+t,\\; 50+t,\\; 30+t,\\; t)$. "
      "Solusi dengan norma terkecil harus tegak lurus terhadap ruang null, yaitu $x \\cdot n = 0$:"
  )
  jml_konst = 50 + 50 + 30 + 0
  t_min = -jml_konst / 4
  st.latex(
      r"(50+t)+(50+t)+(30+t)+t = 0 \;\Rightarrow\; 130 + 4t = 0 \;\Rightarrow\; "
      rf"t = \frac{{-130}}{{4}} = {f_num(t_min).replace('.', '{,}')}"
  )
  x_min = np.array([50 + t_min, 50 + t_min, 30 + t_min, t_min])
  st.markdown("**Masukkan nilai $t$:**")
  st.dataframe(
      pd.DataFrame(
          {
              "Debit": nama_q,
              "Perhitungan": [
                  f"50 + ({f_num(t_min)})", f"50 + ({f_num(t_min)})",
                  f"30 + ({f_num(t_min)})", f"{f_num(t_min)}",
              ],
              "Nilai": [f_num(v) for v in x_min],
          }
      ),
      hide_index=True,
  )
  kuadrat = x_min ** 2
  norma = float(np.sqrt(kuadrat.sum()))
  st.write(
      f"**Panjang norma:** $\\|x_{{\\min}}\\| = \\sqrt{{{' + '.join(f_num(k) for k in kuadrat)}}}"
      f" = \\sqrt{{{f_num(kuadrat.sum())}}} \\approx {norma:.2f}$"
  )
  st.metric("Norma Euclidean $\\|x_{\\min}\\|_2$", f"{norma:.4f}")
  st.write(
      "**Cek hasil:** $A x_{\\min} = $", tampil_vektor(A @ x_min),
      "→ sama dengan $b$:", bool(np.allclose(A @ x_min, b)),
  )
  st.write(
      "**Cek dengan pseudoinvers NumPy** ($A^+ b$):",
      tampil_vektor(np.linalg.pinv(A) @ b),
      "→ sama:", bool(np.allclose(np.linalg.pinv(A) @ b, x_min)),
  )
  st.caption(
      "Solusi ini punya $q_3 < 0$ dan $q_4 < 0$ (air mengalir berbalik arah), sehingga secara fisik "
      "dipakai $t = 0$, yaitu $q = (50, 50, 30, 0)^T$. Solusi norma minimum hanya "
      "yang paling 'hemat' secara matematis."
  )

# ------------------------------------------
# TAB 4
# ------------------------------------------
with tabs[3]:
  st.subheader("4. Data Tidak Konsisten, Kuadrat Terkecil & Residual")
  st.write(
      "**Data diubah:** pemakaian di D dari $-30$ menjadi $-20$, sehingga "
      f"$b' = $ {tampil_vektor(b_inc)}. Jumlah $b'$ = **{f_num(b_inc.sum())}** (bukan 0)."
  )
  langkah_inc = langkah_obe(b_inc)
  rank_Ab_inc = int(np.linalg.matrix_rank(np.hstack([A, b_inc.reshape(-1, 1)])))
  st.markdown("**Cek konsistensi:** bentuk akhir OBE $[A \\mid b']$:")
  st.dataframe(tabel(langkah_inc[-1][1], nama_q + ["b'"], nama_titik))
  st.write(
      f"Rank(A) = {rank_A}, Rank([A | b']) = {rank_Ab_inc} → **tidak konsisten** "
      "(baris ke-4: 0 = 10, mustahil). Karena itu dicari solusi kuadrat terkecil dari "
      "$A^T A\\,x = A^T b'$."
  )

  AtA = A.T @ A
  Atb = A.T @ b_inc
  c4a, c4b = st.columns([3, 1])
  with c4a:
    st.markdown("**$A^T A$:**")
    st.dataframe(tabel(AtA, nama_q, nama_q))
  with c4b:
    st.markdown("**$A^T b'$:**")
    st.dataframe(tabel(Atb.reshape(-1, 1), ["Aᵀb'"], nama_q))

  st.markdown("**Persamaan normal $A^T A\\,x = A^T b'$ (rank = 3, jadi ada 1 parameter bebas $s = q_4$):**")
  st.latex(
      r"\begin{aligned}"
      r"2q_1 - q_2 - q_4 &= 50\\ -q_1 + 2q_2 - q_3 &= 20\\"
      r"-q_2 + 2q_3 - q_4 &= 0\\ -q_1 - q_3 + 2q_4 &= -70"
      r"\end{aligned}"
  )
  # solusi khusus dengan q4 = 0
  x_khusus = np.append(np.linalg.lstsq(A[:, :3], b_inc, rcond=None)[0], 0.0)
  st.markdown("**Solusi umum kuadrat terkecil:**")
  st.latex(
      rf"x(s) = \begin{{bmatrix}} {f_num(x_khusus[0])} \\ {f_num(x_khusus[1])} \\ {f_num(x_khusus[2])} \\ 0 \end{{bmatrix}}"
      r" + s \begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}"
  )
  s_min = -x_khusus.sum() / 4
  st.write(
      "Norma minimum: syaratnya $x(s) \\cdot (1,1,1,1) = 0$ → "
      f"${f_num(x_khusus.sum())} + 4s = 0$ → $s = {f_num(s_min)}$."
  )
  x_ls = x_khusus + s_min * n_vec
  Ax_ls = A @ x_ls
  res_vec = b_inc - Ax_ls
  st.write("**Solusi kuadrat terkecil $x_{LS}$:**", tampil_vektor(x_ls))
  st.write("**$A\\,x_{LS}$:**", tampil_vektor(Ax_ls))
  st.write("**Residual $r = b' - A x_{LS}$:**", tampil_vektor(res_vec))
  st.metric("Norma residual $\\|r\\|_2$", f"{np.linalg.norm(res_vec):.4f}")
  st.write(
      "**Cek ortogonalitas** $A^T r = 0$ (residual tegak lurus ruang kolom $A$):",
      tampil_vektor(A.T @ res_vec),
  )
  st.write(
      "**Cek dengan `np.linalg.lstsq`:**",
      bool(np.allclose(x_ls, np.linalg.lstsq(A, b_inc, rcond=None)[0])),
  )

# ------------------------------------------
# TAB 5
# ------------------------------------------
with tabs[4]:
  st.subheader("5. Nilai Eigen, Vektor Eigen & Diagonalisasi")
  st.markdown("**Persamaan karakteristik** $\\det(\\lambda I - A) = 0$:")
  st.latex(
      r"(\lambda-1)^4 - 1 = 0 \;\Rightarrow\; "
      r"\big((\lambda-1)^2 - 1\big)\big((\lambda-1)^2 + 1\big) = 0"
  )
  st.latex(
      r"(\lambda-1)^2 = 1 \Rightarrow \lambda = 2,\; 0 \qquad\qquad "
      r"(\lambda-1)^2 = -1 \Rightarrow \lambda = 1 \pm i"
  )

  # nilai & vektor eigen sesuai pengerjaan manual (urutan: 2, 0, 1+i, 1-i)
  lam = np.array([2, 0, 1 + 1j, 1 - 1j], dtype=complex)
  P = np.array(
      [
          [-1, 1, 1j, -1j],
          [1, 1, -1, -1],
          [-1, 1, -1j, 1j],
          [1, 1, 1, 1],
      ],
      dtype=complex,
  )  # kolom = v1, v2, v3, v4
  sisa = [np.linalg.norm(A @ P[:, k] - lam[k] * P[:, k]) for k in range(4)]
  df_eig = pd.DataFrame(
      {
          "Nilai eigen λ": [f_cplx(v) for v in lam],
          "Vektor eigen v": [
              "(" + ", ".join(f_cplx(z) for z in P[:, k]) + ")" for k in range(4)
          ],
          "Cek A·v = λ·v": ["benar" if s < 1e-9 else "salah" for s in sisa],
      },
      index=["λ₁, v₁", "λ₂, v₂", "λ₃, v₃", "λ₄, v₄"],
  )
  st.markdown("**Nilai eigen dan vektor eigen:**")
  st.dataframe(df_eig)
  st.caption(
      "Vektor eigen diambil dengan $x_4 = 1$ (tanpa dinormalkan), sama seperti di laporan. "
      "$\\lambda = 0$ dengan $v_2 = (1,1,1,1)$ adalah ruang null (sirkulasi air). "
      "Nilai eigen kompleks muncul karena aliran di cincin hanya satu arah."
  )

  st.markdown("**Diagonalisasi** $D = P^{-1} A P$ dengan $P = [v_1\\; v_2\\; v_3\\; v_4]$:")
  P_inv = np.linalg.inv(P)
  D = np.diag(lam)
  c5a, c5b = st.columns(2)
  with c5a:
    st.markdown("**$P$:**")
    st.dataframe(tabel(P, ["v1", "v2", "v3", "v4"], nama_titik, cplx=True))
  with c5b:
    st.markdown("**$D$ (diagonal berisi nilai eigen):**")
    st.dataframe(tabel(D, ["λ₁", "λ₂", "λ₃", "λ₄"], nama_titik, cplx=True))

  c5c, c5d = st.columns(2)
  with c5c:
    st.markdown("**$4\\,P^{-1}$** (jadi $P^{-1} = \\tfrac{1}{4}\\times$ tabel ini):")
    st.dataframe(tabel(4 * P_inv, nama_q, ["v1", "v2", "v3", "v4"], cplx=True))
  with c5d:
    st.markdown("**$A P$:**")
    st.dataframe(tabel(A @ P, ["v1", "v2", "v3", "v4"], nama_titik, cplx=True))
  st.write(
      "**Verifikasi $P^{-1}(AP) = D$:**", bool(np.allclose(P_inv @ A @ P, D)),
      " | **$P P^{-1} = I$:**", bool(np.allclose(P @ P_inv, np.eye(4))),
  )
  st.caption(
      "Empat nilai eigen berbeda → empat vektor eigen bebas linier → $A$ dapat didiagonalisasi "
      "(di bilangan kompleks)."
  )

# ------------------------------------------
# TAB 6
# ------------------------------------------
with tabs[5]:
  st.subheader("6. Transformasi Linier $T(q) = Aq$ & Teorema Rank-Nullity")
  st.latex(
      r"T(q) = Aq = \begin{bmatrix} q_1 - q_4 \\ -q_1 + q_2 \\ -q_2 + q_3 \\ -q_3 + q_4 \end{bmatrix}"
  )

  st.markdown("**Kernel** $\\ker(T) = \\{q : T(q) = 0\\}$:")
  st.latex(
      r"q_1 - q_4 = 0,\; -q_1+q_2 = 0,\; -q_2+q_3 = 0,\; -q_3+q_4 = 0"
      r"\;\Rightarrow\; q_1=q_2=q_3=q_4=t"
  )
  st.latex(
      r"\ker(T) = \text{Span}\left\{\begin{bmatrix}1\\1\\1\\1\end{bmatrix}\right\},"
      r"\qquad \text{nullity} = 1"
  )

  st.markdown("**Range** $T$ = ruang kolom $A$. Karena $a_1 + a_2 + a_3 + a_4 = 0$, kolom ke-4 bergantung pada tiga kolom lain:")
  st.latex(r"\text{Range}(T) = \text{Span}\{a_1, a_2, a_3\}")
  st.dataframe(tabel(A[:, :3], ["a1", "a2", "a3"], nama_titik))
  st.markdown("**Bentuk persamaan Range.** Jumlah keempat komponen $T(q)$ selalu nol:")
  st.latex(
      r"y_1+y_2+y_3+y_4 = (q_1-q_4)+(-q_1+q_2)+(-q_2+q_3)+(-q_3+q_4) = 0"
  )
  st.latex(r"\text{Range}(T) = \{\, y \in \mathbb{R}^4 : y_1+y_2+y_3+y_4 = 0 \,\}")

  st.markdown("**Pemeriksaan rank + nullity:**")
  st.latex(
      rf"\text{{Rank}}(A) + \text{{Nullity}}(A) = {rank_A} + {nullitas} = {rank_A + nullitas} = n = 4"
  )
  st.write(
      f"**Jumlah $b$ = {f_num(b.sum())}** → $b$ berada di Range $T$ (sistem konsisten). "
      f"**$T(1,1,1,1)$ =** {tampil_vektor(A @ np.ones(4))} (anggota kernel). "
      f"**$T(50,50,30,0)$ =** {tampil_vektor(A @ np.array([50.0, 50.0, 30.0, 0.0]))} = $b$."
  )

# ------------------------------------------
# TAB 7
# ------------------------------------------
with tabs[6]:
  st.subheader("7. Dekomposisi LU, Nilai Singular, Pseudoinvers & Sparsitas")

  # --- LU ---
  st.markdown("### a) Dekomposisi LU")
  st.markdown(
      "OBE: $R_2 \\to R_2 + R_1$, $R_3 \\to R_3 + R_2$, $R_4 \\to R_4 + R_3$. "
      "Faktor pengalinya (dengan tanda dibalik): $l_{21} = -1$, $l_{32} = -1$, $l_{43} = -1$."
  )
  L_lu, U_lu = lu_tanpa_pivot(A)
  c_lu1, c_lu2 = st.columns(2)
  with c_lu1:
    st.markdown("**Matriks $L$:**")
    st.dataframe(tabel(L_lu))
  with c_lu2:
    st.markdown("**Matriks $U$:**")
    st.dataframe(tabel(U_lu))
  pivot = np.diag(U_lu)
  st.write(
      "**Pivot $U$:** " + ", ".join(f"$u_{{{i + 1}{i + 1}}} = {f_num(p)}$" for i, p in enumerate(pivot))
      + f" → **pivot nol di $u_{{44}}$**, sehingga $\\det(A) = 1\\cdot1\\cdot1\\cdot0 = {f_num(np.prod(pivot))}$ "
      "(A singular). Cek $A = LU$: " + str(bool(np.allclose(L_lu @ U_lu, A)))
  )

  # --- Nilai singular ---
  st.markdown("### b) Nilai singular")
  AtA7 = A.T @ A
  eig_AtA = np.sort(np.linalg.eigvalsh(AtA7))[::-1]
  sigma = np.sqrt(np.clip(eig_AtA, 0, None))
  st.markdown(
      "Nilai singular adalah **akar dari nilai eigen $A^T A$**, bukan nilai eigen $A$ itu sendiri."
  )
  st.markdown("**$A^T A$:**")
  st.dataframe(tabel(AtA7, nama_q, nama_q))
  st.latex(
      r"\lambda(A^TA) = 4,\; 2,\; 2,\; 0 \;\Rightarrow\; "
      r"\sigma_1 = \sqrt{4} = 2,\; \sigma_2 = \sqrt{2},\; \sigma_3 = \sqrt{2},\; \sigma_4 = \sqrt{0} = 0"
  )
  st.dataframe(
      pd.DataFrame(
          {
              "λ(AᵀA) (hitungan NumPy)": [f_num(v) for v in eig_AtA],
              "σ = √λ (bentuk akar)": ["2", "√2", "√2", "0"],
              "σ (desimal)": [f"{s:.4f}" for s in sigma],
          },
          index=["σ₁", "σ₂", "σ₃", "σ₄"],
      )
  )
  st.write(
      f"**Cek trace:** trace($A^TA$) = {f_num(np.trace(AtA7))} = jumlah nilai eigen "
      f"{' + '.join(f_num(v) for v in eig_AtA)} = {f_num(eig_AtA.sum())}. "
      f"Rank(A) = jumlah σ tidak nol = {int(np.sum(sigma > 1e-9))}."
  )

  st.markdown("**Hubungan dengan nilai eigen $A$ (tab 5):**")
  mod_lam = np.sort(np.abs(np.array([2, 0, 1 + 1j, 1 - 1j])))[::-1]
  normal = bool(np.allclose(A @ A.T, A.T @ A))
  st.dataframe(
      pd.DataFrame(
          {
              "Nilai eigen λ (tab 5)": ["2", "1+i", "1-i", "0"],
              "|λ|": ["2", "√2", "√2", "0"],
              "σ (nilai singular)": ["2", "√2", "√2", "0"],
          }
      ),
      hide_index=True,
  )
  st.caption(
      "Nilai singularnya tidak sama dengan nilai eigen $A$ (λ = 2, 0, 1±i), tetapi sama dengan "
      "**harga mutlak** nilai eigen ($|1\\pm i| = \\sqrt{2}$). Ini terjadi karena $A$ matriks normal "
      f"($AA^T = A^TA$: {normal}). "
      f"Cek NumPy: $|\\lambda|$ = σ → {bool(np.allclose(mod_lam, sigma))}."
  )

  # --- Pseudoinvers ---
  st.markdown("### c) Pseudoinvers $A^+ = V \\Sigma^+ U^T$")
  st.latex(
      r"\Sigma^+ = \text{diag}\left(\tfrac{1}{2},\; \tfrac{1}{\sqrt{2}},\; \tfrac{1}{\sqrt{2}},\; 0\right)"
  )
  A_plus = np.linalg.pinv(A)
  st.markdown("**$8\\,A^+$** (jadi $A^+ = \\tfrac{1}{8}\\times$ tabel ini):")
  st.dataframe(tabel(8 * A_plus, nama_q, nama_titik))
  x_pinv = A_plus @ b
  st.write(
      "**$x = A^+ b$ =** " + tampil_vektor(x_pinv)
      + " → sama dengan solusi norma minimum di tab 3: "
      + str(bool(np.allclose(x_pinv, x_min)))
  )

  # --- Sparsitas ---
  st.markdown("### d) Sparsitas matriks")
  nnz_baris = [int(np.count_nonzero(r)) for r in A]
  nnz = int(np.count_nonzero(A))
  st.write(
      f"Elemen tak nol per baris: {' + '.join(map(str, nnz_baris))} = **{nnz}** dari {A.size} elemen. "
      f"Elemen nol = {A.size} − {nnz} = **{A.size - nnz}**."
  )
  st.latex(
      rf"S = \frac{{\text{{jumlah elemen nol}}}}{{\text{{jumlah seluruh elemen}}}} \times 100\% "
      rf"= \frac{{{A.size - nnz}}}{{{A.size}}} \times 100\% = {100 * (A.size - nnz) / A.size:.0f}\%"
  )
  A_csr = sp.csr_matrix(A)
  csr_bytes = A_csr.data.nbytes + A_csr.indices.nbytes + A_csr.indptr.nbytes
  dense_bytes = A.size * 8
  st.dataframe(
      pd.DataFrame(
          {
              "Bagian": [
                  "Penyimpanan penuh (16 elemen × 8 byte)",
                  "CSR: nilai tak nol (8 × 8 byte)",
                  "CSR: posisi kolom (8 × 4 byte)",
                  "CSR: pointer awal baris ((4+1) × 4 byte)",
                  "Total CSR",
              ],
              "Byte": [dense_bytes, nnz * 8, nnz * 4, (A.shape[0] + 1) * 4, csr_bytes],
          }
      ),
      hide_index=True,
  )
  st.info(
      f"Penghematan memori: {dense_bytes} − {csr_bytes} = **{dense_bytes - csr_bytes} byte**. "
      "Untuk matriks sekecil 4x4 hematnya tipis; manfaatnya besar pada jaringan pipa yang jauh lebih besar."
  )

  nnz_L = int(np.count_nonzero(np.tril(L_lu, -1)))
  nnz_U = int(np.count_nonzero(U_lu))
  pola_lu = (np.tril(L_lu, -1) != 0) | (U_lu != 0)
  fill_baru = int(np.sum(pola_lu & (A == 0)))
  jadi_nol = int(np.sum((A != 0) & ~pola_lu))
  st.info(
      f"**Sparsitas setelah LU:** tak nol di bawah diagonal $L$ = {nnz_L}, di $U$ = {nnz_U}, "
      f"total {nnz_L + nnz_U} dibanding $A$ = {nnz}. Fill-in: {fill_baru} entri baru, "
      f"{jadi_nol} entri $A$ menjadi 0 (bersih {nnz_L + nnz_U - nnz:+d})."
  )
