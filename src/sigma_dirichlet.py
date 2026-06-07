"""Sigma 估计: Dirichlet 核先验版。

替换 MoM/ridge 估计: 直接从物理路径参数 (delay, Doppler, 增益, 簇结构)
计算 Sigma 和 CFAR 门限, 利用 Dirichlet 核的解析耦合结构。

Sigma[k,l] = Σ_{i,j} R_{ij} · Σ_d D_N(d-m_i-k,a_i) · D_N(d-m_j-l,a_j)* + N0·δ_{kl}
           = Σ_{i,j} R_{ij} · D_N(l−k+m_j−m_i, a_i−a_j) + N0·δ_{kl}  (全展开Dirichlet卷积)

与 MoM 的差异:
  - MoM: 从样本残差估计 Σ = (1/N_mc) Σ y_t y_t^H → 高方差 (样本量 = 1)
  - Dirichlet: 从物理参数计算 Σ → 低方差, 利用 Dirichlet 核的结构先验

P3-v3 Oracle 验证: Sigma 从 estimated → oracle 改善 159 dB NMSE.
Dirichlet 核提供的是 "物理约束的 Sigma" — 介于 estimated 和 oracle 之间.
"""
import numpy as np
from scipy.linalg import solve, eigvalsh

from id2p_dirichlet import (
    dirichlet_kernel, dirichlet_inner_product,
    compute_path_daft_positions, compute_dirichlet_s2,
    cfar_threshold_gamma, gamma_shape_parameter, auto_radius,
)
from channel import build_path_matrix, compute_chirp_params


# =========================================================================
# 1. Sigma 矩阵构造
# =========================================================================

def sigma_dirichlet_full(m_active, a_active, R_bdlr, N, N0=0.0, radius=None,
                          epsilon=None, candidate_indices=None):
    """从 Dirichlet 核构造完整 N×N (或 M×M) Sigma 矩阵。

    Sigma[k,l] = Σ_{i,j} R_{ij} · D_N(l−k + m_j−m_i, a_i−a_j) + N0·δ_{kl}

    若 candidate_indices 给定, 仅对候选位置子集构造 M×M 子矩阵。

    参数:
      m_active:   (P,) int, 活跃路径的DAFT位置
      a_active:   (P,) float, 活跃路径的分数多普勒
      R_bdlr:     (P,P) complex, 路径增益协方差
      N:          int, 子载波数
      N0:         float, 噪声功率
      radius:     int或None, Dirichlet截断半径
      epsilon:    float或None, 尾能量损失目标 (若radius=None则自动计算)
      candidate_indices: (M,) int或None, 候选位置子集

    返回:
      Sigma: (K,K) complex, 其中 K=N (若candidate_indices=None) 或 K=len(candidate_indices)
    """
    P = len(m_active)
    R = np.asarray(R_bdlr, dtype=complex)
    if R.ndim == 0:
        R = np.array([[R]])

    if radius is None and epsilon is not None:
        radius = auto_radius(epsilon, N)

    if candidate_indices is None:
        indices = np.arange(N)
    else:
        indices = np.asarray(candidate_indices, dtype=int)
    K = len(indices)

    # ---- 准正交性预计算 ----
    # Dirichlet 核准正交性: |D_N(d,Δa)| ≈ |sin(πΔa)|/(π|d|) 对 |d|>>0.
    # 当内积 < 1e-3 时路径对 (i,j) 的交叉项可忽略, O(P²)→O(P·neighbors).
    quasi_ortho_tol = 1e-3
    # 预计算所有路径对的核内积, 标记可跳过的对
    dip_mag = np.zeros((P, P))
    for i in range(P):
        for j in range(i + 1, P):
            dip = dirichlet_kernel(
                m_active[j] - m_active[i],
                a_active[i] - a_active[j], N
            )
            mag = float(abs(dip))
            dip_mag[i, j] = mag
            dip_mag[j, i] = mag

    Sigma = np.zeros((K, K), dtype=complex)

    for ki, k in enumerate(indices):
        for li, l in enumerate(indices):
            # 截断门控: radius 不为 None 时, 跳过超出截断距离的条目
            if radius is not None:
                d_kl = min(abs(k - l), N - abs(k - l))
                if d_kl > radius:
                    # 带外条目强制置零 (C1 保证残余能量 ≤ ε)
                    continue

            if ki == li:
                # 对角: 直接用 R[i,i] 求和 (与 compute_dirichlet_s2 第245行一致)
                val = 0.0
                for i in range(P):
                    val += float(R[i, i].real)
                # 仅对非准正交路径对计算交叉项
                for i in range(P):
                    for j in range(i + 1, P):
                        if abs(R[i, j]) <= 1e-15:
                            continue
                        if dip_mag[i, j] < quasi_ortho_tol:
                            continue
                        dip_ij = dirichlet_inner_product(
                            m_active[i], a_active[i], m_active[j], a_active[j], N
                        )
                        val += 2.0 * float((R[i, j] * dip_ij).real)
                val += N0
                Sigma[ki, li] = val
            else:
                # 非对角: Dirichlet 交叉项 (同样应用准正交性跳跃)
                val = 0.0 + 0.0j
                for i in range(P):
                    for j in range(P):
                        if abs(R[i, j]) <= 1e-15:
                            continue
                        if dip_mag[i, j] < quasi_ortho_tol and i != j:
                            continue
                        d = dirichlet_kernel(
                            l - k + m_active[j] - m_active[i],
                            a_active[i] - a_active[j], N
                        )
                        val += R[i, j] * d
                Sigma[ki, li] = val
                Sigma[li, ki] = np.conj(val)

    return Sigma


def sigma_dirichlet_from_paths(delays, dopplers, gains, cluster_labels,
                                 rho_per_cluster, N, c1, N0=0.0,
                                 candidate_indices=None, epsilon=0.01):
    """一站式: 从原始路径参数构造 Sigma。

    参数:
      delays, dopplers: 路径几何
      gains:            (P,) float, 增益幅度
      cluster_labels:   (P,) int, 簇分配
      rho_per_cluster:  (C,) float, BDLR相关系数
      N: int
      c1: float, chirp参数
      N0: float
      candidate_indices: (M,) int或None
      epsilon: float, 尾能量损失目标

    返回:
      Sigma: (K,K) complex
      m_i, a_i: 路径DAFT参数
      radius: 使用的截断半径
    """
    from id2p_dirichlet import build_bdlr_covariance

    loc_step = int(round(2.0 * N * c1)) % N
    m_i, a_i = compute_path_daft_positions(delays, dopplers, N, loc_step)
    radius = auto_radius(epsilon, N)

    # 活跃路径筛选
    gains_arr = np.asarray(gains, dtype=float)
    active = gains_arr > 1e-15
    m_active = m_i[active]
    a_active = a_i[active]
    gains_active = gains_arr[active]
    clusters_active = np.asarray(cluster_labels, dtype=int)[active]

    R_bdlr = build_bdlr_covariance(gains_active, clusters_active, rho_per_cluster)

    Sigma = sigma_dirichlet_full(m_active, a_active, R_bdlr, N, N0, radius,
                                  None, candidate_indices)
    return Sigma, m_i, a_i, radius


# =========================================================================
# 2. 数值特性分析
# =========================================================================

def sigma_condition_number(Sigma, top_k=5):
    """分析 Sigma 的数值特性: 条件数, 前 k 特征值。

    用于判断 Dirichlet Sigma 是否良态 — 若 κ(Sigma) ≫ 1e6,
    说明白化 (Sigma^{-1}) 会有数值问题, 需要正则化。

    参数:
      Sigma: (K,K) ndarray, Hermitian 协方差矩阵
      top_k: int, 返回前几大特征值（默认 5）

    返回:
      dict, 含 kappa（条件数）, eigenvalues（全特征值降序）,
      top_k_energy_frac（前k特征值能量占比）, min_eig, max_eig
    """
    eigvals = eigvalsh(Sigma)
    eigvals = np.maximum(eigvals, 0.0)
    eigvals_desc = np.sort(eigvals)[::-1]

    kappa = eigvals_desc[0] / max(eigvals_desc[-1], 1e-30)
    top_k_frac = np.sum(eigvals_desc[:top_k]) / max(np.sum(eigvals_desc), 1e-30)

    return {
        "kappa": float(kappa),
        "eigenvalues": eigvals_desc,
        f"top_{top_k}_energy_frac": float(top_k_frac),
        "min_eig": float(eigvals_desc[-1]),
        "max_eig": float(eigvals_desc[0]),
    }


# =========================================================================
# 3. 白化矩阵: 用于 LRT 检测器
# =========================================================================

def sigma_cholesky_whiten(Sigma, r_block):
    """Cholesky 白化: r̃ = L^{-1} r_block, 其中 Sigma = L L^H.

    白化后 H_0 下各坐标独立且 |r̃_k|² ~ Exp(1), 可跳过 CFAR 近似直接做精确门限。

    参数:
      Sigma: (Q,Q) complex, 候选 block 的协方差矩阵 (Hermitian PSD)
      r_block: (Q,) complex, 候选位置的接收信号

    返回:
      r_tilde: (Q,) complex, 白化后的信号 (H_0 下各分量 i.i.d. CN(0,1))
      L_inv: (Q,Q) complex, 白化矩阵 (保留供后续使用)
    """
    from scipy.linalg import cholesky, solve_triangular
    Q = Sigma.shape[0]
    # 微扰保证 PSD
    Sigma_reg = Sigma + 1e-12 * np.eye(Q, dtype=complex)
    L = cholesky(Sigma_reg, lower=True)  # L L^H = Sigma_reg
    r_tilde = solve_triangular(L, r_block.reshape(-1, 1), lower=True)
    return r_tilde.ravel(), L


def sigma_cholesky_whiten_banded(Sigma, r_block, band_half):
    """带状 Cholesky 白化: 利用 C1 带状性, O(Q·band_half²).

    C1 定理保证 |k-l| > band_half 时 |Σ[k,l]| ≤ ε·|Σ[k,k]|.
    只处理带内元素, 复杂度和 memory footprint 从 O(Q³/Q²) 降至 O(Q·band_half²/Q·band_half).

    参数:
      Sigma: (Q,Q) complex, Hermitian PSD 带状协方差矩阵
      r_block: (Q,) complex, 接收信号
      band_half: int, 半带宽 (= 2*R_radius)

    返回:
      r_tilde: (Q,) complex, 白化信号
      diag: dict, 含 path='banded' 和残余诊断
    """
    Q = Sigma.shape[0]
    bw = band_half

    # 带状 LDL 分解: Sigma = L·D·L^H，仅处理 |i−j|≤bw 的带内条目
    # L 为下三角 (单位对角)，D 为对角阵，O(Q·bw²) 替代 O(Q³)
    L_band = np.zeros((Q, bw + 1), dtype=complex)
    D = np.zeros(Q, dtype=float)

    for j in range(Q):
        d_val = float(np.real(Sigma[j, j]))
        k_start = max(0, j - bw)
        for k in range(k_start, j):
            d_jk = j - k
            L_jk = complex(L_band[j, d_jk])
            # 递推: D[j] = Σ[j,j] − Σ_{k<j} |L[j,k]|²·D[k]
            d_val -= (L_jk.real ** 2 + L_jk.imag ** 2) * float(D[k])

        if d_val <= 0:
            d_val = max(float(np.real(Sigma[j, j])) * 0.1, 1e-12)
        D[j] = d_val + 1e-12

        i_max = min(Q - 1, j + bw)
        dj_rec = 1.0 / D[j]
        for i in range(j + 1, i_max + 1):
            d_ij = i - j
            sum_v = 0.0 + 0.0j
            k_start2 = max(0, i - bw, j - bw)
            for k in range(k_start2, j):
                d_ik = i - k
                d_jk = j - k
                sum_v += (complex(L_band[i, d_ik])
                          * np.conj(complex(L_band[j, d_jk]))
                          * float(D[k]))
            L_band[i, d_ij] = complex(Sigma[i, j] - sum_v) * dj_rec

        L_band[j, 0] = 1.0 + 0.0j

    # 白化: r_tilde = Σ^{-1/2} r = D^{-1/2} L^{-1} r
    # Σ = L_ldl D L_ldl^H → Σ^{1/2} = L_ldl D^{1/2} → Σ^{-1/2} = D^{-1/2} L_ldl^{-1}
    # Step 1: 前代 L y = r
    y = np.zeros(Q, dtype=complex)
    for i in range(Q):
        total = complex(r_block[i])
        for k in range(max(0, i - bw), i):
            total -= complex(L_band[i, i - k]) * complex(y[k])
        y[i] = total

    # Step 2: r_tilde = D^{-1/2} y
    r_tilde = np.zeros(Q, dtype=complex)
    for i in range(Q):
        r_tilde[i] = complex(y[i]) / np.sqrt(max(float(D[i]), 1e-30))

    # 残余: 带外元素被强制忽略, 估计量级
    off_band_max = 0.0
    for i in range(Q):
        for j in range(Q):
            if abs(i - j) > bw:
                off_band_max = max(off_band_max, abs(Sigma[i, j]))
    diag_val = float(np.mean(np.abs(np.diag(Sigma))))
    residual = off_band_max / max(diag_val, 1e-30)

    return r_tilde, {
        'path': 'banded',
        'min_diag_D': float(np.min(D)),
        'max_diag_D': float(np.max(D)),
        'residual_offband_ratio': float(residual),
    }


def sigma_whiten_block_diag(Sigma, r, blocks):
    """C4 块对角白化: 将 Σ 按 C4 条件切分为 K 个独立 block, 并行白化.

    C4 定理: 路径间距 > 2R 时 Σ 呈块对角, 块间交叉项 ≤ ε.
    每个 block 独立 Cholesky 白化, 块间零通信, 适合多 PE 并发.

    参数:
      Sigma: (N,N) complex, 全协方差矩阵
      r: (N,) complex, 全接收信号向量
      blocks: list[tuple[int,int]], 每 block 的 [start, end) DAFT 位置

    返回:
      r_tilde: (N,) complex, 白化信号 (按原索引排列)
      diag: dict, 含 path='block_diag'
    """
    r_tilde = np.zeros_like(r)
    block_diags = []

    for start, end in blocks:
        n_block = end - start
        if n_block <= 0:
            continue
        Sigma_block = Sigma[start:end, start:end]
        r_block = r[start:end]
        r_tilde_block, _, diag_block = sigma_cholesky_whiten_adaptive(
            Sigma_block, r_block, return_diag=True)
        r_tilde[start:end] = r_tilde_block
        block_diags.append({
            'block_range': (int(start), int(end)),
            'n_block': n_block,
            'whiten_path': diag_block.get('path', 'dense'),
        })

    return r_tilde, {
        'path': 'block_diag',
        'n_blocks': len(blocks),
        'blocks': blocks,
        'block_diagnostics': block_diags,
    }


def sigma_cholesky_whiten_adaptive(Sigma, r_block, band_half=None,
                                    return_diag=False):
    """自适应白化: C4/candidate_probe → C1 带状 → dense 回落.

    路由:
      1. 若 Q ≤ 2*band_half: 带内全耦合, 直接用 dense (无节省)
      2. 若 band_half ≥ 4 且 Q ≥ 16: 用带状 LDL (有实际加速)
      3. 否则: dense Cholesky

    参数:
      Sigma: (Q,Q) complex
      r_block: (Q,) complex
      band_half: int 或 None, 半带宽 (= 2*R). None 时自动估计或走 dense.
      return_diag: bool, 是否返回诊断 dict

    返回:
      r_tilde: (Q,) complex
      L_or_diag: 诊断 dict (return_diag=True) 或 None
    """
    Q = Sigma.shape[0]

    # 自动估计带宽度
    if band_half is None:
        if Q <= 16:
            band_half = Q  # 太小, 无需带状
        else:
            # 估计 Σ 的实际带宽度: 找到 |Σ[i,j]| / |Σ[i,i]| > ε 的最远距离
            eps = 0.01
            diag = np.abs(np.diag(Sigma))
            diag_mean = float(np.mean(diag))
            max_band = 0
            for d in range(1, min(Q, 32)):
                off_diag_vals = np.abs(np.diag(Sigma, k=d))
                off_diag_vals_neg = np.abs(np.diag(Sigma, k=-d))
                max_off = max(float(np.max(off_diag_vals)) if len(off_diag_vals) > 0 else 0,
                              float(np.max(off_diag_vals_neg)) if len(off_diag_vals_neg) > 0 else 0)
                if max_off / max(diag_mean, 1e-30) > eps:
                    max_band = d
            band_half = max(max_band, 1)

    use_banded = (band_half >= 2) and (Q >= 12) and (2 * band_half < Q)

    if use_banded:
        r_tilde, diag = sigma_cholesky_whiten_banded(Sigma, r_block, band_half)
        if return_diag:
            return r_tilde, None, diag
        return r_tilde, None

    # dense 回落
    r_tilde, L = sigma_cholesky_whiten(Sigma, r_block)
    if return_diag:
        return r_tilde, None, {'path': 'dense', 'Q': Q}
    return r_tilde, L


def sigma_inverse_dirichlet(Sigma, kappa_reg=100.0, N0=None):
    """计算 Sigma^{-1} (带 Tikhonov 正则化)。

    Sigma^{-1} = (Sigma + (σ²_min/κ_reg)·I)^{-1}
    Tikhonov 正则化: 向对角加正则项改善条件数，避免奇异性。
    若 N0 给定, 正则项为 N0/κ_reg; 否则用最小特征值/κ_reg.

    参数:
      Sigma: (C,C) ndarray, Hermitian PSD 协方差矩阵
      kappa_reg: float, 目标条件数上界（默认 100.0）
      N0: float 或 None, 噪声功率（给定则作为正则基准）

    返回:
      (C,C) ndarray, Sigma 的正则化逆矩阵
    """
    C = Sigma.shape[0]
    if N0 is not None and N0 > 0:
        reg = N0 / kappa_reg
    else:
        eigvals = eigvalsh(Sigma)
        min_eig = max(np.min(eigvals[eigvals > 0]) if np.any(eigvals > 1e-15) else 1e-6, 1e-10)
        reg = min_eig / kappa_reg

    Sigma_reg = Sigma + reg * np.eye(C, dtype=complex)
    return solve(Sigma_reg, np.eye(C, dtype=complex))


# =========================================================================
# 4. 接入检测管线的 CFAR 门限
# =========================================================================

def cfar_for_detection(m_active, a_active, R_bdlr, N, N0, P_fa,
                        M_candidates=None, epsilon=0.01):
    """Dirichlet核 + Gamma尾部 CFAR, 供检测管线直接调用。

    参数:
      m_active: (P,) int, 活跃路径DAFT整数位置
      a_active: (P,) float, 活跃路径分数多普勒
      R_bdlr: (P,P) complex, 路径增益协方差矩阵
      N: int, 子载波数
      N0: float, 噪声功率
      P_fa: float, 目标虚警率
      M_candidates: int 或 None, 候选位置数（None 则不做 M_eff 修正）
      epsilon: float, 尾能量损失率目标（默认 0.01）

    返回:
      gamma: float, 门限值
      s2: float, 有效ID2P功率
      M_eff: float, 有效候选数
      alpha: float, Gamma 形状参数
      radius: int, 使用的截断半径
    """
    radius = auto_radius(epsilon, N)
    gamma, s2, M_eff, alpha = cfar_threshold_gamma(
        m_active, a_active, R_bdlr, N, N0, P_fa,
        radius=radius, alpha=None
    )
    return gamma, s2, M_eff, alpha, radius


# =========================================================================
# 5. 对比: Dirichlet vs MoM Sigma
# =========================================================================

def compare_sigma_estimators(delays, dopplers, gains_true, cluster_labels,
                              rho_vec, N, c1, N0, epsilon=0.01):
    """对比 Dirichlet Sigma 和 MoM Sigma (用合成数据)。

    生成 MC 残差样本, 同时输出:
      - Dirichlet Sigma (物理先验)
      - MoM sample Sigma (从残差估计)
      - Oracle Sigma (已知增益, 仅对角)

    参数:
      delays: (P,) int, 路径延迟索引
      dopplers: (P,) float, 路径多普勒值
      gains_true: (P,) float, 路径增益幅度真值
      cluster_labels: (P,) int, 每径簇编号
      rho_vec: (C,) float, 每簇相关系数 ∈ [0, 1]
      N: int, 子载波数
      c1: float, chirp 参数
      N0: float, 噪声功率
      epsilon: float, 尾能量损失率目标（默认 0.01）

    返回:
      dict, 含 sigma_dirichlet_diag_mean, sigma_mom_diag_mean, sigma_oracle_diag,
      sigma_dirichlet_off_max, sigma_mom_off_max, radius_used, kappa_dirichlet
    """
    from id2p_dirichlet import build_bdlr_covariance, mc_id2p_dirichlet_bdlr

    n_paths = len(delays)
    gains_arr = np.asarray(gains_true, dtype=float)
    active = gains_arr > 1e-15
    active_idx = np.where(active)[0]

    # Oracle Sigma
    Sigma_dirichlet, m_i, a_i, radius = sigma_dirichlet_from_paths(
        delays, dopplers, gains_arr, cluster_labels, rho_vec, N, c1, N0,
        epsilon=epsilon
    )

    # MoM: 从样本残差估计
    n_mc = 200
    ck_all, ck_mat = mc_id2p_dirichlet_bdlr(
        delays, dopplers, gains_arr, cluster_labels, rho_vec,
        N, c1, radius, N0, n_mc, np.random.default_rng(42)
    )
    if len(ck_all) > 0:
        n_decoy = ck_mat.shape[1]
        resid_matrix = ck_mat.T  # (n_decoy, n_mc) — 转置使得每列是一个trial
        Sigma_mom = np.cov(resid_matrix, bias=True)  # (n_decoy, n_decoy)
    else:
        Sigma_mom = np.array([[0.0]])

    # Oracle: 只用对角线 (独立假设下的真值)
    from id2p_dirichlet import compute_path_daft_positions
    loc_step = int(round(2.0 * N * c1)) % N
    m_all, a_all = compute_path_daft_positions(delays, dopplers, N, loc_step)
    decoy_idx = np.where(~active)[0]
    K = len(decoy_idx)
    Sigma_oracle = np.zeros((K, K), dtype=complex)
    s2_oracle = compute_dirichlet_s2(m_i[active], a_i[active],
                                      build_bdlr_covariance(gains_arr[active],
                                                            np.asarray(cluster_labels, dtype=int)[active],
                                                            rho_vec),
                                      N, N0, radius)
    np.fill_diagonal(Sigma_oracle, s2_oracle)

    return {
        "sigma_dirichlet_diag_mean": float(np.mean(np.diag(Sigma_dirichlet).real)),
        "sigma_mom_diag_mean": float(np.mean(np.diag(Sigma_mom).real)),
        "sigma_oracle_diag": s2_oracle,
        "sigma_dirichlet_off_max": float(np.max(np.abs(Sigma_dirichlet - np.diag(np.diag(Sigma_dirichlet))))),
        "sigma_mom_off_max": float(np.max(np.abs(Sigma_mom - np.diag(np.diag(Sigma_mom))))),
        "radius_used": radius,
        "kappa_dirichlet": sigma_condition_number(Sigma_dirichlet)["kappa"],
    }


# =========================================================================
# 6. Oracle Sigma 构造（从 p9_config.py 迁入）
# =========================================================================


def build_oracle_sigma(scene):
    """从场景构造 oracle Sigma 矩阵.

    参数:
      scene: dict, generate_p9_scene 的输出

    返回:
      Sigma: (N, N) complex, oracle 协方差矩阵
    """
    N = scene['N']
    P = scene['P']
    m_active = scene['m_i'][:P]
    a_active = scene['a_i'][:P]
    R_active = scene['R_bdlr'][:P, :P]
    N0 = scene['N0']
    R_radius = scene['R_radius']

    return sigma_dirichlet_full(m_active, a_active, R_active, N,
                                N0=N0, radius=R_radius)
