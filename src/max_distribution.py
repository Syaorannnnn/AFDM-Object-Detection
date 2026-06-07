"""精确 CFAR: Dirichlet候选协方差直接计算 max|c_k|² 分布。

绕过 Bonferroni+Exp 三级放缩:
  P_FA ≤ M·exp(−γ/s²)          ← Bonferroni 上界 (H0, M个候选并集)
  P(c_k>γ) = exp(−γ/s²)         ← Exp假说 (c_k ~ Exp(1/s²))
  c_k = |CN(0,s²)|² / s²        ← Gaussian假说 (CLT, QPSK偏离)

精确路径:
  z = [z_1, ..., z_M]^T ~ CN(0, C)    z_k = r^H φ_k, 候选相关统计量
  C_kl = Σ_{i,j} R_{ij} · D_N(l−k+m_j−m_i, a_i−a_j) + N0·δ_{kl}

  P_FA(γ) = P(max_k |z_k|² > γ)
           = 1 − P(∀k: |z_k|² ≤ γ)
           = 1 − F_max(γ; C)

  对 C 特征分解 C = UΛU^H, w = Λ^{-1/2}U^H z ~ CN(0, I).
  |z_k|² ≤ γ → w 空间中的 M 个椭球约束.
  对 M ≤ 50 用准Monte Carlo (Sobol序列) 直接求解.

复杂度: O(M³) 特征分解 + O(N_qmc·M) 积分, M ≤ 50 时 < 1ms.
"""
import numpy as np
from scipy.linalg import eigh, sqrtm
from scipy.special import gammaincc, gammaln
from scipy.stats import qmc

from id2p_dirichlet import (dirichlet_kernel, compute_path_daft_positions,
                             build_bdlr_covariance, compute_dirichlet_s2)
from sigma_dirichlet import sigma_dirichlet_full


# =========================================================================
# 1. 候选协方差矩阵
# =========================================================================

def candidate_covariance(candidate_positions, m_active, a_active, R_bdlr, N, N0):
    """Dirichlet核导出的候选检测统计量协方差矩阵。

    z_k = r^H φ_k,  H0下 z_k ~ CN(0, C_kk).
    C_kl = Cov(z_k, z_l) = Σ_{i,j} R_{ij}·D_N(l−k+m_j−m_i, a_i−a_j) + N0·δ_kl.

    参数:
      candidate_positions: (M,) int, 候选DAFT位置
      m_active, a_active: (P,) 活跃路径DAFT参数
      R_bdlr: (P,P) complex, 路径增益协方差
      N: int, 子载波数
      N0: float

    返回:
      C: (M,M) complex, Hermitian协方差矩阵
    """
    M = len(candidate_positions)
    P = len(m_active)
    C = np.zeros((M, M), dtype=complex)

    for k in range(M):
        for l in range(k, M):
            val = 0.0 + 0.0j
            for i in range(P):
                for j in range(P):
                    d = dirichlet_kernel(
                        candidate_positions[l] - candidate_positions[k]
                        + m_active[j] - m_active[i],
                        a_active[i] - a_active[j], N
                    )
                    val += R_bdlr[i, j] * d
            C[k, l] = val
            C[l, k] = np.conj(val)

    C += N0 * np.eye(M)
    return C


# =========================================================================
# 2. 精确 max 分布 (QMC 积分)
# =========================================================================

def _sample_max_candidates_qmc(C_sqrt, n_samples, rng=None):
    """用QMC Sobol序列采样 max_k |z_k|².

    z = C^{1/2} w, w ~ CN(0, I) (2M维标准正态).
    Sobol序列生成低差异的 [0,1]^{2N}→erfinv逆正态变换→w→C^{1/2}w→取max|·|².
    QMC比普通MC收敛更快 (O(1/N) vs O(1/√N)), 样本间低差异减少方差.

    参数:
      C_sqrt: (M,M) ndarray, 协方差矩阵的平方根 C^{1/2}（由特征分解构造）
      n_samples: int, 目标采样数
      rng: numpy Generator 或 None, 随机数生成器（用于 Sobol scrambling）

    返回:
      (n_samples,) ndarray, 每样本的 max_k |z_k|² 值
    """
    M = C_sqrt.shape[0]
    dim = 2 * M  # 实部和虚部各M维

    if rng is None:
        qmc_engine = qmc.Sobol(dim, scramble=True)
    else:
        qmc_engine = qmc.Sobol(dim, scramble=True, seed=rng.integers(2**31))

    samples = np.zeros(n_samples)
    batch_size = min(n_samples, 4096)
    offset = 0

    while offset < n_samples:
        n_batch = min(batch_size, n_samples - offset)
        sobol_points = qmc_engine.random(n_batch)

        # 逆正态变换: u ∈ [0,1] → N(0,1)
        # Φ⁻¹(u) = √2·erfinv(2u−1)，将 Sobol 低差异点映射到标准正态
        # scipy.special.ndtri not available, use erfinv
        from scipy.special import erfinv
        normal_points = np.sqrt(2) * erfinv(2.0 * sobol_points - 1.0)

        # 复高斯: w = (real + j·imag) / √2
        w_real = normal_points[:, :M] / np.sqrt(2.0)
        w_imag = normal_points[:, M:] / np.sqrt(2.0)
        w = w_real + 1j * w_imag  # (batch, M)

        # z = C^{1/2} w
        z_batch = (C_sqrt @ w.T).T  # (batch, M)
        c_max = np.max(np.abs(z_batch) ** 2, axis=1)
        samples[offset:offset+n_batch] = c_max
        offset += n_batch

    return samples


def max_survival_function(gamma, C, n_qmc=20000, rng=None):
    """精确 P(max_k |z_k|² > γ) via QMC.

    参数:
      gamma:  float 或 ndarray
      C:      (M,M) Hermitian
      n_qmc:  QMC采样数 (20000 → ~0.1% 精度 at P=1e-3)
      rng:    numpy Generator

    返回:
      sf:  P(max > γ)
    """
    gamma = np.asarray(gamma, dtype=float)
    scalar = gamma.ndim == 0
    gamma = np.atleast_1d(gamma)

    M = C.shape[0]

    # C^{1/2} via 特征分解
    C_reg = C + 1e-12 * np.eye(M) * np.mean(np.abs(np.diag(C)))
    eigvals, eigvecs = eigh(C_reg)
    eigvals = np.maximum(eigvals, 0.0)
    C_sqrt = eigvecs @ np.diag(np.sqrt(eigvals))

    # QMC 采样
    samples = _sample_max_candidates_qmc(C_sqrt, n_qmc, rng)

    # 经验 SF
    sf = np.zeros(len(gamma))
    for i, g in enumerate(gamma):
        sf[i] = float(np.mean(samples > g))
    sf = np.clip(sf, 0.0, 1.0)

    if scalar:
        return float(sf[0])
    return sf


def exact_cfar_threshold(C, P_fa, n_qmc=20000, rng=None, gamma_bounds=None):
    """精确 CFAR 门限: 求解 P(max|z_k|² > γ) = P_fa.

    二分搜索, 每步 QMC 估计 SF.

    参数:
      C:       (M,M) Hermitian
      P_fa:    float, 目标虚警率
      n_qmc:   int
      rng:     Generator
      gamma_bounds: (lo, hi) 或 None (自动估计)

    返回:
      gamma:   float, 门限
      sf_gamma: float, 门限处的实际 SF
      n_qmc_used: int
    """
    M = C.shape[0]

    # 初始界限
    if gamma_bounds is None:
        # 下界: 最弱候选的 Exp 门限
        min_s2 = float(np.min(np.diag(C).real))
        gamma_lo = min_s2 * np.log(1.0 / P_fa) * 0.1

        # 上界: Bonferroni 最坏情形
        max_s2 = float(np.max(np.diag(C).real))
        gamma_hi = max_s2 * np.log(M / P_fa) * 2.0

        # 验证上下界
        sf_hi = max_survival_function(gamma_hi, C, n_qmc, rng)
        while sf_hi > P_fa and gamma_hi < 1e6:
            gamma_hi *= 2.0
            sf_hi = max_survival_function(gamma_hi, C, n_qmc, rng)
    else:
        gamma_lo, gamma_hi = gamma_bounds

    # 二分搜索
    for _ in range(40):
        gamma_mid = (gamma_lo + gamma_hi) / 2.0
        sf_mid = max_survival_function(gamma_mid, C, n_qmc, rng)

        if sf_mid > P_fa:
            gamma_lo = gamma_mid
        else:
            gamma_hi = gamma_mid

        if gamma_hi - gamma_lo < 1e-6 * max(gamma_hi, 1.0):
            break

    gamma_final = (gamma_lo + gamma_hi) / 2.0
    sf_final = max_survival_function(gamma_final, C, n_qmc, rng)

    return gamma_final, sf_final, n_qmc


# =========================================================================
# 3. 对比: Bonferroni+Exp vs Bonferroni+Gamma vs 精确QMC
# =========================================================================

def compare_cfar_methods(C, P_fa_list=(1e-2, 1e-3, 1e-4), n_qmc=20000):
    """对比三类 CFAR 门限方法: Bonferroni+Exp 与精确 QMC。

    对每个目标 P_fa，计算 Bonferroni+Exp 门限和精确 QMC 门限，
    输出比值以衡量 Bonferroni 近似的保守程度 (ratio < 1 时 Bonferroni 过高估计门限)。

    参数:
      C: (M,M) ndarray, Hermitian 候选协方差矩阵
      P_fa_list: tuple of float, 目标虚警率列表
      n_qmc: int, QMC 采样数（默认 20000）

    返回:
      dict, key=P_fa, value=dict 含 gamma_bf_exp（Bonferroni+Exp门限）,
      gamma_exact（精确QMC门限）, ratio, bf_exp_factor, M, s2_diag
    """
    M = C.shape[0]
    s2_diag = float(np.mean(np.diag(C).real))

    results = {}

    for P_fa in P_fa_list:
        # Bonferroni+Exp (论文)
        gamma_bf_exp = s2_diag * np.log(M / P_fa)

        # 精确 QMC
        gamma_exact, sf_exact, _ = exact_cfar_threshold(C, P_fa, n_qmc)

        results[P_fa] = {
            "gamma_bf_exp": gamma_bf_exp,
            "gamma_exact": gamma_exact,
            "ratio": gamma_exact / max(gamma_bf_exp, 1e-16),
            "bf_exp_factor": np.log(M / P_fa),
            "M": M,
            "s2_diag": s2_diag,
        }

    return results
