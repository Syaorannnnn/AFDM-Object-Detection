"""ID2P 建模: Dirichlet 核直接框架。

物理模型（DAFT域）：
  y[p] = Σ_i h_i · Σ_q Phi_i[p,q] · x[q] + z[p]

其中 Phi_i[p,q] = D_N(q − m_i − p, a_i) · (相位因子),
m_i = α_i + locStep·l_i 为路径i的整数DAFT位置, a_i ∈ (−0.5, 0.5).

导频在DAFT位置0. 对诱饵候选位置k:
  c_k = |r[k']|² / ||h_k||² ≈ |r[k']|²
  其中 k' 是候选签名向量的非零位置.

核心定理（Dirichlet卷积）：
  Σ_{d} D_N(d−m_i, a_i) · D_N(d−m_j, a_j)* = D_N(m_j−m_i, a_i−a_j)

推论：BDLR交叉项耦合独立于诱饵位置k.
  s² = Σ_{i,j} R_{ij} · D_N(m_j−m_i, a_i−a_j) + N0  (位置无关)

候选协方差（仅依赖Dirichlet核）：
  Cov(r[k], r[l]) = Σ_{i,j} R_{ij} · D_N(k−l+m_j−m_i, a_i−a_j) + δ_{kl}·N0

从 id2p.py 迁移的函数：
  compute_id2p_spectrum    — 逐簇分解 ID2P 频谱
  compute_effective_id2p   — 给定 rho 下的期望 ID2P 功率
  compute_null_hotspot_map — 分类 null/hotspot 子载波
  compute_spatial_cov      — MC 估计检测统计量空间协方差

计算复杂度：O(P²) + O(M²) → 替代枚举(4^{P_c}) 和 Monte Carlo.

参考:
  FractionalChannelBuilder.computeDirichletCoeff (MATLAB)
  channel._dirichlet_coeffs (Python)
"""
import numpy as np
from scipy.special import k0 as bessel_k0, gammaincc, gammainccinv, gamma as gamma_func
from scipy.linalg import sqrtm

# 复用现有信道模型工具——使用 deferred import 避免循环依赖
# 这些函数在需要时在函数体内按需导入


# =========================================================================
# 1. Dirichlet 核基础
# =========================================================================

def dirichlet_kernel(x, a, N):
    """D_N(x, a): Dirichlet 核在位置x、分数偏移a处的值。

    D_N(x,a) = sin(π(x−a)) / (N·sin(π(x−a)/N)) · exp(jπ(N−1)(x−a)/N)

    参数:
      x: float 或 ndarray, 整数位置偏移
      a: float, 分数偏移 ∈ (−0.5, 0.5)
      N: int, 子载波数

    返回:
      complex 或 complex ndarray, 核值（已归一化）
    """
    x = np.asarray(x, dtype=float)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    alpha = x - a
    num = np.sin(np.pi * alpha)
    den = N * np.sin(np.pi * alpha / N)
    out = np.zeros(len(x), dtype=complex)
    # 当 alpha/N≈0 mod 1 时 den≈0，核退化为纯相位 exp(jπ(N−1)·alpha/N)
    # 分子分母同时趋零，由 L'Hopital 法则极限为 1·exp(jπ(N−1)·alpha/N)
    safe = np.abs(den) > 1e-15
    out[safe] = (num[safe] / den[safe]) * np.exp(
        1j * np.pi * alpha[safe] * (N - 1) / N
    )
    out[~safe] = np.exp(1j * np.pi * alpha[~safe] * (N - 1) / N)
    if scalar:
        return out[0]
    return out


def dirichlet_inner_product(m_i, a_i, m_j, a_j, N):
    """Dirichlet 核向量内积的闭式：Σ_d D_N(d−m_i,a_i)·D_N(d−m_j,a_j)*.

    通过 Dirichlet 卷积性质:
      Σ_d D_N(d−m_i,a_i)·D_N(d−m_j,a_j)* = D_N(m_j−m_i, a_i−a_j)

    Dirichlet卷积: 两个Dirichlet核内积退化为单个核在位置差处的值。
    对全展开网格(d=0..N-1)严格成立; 截断半径R时近似成立.

    参数:
      m_i: int, 路径i的DAFT整数位置
      a_i: float, 路径i的分数多普勒
      m_j: int, 路径j的DAFT整数位置
      a_j: float, 路径j的分数多普勒
      N: int, 子载波数

    返回:
      complex, Dirichlet 核内积值 D_N(m_j−m_i, a_i−a_j)
    """
    return dirichlet_kernel(m_j - m_i, a_i - a_j, N)


def dirichlet_squared_norm(m, a, N, radius=None, exclude_pilot=True):
    """Dirichlet 核行向量的平方范数: σ² = Σ_d |D_N(d−m, a)|².

    按 Parseval: 全展开时 σ² = 1. 排除导频位置(d=0)和截断时略小于1.

    参数:
      m: int, DAFT位置
      a: float, 分数多普勒
      N: int
      radius: int或None, 截断半径 (None=全部N个位置)
      exclude_pilot: bool, 是否排除d=0 (导频位置)

    返回:
      float, Dirichlet 核行向量的平方范数 σ²
    """
    if radius is None:
        d_range = np.arange(N)
    else:
        d_range = np.arange(max(0, m - radius), min(N, m + radius + 1))
    if exclude_pilot:
        d_range = d_range[d_range != 0]
    coeffs = dirichlet_kernel(d_range - m, a, N)
    return float(np.sum(np.abs(coeffs) ** 2))


# =========================================================================
# 1b. 自动截断半径: 从尾能量损失 ε 反推 R(ε)
# =========================================================================

def tail_energy_loss(R, a, N):
    """截断半径 R 下的 Dirichlet 核尾能量损失率 ε。

    ε(R,a) = 2 · Σ_{d=R+1}^{N/2} |D_N(d, a)|²

    尾能量集中在远离主瓣的 d 位置, 对称性使得单侧能量乘以 2。
    最坏情况在 |a|=0.5；对 a≈0, 尾能量指数级衰减可忽略。

    参数:
      R: int, 截断半径（主瓣保留的上界）
      a: float, 分数多普勒偏移 ∈ (−0.5, 0.5)
      N: int, 子载波数

    返回:
      float, 尾能量损失率 ε ∈ [0, 1]
    """
    if R >= N // 2:
        return 0.0
    d_tail = np.arange(R + 1, N // 2 + 1)
    dk = dirichlet_kernel(d_tail, a, N)
    return float(2.0 * np.sum(np.abs(dk) ** 2))


def auto_radius(epsilon, N, a_max=0.5):
    """从目标尾能量损失率反推 Dirichlet 截断半径。

    渐近公式: R(ε) ≈ 0.203 / ε − 0.5 (最坏情况 |a|=0.5)
    使用二分搜索精确求解 ε(R, a_max) ≤ epsilon.

    参数:
      epsilon: float, 目标尾能量损失率 (典型 0.01-0.05)
      N:       int, 子载波数
      a_max:   float, 最坏分数多普勒 (默认 0.5)

    返回:
      R: int, 自动确定的截断半径
    """
    # 渐近估计作为初值
    R_init = max(1, int(np.ceil(0.203 / max(epsilon, 1e-6) - 0.5)))
    R_lo = max(1, int(R_init * 0.5))
    R_hi = min(N // 2, int(R_init * 3.0))

    # 扩展上界直到满足约束
    for _ in range(20):
        if tail_energy_loss(R_hi, a_max, N) <= epsilon:
            break
        R_hi = min(N // 2, R_hi * 2)
    else:
        return N // 2

    # 二分搜索
    for _ in range(30):
        R_mid = (R_lo + R_hi) // 2
        if R_mid == R_lo:
            break
        if tail_energy_loss(R_mid, a_max, N) <= epsilon:
            R_hi = R_mid
        else:
            R_lo = R_mid

    return R_hi


# =========================================================================
# 1c. Gamma 尾部修正: c_k ~ Gamma(α, θ)
# =========================================================================

def gamma_shape_parameter(R):
    """从截断半径推导 Gamma 形状参数 α。

    α = (2R+1) / (2R+3)

    物理解释: Dirichlet 核截断将能量集中于 2R+1 个有效位置,
    减少有效自由度, 方差膨胀因子 ≈ 1 + 2/(2R+1).
    Var(c_k) ≈ (s²)² · (1 + 2/(2R+1)) → α = 1/(1 + 2/(2R+1)).

    参数:
      R: int, Dirichlet 截断半径

    返回:
      alpha: float, Gamma 形状参数 ∈ (0, 1]
    """
    return (2.0 * R + 1.0) / (2.0 * R + 3.0)


# =========================================================================
# 2. 路径几何参数 → Dirichlet 耦合
# =========================================================================

def compute_path_daft_positions(delays, dopplers, n_sc, loc_step):
    """计算所有路径的DAFT域整数位置和分数部分。

    DAFT位置 = (round(doppler) + loc_step * delay) mod n_sc,
    分数多普勒 = doppler − round(doppler).

    参数:
      delays: (P,) int 或 ndarray, 路径延迟索引
      dopplers: (P,) float 或 ndarray, 路径多普勒值
      n_sc: int, 子载波数
      loc_step: int, DAFT域每延迟步进对应的位置偏移

    返回:
      m_i: (P,) int, 整数DAFT位置
      a_i: (P,) float, 分数多普勒 ∈ (−0.5, 0.5]
    """
    delays = np.asarray(delays, dtype=int)
    dopplers = np.asarray(dopplers, dtype=float)
    alpha_int = np.round(dopplers).astype(int)
    a_i = dopplers - alpha_int
    m_i = (alpha_int + loc_step * delays) % n_sc
    return m_i, a_i


def compute_dirichlet_s2(m_i, a_i, R_bdlr, N, N0=0.0, radius=None, epsilon=None,
                          exclude_pilot=True):
    """从Dirichlet核计算诱饵位置的有效ID2P功率s²。

    s² = Σ_{i,j} R_{ij} · D_N(m_j−m_i, a_i−a_j) + N0

    若 radius 和 epsilon 同时指定, radius 优先; 否则用 epsilon 自动计算.

    参数:
      m_i:       (P,) int, 路径DAFT位置
      a_i:       (P,) float, 分数多普勒
      R_bdlr:    (P,P) complex, 路径增益协方差矩阵
      N:         int, 子载波数
      N0:        float, 噪声功率
      radius:    int或None, Dirichlet截断半径
      epsilon:   float或None, 尾能量损失目标 (0.01=1%)
      exclude_pilot: bool

    返回:
      s2: float, 有效ID2P功率（标量, 位置无关）
    """
    P = len(m_i)
    R_bdlr = np.asarray(R_bdlr, dtype=complex)
    if R_bdlr.ndim == 0:
        R_bdlr = np.array([[R_bdlr]])

    # 自动半径
    if radius is None and epsilon is not None:
        radius = auto_radius(epsilon, N)

    # 每个路径的归一化因子: σ²_i (排除导频/截断后)
    sigma2_i = np.array([
        dirichlet_squared_norm(m_i[i], a_i[i], N, radius, exclude_pilot)
        for i in range(P)
    ])

    # 对角项: R_{ii} · σ²_i (自耦合)
    s2 = float(np.sum(np.diag(R_bdlr).real * sigma2_i))

    # 非对角项: R_{ij} · D_N(m_j−m_i, a_i−a_j) · √(σ²_i·σ²_j)
    for i in range(P):
        for j in range(i + 1, P):
            if abs(R_bdlr[i, j]) < 1e-15:
                continue
            dip = dirichlet_inner_product(m_i[i], a_i[i], m_i[j], a_i[j], N)
            cross = R_bdlr[i, j] * dip * np.sqrt(sigma2_i[i] * sigma2_i[j])
            # R_bdlr Hermitian: 交叉项贡献 2·Re(cross)
            if j < P:
                s2 += 2.0 * float(cross.real)

    s2 += N0
    return max(s2, 1e-30)


# =========================================================================
# 3. 候选协方差与M_eff
# =========================================================================

def compute_candidate_covariance(candidate_positions, m_i, a_i, R_bdlr, N, N0=0.0):
    """计算诱饵候选位置间的检测统计量协方差矩阵。

    Cov(r[pos_k], r[pos_l]) = Σ_{i,j} R_{ij} · D_N(pos_k−pos_l+m_j−m_i, a_i−a_j) + δ_{kl}·N0

    参数:
      candidate_positions: (M,) int, 诱饵候选的DAFT位置
      m_i, a_i, R_bdlr, N, N0: 同上

    返回:
      cov: (M,M) complex, 候选协方差矩阵
    """
    M = len(candidate_positions)
    P = len(m_i)
    cov = np.zeros((M, M), dtype=complex)

    # 基础 s² (共用)
    s2 = compute_dirichlet_s2(m_i, a_i, R_bdlr, N, N0)

    for k in range(M):
        for l in range(k, M):
            if k == l:
                cov[k, k] = s2
            else:
                delta_pos = candidate_positions[k] - candidate_positions[l]
                val = 0.0 + 0.0j
                for i in range(P):
                    for j in range(P):
                        d = dirichlet_kernel(
                            delta_pos + m_i[j] - m_i[i],
                            a_i[i] - a_i[j], N
                        )
                        val += R_bdlr[i, j] * d
                cov[k, l] = val
                cov[l, k] = np.conj(val)

    return cov


def compute_effective_candidates(candidate_positions, m_i, a_i, R_bdlr, N, N0=0.0):
    """从候选协方差矩阵的特征值计算有效独立候选数。

    M_eff = (Σ λ_k)² / Σ λ_k²  (Raghavan, IEEE TAES 2017)

    参数同 compute_candidate_covariance.
    """
    cov = compute_candidate_covariance(
        candidate_positions, m_i, a_i, R_bdlr, N, N0
    )
    # 取实部作相关矩阵（协方差为复对称但正半定, 特征值实数）
    eigvals = np.linalg.eigvalsh(cov.real)
    eigvals = np.maximum(eigvals, 0.0)
    sum_eig = float(np.sum(eigvals))
    sum_sq = float(np.sum(eigvals ** 2))
    if sum_sq < 1e-30:
        return float(len(candidate_positions))
    M_eff = sum_eig ** 2 / sum_sq
    return max(min(M_eff, len(candidate_positions)), 1.0)


# =========================================================================
# 4. 分布函数
# =========================================================================

def survival_c_k_exp(x, s2):
    """Exp 尾生存函数: F̄(x) = exp(−x / s²).

    c_k ~ Exp(1/s²) 时，生存函数为闭合指数形式。
    用于计算 H0 下检测统计量超过门限的概率。

    参数:
      x: float 或 ndarray, 检测统计量值 (≥0)
      s2: float, ID2P 有效功率（指数分布尺度倒数 = 均值）

    返回:
      float 或 ndarray, 生存函数值 ∈ [0, 1]
    """
    x = np.asarray(x, dtype=float)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    sf = np.exp(-np.maximum(x, 0.0) / s2)
    sf = np.clip(sf, 0.0, 1.0)
    if scalar:
        return float(sf[0])
    return sf


def survival_c_k_gamma(x, s2, alpha):
    """Gamma 尾生存函数: F̄(x) = Γ(α, x/θ) / Γ(α), θ = s²/α.

    gammaincc(a, x) = Γ(a, x)/Γ(a) 为正则化上不完全 Gamma 函数。

    参数:
      x:     float 或 ndarray, 检测统计量值
      s2:    float, E[c_k] = αθ（Gamma 均值）
      alpha: float, 形状参数 ∈ (0, 1]

    返回:
      float 或 ndarray, 生存函数值 ∈ [0, 1]
    """
    x = np.asarray(x, dtype=float)
    scalar = x.ndim == 0
    x = np.atleast_1d(x)
    theta = s2 / alpha
    out = np.zeros_like(x)
    mask = x > 0
    # scipy.special.gammaincc = Γ(a,x)/Γ(a) — 正则化上不完全 Gamma
    out[mask] = gammaincc(alpha, x[mask] / theta)
    out[~mask] = 1.0
    if scalar:
        return float(out[0])
    return out


# =========================================================================
# 5. CFAR门限
# =========================================================================

def cfar_threshold_exp(m_i, a_i, R_bdlr, N, N0, P_fa,
                        candidate_positions=None, radius=None, epsilon=None):
    """Exp-尾 CFAR 门限 (论文兼容形式, 但s²来自Dirichlet核).

    γ = s² · ln(M_eff / P_fa)

    参数:
      m_i: (P,) int, 活跃路径DAFT整数位置
      a_i: (P,) float, 活跃路径分数多普勒
      R_bdlr: (P,P) complex, 路径增益协方差矩阵
      N: int, 子载波数
      N0: float, 噪声功率
      P_fa: float, 目标虚警率
      candidate_positions: (M,) int 或 None, 候选DAFT位置（None则M_eff=1）
      radius: int 或 None, Dirichlet 截断半径
      epsilon: float 或 None, 尾能量损失率目标（radius 未指定时使用）

    返回:
      gamma: float, CFAR 门限
      s2: float, 有效 ID2P 功率
      M_eff: float, 有效候选数
    """
    s2 = compute_dirichlet_s2(m_i, a_i, R_bdlr, N, N0, radius, epsilon)

    if candidate_positions is not None and len(candidate_positions) > 0:
        M_eff = compute_effective_candidates(
            candidate_positions, m_i, a_i, R_bdlr, N, N0
        )
    else:
        M_eff = 1.0

    gamma = s2 * np.log(M_eff / P_fa)
    return gamma, s2, M_eff


def cfar_threshold_gamma(m_i, a_i, R_bdlr, N, N0, P_fa,
                          candidate_positions=None, radius=None, epsilon=None,
                          alpha=None):
    """Gamma-尾 CFAR 门限 (Dirichlet核 + 自由度修正).

    c_k ~ Gamma(α, θ), E[c_k] = s², θ = s²/α.
    α = (2R+1)/(2R+3) 或显式指定.

    门限反演: γ = θ · gammainccinv(α, P_fa / M_eff)
    若M_eff>1则做Bonferroni: gammainccinv(α, P_fa/M_eff).

    参数:
      m_i: (P,) int, 活跃路径DAFT整数位置
      a_i: (P,) float, 活跃路径分数多普勒
      R_bdlr: (P,P) complex, 路径增益协方差矩阵
      N: int, 子载波数
      N0: float, 噪声功率
      P_fa: float, 目标虚警率
      candidate_positions: (M,) int 或 None, 候选DAFT位置
      radius: int 或 None, Dirichlet 截断半径
      epsilon: float 或 None, 尾能量损失率目标
      alpha: float 或 None, Gamma 形状参数（None 则自动推导）

    返回:
      gamma: float, CFAR 门限
      s2: float, 有效 ID2P 功率
      M_eff: float, 有效候选数
      alpha: float, 使用的 Gamma 形状参数
    """
    s2 = compute_dirichlet_s2(m_i, a_i, R_bdlr, N, N0, radius, epsilon)
    R_eff = radius if radius is not None else auto_radius(
        epsilon if epsilon is not None else 0.05, N
    )

    if alpha is None:
        alpha = gamma_shape_parameter(R_eff)

    if candidate_positions is not None and len(candidate_positions) > 0:
        M_eff = compute_effective_candidates(
            candidate_positions, m_i, a_i, R_bdlr, N, N0
        )
    else:
        M_eff = 1.0

    theta = s2 / alpha
    # gammainccinv(a, y) = x such that gammaincc(a, x) = y
    p_per_candidate = P_fa / M_eff
    # 数值安全: p极小时用渐近: −ln(p) ≈ x/θ − (1−α)·ln(x/θ) + lnΓ(α)
    # 对α∈(0,1], gammainccinv 在 p < 1e-15 时可能underflow
    if p_per_candidate < 1e-15:
        # 渐近: Γ(α,x/θ)/Γ(α) ≈ (x/θ)^{α−1}·exp(−x/θ)/Γ(α)
        # → x/θ ≈ −ln(p·Γ(α))—对α→1退化为exp
        log_pg = -np.log(p_per_candidate * gamma_func(alpha) + 1e-300)
        gamma = theta * log_pg
    else:
        gamma = theta * float(gammainccinv(alpha, p_per_candidate))

    return gamma, s2, M_eff, alpha


# 向后兼容别名
cfar_threshold_dirichlet = cfar_threshold_gamma


# =========================================================================
# 6. BDLR 推广
# =========================================================================

def build_bdlr_covariance(gains, cluster_labels, rho_per_cluster):
    """从簇结构构建 BDLR 路径增益协方差矩阵。

    R_{ij} = {
        g_i · g_j · ρ_c    for i≠j 同簇 c
        g_i²              for i=j
        0                  for 不同簇
    }

    参数:
      gains:           (P,) float, 各路径增益幅度
      cluster_labels:  (P,) int, 簇编号 0..C-1
      rho_per_cluster: (C,) float, 每簇的相关度 ρ ∈ [0, 1]

    返回:
      R: (P, P) complex, 路径增益协方差矩阵 (Hermitian)
    """
    gains = np.asarray(gains, dtype=float)
    cluster_labels = np.asarray(cluster_labels, dtype=int)
    rho_per_cluster = np.asarray(rho_per_cluster, dtype=float)
    P = len(gains)

    R = np.zeros((P, P), dtype=complex)
    for i in range(P):
        R[i, i] = gains[i] ** 2
        for j in range(i + 1, P):
            if cluster_labels[i] == cluster_labels[j]:
                c = cluster_labels[i]
                R[i, j] = rho_per_cluster[c] * gains[i] * gains[j]
                R[j, i] = np.conj(R[i, j])

    return R


def _sample_bdlr_gains_unit_var(n_paths, cluster_labels, rho_per_cluster, rng):
    """采样 BDLR 相关复增益 — 单位边际方差。

    每簇c: common ~ CN(0, ρ_c), independent_i ~ CN(0, 1−ρ_c).
    h_i = common_c + independent_i,  Var[h_i] = 1.

    参数:
      n_paths:         int
      cluster_labels:  (P,) int
      rho_per_cluster: (C,) float
      rng:             numpy Generator

    返回:
      gains: (P,) complex128
    """
    P = n_paths
    gains = np.zeros(P, dtype=complex)
    n_clusters = int(cluster_labels.max()) + 1 if P > 0 else 0

    for c in range(n_clusters):
        members = np.where(cluster_labels == c)[0]
        rho = rho_per_cluster[c]
        common = (np.sqrt(rho / 2.0)
                  * (rng.standard_normal() + 1j * rng.standard_normal()))
        for idx in members:
            indep = (np.sqrt((1.0 - rho) / 2.0)
                     * (rng.standard_normal() + 1j * rng.standard_normal()))
            gains[idx] = common + indep
    return gains


def mc_id2p_dirichlet_bdlr(delays, dopplers, gains_true, cluster_labels,
                             rho_per_cluster, N, c1, radius, N0, n_mc,
                             rng=None, pilot_pos=0):
    """Monte Carlo ID2P 仿真 — BDLR 相关增益版。

    用 _sample_bdlr_gains_unit_var 生成单位方差相关增益,
    乘以 gains_true 得到目标边际方差。

    参数:
      delays: (P,) int, 路径延迟索引
      dopplers: (P,) float, 路径多普勒值
      gains_true: (P,) float, 路径增益幅度真值
      cluster_labels: (P,) int, 每径簇编号 0..C-1
      rho_per_cluster: (C,) float, 每簇相关系数 ∈ [0, 1]
      N: int, 子载波数
      c1: float, chirp 参数
      radius: int, Dirichlet 展宽半径
      N0: float, 噪声功率
      n_mc: int, Monte Carlo 试验次数
      rng: numpy Generator 或 None, 随机数生成器
      pilot_pos: int, 导频 DAFT 位置（默认 0）

    返回:
      ck_all: (n_mc*n_decoy,) float, 所有 trial 各诱饵位置的 c_k（展平一维）
      ck_per_trial: (n_mc, n_decoy) float, 每 trial 各诱饵位置的 c_k
    """
    if rng is None:
        rng = np.random.default_rng()

    loc_step = int(round(2.0 * N * c1)) % N
    n_paths = len(delays)
    gains_true = np.asarray(gains_true, dtype=float)
    active_mask = gains_true > 1e-15
    active_idx = np.where(active_mask)[0]
    n_active = len(active_idx)

    from channel import build_path_matrix as _bpm
    m_all, a_all = compute_path_daft_positions(delays, dopplers, N, loc_step)
    decoy_idx = np.where(~active_mask)[0]
    n_decoy = len(decoy_idx)

    if n_decoy == 0:
        return np.array([]), np.array([])

    decoy_positions = m_all[decoy_idx]
    ck_per_trial = np.zeros((n_mc, n_decoy))

    # 活跃路径的固定几何 Phi
    Phi_active_fixed = [
        _bpm(int(delays[a]), dopplers[a], N, loc_step, radius)
        for a in active_idx
    ]

    for t in range(n_mc):
        # BDLR 增益: 单位方差 → 乘以 gains_true 到目标方差
        gains_bdlr = _sample_bdlr_gains_unit_var(
            n_paths, cluster_labels, rho_per_cluster, rng
        )
        gains_mc = gains_bdlr * gains_true  # Var[gains_mc[i]] = gains_true[i]²

        # 各路径共用同一组QPSK数据 (物理正确)
        qpsk = (2.0 * (rng.integers(0, 2, N).astype(float) - 0.5) +
                1j * 2.0 * (rng.integers(0, 2, N).astype(float) - 0.5)) / np.sqrt(2)
        qpsk[pilot_pos] = 0.0

        e_id2p = np.zeros(N, dtype=complex)
        for a_idx, a in enumerate(active_idx):
            e_id2p += gains_mc[a] * (Phi_active_fixed[a_idx] @ qpsk)

        z = np.sqrt(N0 / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
        e_id2p += z

        for d_idx, d in enumerate(decoy_idx):
            pos_d = int(m_all[d])
            ck_per_trial[t, d_idx] = float(
                (e_id2p[pos_d] * e_id2p[pos_d].conjugate()).real
            )

    return ck_per_trial.ravel(), ck_per_trial


# =========================================================================
# 6. MC验证: DAFT域全仿真
# =========================================================================

def mc_id2p_dirichlet(delays, dopplers, gains_true, N, c1, radius,
                       N0, n_mc, rng=None, pilot_pos=0):
    """Monte Carlo ID2P仿真: 使用完整DAFT域信道模型。

    每trial:
      1. 对活跃路径构建 build_path_matrix → Phi_i
      2. 用随机QPSK数据和CN(0,1)信道生成e_id2p
      3. 计算诱饵候选位置的c_k

    参数:
      delays: (P,) int, 路径延迟索引
      dopplers: (P,) float, 路径多普勒值
      gains_true: (P,) float, 路径增益幅度真值
      N: int, 子载波数
      c1: float, chirp 参数
      radius: int, Dirichlet 展宽半径
      N0: float, 噪声功率
      n_mc: int, Monte Carlo 试验次数
      rng: numpy Generator 或 None, 随机数生成器
      pilot_pos: int, 导频 DAFT 位置（默认 0）

    返回:
      ck_all: (n_mc*n_decoy,) float, 所有 trial 各诱饵位置的 c_k（展平一维）
      ck_per_trial: (n_mc, n_decoy) float, 每 trial 各诱饵位置的 c_k
    """
    if rng is None:
        rng = np.random.default_rng()

    loc_step = int(round(2.0 * N * c1)) % N
    n_paths = len(delays)
    gains_true = np.asarray(gains_true, dtype=float)
    active_mask = gains_true > 1e-15
    active_idx = np.where(active_mask)[0]
    n_active = len(active_idx)

    from channel import build_path_matrix as _bpm

    # 所有候选位置 (包括活跃和诱饵)
    m_all, a_all = compute_path_daft_positions(delays, dopplers, N, loc_step)
    decoy_idx = np.where(~active_mask)[0]
    n_decoy = len(decoy_idx)

    if n_decoy == 0:
        return np.array([]), np.array([])

    # 诱饵候选的DAFT位置
    decoy_positions = m_all[decoy_idx]

    ck_per_trial = np.zeros((n_mc, n_decoy))

    for t in range(n_mc):
        # 生成活跃路径的Phi矩阵
        Phi_active = [
            _bpm(int(delays[a]), dopplers[a], N, loc_step, radius)
            for a in active_idx
        ]

        # 生成随机信道 (独立增益 + QPSK数据)
        e_id2p = np.zeros(N, dtype=complex)
        for a_idx, a in enumerate(active_idx):
            # 随机QPSK数据符号
            qpsk = (2.0 * (rng.integers(0, 2, N).astype(float) - 0.5) +
                    1j * 2.0 * (rng.integers(0, 2, N).astype(float) - 0.5)) / np.sqrt(2)
            qpsk[pilot_pos] = 0.0  # 导频位置无数据
            h_c = (rng.standard_normal() + 1j * rng.standard_normal()) / np.sqrt(2)
            # ID2P贡献: h_c * Phi_a * x_data
            e_id2p += gains_true[a] * h_c * (Phi_active[a_idx] @ qpsk)

        # 加噪声
        z = np.sqrt(N0 / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
        e_id2p += z

        # 计算诱饵位置的c_k (对整数Doppler候选, h_k为单位向量)
        for d_idx, d in enumerate(decoy_idx):
            # 候选的DAFT位置
            pos_d = int(m_all[d])
            # c_k = |e_id2p[pos_d]|²  (候选签名为单位向量)
            ck_per_trial[t, d_idx] = float((e_id2p[pos_d] *
                                            e_id2p[pos_d].conjugate()).real)

    return ck_per_trial.ravel(), ck_per_trial


def validate_dirichlet_vs_mc(delays, dopplers, gains_true, N, c1, radius,
                              N0, n_mc=5000, P_fa_targets=(1e-2, 1e-3, 1e-4),
                              seed=42):
    """完整验证管线: Dirichlet解析 vs DAFT MC。

    依次执行: s² 计算、MC 采样、KS 检验、PIT 均匀性、M_eff、CFAR 门限对比。
    返回诊断字典，含各步骤的定量结果。

    参数:
      delays: (P,) int, 路径延迟索引
      dopplers: (P,) float, 路径多普勒值
      gains_true: (P,) float, 路径增益幅度真值
      N: int, 子载波数
      c1: float, chirp 参数
      radius: int, Dirichlet 展宽半径
      N0: float, 噪声功率
      n_mc: int, MC 试验次数（默认 5000）
      P_fa_targets: tuple of float, 目标虚警率列表
      seed: int, 随机种子

    返回:
      dict, 含 N, P, radius, N0, s2_dirichlet, s2_mc, ks_stat, ks_pit,
      results（每 P_fa 的 gamma_dirichlet, fa_dirichlet, gamma_paper, fa_paper, s2, M_eff）
    """
    rng = np.random.default_rng(seed)
    loc_step = int(round(2.0 * N * c1)) % N

    delays = np.asarray(delays, dtype=int)
    dopplers = np.asarray(dopplers, dtype=float)
    gains_true = np.asarray(gains_true, dtype=float)
    active_mask = gains_true > 1e-15

    # Dirichlet参数
    m_i, a_i = compute_path_daft_positions(delays, dopplers, N, loc_step)
    P = len(delays)

    # BDLR矩阵: 独立增益 → 对角
    R_bdlr = np.diag(gains_true[active_mask] ** 2)
    m_active = m_i[active_mask]
    a_active = a_i[active_mask]

    # 诱饵候选
    decoy_idx = np.where(~active_mask)[0]
    decoy_positions = m_i[decoy_idx]
    n_decoy = len(decoy_idx)

    print(f"=== Dirichlet核 ID2P验证 ===")
    print(f"N={N}, P={P}, R={radius}, N0={N0}")
    print(f"活跃路径: {np.where(active_mask)[0]}, 诱饵: {decoy_idx}")
    print(f"路径DAFT位置: {m_i}")
    print(f"分数多普勒: {a_i}")
    print()

    # --- S1: s² 计算 ---
    print("--- S1: Dirichlet s² ---")
    s2 = compute_dirichlet_s2(m_active, a_active, R_bdlr, N, N0, radius)
    # 每路径的自耦合
    for i in range(len(m_active)):
        sig2 = dirichlet_squared_norm(m_active[i], a_active[i], N, radius)
        print(f"  路径 {np.where(active_mask)[0][i]}: σ²_i = {sig2:.6f} "
              f"(m={m_active[i]}, a={a_active[i]:.4f})")
    # 交叉项
    for i in range(len(m_active)):
        for j in range(i + 1, len(m_active)):
            dip = dirichlet_inner_product(
                m_active[i], a_active[i], m_active[j], a_active[j], N
            )
            print(f"  cross({i},{j}): D_N = {dip.real:.6f}{dip.imag:+.6f}j")
    print(f"  s² = {s2:.6e}")
    print()

    # --- S2: MC采样 ---
    print(f"--- S2: MC采样 (n_mc={n_mc}) ---")
    ck_all, ck_mat = mc_id2p_dirichlet(
        delays, dopplers, gains_true, N, c1, radius, N0, n_mc, rng
    )
    if len(ck_all) == 0:
        print("  无诱饵候选, 跳过")
        return {}
    print(f"  样本数: {len(ck_all)}")
    print(f"  mean: {np.mean(ck_all):.4e}, std: {np.std(ck_all):.4e}")
    print(f"  median: {np.median(ck_all):.4e}")
    print(f"  99th: {np.percentile(ck_all, 99):.4e}")
    print(f"  99.9th: {np.percentile(ck_all, 99.9):.4e}")
    s2_mc = float(np.mean(ck_all))
    print(f"  MC s² = {s2_mc:.6e} vs Dirichlet s² = {s2:.6e} "
          f"(ratio={s2/s2_mc:.4f})")
    print()

    # --- S3: KS检验 (Exp(s²) vs 经验) ---
    print("--- S3: KS检验 ---")
    from scipy.stats import kstest
    ck_sorted = np.sort(ck_all)
    exp_cdf = 1.0 - np.exp(-ck_sorted / s2)
    emp_cdf = np.arange(1, len(ck_all) + 1) / len(ck_all)
    ks_stat = float(np.max(np.abs(exp_cdf - emp_cdf)))
    print(f"  KS(s²_dirichlet): {ks_stat:.4f}")

    # 对比: KS(MC s²)
    exp_mc_cdf = 1.0 - np.exp(-ck_sorted / s2_mc)
    ks_mc = float(np.max(np.abs(exp_mc_cdf - emp_cdf)))
    print(f"  KS(s²_mc):        {ks_mc:.4f}")
    print()

    # --- S4: PIT均匀性 ---
    print("--- S4: PIT ---")
    pit = np.exp(-ck_all / s2)
    pit_sorted = np.sort(pit)
    n_pit = len(pit)
    ks_pit = float(np.max(np.abs(pit_sorted - np.arange(1, n_pit + 1) / n_pit)))
    print(f"  KS(PIT): {ks_pit:.4f}")
    for lo, hi, label in [(0, 0.25, "[0,.25)"), (0.25, 0.5, "[.25,.5)"),
                           (0.5, 0.75, "[.5,.75)"), (0.75, 1.01, "[.75,1]")]:
        frac = np.mean((pit >= lo) & (pit < hi))
        print(f"    {label}: {frac:.4f}")
    print()

    # --- S5: M_eff ---
    print("--- S5: 候选相关性 ---")
    if n_decoy > 1:
        M_eff = compute_effective_candidates(
            decoy_positions, m_active, a_active, R_bdlr, N, N0
        )
        print(f"  M_decoy = {n_decoy}, M_eff = {M_eff:.2f}")
        # 协方差矩阵
        cov = compute_candidate_covariance(
            decoy_positions, m_active, a_active, R_bdlr, N, N0
        )
        corr_matrix = np.abs(cov.real) / np.sqrt(np.diag(cov.real)[:, None] *
                                                  np.diag(cov.real)[None, :])
        print(f"  候选相关系数范围: [{np.min(corr_matrix[~np.eye(n_decoy, dtype=bool)]):.4f}, "
              f"{np.max(corr_matrix[~np.eye(n_decoy, dtype=bool)]):.4f}]")
    print()

    # --- S6: CFAR门限 ---
    print("--- S6: CFAR门限 vs MC ---")
    n_val = 20000
    rng_val = np.random.default_rng(99999)
    ck_val, ck_val_mat = mc_id2p_dirichlet(
        delays, dopplers, gains_true, N, c1, radius, N0, n_val, rng_val
    )
    if len(ck_val) > 0:
        ck_val_mat_2d = ck_val_mat  # (n_val, n_decoy)
        max_per_trial = np.max(ck_val_mat_2d, axis=1)
    else:
        max_per_trial = np.array([])

    results = {}
    for P_fa in P_fa_targets:
        gamma_d, s2_d, M_eff_d, sf_d = cfar_threshold_dirichlet(
            m_active, a_active, R_bdlr, N, N0, P_fa, decoy_positions, radius
        )
        # 论文CFAR
        M = max(n_decoy, 1)
        gamma_paper = s2_mc * np.log(M / P_fa) if s2_mc > 0 else 0

        fa_dirichlet = float(np.mean(max_per_trial > gamma_d)) if len(max_per_trial) > 0 else -1
        fa_paper = float(np.mean(max_per_trial > gamma_paper)) if len(max_per_trial) > 0 else -1

        print(f"  P_fa={P_fa}:")
        print(f"    Dirichlet gamma = {gamma_d:.4e} (s²={s2_d:.4e}, M_eff={M_eff_d:.2f})")
        print(f"    实际FA = {fa_dirichlet:.6f} (rel_err={abs(fa_dirichlet-P_fa)/max(P_fa,1e-9):.2f})")
        print(f"    论文gamma = {gamma_paper:.4e}, 实际FA = {fa_paper:.6f}")
        results[P_fa] = {
            "gamma_dirichlet": gamma_d, "fa_dirichlet": fa_dirichlet,
            "gamma_paper": gamma_paper, "fa_paper": fa_paper,
            "s2": s2_d, "M_eff": M_eff_d,
        }

    return {
        "N": N, "P": P, "radius": radius, "N0": N0,
        "s2_dirichlet": s2,
        "s2_mc": s2_mc,
        "ks_stat": ks_stat,
        "ks_pit": ks_pit,
        "results": results,
    }


# =========================================================================
# 7. ID2P 频谱分解（从 id2p.py 迁移）
# =========================================================================

def compute_id2p_spectrum(Phi_list, cluster_labels, n_data, pilot_idx, data_idx):
    """
    逐簇分解 ID2P 频谱。

    参数:
      Phi_list:       length P list of (N,N) 每径的 Dirichlet 展宽矩阵
      cluster_labels: (P,) int 每径归属的簇编号 0..C-1
      n_data:         int 数据子载波数
      pilot_idx:      int 导频在 DAFT 域的索引
      data_idx:       (n_data,) int 数据子载波索引

    返回:
      B_by_cluster: (C, n_data) float 每簇每子载波的 B_c(j)
      D_by_cluster: (C, n_data) float 每簇每子载波的 Delta_c(j)
      B_total:      (n_data,) float    sum_c B_c(j)
      D_total:      (n_data,) float    sum_c Delta_c(j)
    """
    n_clusters = cluster_labels.max() + 1
    A_by_cluster = np.zeros((n_clusters, n_data), dtype=complex)
    B_by_cluster = np.zeros((n_clusters, n_data))

    for i, Phi_i in enumerate(Phi_list):
        c = cluster_labels[i]
        row = Phi_i[pilot_idx, :][data_idx]  # 导频位置到各数据子载波的耦合
        A_by_cluster[c] += row
        B_by_cluster[c] += np.abs(row) ** 2

    D_by_cluster = np.abs(A_by_cluster) ** 2 - B_by_cluster
    B_total = B_by_cluster.sum(axis=0)
    D_total = D_by_cluster.sum(axis=0)
    return B_by_cluster, D_by_cluster, B_total, D_total


def compute_effective_id2p(B_total, D_total, rho, gain_var):
    """
    给定相关度 rho 下的期望 ID2P 功率。

    E[|H(0, j)|^2] = gain_var * (B_total(j) + rho * D_total(j))

    验证: rho=0 -> gain_var * B_total (i.i.d. 基线)
          rho=1 -> gain_var * (B_total + D_total) (全相关)

    参数:
      B_total: (n_data,) float, 每子载波的对角自耦合项 B(j)
      D_total: (n_data,) float, 每子载波的交叉耦合项 Delta(j)
      rho: float, BDLR 相关度 ∈ [0, 1]
      gain_var: float, 路径增益方差

    返回:
      (n_data,) float, 各子载波的期望 ID2P 功率
    """
    return gain_var * (B_total + rho * D_total)


def compute_null_hotspot_map(D_total):
    """
    分类每个数据子载波为 null 或 hotspot。

    null: D_total(j) < 0  → 相关导致干扰相消
    hotspot: D_total(j) > 0  → 相关导致干扰增强

    参数:
      D_total: (n_data,) float, 每子载波的交叉耦合项 Delta(j)

    返回:
      is_null: (n_data,) bool, 各子载波是否为 null（干扰相消）
      is_hotspot: (n_data,) bool, 各子载波是否为 hotspot（干扰增强）
      n_null: int, null 子载波数量
      n_hotspot: int, hotspot 子载波数量
    """
    is_null = D_total < 0
    is_hotspot = D_total > 0
    return is_null, is_hotspot, int(is_null.sum()), int(is_hotspot.sum())


def compute_spatial_cov(
    delays, dopplers, cluster_labels, n_sc, c1, radius,
    pilot_idx, data_idx, n_mc, rho, n_clusters, rng=None
):
    """
    Monte Carlo 估计 ID2P 检测统计量的空间协方差矩阵。

    对每对数据子载波 (j, j'), 估计 Cov(|H(pilot, j)|^2, |H(pilot, j')|^2)。

    参数:
      delays:       (P,) 路径延迟
      dopplers:     (P,) 路径多普勒
      cluster_labels: (P,) int
      n_sc:         int 子载波数
      c1:           float chirp 参数
      radius:       int Dirichlet 展宽半径
      pilot_idx:    int
      data_idx:     (n_data,)
      n_mc:         int Monte Carlo 次数
      rho:          float BDLR rho
      n_clusters:   int
      rng:          numpy Generator

    返回:
      cov: (n_data, n_data) float64 协方差矩阵
    """
    if rng is None:
        rng = np.random.default_rng()

    n_data = len(data_idx)
    n_paths = len(delays)

    # 预先构建所有路径的固定-几何 Phi 矩阵
    from channel import build_path_matrix as _bpm, bdlr_gains as _bdlr
    loc_step = int(round(2.0 * n_sc * c1)) % n_sc
    Phi_fixed = [
        _bpm(int(delays[i]), dopplers[i], n_sc, loc_step, radius)
        for i in range(n_paths)
    ]

    power_samples = np.zeros((n_mc, n_data))
    for t in range(n_mc):
        gains = _bdlr(n_paths, n_clusters, rho, rng)
        row = np.zeros(n_data, dtype=complex)
        for i in range(n_paths):
            row += gains[i] * Phi_fixed[i][pilot_idx, :][data_idx]
        power_samples[t, :] = np.abs(row) ** 2

    # 无偏协方差
    cov = np.cov(power_samples, rowvar=False)
    return cov
