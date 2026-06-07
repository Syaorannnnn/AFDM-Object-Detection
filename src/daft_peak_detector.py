"""GLRT DAFT 峰值检测器：全 DAFT 域二维匹配滤波 + 多层优化。

优化模式:
  kernel_mode:
    'dirichlet'          — 标准 Dirichlet 核 + FFT 互相关 (基线)
    'dirichlet_truncated' — 截断 Dirichlet 核 (auto_radius) + 直接互相关
    'kaiser_bessel'      — Kaiser-Bessel 核近似 (指数衰减尾部)

  search_mode:
    'full'            — 全 N×N_a 网格搜索 (基线)
    'two_stage'       — 第一级 daft_peak 预筛 top-K, 第二级 GLRT 精检
    'coarse_to_fine'  — 粗步长 Δa 全扫描 → 细步长 Δa 局部细化

  use_lookup: 预计算并缓存所有 Dirichlet/截断核 (消除运行时核计算开销)
"""

import time
import numpy as np
from id2p_dirichlet import dirichlet_kernel, auto_radius, dirichlet_inner_product


# =========================================================================
# 共享工具函数：峰值二次曲面插值 + quiet-bin 噪声估计
# =========================================================================

def fit_peak_quadratic_2d(surface, peak_row, peak_col):
    """对 2D 曲面在整数峰值邻域做二元二次曲面插值。

    在 (peak_row, peak_col) 的 3×3 邻域上拟合模型:
        z = a·x² + b·y² + c·x·y + d·x + e·y + f
    闭合解出亚网格峰值高度与偏移量，消除 scalloping loss。

    参数
    ----------
    surface : ndarray (N_rows, N_cols) float
        2D 检测统计量曲面（如 |corr|² 图）。
    peak_row : int
        整数行索引（m 维，DAFT bin）。
    peak_col : int
        整数列索引（a_frac 维，支持循环边界）。

    返回
    -------
    dict:
        interpolated_peak : float, 插值后的峰值高度（≥ 原网格最大值）
        delta_row : float, 亚网格行偏移 ∈ [-0.5, 0.5]
        delta_col : float, 亚网格列偏移 ∈ [-0.5, 0.5]
        valid : bool, 插值是否有效
    """
    n_rows, n_cols = surface.shape
    xs, ys, zs = [], [], []

    for dr in [-1, 0, 1]:
        r = peak_row + dr
        if r < 0 or r >= n_rows:
            continue
        for dc in [-1, 0, 1]:
            c = (peak_col + dc) % n_cols
            xs.append(float(dr))
            ys.append(float(dc))
            zs.append(float(surface[r, c]))

    if len(xs) < 6:
        return dict(interpolated_peak=float(surface[peak_row, peak_col]),
                    delta_row=0.0, delta_col=0.0, valid=False)

    xs_arr = np.array(xs)
    ys_arr = np.array(ys)
    zs_arr = np.array(zs)

    A = np.column_stack([xs_arr**2, ys_arr**2, xs_arr*ys_arr,
                         xs_arr, ys_arr, np.ones_like(xs_arr)])
    try:
        coeffs = np.linalg.lstsq(A, zs_arr, rcond=None)[0]
    except np.linalg.LinAlgError:
        return dict(interpolated_peak=float(surface[peak_row, peak_col]),
                    delta_row=0.0, delta_col=0.0, valid=False)

    a, b, c, d, e, _f = coeffs
    denom = 4.0 * a * b - c**2
    if abs(denom) < 1e-15 or a >= 0 or b >= 0:
        # 曲面非凹（非局部极大）→ 退化为网格点值
        return dict(interpolated_peak=float(surface[peak_row, peak_col]),
                    delta_row=0.0, delta_col=0.0, valid=False)

    dx = (c * e - 2.0 * b * d) / denom
    dy = (c * d - 2.0 * a * e) / denom

    if abs(dx) > 1.0 or abs(dy) > 1.0:
        return dict(interpolated_peak=float(surface[peak_row, peak_col]),
                    delta_row=0.0, delta_col=0.0, valid=False)

    # 插值峰值 = 曲面在极值点处的值
    interp_z = (a * dx**2 + b * dy**2 + c * dx * dy
                + d * dx + e * dy + _f)
    # 确保不退化：插值结果不低于原始网格最大值
    grid_max = float(surface[peak_row, peak_col])
    interp_z = max(interp_z, grid_max)

    return dict(
        interpolated_peak=float(interp_z),
        delta_row=float(np.clip(dx, -0.5, 0.5)),
        delta_col=float(np.clip(dy, -0.5, 0.5)),
        valid=True,
    )


def estimate_noise_quiet(power_spectrum, exclude_bins, R_radius):
    """在排除信号候选区域后的"安静"bin 上用 median 估计噪声功率。

    参数
    ----------
    power_spectrum : ndarray (N,) float
        DAFT 域功率谱 |y|²。
    exclude_bins : ndarray (M,) int
        需排除的候选 DAFT bin 索引。
    R_radius : int
        排除半径（每个候选 ±R 内的 bin 均被 mask）。

    返回
    -------
    dict:
        sigma2 : float, 估计的噪声方差 σ² = median(quiet_power) / log(2)
        n_quiet : int, 安静 bin 数量
    """
    N = len(power_spectrum)
    quiet_mask = np.ones(N, dtype=bool)
    margin = max(R_radius, 3)
    for m_pos in exclude_bins:
        for d in range(N):
            if min(abs(d - m_pos), N - abs(d - m_pos)) <= margin:
                quiet_mask[d] = False
    n_quiet = int(np.sum(quiet_mask))
    if n_quiet >= 5:
        sigma2 = float(np.median(power_spectrum[quiet_mask])) / np.log(2)
    else:
        sigma2 = float(np.median(power_spectrum)) / np.log(2)
    return dict(sigma2=sigma2, n_quiet=n_quiet)


# =========================================================================
# Kaiser-Bessel 核
# =========================================================================

def kaiser_bessel_kernel(x, width, beta, N):
    """Kaiser-Bessel 核：指数衰减的平滑窗函数。

    K(x; W, β) = I₀(β·√(1-(2x/W)²)) / I₀(β),  |x| < W/2
    K(x; W, β) = 0,                                  |x| ≥ W/2

    相比 Dirichlet 核 O(1/x) 尾部, KB 核尾部指数衰减,
    允许更小的截断半径达到同样精度。

    参数
    ----------
    x : ndarray, 位置 (整数 bins)
    width : float, 窗宽 (bins), 通常设为 2R+1
    beta : float, 形状参数, β↑→主瓣宽但尾部衰减快
    N : int, 子载波数 (用于归一化)

    返回
    -------
    ndarray, KB 核值 (已归一化使得 Σ|K|² ≈ 1)
    """
    from scipy.special import i0 as bessel_i0
    x = np.asarray(x, dtype=float)
    half_w = width / 2.0
    out = np.zeros_like(x, dtype=complex)

    mask = np.abs(x) < half_w
    if np.any(mask):
        arg = beta * np.sqrt(np.maximum(0, 1.0 - (2.0 * x[mask] / max(width - 1, 1)) ** 2))
        out[mask] = bessel_i0(arg) / bessel_i0(beta)

    # 归一化：使核能量 ≈ 1 (与 Dirichlet 核的 ‖D_N‖² = 1 对齐)
    norm = np.sqrt(np.sum(np.abs(out) ** 2))
    if norm > 1e-15:
        out = out / norm
    return out


def kb_kernel_circular(x, width, beta, N):
    """循环版本的 Kaiser-Bessel 核，处理 DAFT 域边界折叠。

    x 是位置差 (m - m_loc)，可能为负或超过 N-1。
    核值 = KB(|x_mod|, width, beta) 其中 x_mod = min(|x|, N-|x|)。
    """
    x_abs = np.abs(np.asarray(x, dtype=float))
    x_mod = np.minimum(x_abs, N - x_abs)
    return kaiser_bessel_kernel(x_mod, width, beta, N)


def scan_kb_matching(dirichlet_a_fracs, n_sc, betas=None, widths=None):
    """扫描 KB 核参数与 Dirichlet 核的 L2 匹配误差。

    对每个 a_frac 值计算 Dirichlet 核，然后扫描 (width, beta)
    参数组合的 KB 核，返回每个 a_frac 下的最优参数与误差。

    参数
    ----------
    dirichlet_a_fracs : ndarray, 需匹配的 a_frac 值列表
    n_sc : int
    betas : list 或 None, KB beta 候选值 (None 则默认 [2,3,4,5,6,8,10])
    widths : list 或 None, KB 窗宽候选值 (None 则默认从 R 推导)

    返回
    -------
    dict, 含:
      - 'best_params': (best_width, best_beta) 平均最优参数
      - 'per_a_frac': list of dict, 每个 a_frac 的匹配结果
      - 'overall_l2_error': float, 平均最优 L2 误差
    """
    if betas is None:
        betas = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    if widths is None:
        # 从 auto_radius 推导窗宽范围
        R_ref = auto_radius(0.01, n_sc, 0.5)
        widths = list(range(max(3, R_ref - 4), R_ref + 8, 2))

    m_vals = np.arange(n_sc)
    results = []

    for a_f in dirichlet_a_fracs:
        d_dir = dirichlet_kernel(m_vals, a_f, n_sc)
        d_norm_sq = np.sum(np.abs(d_dir) ** 2)

        best_err = float('inf')
        best_w = None
        best_b = None

        for w in widths:
            for b in betas:
                d_kb = kb_kernel_circular(m_vals, w, b, n_sc)
                # 对齐幅度: scale KB 使能量匹配
                kb_norm_sq = np.sum(np.abs(d_kb) ** 2)
                if kb_norm_sq < 1e-15:
                    continue
                scale = np.sqrt(d_norm_sq / kb_norm_sq)
                l2_err = np.sqrt(np.sum(np.abs(d_dir - scale * d_kb) ** 2) / d_norm_sq)

                if l2_err < best_err:
                    best_err = l2_err
                    best_w = w
                    best_b = b

        results.append({
            'a_frac': float(a_f),
            'best_width': best_w,
            'best_beta': best_b,
            'l2_error': float(best_err),
        })

    # 统计最优参数（取中位数）
    all_w = [r['best_width'] for r in results]
    all_b = [r['best_beta'] for r in results]
    all_err = [r['l2_error'] for r in results]

    from collections import Counter
    best_w = Counter(all_w).most_common(1)[0][0]
    best_b = Counter(all_b).most_common(1)[0][0]
    avg_err = np.mean(all_err)

    return {
        'best_params': (best_w, best_b),
        'per_a_frac': results,
        'overall_l2_error': float(avg_err),
        'max_l2_error': float(np.max(all_err)),
        'min_l2_error': float(np.min(all_err)),
    }


# =========================================================================
# 增强版 GLRT 检测器 (含所有优化模式)
# =========================================================================

class GLRTDAFTDetector:
    """全 DAFT 域 GLRT 匹配滤波检测器 (多层优化版)。

    参数
    ----------
    n_sc : int
        子载波数 N。
    step_a : float
        分数多普勒搜索步长 (默认 0.02)。
    c1, c2 : float
        啁啾参数 (接口保留)。
    pilot_idx : int
        导频 DAFT 位置。
    guard_half : int
        导频保护半宽。
    sigma2_mode : str
        噪声估计模式 'median' | 'mean'。

    kernel_mode : str
        'dirichlet'           — 标准 Dirichlet 核 + FFT
        'dirichlet_truncated' — 截断 Dirichlet 核 + 直接互相关
        'kaiser_bessel'       — Kaiser-Bessel 核 + 直接互相关

    search_mode : str
        'full'            — 全网格搜索
        'two_stage'       — 两级级联 (daft_peak 预筛 → GLRT)
        'coarse_to_fine'  — 粗-细层次化搜索

    truncation_epsilon : float
        截断尾能量损失率 (默认 0.01 = 1%), 用于 auto_radius。
    kb_beta : float
        Kaiser-Bessel 核形状参数 (默认 3.0)。
    two_stage_K : int
        两级检测中第一级保留的候选峰数 (默认 3)。
    use_lookup : bool
        是否预计算核查找表 (默认 True)。
    """

    def __init__(self, n_sc, step_a=0.02, c1=None, c2=None,
                 pilot_idx=0, guard_half=5, sigma2_mode='median',
                 kernel_mode='dirichlet', search_mode='full',
                 truncation_epsilon=0.01, kb_beta=3.0,
                 two_stage_K=3, use_lookup=True,
                 alpha_int_range=None):
        self.n_sc = n_sc
        self.step_a = step_a
        self.c1 = c1
        self.c2 = c2
        self.pilot_idx = pilot_idx
        self.guard_half = guard_half
        self.sigma2_mode = sigma2_mode
        self.kernel_mode = kernel_mode
        self.search_mode = search_mode
        self.truncation_epsilon = truncation_epsilon
        self.kb_beta = kb_beta
        self.two_stage_K = two_stage_K
        self.use_lookup = use_lookup

        # 整数多普勒搜索范围
        if alpha_int_range is not None:
            self.alpha_int_vals = list(range(-alpha_int_range, alpha_int_range + 1))
        else:
            self.alpha_int_vals = [0]
        self.alpha_int_range = alpha_int_range

        # 分数多普勒搜索值
        n_a = int(np.ceil(1.0 / step_a))
        self.a_frac_vals = np.linspace(-0.5 + step_a/2, 0.5 - step_a/2, n_a)
        if self.a_frac_vals[-1] < 0.49:
            self.a_frac_vals = np.arange(-0.5 + step_a/2, 0.5, step_a)
        self.n_a = len(self.a_frac_vals)

        # 粗搜索 a_frac (用于 coarse_to_fine)
        step_coarse = min(0.05, step_a * 5)
        n_a_coarse = int(np.ceil(1.0 / step_coarse))
        self.a_frac_coarse = np.linspace(-0.5 + step_coarse/2, 0.5 - step_coarse/2, n_a_coarse)
        self.step_coarse = step_coarse

        # 导频保护掩码
        self._excluded_mask = np.zeros(n_sc, dtype=bool)
        for g in range(-self.guard_half, self.guard_half + 1):
            self._excluded_mask[(pilot_idx + g) % n_sc] = True

        # 截断半径
        if kernel_mode in ('dirichlet_truncated', 'kaiser_bessel'):
            self.truncation_R = auto_radius(truncation_epsilon, n_sc, 0.5)
        else:
            self.truncation_R = n_sc // 2

        # KB 核窗宽
        self.kb_width = 2 * self.truncation_R + 1

        # 时间统计
        self.timing = dict(init=0.0, kernel=0.0, correlation=0.0,
                           search=0.0, total=0.0)

        # 预计算查找表
        if self.use_lookup:
            t0 = time.perf_counter()
            self._build_lookup()
            self.timing['init'] = time.perf_counter() - t0

    # ---- 查找表 ----

    def _build_lookup(self):
        """预计算所有 a_frac 对应的核及其 FFT 共轭缓存。

        核模式 (kernel_mode) 决定核的形状，搜索模式 (search_mode)
        决定预计算哪些 a_frac 值。运行时直接查表避免核计算开销。
        """
        self._fft_cache = {}

        for a_f in self.a_frac_vals:
            key = round(a_f, 10)
            d = self._build_kernel(a_f)
            self._fft_cache[key] = np.conj(np.fft.fft(d))

        # 粗搜索用核 (coarse_to_fine 模式额外缓存)
        if self.search_mode == 'coarse_to_fine':
            self._fft_coarse_cache = {}
            for a_f in self.a_frac_coarse:
                key = round(a_f, 10)
                m_vals = np.arange(self.n_sc)
                d = dirichlet_kernel(m_vals, a_f, self.n_sc)
                self._fft_coarse_cache[key] = np.conj(np.fft.fft(d))

    # ---- 噪声估计 ----

    def estimate_noise_power(self, y_daft):
        """用 quiet-bin 中位数估计噪声方差。

        排除导频保护区及主瓣展宽区域,仅在"安静"bin 上取 median,
        避免信号能量泄漏抬高门限。
        """
        power = np.abs(y_daft) ** 2
        # 构造排除列表：导频保护区 + 若已知上一次检测的候选位置
        exclude = list(np.where(self._excluded_mask)[0])
        if hasattr(self, '_last_detect_bins') and len(self._last_detect_bins) > 0:
            for b in self._last_detect_bins:
                if b not in exclude:
                    exclude.append(b)
        exclude_arr = np.array(exclude, dtype=int) if exclude else np.array([], dtype=int)
        result = estimate_noise_quiet(power, exclude_arr, self.truncation_R)
        return result['sigma2']

    # ---- 互相关计算 (所有模式统一 FFT) ----

    def _cross_correlate(self, y_daft, a_frac):
        """FFT 循环互相关 (所有核模式统一)。

        核的差异在 _build_lookup 阶段处理（预计算不同核的 FFT 缓存），
        运行时不做区分，均从缓存取 FFT 共轭做频域乘积。
        O(N log N)，NumPy FFT 高度优化。
        """
        key = round(a_frac, 10)
        if self.use_lookup and key in self._fft_cache:
            d_fft_conj = self._fft_cache[key]
        else:
            # 回退：运行时计算核
            d_base = self._build_kernel(a_frac)
            d_fft_conj = np.conj(np.fft.fft(d_base))

        y_fft = np.fft.fft(y_daft)
        return np.fft.ifft(y_fft * d_fft_conj)

    def _build_kernel(self, a_frac):
        """根据 kernel_mode 构造核向量（运行时回退用）。"""
        m_vals = np.arange(self.n_sc)
        if self.kernel_mode == 'dirichlet':
            return dirichlet_kernel(m_vals, a_frac, self.n_sc)
        elif self.kernel_mode == 'dirichlet_truncated':
            R = self.truncation_R
            d = np.zeros(self.n_sc, dtype=complex)
            for offset in range(-R, R + 1):
                m = offset % self.n_sc
                d[m] = dirichlet_kernel(offset, a_frac, self.n_sc)
            return d
        elif self.kernel_mode == 'kaiser_bessel':
            return kb_kernel_circular(m_vals, self.kb_width, self.kb_beta, self.n_sc)
        else:
            return dirichlet_kernel(m_vals, a_frac, self.n_sc)

    # ---- 统计量图计算 ----

    def compute_statistic_map(self, y_daft):
        """计算 GLRT 统计量二维图。"""
        t0 = time.perf_counter()
        stat_map = np.zeros((self.n_sc, self.n_a))

        t_kernel = 0.0
        t_corr = 0.0

        for a_idx, a_f in enumerate(self.a_frac_vals):
            t1 = time.perf_counter()
            corr = self._cross_correlate(y_daft, a_f)
            t2 = time.perf_counter()
            stat_map[:, a_idx] = np.abs(corr) ** 2
            t_kernel += (t2 - t1)  # approximation: kernel+corr time

        self.timing['correlation'] = time.perf_counter() - t0
        return stat_map

    # ---- 两级级联搜索 ----

    def _two_stage_search(self, y_daft):
        """两级级联: |y_daft|² 预筛 top-K → GLRT 局部精检。

        第一级用 DAFT 域功率做快速预筛 (O(N))，
        第二级对预筛候选的邻域做完整 GLRT 匹配滤波 (O(K·N_a·N log N))。
        互相关每 a_frac 仅计算一次，所有候选共享。
        """
        # 第一级: |y_daft|² 找 top-K 候选
        power = np.abs(y_daft) ** 2
        power_masked = power.copy()
        power_masked[self._excluded_mask] = -np.inf

        top_indices = []
        sorted_idx = np.argsort(power_masked)[::-1]
        for idx in sorted_idx:
            if len(top_indices) >= self.two_stage_K:
                break
            if not self._excluded_mask[idx]:
                top_indices.append(idx)

        # 构建候选搜索区域 (并集所有候选邻域避免重复)
        search_radius = min(self.truncation_R + 2, self.n_sc // 4)
        candidate_set = set()
        for m_c in top_indices:
            for offset in range(-search_radius, search_radius + 1):
                m = (m_c + offset) % self.n_sc
                if not self._excluded_mask[m]:
                    candidate_set.add(m)

        # 第二级: 遍历 a_frac (每个仅计算一次互相关), 在所有候选区取 max
        best_stat = -np.inf
        best_m = 0
        best_a = 0.0

        for a_f in self.a_frac_vals:
            corr = self._cross_correlate(y_daft, a_f)
            power_corr = np.abs(corr) ** 2
            for m in candidate_set:
                val = power_corr[m]
                if val > best_stat:
                    best_stat = val
                    best_m = m
                    best_a = a_f

        return dict(
            statistic=float(best_stat),
            est_m=int(best_m),
            est_a_frac=float(best_a),
            stat_map=None,
        )

    # ---- 粗-细层次化搜索 ----

    def _coarse_to_fine_search(self, y_daft):
        """粗-细层次化: 粗步长扫描 → 细步长局部细化。"""
        # 第一阶段: 粗步长全扫描
        stat_coarse = np.zeros((self.n_sc, len(self.a_frac_coarse)))

        for a_idx, a_f in enumerate(self.a_frac_coarse):
            key = round(a_f, 10)
            if self.use_lookup and key in self._fft_coarse_cache:
                d_fft_conj = self._fft_coarse_cache[key]
            else:
                m_vals = np.arange(self.n_sc)
                d_base = dirichlet_kernel(m_vals, a_f, self.n_sc)
                d_fft_conj = np.conj(np.fft.fft(d_base))

            y_fft = np.fft.fft(y_daft)
            corr = np.fft.ifft(y_fft * d_fft_conj)
            stat_coarse[:, a_idx] = np.abs(corr) ** 2

        # 找到粗搜索的 top-1 峰值
        masked_coarse = stat_coarse.copy()
        masked_coarse[self._excluded_mask, :] = -np.inf
        flat_idx = np.argmax(masked_coarse)
        m_coarse, a_coarse_idx = np.unravel_index(flat_idx, masked_coarse.shape)
        a_coarse = self.a_frac_coarse[a_coarse_idx]

        # 第二阶段: 在粗峰值周围做细步长搜索
        fine_half = int(np.ceil(self.step_coarse / self.step_a)) + 2
        a_fine_start = max(-0.5, a_coarse - fine_half * self.step_a)
        a_fine_end = min(0.5, a_coarse + fine_half * self.step_a)
        a_fine_vals = np.arange(a_fine_start, a_fine_end + self.step_a/2, self.step_a)

        search_radius = min(self.truncation_R + 2, self.n_sc // 4)
        best_stat = -np.inf
        best_m = 0
        best_a = 0.0

        for a_f in a_fine_vals:
            corr = self._cross_correlate(y_daft, a_f)
            for offset in range(-search_radius, search_radius + 1):
                m = (m_coarse + offset) % self.n_sc
                if self._excluded_mask[m]:
                    continue
                val = np.abs(corr[m]) ** 2
                if val > best_stat:
                    best_stat = val
                    best_m = m
                    best_a = a_f

        return dict(
            statistic=float(best_stat),
            est_m=int(best_m),
            est_a_frac=float(best_a),
            stat_map=None,
        )

    # ---- 检测入口 ----

    def detect(self, y_daft):
        """执行 GLRT 检测。根据 search_mode 选择搜索策略。

        若 alpha_int_range 非 None, 对每个整数多普勒偏移循环移位 y_daft
        后搜索, 取全局最优。
        """
        t0 = time.perf_counter()

        best_overall = dict(statistic=-np.inf, est_m=0, est_a_frac=0.0,
                           stat_map=None, est_alpha_int=0)
        best_surface = None
        best_alpha_int = 0

        for alpha_int in self.alpha_int_vals:
            y_shifted = np.roll(y_daft, -alpha_int) if alpha_int != 0 else y_daft

            if self.search_mode == 'two_stage':
                result = self._two_stage_search(y_shifted)
            elif self.search_mode == 'coarse_to_fine':
                result = self._coarse_to_fine_search(y_shifted)
            else:
                # 'full' 模式: 计算统计量图 + 二次曲面插值
                stat_map = self.compute_statistic_map(y_shifted)
                # 用干净副本做 argmax (排除导频区), 插值用原始 stat_map 避免 -inf
                masked_for_peak = stat_map.copy()
                masked_for_peak[self._excluded_mask, :] = -np.inf
                flat_idx = np.argmax(masked_for_peak)
                m_idx, a_idx = np.unravel_index(flat_idx, masked_for_peak.shape)

                # 二次曲面插值在原始 stat_map 上做, 避免 -inf 污染邻域
                interp = fit_peak_quadratic_2d(stat_map, m_idx, a_idx)
                stat_val = interp['interpolated_peak']
                result = dict(
                    statistic=float(stat_val),
                    est_m=int(m_idx),
                    est_a_frac=float(self.a_frac_vals[a_idx]),
                    stat_map=stat_map,
                    _interp_valid=interp['valid'],
                    _delta_row=interp['delta_row'],
                    _delta_col=interp['delta_col'],
                )

            # 修正 m 坐标: y_shifted 上的 m 对应原 y_daft 上的 (m + alpha_int) % N
            result['est_m'] = (result['est_m'] + alpha_int) % self.n_sc
            result['est_alpha_int'] = alpha_int

            if result['statistic'] > best_overall['statistic']:
                best_overall = result
                best_alpha_int = alpha_int
                if result.get('stat_map') is not None:
                    best_surface = result['stat_map']

        best_overall['est_alpha_int'] = best_alpha_int
        if best_surface is not None:
            best_overall['stat_map'] = best_surface
        self._last_detect_bins = [best_overall['est_m']]

        self.timing['total'] = time.perf_counter() - t0
        return best_overall

    def detect_with_cfar(self, y_daft, p_fa, sigma2=None):
        base = self.detect(y_daft)
        if sigma2 is None:
            sigma2 = self.estimate_noise_power(y_daft)
        sigma2 = max(sigma2, 1e-30)
        m_eff = self._compute_meff()
        threshold = sigma2 * np.log(m_eff / max(p_fa, 1e-30))
        return dict(**base, detected=base['statistic'] > threshold,
                    threshold=threshold, sigma2=sigma2, m_eff=m_eff)

    def _compute_meff(self):
        """计算 M_eff = (Σλ)²/Σλ² 用于修正 CFAR 门限。

        利用 Dirichlet 内积闭式构造 a_frac 维度的功率相关矩阵:
            R[i,j] = |D_N(0, a_i - a_j)|^2

        H0 下同一 m 行内不同 a_frac 的 MF 输出功率相关由此矩阵刻画。
        M_eff_row 对每行独立，总 M_eff = n_valid × M_eff_row。
        """
        if hasattr(self, '_cached_meff'):
            return self._cached_meff

        n_a = self.n_a
        # 构造 a_frac 相关矩阵
        R = np.zeros((n_a, n_a), dtype=float)
        for i in range(n_a):
            R[i, i] = 1.0
            for j in range(i + 1, n_a):
                val = float(np.abs(dirichlet_inner_product(
                    0, self.a_frac_vals[i],
                    0, self.a_frac_vals[j], self.n_sc)) ** 2)
                R[i, j] = val
                R[j, i] = val

        eigvals = np.linalg.eigvalsh(R)
        eigvals = np.maximum(eigvals, 0.0)
        sum_eig = eigvals.sum()
        if sum_eig < 1e-15:
            m_eff_row = 1.0
        else:
            m_eff_row = float(sum_eig ** 2 / np.sum(eigvals ** 2))

        n_valid = self.n_sc - (2 * self.guard_half + 1)
        # 整数多普勒维度近乎正交, 各 α_int 间独立
        n_alpha = len(self.alpha_int_vals)
        self._cached_meff = max(1.0, n_valid * m_eff_row * n_alpha)
        return self._cached_meff

    @property
    def n_candidates(self):
        n_valid = self.n_sc - (2 * self.guard_half + 1)
        n_alpha = len(self.alpha_int_vals)
        if self.search_mode == 'two_stage':
            return self.two_stage_K * (2 * self.truncation_R + 1) * self.n_a * n_alpha
        elif self.search_mode == 'coarse_to_fine':
            fine_n = int(np.ceil(2 * self.step_coarse / self.step_a)) + 4
            return (2 * self.truncation_R + 3) * fine_n * n_alpha
        return n_valid * self.n_a * n_alpha


def glrt_detect(y_daft, n_sc, step_a=0.02, c1=None, c2=None, **kwargs):
    """便捷函数：单次 GLRT DAFT 峰值检测。"""
    detector = GLRTDAFTDetector(n_sc=n_sc, step_a=step_a, c1=c1, c2=c2, **kwargs)
    result = detector.detect(y_daft)
    return result['statistic'], result['est_m'], result['est_a_frac']


# =========================================================================
# P1: 统一检测器接口 + CLEAN 多目标检测
# =========================================================================

class BaseAFDMDetector:
    """AFDM 检测器抽象基类，定义统一输出接口。

    所有检测器子类实现 detect(y_daft) 方法, 返回标准化 dict:
        statistic: float, 检测统计量值
        threshold: float, CFAR 门限
        detected: bool, 是否判定目标存在
        est_m: int, 估计的 DAFT bin 位置
        est_a_frac: float, 估计的分数多普勒
        est_alpha_int: int, 估计的整数多普勒偏移
        residual_y: ndarray or None, 减去已检测目标后的残差 DAFT 信号
        targets: list of dict, 多目标检测时每目标的估计参数
    """

    def detect(self, y_daft) -> dict:
        raise NotImplementedError

    def detect_with_cfar(self, y_daft, p_fa) -> dict:
        base = self.detect(y_daft)
        base['detected'] = base['statistic'] > base.get('threshold', 0.0)
        return base


class CLEANDetector(BaseAFDMDetector):
    """CLEAN 迭代多目标检测器。

    对 DAFT 域信号进行"检测-减去-再检测"的迭代过程:
    1. 用内部 base_detector 检测最强峰
    2. 从 DAFT 域减去 gain × Dirichlet 核展宽分量
    3. 在残差上重复, 直到达到 max_iter 或残差功率低于门限

    解决强弱目标共存时 Dirichlet 旁瓣遮蔽弱目标的问题。
    每轮减去的是已估计目标的 pilot 贡献分量 (由 Dirichlet 核展宽)。

    参数
    ----------
    base_detector : GLRTDAFTDetector
        底层单峰检测器。
    max_iter : int
        最大 CLEAN 迭代次数 (默认 5)。
    loop_gain : float
        CLEAN 增益系数 ∈ (0, 1], 控制每轮减去的比例 (默认 0.9)。
    p_fa : float
        虚警率, 用于门限判定 (默认 1e-3)。
    """

    def __init__(self, base_detector, max_iter=5, loop_gain=0.9, p_fa=1e-3):
        self.base = base_detector
        self.max_iter = max_iter
        self.loop_gain = loop_gain
        self.p_fa = p_fa
        self.n_sc = base_detector.n_sc

    def detect(self, y_daft) -> dict:
        n_sc = self.n_sc
        residual = y_daft.copy()
        targets = []
        sigma2 = self.base.estimate_noise_power(y_daft)
        threshold = sigma2 * np.log(self.base._compute_meff() / max(self.p_fa, 1e-30))

        for iteration in range(self.max_iter):
            result = self.base.detect(residual)
            stat = result['statistic']

            if stat < threshold or iteration >= self.max_iter:
                break

            est_m = result['est_m']
            est_a = result['est_a_frac']
            est_alpha = result.get('est_alpha_int', 0)

            # 估计复增益: 用 DAFT bin 值与 Dirichlet 核在峰值处的匹配
            d_peak = dirichlet_kernel(0, est_a, n_sc)
            if abs(d_peak) > 1e-15:
                gain_est = residual[est_m] / d_peak
            else:
                gain_est = residual[est_m]

            # 减去 pilot 贡献的 Dirichlet 核展宽分量
            d_vec = np.arange(n_sc)
            kernel = dirichlet_kernel(d_vec - est_m, est_a, n_sc)
            residual = residual - self.loop_gain * gain_est * kernel

            targets.append(dict(
                est_m=int(est_m),
                est_a_frac=float(est_a),
                est_alpha_int=int(est_alpha),
                statistic=float(stat),
                gain_est=complex(gain_est),
            ))

        detected = len(targets) > 0
        best_stat = targets[0]['statistic'] if detected else 0.0
        best = targets[0] if detected else dict(est_m=0, est_a_frac=0.0, est_alpha_int=0)

        return dict(
            statistic=best_stat,
            threshold=threshold,
            detected=detected,
            est_m=best['est_m'],
            est_a_frac=best['est_a_frac'],
            est_alpha_int=best['est_alpha_int'],
            residual_y=residual if detected else y_daft,
            targets=targets,
            n_targets=len(targets),
        )

    def detect_with_cfar(self, y_daft, p_fa=None):
        if p_fa is not None:
            self.p_fa = p_fa
        result = self.detect(y_daft)
        result['detected'] = len(result['targets']) > 0
        return result


# =========================================================================
# 消融实验 / 基准测试
# =========================================================================

def benchmark_detector(detector, y_daft_list, n_warmup=5):
    """对检测器做基准测试，返回平均耗时 (ms)。"""
    times = []
    for i, y in enumerate(y_daft_list):
        t0 = time.perf_counter()
        detector.detect(y)
        dt = time.perf_counter() - t0
        if i >= n_warmup:
            times.append(dt * 1000)
    return np.mean(times) if times else 0.0


if __name__ == '__main__':
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from radar_channel import target_delay_doppler, make_observation
    from afdm_waveform import afdm_chirp_params, afdm_modulate, afdm_demodulate
    from afdm_detector import daft_peak
    from detection_metrics import pd_at_pfa

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    n_sc = 512
    cpp_len = 32
    fs_hz = 7.68e6
    fc_hz = 3.5e9
    scs_hz = 15e3
    k_max = 2.0
    step_a = 0.02
    n_trials = 200
    snr_db = 0

    c1, c2 = afdm_chirp_params(n_sc, max_doppler=k_max, doppler_guard=1.0)

    rng = np.random.default_rng(42)
    sym_I = 2 * (rng.integers(0, 4, n_sc) // 2) - 1
    sym_Q = 2 * (rng.integers(0, 4, n_sc) % 2) - 1
    symbols = (sym_I + 1j * sym_Q) / np.sqrt(2)
    symbols[0] = 2.0
    tx = afdm_modulate(symbols, c1, c2, cpp_len)

    # 准备测试信号
    ds, dn = target_delay_doppler(300, 100, fc_hz, fs_hz, scs_hz)
    target = dict(delay_samples=ds, doppler_hz=dn * scs_hz, gain=1.0)
    test_signals = []
    for i in range(30):
        rx = make_observation(tx, True, target, snr_db, fs_hz,
                              np.random.default_rng(i + 5000))
        test_signals.append(afdm_demodulate(rx, n_sc, c1, c2, cpp_len))

    # ---- 基线: 标准 Dirichlet + FFT + 全搜索 ----
    print("=" * 70)
    print("多层优化消融基准测试")
    print("=" * 70)

    det_baseline = GLRTDAFTDetector(n_sc, step_a, c1, c2, guard_half=5,
                                     kernel_mode='dirichlet', search_mode='full',
                                     use_lookup=True)
    t_base = benchmark_detector(det_baseline, test_signals)
    print(f"\n[基线] Dirichlet + FFT + 全搜索: {t_base:.2f} ms")

    # ---- 截断 Dirichlet ----
    det_trunc = GLRTDAFTDetector(n_sc, step_a, c1, c2, guard_half=5,
                                  kernel_mode='dirichlet_truncated',
                                  search_mode='full', use_lookup=True,
                                  truncation_epsilon=0.01)
    R = det_trunc.truncation_R
    t_trunc = benchmark_detector(det_trunc, test_signals)
    print(f"[截断] Dirichlet truncated (R={R}, ε=0.01): {t_trunc:.2f} ms "
          f"({t_base/t_trunc:.1f}x vs baseline)")

    # ---- Kaiser-Bessel ----
    det_kb = GLRTDAFTDetector(n_sc, step_a, c1, c2, guard_half=5,
                               kernel_mode='kaiser_bessel', search_mode='full',
                               use_lookup=True, kb_beta=3.0)
    t_kb = benchmark_detector(det_kb, test_signals)
    print(f"[K-B]   Kaiser-Bessel (β=3.0): {t_kb:.2f} ms "
          f"({t_base/t_kb:.1f}x vs baseline)")

    # ---- 两级级联 ----
    det_2stage = GLRTDAFTDetector(n_sc, step_a, c1, c2, guard_half=5,
                                   kernel_mode='dirichlet', search_mode='two_stage',
                                   use_lookup=True, two_stage_K=3,
                                   truncation_epsilon=0.01)
    t_2s = benchmark_detector(det_2stage, test_signals)
    print(f"[两级] 2-stage (K=3): {t_2s:.2f} ms "
          f"({t_base/t_2s:.1f}x vs baseline)")

    # ---- 粗-细层次化 ----
    det_cf = GLRTDAFTDetector(n_sc, step_a, c1, c2, guard_half=5,
                               kernel_mode='dirichlet', search_mode='coarse_to_fine',
                               use_lookup=True)
    t_cf = benchmark_detector(det_cf, test_signals)
    print(f"[粗-细] Coarse-to-fine: {t_cf:.2f} ms "
          f"({t_base/t_cf:.1f}x vs baseline)")

    # ---- 组合: 截断 + 两级 ----
    det_combo = GLRTDAFTDetector(n_sc, step_a, c1, c2, guard_half=5,
                                  kernel_mode='dirichlet_truncated',
                                  search_mode='two_stage',
                                  use_lookup=True, two_stage_K=3,
                                  truncation_epsilon=0.01)
    t_combo = benchmark_detector(det_combo, test_signals)
    print(f"[组合] Truncated + 2-stage: {t_combo:.2f} ms "
          f"({t_base/t_combo:.1f}x vs baseline)")

    # ---- KB 核匹配度扫描 ----
    print("\n" + "=" * 70)
    print("Kaiser-Bessel 核与 Dirichlet 核匹配度扫描")
    print("=" * 70)
    scan_a_vals = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    kb_scan = scan_kb_matching(scan_a_vals, n_sc,
                                betas=[2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0],
                                widths=[5, 7, 9, 11, 13, 15, 19, 25])
    print(f"最优参数: width={kb_scan['best_params'][0]}, beta={kb_scan['best_params'][1]}")
    print(f"L2 误差: avg={kb_scan['overall_l2_error']:.4f}, "
          f"max={kb_scan['max_l2_error']:.4f}, min={kb_scan['min_l2_error']:.4f}")
    print("\n各 a_frac 匹配结果:")
    for r in kb_scan['per_a_frac']:
        print(f"  a={r['a_frac']:.1f}: best_width={r['best_width']}, "
              f"best_beta={r['best_beta']}, L2_err={r['l2_error']:.4f}")

    # ---- 检测性能对比 (Pd) ----
    print("\n" + "=" * 70)
    print("检测性能 (Pd) 对比: SNR=0dB, v=100m/s")
    print("=" * 70)

    configs = {
        'Baseline': det_baseline,
        'Truncated': det_trunc,
        'K-Bessel': det_kb,
        '2-Stage': det_2stage,
        'Coarse-Fine': det_cf,
        'Combo': det_combo,
    }

    n_mc = 200
    p_fa = 1e-2

    for name, det in configs.items():
        sh0 = np.zeros(n_mc); sh1 = np.zeros(n_mc)
        for i in range(n_mc):
            tr = np.random.default_rng(i + 6000)
            rx0 = make_observation(tx, False, target, snr_db, fs_hz, tr)
            rx1 = make_observation(tx, True, target, snr_db, fs_hz, tr)
            y0 = afdm_demodulate(rx0, n_sc, c1, c2, cpp_len)
            y1 = afdm_demodulate(rx1, n_sc, c1, c2, cpp_len)
            sh0[i] = det.detect(y0)['statistic']
            sh1[i] = det.detect(y1)['statistic']
        pd = pd_at_pfa(sh0, sh1, p_fa)
        r_sep = np.mean(sh1) / np.mean(sh0)
        print(f"  {name:<14}: Pd={pd:.4f}, H1/H0={r_sep:.2f}")

    # ---- 截断半径 ε → Pd 消融 ----
    print("\n" + "=" * 70)
    print("截断半径 ε 消融 (truncation_epsilon → Pd)")
    print("=" * 70)
    print(f"{'ε':<10} {'R':<6} {'Pd':<10} {'H1/H0':<10} {'Time(ms)':<12}")
    for eps in [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]:
        det_e = GLRTDAFTDetector(n_sc, step_a, c1, c2, guard_half=5,
                                  kernel_mode='dirichlet_truncated',
                                  search_mode='full', use_lookup=True,
                                  truncation_epsilon=eps)
        R_e = det_e.truncation_R
        t_e = benchmark_detector(det_e, test_signals)
        sh0_e = np.zeros(n_mc); sh1_e = np.zeros(n_mc)
        for i in range(n_mc):
            tr = np.random.default_rng(i + 8000)
            rx0 = make_observation(tx, False, target, snr_db, fs_hz, tr)
            rx1 = make_observation(tx, True, target, snr_db, fs_hz, tr)
            y0 = afdm_demodulate(rx0, n_sc, c1, c2, cpp_len)
            y1 = afdm_demodulate(rx1, n_sc, c1, c2, cpp_len)
            sh0_e[i] = det_e.detect(y0)['statistic']
            sh1_e[i] = det_e.detect(y1)['statistic']
        pd_e = pd_at_pfa(sh0_e, sh1_e, p_fa)
        r_e = np.mean(sh1_e) / np.mean(sh0_e)
        print(f"  {eps:<10.3f} {R_e:<6} {pd_e:<10.4f} {r_e:<10.2f} {t_e:<12.2f}")

    # ---- 加速比汇总 ----
    print("\n" + "=" * 70)
    print("加速比汇总")
    print("=" * 70)
    print(f"  Baseline (Dirichlet+FFT+Full):        {t_base:.2f} ms (1.0x)")
    print(f"  Truncated Dirichlet (ε=0.01):         {t_trunc:.2f} ms ({t_base/t_trunc:.1f}x)")
    print(f"  Kaiser-Bessel:                        {t_kb:.2f} ms ({t_base/t_kb:.1f}x)")
    print(f"  2-Stage Cascade:                      {t_2s:.2f} ms ({t_base/t_2s:.1f}x)")
    print(f"  Coarse-to-Fine:                       {t_cf:.2f} ms ({t_base/t_cf:.1f}x)")
    print(f"  Truncated + 2-Stage (Combo):          {t_combo:.2f} ms ({t_base/t_combo:.1f}x)")
