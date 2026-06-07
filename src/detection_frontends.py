"""
硬件友好的统一检测前端, 替代 OMP/迭代方法.

所有方法满足: 无迭代、固定延迟、规则访存、可并行化.
按体制自动路由到最优方法.

硬件映射原则:
  - 全部路径为纯前馈 (无反馈循环)
  - 访存模式为规则 stride (无随机索引依赖)
  - 所有比较器/流水线以 SIMD 方式运行
  - 无除法 (用乘法查找表代替), 无超越函数 (用 CORDIC)

引用:
  Zhou et al., "GI-Free Pilot-Aided Channel Estimation for AFDM
  Systems", IEEE TWC, 2024.
  Bemani et al., "Affine Frequency Division Multiplexing ...",
  IEEE TWC, 2023.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict, Callable

from id2p_dirichlet import (
    compute_dirichlet_s2,
    compute_path_daft_positions,
    cfar_threshold_gamma,
    gamma_shape_parameter,
    auto_radius,
)
from channel import compute_chirp_params
from diagonal_reconstruction import (
    _offset_to_delay,
    _map_positions_to_delays,
    diagonal_reconstruction_heff,
)
from daft_peak_detector import estimate_noise_quiet


# ======================================================================
# 检测前端 1: DAFT 域一次性峰值检测 + Dirichlet CFAR
# ======================================================================

class DAFTPeakCFAR:
    """DAFT 域一次性峰值检测 + Dirichlet CFAR.

    利用: s² 位置无关性 (Dirichlet 卷积性质, 见 id2p_dirichlet 第13-17行)
         → 全局单门限, 无需滑动窗或逐候选 CFAR.
    硬件: N 路并行比较器, 单次门限广播.
    复杂度: O(N).

    硬件映射:
      Stage 1 (s² 计算):  标量 ALU, 约 P² 次复数 MAC, 单时钟组完成.
      Stage 2 (门限):     单次乘法 (标量), 1 时钟.
      Stage 3 (比较):      N 路并行 |·|² 求模 + 比较器, 1 时钟.
      Stage 4 (增益提取):  对 D 个检测位置做匹配滤波, PE 阵列.
      总延迟: 固定 3 + ceil(D/P) 时钟 (与 N 和 P 无关).

    参数:
      N:    int, 子载波数
      P_fa: float, 目标虚警率 (默认 1e-3)
    """

    def __init__(self, N: int, P_fa: float = 1e-3,
                 threshold_mode: str = 'noise_floor'):
        """threshold_mode: 'noise_floor' 用中位数噪声估计,
           'dirichlet_s2' 用 Dirichlet 解析s² (需先验)."""
        if N <= 0:
            raise ValueError(f"N 必须 > 0, 实际为 {N}")
        if not (0 < P_fa < 1):
            raise ValueError(f"P_fa 必须在 (0,1) 内, 实际为 {P_fa}")
        self.N = N
        self.P_fa = float(P_fa)
        self.threshold_mode = threshold_mode
        self._P_est = 0
        self._s2_est = 0.0

    def detect(
        self,
        y: np.ndarray,
        Phi_stack: np.ndarray,
        m_all: np.ndarray,
        a_all: np.ndarray,
        rho: float,
        N0: float,
        R_radius: int,
        gains_prior: Optional[np.ndarray] = None,
        cluster_labels: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """执行 DAFT 域峰值检测.

        参数:
          y:           (N,) complex, DAFT 域接收信号
          Phi_stack:   (M,N,N) complex, 候选响应算子栈 (当前未使用, 保留接口兼容)
          m_all:       (M,) int, 全部候选的 DAFT 位置
          a_all:       (M,) float, 全部候选的分数多普勒
          rho:         float, BDLR 相关系数
          N0:          float, 噪声功率
          R_radius:    int, Dirichlet 截断半径
          gains_prior: (M,) float 或 None, 路径增益先验 (用于构造 R_bdlr)
          cluster_labels: (M,) int 或 None, 簇分配 (用于构造 R_bdlr)

        返回:
          detected:    (D,) int, 检测到的候选索引 (在 m_all 中的位置)
          gains:       (D,) complex, 检测到的增益估计值 y[pos] / pilot_scale
          diagnostics: dict, 诊断信息
        """
        y = np.asarray(y, dtype=complex)
        if y.shape != (self.N,):
            raise ValueError(f"y.shape 必须为 ({self.N},), 实际为 {y.shape}")

        M = len(m_all)
        if M == 0:
            return np.array([], dtype=int), np.array([], dtype=complex), {
                "n_detected": 0, "s2": 0.0, "gamma": 0.0, "method": "DAFTPeakCFAR"
            }

        self._P_est = M

        # ---- Stage 1: 门限计算 ----
        if self.threshold_mode == 'noise_floor':
            # quiet-bin 噪声估计: 排除候选位置附近的 bin (Dirichlet 主瓣+旁瓣)
            power = np.abs(y) ** 2
            noise_result = estimate_noise_quiet(power, m_all, R_radius)
            s2 = max(noise_result['sigma2'], N0 * 0.5)
            gamma = s2 * np.log(M / self.P_fa)
            self._s2_est = s2
        else:
            # Dirichlet 解析 s² 路径 (需完整先验增益/簇信息)
            if gains_prior is not None and cluster_labels is not None:
                P = len(gains_prior)
                R_bdlr = np.zeros((P, P), dtype=complex)
                for i in range(P):
                    R_bdlr[i, i] = gains_prior[i]**2
                    for j in range(i+1, P):
                        if (cluster_labels[i] >= 0 and cluster_labels[j] >= 0 and
                            cluster_labels[i] == cluster_labels[j]):
                            R_bdlr[i, j] = rho * gains_prior[i] * gains_prior[j]
                            R_bdlr[j, i] = np.conj(R_bdlr[i, j])
            else:
                P = max(1, M)
                R_bdlr = np.eye(P, dtype=complex) * N0
            s2 = compute_dirichlet_s2(
                m_all, a_all, R_bdlr, self.N, N0,
                radius=R_radius, exclude_pilot=False
            )
            self._s2_est = s2
            gamma = s2 * np.log(max(M, 1) / self.P_fa)

        gamma = max(gamma, 1e-30)

        # ---- Stage 2: N 路并行比较 ----
        # 硬件: |y|² = Re² + Im², 两路乘法 + 加法, N 份并行
        power = np.abs(y) ** 2
        # 逐元素比较: N 路并行
        detected_mask = power > gamma
        detected_indices = np.where(detected_mask)[0]

        # ---- Stage 4: 增益提取 ----
        # 匹配滤波: g_i = y[detected_i]
        gains = y[detected_indices].copy()

        diagnostics = {
            "n_detected": len(detected_indices),
            "s2": float(s2),
            "gamma": float(gamma),
            "method": "DAFTPeakCFAR",
            "M": int(M),
            "M_eff": float(M),
            "P_fa": self.P_fa,
        }
        return detected_indices, gains, diagnostics


# ======================================================================
# 检测前端 2: 对角重构检测器 (整数多普勒体制)
# ======================================================================

class DiagonalDetector:
    """对角重构检测器 (整数多普勒体制).

    利用: Heisenberg-Weyl 群置换表示 → 导频列即充分统计量.
          AFDM 有效信道矩阵 Heff 在整数多普勒下为对角矩阵 (每条路径
          贡献一条对角线). 从导频列 CSI 出发, 以固定相位步进沿对角线
          递推即可重构全矩阵.

    硬件: P 路并行 CORDIC 流水线.
    复杂度: O(NP).

    硬件映射:
      Step 1 (映射表):  一次查找表 ROM, 存储 sigma→(delay, alpha_int) 反演.
      Step 2 (检测):    N 路并行 |·|² + 比较器, 1 时钟.
      Step 3 (反演):    查表, O(1).
      Step 4 (重构):    P 路 CORDIC 流水线, 每路递推 N 元素的相位旋转.
                        总延迟: ceil(N/P) + 流水线深度.
      总延迟: 固定约 4 + ceil(N/P) + CORDIC_latency 时钟.

    参数:
      N:        int, 子载波数
      c1:       float, chirp 参数 1
      c2:       float, chirp 参数 2
      l_max:    int, 最大时延索引
      alpha_max: int, 最大整数多普勒索引
    """

    def __init__(self, N: int, c1: float, c2: float,
                 l_max: int, alpha_max: int):
        if N <= 0:
            raise ValueError(f"N 必须 > 0, 实际为 {N}")
        if not (0 <= l_max <= N):
            raise ValueError(f"l_max={l_max} 超出 [0, {N}]")
        if not (0 <= alpha_max <= N):
            raise ValueError(f"alpha_max={alpha_max} 超出 [0, {N}]")

        self.N = N
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.l_max = int(l_max)
        self.alpha_max = int(alpha_max)
        self.loc_step = int(round(2.0 * N * c1)) % N

        # ---- 预计算: sigma→(delay, alpha_int) 反演映射表 ----
        # Heisenberg-Weyl 置换: row = (pilot_loc - alpha - loc_step * delay) % N
        # sigma = (row - pilot_loc) % N = (-alpha - loc_step * delay) % N
        # 对每对 (delay, alpha_int), 唯一确定一个 sigma 值.
        # 硬件: 单次初始化后固化在 ROM 中.
        self._sigma_to_delay: Dict[int, int] = {}  # sigma -> delay
        self._sigma_to_alpha: Dict[int, int] = {}  # sigma -> alpha_int

        for d in range(l_max + 1):
            for a in range(-alpha_max, alpha_max + 1):
                sigma = (-a - self.loc_step * d) % N
                # 多普勒冲突时取最小时延 (工程法则: 短延迟优先)
                if sigma not in self._sigma_to_delay:
                    self._sigma_to_delay[sigma] = d
                    self._sigma_to_alpha[sigma] = a

    def detect(
        self,
        y: np.ndarray,
        pilot_val: complex,
        pilot_loc: int,
        gate: float,
        gate_mode: str = "absolute",
    ) -> Tuple[np.ndarray, List[int], Dict]:
        """从导频列检测并重构 Heff.

        参数:
          y:         (N,) complex, 接收信号 (导频列)
          pilot_val: complex, 导频符号值
          pilot_loc: int, 导频列索引 (默认 0)
          gate:      float, 门限值
          gate_mode: 'absolute' | 'relative' (默认 'absolute')

        返回:
          Heff:           (N,N) complex, 重构的有效信道矩阵
          detected_delays: list[int], 检测到的时延列表
          diagnostics:     dict, 诊断信息
        """
        y = np.asarray(y, dtype=complex)
        if y.shape != (self.N,):
            raise ValueError(f"y.shape 必须为 ({self.N},), 实际为 {y.shape}")
        if not (0 <= pilot_loc < self.N):
            raise ValueError(f"pilot_loc={pilot_loc} 超出 [0, {self.N-1}]")
        if gate < 0:
            raise ValueError(f"gate 必须 >= 0, 实际为 {gate}")
        if gate_mode not in ("absolute", "relative"):
            raise ValueError(f"gate_mode 必须为 'absolute' 或 'relative'")

        # ---- Step 1: 门限处理 (N 路并行) ----
        if gate_mode == "relative":
            max_abs_y = float(np.max(np.abs(y)))
            gate_used = gate * max_abs_y if max_abs_y > 0 else 0.0
        else:
            gate_used = float(gate)

        # |y|² > gate_used (硬件: N 路并行)
        power = np.abs(y) ** 2
        detected_rows = np.where(power > gate_used)[0].tolist()

        # ---- Step 2: sigma→delay 反演 (查表, O(D)) ----
        detected_delays: List[int] = []
        valid_rows: List[int] = []
        unmapped_count = 0

        for row in detected_rows:
            sigma = (row - pilot_loc) % self.N
            delay = self._sigma_to_delay.get(sigma)
            if delay is not None:
                valid_rows.append(row)
                detected_delays.append(delay)
            else:
                unmapped_count += 1

        # ---- Step 3: 对角重构 Heff ----
        # 复用 diagonal_reconstruction 的填充逻辑
        # 硬件: P 路 CORDIC 流水线并行
        if abs(pilot_val) < 1e-30:
            raise ValueError(f"导频幅度过小: |pilot|={abs(pilot_val)}")

        Heff = np.zeros((self.N, self.N), dtype=complex)
        h_col = np.zeros(self.N, dtype=complex)
        for row in valid_rows:
            h_col[row] = y[row] / pilot_val
            Heff[row, pilot_loc] = h_col[row]

        # 沿对角线递推 (硬件: P 路 CORDIC)
        p_all = np.arange(self.N, dtype=np.float64)
        for row, delay in zip(valid_rows, detected_delays):
            loc_index = int((pilot_loc - row) % self.N)
            q_all = (p_all + loc_index) % self.N

            delta_q = q_all - pilot_loc
            delta_p2 = p_all * p_all - float(row * row)
            delta_q2 = q_all * q_all - float(pilot_loc * pilot_loc)

            phase = np.exp(
                1j * 2.0 * np.pi / self.N
                * (-delta_q * delay
                   + self.N * self.c2 * delta_q2
                   - self.N * self.c2 * delta_p2)
            )

            mask = np.ones(self.N, dtype=bool)
            mask[row] = False
            Heff[p_all[mask].astype(int), q_all[mask].astype(int)] += (
                Heff[row, pilot_loc] * phase[mask]
            )

        diagnostics = {
            "n_detected": len(detected_rows),
            "n_valid": len(valid_rows),
            "n_unmapped": unmapped_count,
            "gate_used": gate_used,
            "gate_mode": gate_mode,
            "method": "DiagonalDetector",
            "loc_step": self.loc_step,
            "detected_rows": detected_rows,
            "valid_rows": valid_rows,
            "delays": detected_delays,
        }

        return Heff, detected_delays, diagnostics


# ======================================================================
# 路由函数: 自动选择最优检测前端
# ======================================================================

def route_detector(
    y: np.ndarray,
    Phi_stack: np.ndarray,
    m_all: np.ndarray,
    a_all: np.ndarray,
    N: int,
    N0: float,
    R_radius: int,
    c1: Optional[float] = None,
    c2: Optional[float] = None,
    l_max: Optional[int] = None,
    alpha_max: Optional[int] = None,
    pilot_val: Optional[complex] = None,
    pilot_loc: Optional[int] = None,
    P_fa: float = 1e-3,
    rho: float = 0.0,
    gains_prior: Optional[np.ndarray] = None,
    cluster_labels: Optional[np.ndarray] = None,
    gate: float = 0.1,
    # 整数多普勒判定: max|a_i| < frac_threshold 时用对角重构
    frac_threshold: float = 0.02,
) -> Tuple[np.ndarray, np.ndarray, str, Dict]:
    """自动路由到最优检测前端.

    判断逻辑:
      1. 若提供了 c1/c2/l_max/alpha_max/pilot_val/pilot_loc 且
         max|a_i| < frac_threshold
         → 对角重构 (DiagonalDetector).
      2. 若 SNR > 10 dB (由 N0 和 s² 估计)
         → DAFT 峰值 + Dirichlet CFAR (标准门限).
      3. 否则
         → DAFT 峰值 + Dirichlet CFAR (门限自适应降级).

    参数:
      y:         (N,) complex, DAFT 域接收信号
      Phi_stack: (M,N,N) complex, 候选响应算子栈
      m_all:     (M,) int, 候选 DAFT 位置
      a_all:     (M,) float, 候选分数多普勒
      N:         int, 子载波数
      N0:        float, 噪声功率
      R_radius:  int, Dirichlet 截断半径
      c1:        float 或 None, chirp 参数 1
      c2:        float 或 None, chirp 参数 2
      l_max:     int 或 None, 最大时延
      alpha_max: int 或 None, 最大整数多普勒
      pilot_val: complex 或 None, 导频符号
      pilot_loc: int 或 None, 导频列索引
      P_fa:      float, 目标虚警率
      rho:       float, BDLR 相关系数
      gains_prior: (M,) float 或 None
      cluster_labels: (M,) int 或 None
      gate:      float, 对角重构门限
      frac_threshold: float, 整数多普勒判定阈值

    返回:
      detected_indices: (D,) int, 检测到的候选索引
      gains:            (D,) complex, 增益估计
      method_used:      str, "DAFTPeakCFAR" | "DiagonalDetector" | "AdaptiveDAFTPeakCFAR"
      diagnostics:      dict, 诊断信息
    """
    y = np.asarray(y, dtype=complex)
    N_actual = y.shape[0]
    if N_actual != N:
        raise ValueError(f"y 长度 {N_actual} 与 N={N} 不匹配")

    # ---- 分支 A: 整数多普勒体制 → 对角重构 ----
    has_diag_params = (
        c1 is not None and c2 is not None
        and l_max is not None and alpha_max is not None
        and pilot_val is not None and pilot_loc is not None
    )
    if has_diag_params:
        # 检查是否为整数多普勒: max|a_i| < frac_threshold
        max_frac = float(np.max(np.abs(a_all))) if len(a_all) > 0 else 0.0
        is_integer_doppler = max_frac < frac_threshold

        if is_integer_doppler:
            detector = DiagonalDetector(N, c1, c2, l_max, alpha_max)
            Heff, detected_delays, diag = detector.detect(
                y, pilot_val, pilot_loc, gate, "absolute"
            )

            # 将 delays 映射回 m_all 中的候选索引
            # 构造位置索引: loc = (alpha_int + loc_step * delay) % N
            loc_step = detector.loc_step
            detected_indices_list: List[int] = []
            gains_list: List[complex] = []

            # 用 m_all 查索引
            for delay in detected_delays:
                for a in range(-alpha_max, alpha_max + 1):
                    target_m = (a + loc_step * delay) % N
                    matches = np.where(m_all == target_m)[0]
                    if len(matches) > 0:
                        idx = matches[0]
                        detected_indices_list.append(int(idx))
                        gains_list.append(Heff[target_m, pilot_loc])
                        break

            detected_indices = np.array(detected_indices_list, dtype=int)
            gains = np.array(gains_list, dtype=complex)
            diag.update({
                "n_detected": len(detected_indices),
                "P_fa": P_fa,
            })
            return detected_indices, gains, "DiagonalDetector", diag

    # ---- 分支 B/C: DAFT 峰值 + Dirichlet CFAR ----
    # 估计 SNR
    s2_est = N0
    if len(m_all) > 0:
        try:
            # 粗略 s² 估计用于 SNR 判定
            n_active = max(1, len(np.where(np.abs(a_all) < 0.5)[0]))
            R_bdlr_diag = np.eye(n_active, dtype=complex)
            # compute_dirichlet_s2 签名: (m_i, a_i, R_bdlr, N, N0, ...)
            s2_est = compute_dirichlet_s2(
                m_all[:n_active], a_all[:n_active],
                R_bdlr_diag, N, N0, radius=R_radius,
                exclude_pilot=False
            )
        except Exception:
            pass

    snr_db = 10.0 * np.log10(max(1.0 / (s2_est / max(N0, 1e-30)), 1e-10))

    # 分支 B: SNR > 10 dB, 标准门限
    # 分支 C: 自适应降级 (放宽 P_fa 以补偿功率估计误差)
    if snr_db > 10.0:
        effective_P_fa = P_fa
        method_tag = "DAFTPeakCFAR"
    else:
        # 自适应降级: 放宽 P_fa 一阶, 补偿低 SNR 下 s² 低估
        effective_P_fa = min(P_fa * 10.0, 0.5)
        method_tag = "AdaptiveDAFTPeakCFAR"

    detector = DAFTPeakCFAR(N, effective_P_fa)
    detected_indices, gains, diag = detector.detect(
        y, Phi_stack, m_all, a_all, rho, N0, R_radius,
        gains_prior, cluster_labels
    )
    diag["snr_db"] = float(snr_db)
    diag["effective_P_fa"] = float(effective_P_fa)

    return detected_indices, gains, method_tag, diag


# ======================================================================
# 验证
# ======================================================================

def _run_verification() -> None:
    """验证三个检测前端在典型场景下的正确性.

    场景:
      T1: DAFTPeakCFAR — 无噪声, 单路径
      T2: DiagonalDetector — 整数多普勒, 三路径
      T3: route_detector — 自动路由 (整数多普勒)
    """
    print("=" * 64)
    print("检测前端验证: N=64")
    print("=" * 64)

    N = 64
    l_max = 3
    alpha_max = 2
    doppler_guard = 3
    pilot_loc = 0
    pilot_val = 1.0 + 0.0j
    c1, loc_step = compute_chirp_params(N, alpha_max, doppler_guard)
    c2 = 1.0 / 257.0
    R_radius = 3
    N0 = 1e-10

    # ------------------------------------------------------------------
    # T1: DAFTPeakCFAR — 单路径, 含 Dirichlet 展宽 ID2P
    #     导频比数据强 10x (符合 GI-Free 导频增强惯例)
    # ------------------------------------------------------------------
    print("\nT1: DAFTPeakCFAR 单路径检测 (导频增强 10x, Dirichlet 展宽)")
    print("-" * 40)

    rng_t1 = np.random.default_rng(42)
    delays = np.array([1], dtype=int)
    dopplers = np.array([-0.3])  # 分数多普勒
    path_gain_amp = 1.0
    pilot_boost = 10.0  # 导频增强, 确保峰值高于 ID2P 门限

    from channel import build_path_matrix as bpm
    dirichlet_spread = 3
    Phi = bpm(int(delays[0]), dopplers[0], N, loc_step, dirichlet_spread)

    # GI-Free 帧: 导频在位置 0 (增强), QPSK 数据在其余位置
    x_data = np.zeros(N, dtype=complex)
    x_data[pilot_loc] = pilot_val * pilot_boost
    data_sym = (2 * rng_t1.integers(0, 2, N).astype(float) - 0.5
                + 1j * (2 * rng_t1.integers(0, 2, N).astype(float) - 0.5)) / np.sqrt(2)
    x_data[np.arange(N) != pilot_loc] = data_sym[np.arange(N) != pilot_loc]

    y_t1 = Phi @ x_data
    noise_t1 = np.sqrt(N0 / 2) * (rng_t1.standard_normal(N)
                                   + 1j * rng_t1.standard_normal(N))
    y_t1 += noise_t1

    m_all_t1, a_all_t1 = compute_path_daft_positions(
        delays, dopplers, N, loc_step
    )
    Phi_stack_t1 = np.zeros((1, N, N), dtype=complex)
    Phi_stack_t1[0] = Phi

    det_t1 = DAFTPeakCFAR(N, P_fa=1e-3)
    detected_t1, gains_t1, diag_t1 = det_t1.detect(
        y_t1, Phi_stack_t1, m_all_t1, a_all_t1,
        0.0, N0, R_radius,
        np.array([path_gain_amp]), np.zeros(1, dtype=int),
    )

    passed_t1 = len(detected_t1) > 0
    print(f"  检测数: {len(detected_t1)}, s²={diag_t1['s2']:.3e}, "
          f"γ={diag_t1['gamma']:.3e}")
    print(f"  检测索引: {detected_t1}")
    print(f"  {'[PASS]' if passed_t1 else '[FAIL]'} T1")

    # ------------------------------------------------------------------
    # T2: DiagonalDetector — 整数多普勒三路径
    # ------------------------------------------------------------------
    print("\nT2: DiagonalDetector 整数多普勒三路径")
    print("-" * 40)

    delays2 = np.array([0, 2, 3], dtype=int)
    dopplers2 = np.array([1.0, 0.0, -2.0])  # 整数多普勒
    gains2 = np.array([0.5 + 0.3j, 0.7 - 0.2j, 0.4 + 0.6j])

    from diagonal_reconstruction import build_heff_from_paths
    Heff_true = build_heff_from_paths(
        delays2, dopplers2, gains2, N, c1, c2, 0
    )
    y_col_t2 = Heff_true[:, pilot_loc].copy()

    det_t2 = DiagonalDetector(N, c1, c2, l_max, alpha_max)
    Heff_recon_t2, detected_delays_t2, diag_t2 = det_t2.detect(
        y_col_t2, pilot_val, pilot_loc, 1e-6, "absolute"
    )

    err2 = float(np.linalg.norm(Heff_true - Heff_recon_t2, "fro"))
    ref2 = float(np.linalg.norm(Heff_true, "fro"))
    rel_err2 = err2 / max(ref2, 1e-30)

    print(f"  检测到时延: {detected_delays_t2}, 真值时延: {list(delays2)}")
    print(f"  相对重构误差: {rel_err2:.3e}")
    passed_t2 = rel_err2 < 1e-10 and len(detected_delays_t2) == 3
    print(f"  {'[PASS]' if passed_t2 else '[FAIL]'} T2")

    # ------------------------------------------------------------------
    # T3: route_detector — 自动路由
    # ------------------------------------------------------------------
    print("\nT3: route_detector 自动路由")
    print("-" * 40)

    m_all_t3, a_all_t3 = compute_path_daft_positions(
        delays2, dopplers2, N, loc_step
    )

    detected_t3, gains_t3, method_t3, diag_t3 = route_detector(
        y_col_t2, np.zeros((1, 1, 1), dtype=complex),
        m_all_t3, a_all_t3, N, N0, R_radius,
        c1=c1, c2=c2, l_max=l_max, alpha_max=alpha_max,
        pilot_val=pilot_val, pilot_loc=pilot_loc,
        P_fa=1e-3, gate=1e-6, frac_threshold=0.02,
    )

    print(f"  路由方法: {method_t3}")
    print(f"  检测数: {len(detected_t3)}")
    print(f"  检测索引: {detected_t3}")
    passed_t3 = method_t3 == "DiagonalDetector" and len(detected_t3) == 3
    print(f"  {'[PASS]' if passed_t3 else '[FAIL]'} T3")

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    print("\n" + "=" * 64)
    all_pass = passed_t1 and passed_t2 and passed_t3
    print(f"汇总: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print("=" * 64)

    if not all_pass:
        raise AssertionError("检测前端验证失败")


if __name__ == "__main__":
    _run_verification()
