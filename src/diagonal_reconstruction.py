"""
对角重构 AFDM 等效信道矩阵。

从接收信号 y 的导频列出发，经门限检测提取 CSI，
将各非零分量按时延分配到对应对角线，沿对角线递推重构完整 Heff。

核心思想:
  AFDM 有效信道矩阵 Heff 具有对角结构。对于整数多普勒（无分数展宽），
  每条路径在 Heff 中贡献一条特定对角线。给定导频列（第 pilot_loc 列）
  的 CSI，可沿每条对角线以固定相位步进递推至全矩阵。

对于整数多普勒 (dirichlet_r=0)，Heff 的每个元素满足:
  Heff[(p+1)%N, (q+1)%N] = Heff[p, q] * exp(j*2*pi/N * phase_term)

其中 phase_term = -delay + 2*N*c2*(pilot_loc - start_row) 取决于
路径时延 delay 和导频列中该路径的起始行 start_row。

参考文献:
  Bemani et al., "Affine Frequency Division Multiplexing ...", IEEE TWC 2023.
  Zhou et al., "GI-Free Pilot-Aided Channel Estimation for AFDM Systems".
"""

import numpy as np
from typing import List, Tuple, Optional, Dict


# ======================================================================
# 内部辅助: 时延映射
# ======================================================================


def _offset_to_delay(
    offset: int, N: int, l_max: int, a_max: int, loc_step: int
) -> Optional[int]:
    """
    将导频列中的行偏移 (row - pilot_loc) % N 映射到时延索引 delay。

    对于每组 (delay=d, integer_doppler=alpha)，导频列中的响应行位置为:
      row = (pilot_loc - alpha - loc_step * d) % N
    对应偏移 offset = (row - pilot_loc) % N = (-alpha - loc_step*d) % N.

    当 alpha 遍历 [-a_max, a_max] 时，各 delay=d 占据的偏移区间为:
      d=0:  offset ∈ N - [a_max, 0] + [0, a_max]  即 [0, a_max] ∪ [N-a_max, N-1]
      d>=1: offset ∈ [N - a_max - loc_step*d, N + a_max - loc_step*d] (取模 N)

    更直观地，用 N 减去上述区间:
      -alpha - loc_step*d ∈ [loc_step*d - a_max, loc_step*d + a_max]  (negated, mode N)

    因此映射规则:
      d=0:  offset ∈ [0, a_max] ∪ [N-a_max, N-1]
      d>=1: offset_base = (N - loc_step*d) % N
            offset ∈ [offset_base - a_max, offset_base + a_max] (取模 N)

    参数:
      offset:   (row - pilot_loc) % N，取值 [0, N-1]
      N:        子载波数
      l_max:    最大时延索引
      a_max:    最大多普勒索引
      loc_step: DAFT 域每延迟步进的位置偏移 (round(2*N*c1) % N)

    返回:
      delay:    int，时延索引；无法映射时返回 None
    """
    # d=0: 靠近 pilot_loc 两侧
    if offset <= a_max or offset >= N - a_max:
        return 0

    # d >= 1: 在 loc_step*d 的翻折点附近
    for d in range(1, l_max + 1):
        # 偏移基准: delay=d 的基座行在 pilot_loc - loc_step*d (模 N)
        offset_base = (N - (loc_step * d) % N) % N
        lo = (offset_base - a_max) % N
        hi = (offset_base + a_max) % N

        if lo <= hi:
            if lo <= offset <= hi:
                return d
        else:
            # 绕过 N 边界
            if offset >= lo or offset <= hi:
                return d

    return None


def _map_positions_to_delays(
    detected_rows: List[int],
    N: int,
    l_max: int,
    a_max: int,
    pilot_loc: int,
    loc_step: int,
) -> Tuple[List[int], List[int], Dict]:
    """
    将导频列中检测到的行索引映射为时延列表。

    参数:
      detected_rows: 检测到的行索引列表 (0-indexed)
      N:             子载波数
      l_max:         最大时延
      a_max:         最大多普勒索引
      pilot_loc:     导频列索引
      loc_step:      DAFT 域每延迟步进的位置偏移

    返回:
      valid_rows:   成功映射的行索引
      delays:       对应的时延索引列表
      diagnostics:  诊断信息
    """
    valid_rows: List[int] = []
    delays: List[int] = []
    stats = {"unmapped_count": 0, "overflow_delays": 0}

    for row in detected_rows:
        offset = (row - pilot_loc) % N
        d = _offset_to_delay(offset, N, l_max, a_max, loc_step)
        if d is not None:
            valid_rows.append(row)
            delays.append(d)
            if d > l_max:
                stats["overflow_delays"] += 1
        else:
            stats["unmapped_count"] += 1

    return valid_rows, delays, stats


# ======================================================================
# 核心: 对角重构
# ======================================================================


def diagonal_reconstruction_heff(
    y: np.ndarray,
    pilot: complex,
    gate: float,
    N: int,
    l_max: int,
    a_max: int,
    c1: float,
    c2: float,
    pilot_loc: int = 0,
    enable_fractional_correction: bool = False,
    gate_mode: str = "absolute",
) -> Tuple[np.ndarray, List[int], Dict]:
    """
    对角重构 AFDM 等效信道矩阵。

    从接收信号 y 的导频列出发，经门限检测提取 CSI，将非零分量按
    时延分配到对应对角线，沿对角线递推重构完整 Heff。

    重构原理:
      对检测到的每条路径（时延 d，起始行 start_row），沿第 d 条
      对角线递推:
        Heff[(start_row+k)%N, (pilot_loc+k)%N]
          = Heff[(start_row+k-1)%N, (pilot_loc+k-1)%N]
            * exp(j*2*pi*(-d + 2*N*c2*(pilot_loc-start_row)) / N)

      多个路径的贡献在 Heff 中叠加。

    参数:
      y:        (N,) 复数接收信号
      pilot:    导频符号值（标量复数）
      gate:     门限值；gate_mode='absolute' 时直比 |y[i]| > gate；
                gate_mode='relative' 时作为比例: |y[i]| > gate * max|y|
      N:        子载波数
      l_max:    最大时延索引
      a_max:    最大整数多普勒索引
      c1:       chirp 参数 1（时域）
      c2:       chirp 参数 2（频域）
      pilot_loc: 导频列索引（默认 0）
      enable_fractional_correction: 是否启用分数多普勒相位修正
                （默认 False，仅整数多普勒）
      gate_mode: 'absolute' | 'relative'（默认 'absolute'）

    返回:
      Heff:           (N, N) 复数重构等效信道矩阵
      detected_delays: list[int] 成功检测到的时延列表（可重复）
      diagnostics:    dict 包含诊断字段:
                        - n_detected:        检测位置数
                        - n_unmapped:        未映射延迟数
                        - gate_used:         实际使用的门限值
                        - pilot_area:        搜索范围 (start, end)
                        - residual_power:    门限以下功率占比
                        - heff_fro_norm:     Heff 的 Frobenius 范数
                        - enable_fractional_correction: 是否启用分数修正
                        - gate_mode:         门限模式
    """
    # ---------- 输入验证 ----------
    y = np.asarray(y, dtype=complex)
    if y.ndim != 1 or y.shape[0] != N:
        raise ValueError(f"y.shape 必须为 ({N},)，实际为 {y.shape}")
    if not np.isfinite(gate) or gate < 0:
        raise ValueError(f"gate 必须为非负有限值，实际为 {gate}")
    if gate_mode not in ("absolute", "relative"):
        raise ValueError(f"gate_mode 必须为 'absolute' 或 'relative'，实际为 {gate_mode}")
    if not (0 <= pilot_loc < N):
        raise ValueError(f"pilot_loc={pilot_loc} 超出 [0, {N-1}]")
    if not (0 <= l_max <= N):
        raise ValueError(f"l_max={l_max} 超出 [0, {N}]")
    if not (0 <= a_max <= N):
        raise ValueError(f"a_max={a_max} 超出 [0, {N}]")

    # ---------- 1. 门限提取 ----------
    # Q = (l_max+1)*(2*a_max+1) - 1 = 2*l_max*a_max + 2*a_max + l_max
    Q = 2 * l_max * a_max + 2 * a_max + l_max

    # 导频搜索区域: 搜索全部 N 个位置的导频列响应。
    #
    # 对时延 d 和多普勒 alpha (-a_max..a_max)，导频列中响应位置:
    #   row = (pilot_loc - alpha - loc_step * d - kv) % N
    # 其中 loc_step = round(2*N*c1)，kv 为 Dirichlet 展宽偏移。
    #
    # 各 (delay, Doppler) 组合产生互不重叠的共 (l_max+1)*(2*a_max+1) 个
    # 非零位置（Theorem-1 保证），但它们在模 N 下不构成单一连续区间，
    # 因此直接搜索全列。
    loc_step = int(round(2.0 * N * c1)) % N
    pilot_area = list(range(N))

    # 解析门限
    if gate_mode == "relative":
        max_abs_y = float(np.max(np.abs(y)))
        gate_used = gate * max_abs_y if max_abs_y > 0 else 0.0
    else:
        gate_used = float(gate)

    # 提取导频列 CSI
    if abs(pilot) < 1e-30:
        raise ValueError(f"pilot 符号幅度过小: |pilot|={abs(pilot)}")

    h_col = np.zeros(N, dtype=complex)
    detected_rows: List[int] = []
    power_gated = 0.0   # 门限以下功率
    power_total = 0.0   # pilot_area 总功率

    for i in pilot_area:
        amp = abs(y[i])
        power_total += amp * amp
        if amp > gate_used:
            h_col[i] = y[i] / pilot
            detected_rows.append(i)
        else:
            power_gated += amp * amp

    residual_power_ratio = power_gated / max(power_total, 1e-30)

    # ---------- 2. 时延映射 ----------
    valid_rows, delays, delay_stats = _map_positions_to_delays(
        detected_rows, N, l_max, a_max, pilot_loc, loc_step
    )

    # ---------- 3. 对角重构 ----------
    Heff = np.zeros((N, N), dtype=complex)

    # 第一步: 填入导频列
    for row in valid_rows:
        Heff[row, pilot_loc] = h_col[row]

    # 第二步: 沿对角线直接填充（向量化）
    #
    # 对每个检测到的 (start_row, pilot_loc, delay) 三元组,
    # 路径在 Heff 中的非零元素满足:
    #   q = (p + loc_index) % N,  其中 loc_index = (pilot_loc - start_row) % N
    #
    # 从起始点 (start_row, pilot_loc) 到 (p, q) 的相位关系:
    #
    #   Heff[p, q]    / Heff[start_row, pilot_loc]
    #     = exp(j*2*pi/N * (-(q-pilot_loc)*delay
    #                      + N*c2*(q^2 - pilot_loc^2)
    #                      - N*c2*(p^2 - start_row^2)))
    #
    # 推导: 单径 AFDM 有效信道元素相位为 c1*delay^2 - q*delay/N + c2*q^2 - c2*p^2，
    # 移至 (p,q) 时减去 (start_row,pilot_loc) 的相位后 c1*delay^2 项消去。
    # 此式对任意 p 均成立，无需处理绕回边界。
    p_all = np.arange(N, dtype=np.float64)

    for row, delay in zip(valid_rows, delays):
        loc_index = int((pilot_loc - row) % N)

        # 目标列索引: q = (p + loc_index) % N
        q_all = (p_all + loc_index) % N

        # 相位因子:
        #   delta_q       = q - pilot_loc
        #   delta_p2      = p^2 - start_row^2
        #   delta_q2      = q^2 - pilot_loc^2
        delta_q = q_all - pilot_loc
        delta_p2 = p_all * p_all - float(row * row)
        delta_q2 = q_all * q_all - float(pilot_loc * pilot_loc)

        phase = np.exp(
            1j * 2.0 * np.pi / N
            * (-delta_q * delay + N * c2 * delta_q2 - N * c2 * delta_p2)
        )

        # 叠加: 多条路径可能贡献到相同位置
        # 注意: Heff[:, pilot_loc] 的行已从 h_col 填入，此处跳过以
        # 避免重复叠加（h_col[row] 已直接从 y[row]/pilot 提取）。
        mask = np.ones(N, dtype=bool)
        mask[row] = False  # 跳过起始行（已在第一步填入）
        Heff[p_all[mask].astype(int), q_all[mask].astype(int)] += (
            Heff[row, pilot_loc] * phase[mask]
        )

    # 稳定化: 修正可能由多次叠加导致的数值溢出
    max_abs = np.max(np.abs(Heff))
    if max_abs > 1e10:
        Heff *= 1.0 / max_abs

    # ---------- 诊断 ----------
    diagnostics: Dict = {
        "n_detected": len(detected_rows),
        "n_valid": len(valid_rows),
        "n_unmapped": delay_stats["unmapped_count"],
        "gate_used": gate_used,
        "gate_mode": gate_mode,
        "search_all": True,
        "residual_power_ratio": residual_power_ratio,
        "heff_fro_norm": float(np.linalg.norm(Heff, "fro")),
        "enable_fractional_correction": enable_fractional_correction,
        "q_value": Q,
        "loc_step": loc_step,
        "detected_rows": detected_rows,
        "valid_rows": valid_rows,
        "delays": delays,
    }

    return Heff, delays, diagnostics


# ======================================================================
# 简化接口: 从路径参数直接构造 Heff（用于对比验证）
# ======================================================================


def build_heff_from_paths(
    delays: np.ndarray,
    dopplers: np.ndarray,
    gains: np.ndarray,
    N: int,
    c1: float,
    c2: float,
    dirichlet_r: int = 0,
) -> np.ndarray:
    """
    从已知路径参数构造 Heff（地面真值），用于验证对角重构算法的正确性。

    使用与 MATLAB FractionalChannelBuilder.buildPathMatrix 一致的
    全相位公式（含 chirp 相位 c1, c2），而非 channel.py 的简化版本。

    Heff[p,q] = sum_i gains[i] * exp(j*2*pi/N * phase_i) * D(frac_i, kv_i, N)

    其中 phase_i = N*c1*delay^2 - q*delay + N*c2*q^2 - N*c2*p^2
    整数多普勒 (dirichlet_r=0) 时 D = 1（仅 kv=0 非零），退化为对角结构。

    参数:
      delays:     (P,) int 时延索引
      dopplers:   (P,) float 多普勒值（可含分数）
      gains:      (P,) complex 路径增益
      N:          子载波数
      c1:         chirp 参数 1
      c2:         chirp 参数 2
      dirichlet_r: Dirichlet 核展宽半径（0 = 整数多普勒，仅中心元素）

    返回:
      H: (N, N) complex 有效信道矩阵（与 MATLAB FractionalChannelBuilder 一致）
    """
    P = len(delays)
    loc_step = int(round(2.0 * N * c1)) % N
    H = np.zeros((N, N), dtype=complex)

    p_vec = np.arange(N, dtype=int)
    c2_psq = c2 * (p_vec * p_vec)  # c2 * p^2

    for i in range(P):
        delay = int(delays[i])
        doppler = float(dopplers[i])
        gain = complex(gains[i])

        alpha_int = int(round(doppler))
        frac = doppler - alpha_int

        # Dirichlet 核系数
        if dirichlet_r <= 0:
            k_range = np.array([0], dtype=int)
            d_coeffs = np.array([1.0 + 0.0j])
        else:
            k_range = np.arange(-dirichlet_r, dirichlet_r + 1, dtype=int)
            # 使用 id2p_dirichlet 的 _dirichlet_coeffs
            from id2p_dirichlet import _dirichlet_coeffs
            d_coeffs = _dirichlet_coeffs(frac, dirichlet_r, N)

        loc_index = (alpha_int + loc_step * delay) % N

        for ki, kv in enumerate(k_range):
            dc = d_coeffs[ki]
            if abs(dc) < 1e-15:
                continue

            # 目标列索引: q = (p + loc_index + kv) % N
            q_vec = (p_vec + loc_index + kv) % N

            # 相位: exp(j*2*pi/N * (N*c1*delay^2 - q_vec*delay + N*c2*q_vec^2 - N*c2*p_vec^2))
            phase_arg = (N * c1 * delay * delay
                         - q_vec * delay
                         + N * c2 * (q_vec * q_vec)
                         - N * c2_psq)
            phase_factor = np.exp(1j * 2.0 * np.pi * phase_arg / N)

            H[p_vec, q_vec] += gain * dc * phase_factor

    return H


# ======================================================================
# 验证
# ======================================================================


def _run_verification() -> None:
    """
    简单验证: N=64 单径场景验证对角重构正确性。

    使用包含完整 AFDM chirp 相位的 build_heff_from_paths 构造地面真值，
    验证对角重构算法能否从导频列恢复完整 Heff。

    测试场景:
      T1: 单径 (delay=1, doppler=-1) — 验证基础对角传播
      T2: 三径 (delays=[0,2,3])     — 验证多径叠加
      T3: 对角相位关系自洽性检查
    """
    print("=" * 64)
    print("对角重构验证: N=64")
    print("=" * 64)

    N = 64
    l_max = 3
    a_max = 2
    pilot_loc = 0
    doppler_guard = 3

    c1 = (2.0 * (a_max + doppler_guard) + 1.0) / (2.0 * N)
    c2 = 1.0 / 257.0  # 典型无理数近似

    pilot = 1.0 + 0.0j
    gate = 1e-6  # 无噪声场景，低门限

    # ------------------------------------------------------------------
    # T1: 单径
    # ------------------------------------------------------------------
    print("\nT1: 单径 (delay=1, doppler=-1, gain=1+0j)")
    print("-" * 40)

    delays = np.array([1], dtype=int)
    dopplers = np.array([-1.0])
    gains = np.array([1.0 + 0.0j])

    Heff_true = build_heff_from_paths(delays, dopplers, gains, N, c1, c2, 0)
    y_col = Heff_true[:, pilot_loc].copy()

    Heff_recon_t1, detected_delays_t1, diag_t1 = diagonal_reconstruction_heff(
        y_col, pilot, gate, N, l_max, a_max, c1, c2, pilot_loc,
        enable_fractional_correction=False, gate_mode="absolute",
    )

    err = float(np.linalg.norm(Heff_true - Heff_recon_t1, "fro"))
    ref = float(np.linalg.norm(Heff_true, "fro"))
    rel_err = err / max(ref, 1e-30)

    nz_true = np.where(np.abs(Heff_true[:, pilot_loc].flatten()) > 1e-10)[0]
    print(f"  导频列非零行:    {nz_true}")
    print(f"  检测到的行:      {diag_t1['detected_rows']}")
    print(f"  映射的时延:      {detected_delays_t1}")
    print(f"  真值时延:        {list(delays)}")
    print(f"  Heff true 非零数: {np.count_nonzero(np.abs(Heff_true) > 1e-10)}")
    print(f"  Heff recon 非零数:{np.count_nonzero(np.abs(Heff_recon_t1) > 1e-10)}")
    print(f"  相对重构误差:    {rel_err:.3e}")

    assert ref > 0, "地面真值 Heff 不应为零矩阵"
    passed_t1 = rel_err < 1e-10
    print(f"  {'[PASS]' if passed_t1 else '[FAIL]'} T1")

    # ------------------------------------------------------------------
    # T2: 多径
    # ------------------------------------------------------------------
    print("\nT2: 三径 (delays=[0,2,3], dopplers=[1,0,-2])")
    print("-" * 40)

    delays2 = np.array([0, 2, 3], dtype=int)
    dopplers2 = np.array([1.0, 0.0, -2.0])
    gains2 = np.array([0.5 + 0.3j, 0.7 - 0.2j, 0.4 + 0.6j])

    Heff_true2 = build_heff_from_paths(delays2, dopplers2, gains2, N, c1, c2, 0)
    y_col2 = Heff_true2[:, pilot_loc].copy()

    Heff_recon_t2, detected_delays_t2, diag_t2 = diagonal_reconstruction_heff(
        y_col2, pilot, gate, N, l_max, a_max, c1, c2, pilot_loc,
        enable_fractional_correction=False, gate_mode="absolute",
    )

    err2 = float(np.linalg.norm(Heff_true2 - Heff_recon_t2, "fro"))
    ref2 = float(np.linalg.norm(Heff_true2, "fro"))
    rel_err2 = err2 / max(ref2, 1e-30)

    nz_true2 = np.where(np.abs(Heff_true2[:, pilot_loc].flatten()) > 1e-10)[0]
    print(f"  导频列非零行:    {nz_true2}")
    print(f"  检测到的行:      {diag_t2['detected_rows']}")
    print(f"  映射的时延:      {detected_delays_t2}")
    print(f"  真值时延:        {list(delays2)}")
    print(f"  相对重构误差:    {rel_err2:.3e}")

    passed_t2 = rel_err2 < 1e-10
    print(f"  {'[PASS]' if passed_t2 else '[FAIL]'} T2")

    # ------------------------------------------------------------------
    # T3: 单径相位自洽性（用 T1 结果）
    # ------------------------------------------------------------------
    print("\nT3: 单径相位自洽性检查")
    print("-" * 40)

    phase_ok = True
    for row, delay in zip(diag_t1['valid_rows'], detected_delays_t1):
        loc_index = int((pilot_loc - row) % N)
        ref_val = Heff_recon_t1[int(row), int(pilot_loc)]
        if abs(ref_val) < 1e-12:
            continue

        for p_test in range(0, N, max(1, N // 16)):
            q_test = int((p_test + loc_index) % N)
            if p_test == row:
                continue

            val = Heff_recon_t1[p_test, q_test]
            if abs(val) < 1e-12:
                continue

            delta_q = q_test - pilot_loc
            delta_p2 = p_test * p_test - row * row
            delta_q2 = q_test * q_test - pilot_loc * pilot_loc
            expected_phase = np.exp(
                1j * 2.0 * np.pi / N
                * (-delta_q * delay + N * c2 * delta_q2 - N * c2 * delta_p2)
            )
            observed_ratio = val / ref_val
            if abs(observed_ratio - expected_phase) > 1e-8:
                phase_ok = False
                break
        if not phase_ok:
            break

    print(f"  相位关系一致性: {'通过' if phase_ok else '失败'}")
    passed_t3 = phase_ok
    print(f"  {'[PASS]' if passed_t3 else '[FAIL]'} T3")

    # ------------------------------------------------------------------
    # 汇总
    # ------------------------------------------------------------------
    print("\n" + "=" * 64)
    all_pass = passed_t1 and passed_t2 and passed_t3
    print(f"汇总: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    print("=" * 64)

    if not all_pass:
        raise AssertionError("对角重构验证失败")


# ======================================================================
# 主入口
# ======================================================================

if __name__ == "__main__":
    _run_verification()
