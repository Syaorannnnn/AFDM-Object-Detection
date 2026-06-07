"""AFDM 目标检测模块：基于 DAFT 域峰值搜索与 CFAR 自适应门限判决。

提供 AFDM 延迟谱估计、DAFT 域峰值检测、CFAR 门限计算等功能，
用于双色散（时延-多普勒）信道下的目标存在性判决。
"""

import numpy as np
import os
from afdm_waveform import idaft


def afdm_delay_spectrum(y_daft, x_daft, c1, c2):
    """AFDM 延迟谱：通过 IDAFT 从 DAFT 域信道估计恢复时延轮廓。

    类比 OFDM 的 delay_spectrum 方法：对 DAFT 域非零探测子载波进行
    最小二乘信道估计 H_est[k] = y_daft[k] / x_daft[k]，再通过 IDAFT
    将估计结果变换到时域，得到等效延迟谱（时域信道轮廓）。
    该延迟谱的峰值位置与目标时延一一对应。

    参数
    ----------
    y_daft : ndarray
        (N,) 复数，接收 DAFT 域符号。
    x_daft : ndarray
        (N,) 复数，发送 DAFT 域探测符号（有效子载波均为非零）。
    c1 : float
        第一啁啾参数。
    c2 : float
        第二啁啾参数。

    返回
    -------
    ndarray
        (N,) 复数，AFDM 延迟谱（时域等效轮廓）。
    """
    n_sc = len(y_daft)
    h_est = np.zeros(n_sc, dtype=complex)
    # 仅对非零探测子载波做除法信道估计
    nonzero_mask = np.abs(x_daft) > 1e-15
    if not np.any(nonzero_mask):
        return np.zeros(n_sc, dtype=complex)
    h_est[nonzero_mask] = y_daft[nonzero_mask] / x_daft[nonzero_mask]
    # IDAFT 将 DAFT 域信道估计转换回时域延迟谱
    return idaft(h_est, c1, c2)


def afdm_delay_spectrum_peak(y_daft, x_daft, c1, c2):
    """AFDM 延迟谱峰值检测统计量：max |afdm_delay_spectrum|²。

    AFDM 版的 OFDM delay_spectrum_peak。使用全探测帧
    （所有 DAFT 子载波携带已知符号），计算 IDAFT 变换后信道估计
    的最大幅度平方，作为目标检测统计量。

    参数
    ----------
    y_daft : ndarray
        (N,) 复数，接收 DAFT 域符号。
    x_daft : ndarray
        (N,) 复数，发送 DAFT 域探测符号。
    c1 : float
        第一啁啾参数。
    c2 : float
        第二啁啾参数。

    返回
    -------
    float
        max |afdm_delay_spectrum|²。
    """
    spectrum = afdm_delay_spectrum(y_daft, x_daft, c1, c2)
    return float(np.max(np.abs(spectrum) ** 2))


def daft_peak(y_daft, pilot_idx=0, guard=2, use_interp=True):
    """在 DAFT 域搜索最强峰值，排除导频保护区。

    在 DAFT 域接收信号中搜索幅度平方最大的子载波索引，自动排除
    导频索引附近的保护区域（pilot_idx ± guard），避免导频自泄漏
    或旁瓣干扰峰值检测。保护区域对子载波总数取模以处理循环边界。

    若 use_interp=True, 在峰值 bin 的 3 点邻域做二次插值,
    补偿 Dirichlet 主瓣展宽造成的 scalloping loss (约 1–3 dB)。

    参数
    ----------
    y_daft : ndarray
        (N,) 复数，DAFT 域接收信号。
    pilot_idx : int
        需排除的导频子载波索引（默认 0）。
    guard : int
        导频保护区域半宽（默认 2），排除范围为 [pilot_idx-guard, pilot_idx+guard]。
    use_interp : bool
        是否启用峰值邻域二次插值 (默认 True)。

    返回
    -------
    peak_idx : int
        排除保护区后的最强峰值所在子载波索引。
    peak_power : float
        插值后 (或原始) 的峰值功率。
    """
    n_sc = len(y_daft)

    # 构造排除索引集合（导频 ± guard，对 N 取模以处理循环边界）
    excluded = set()
    for g in range(-guard, guard + 1):
        excluded.add((pilot_idx + g) % n_sc)

    power = np.abs(y_daft) ** 2

    # 将保护区功率置为 -inf，使 argmax 略过这些子载波
    masked_power = power.copy()
    for e in excluded:
        masked_power[e] = -np.inf

    peak_idx = int(np.argmax(masked_power))
    peak_val = float(power[peak_idx])

    if use_interp:
        # 三点二次插值: 用相邻 DAFT bin 的功率拟合抛物线
        # z = a·x² + b·x + c, 极值点 x0 = -b/(2a), z0 = c - b²/(4a)
        left_idx = (peak_idx - 1) % n_sc
        right_idx = (peak_idx + 1) % n_sc
        p_left = power[left_idx] if left_idx not in excluded else -np.inf
        p_center = power[peak_idx]
        p_right = power[right_idx] if right_idx not in excluded else -np.inf

        if p_left > -np.inf and p_right > -np.inf:
            # 解二次系数: a = (p_left + p_right - 2·p_center) / 2
            #             b = (p_right - p_left) / 2
            a_coeff = 0.5 * (p_left + p_right - 2.0 * p_center)
            b_coeff = 0.5 * (p_right - p_left)
            if a_coeff < -1e-15:
                # 凹函数, 存在有效极大值
                x0 = -b_coeff / (2.0 * a_coeff)
                if abs(x0) <= 1.0:
                    interp_val = p_center - b_coeff**2 / (4.0 * a_coeff)
                    peak_val = max(interp_val, p_center)

    return peak_idx, peak_val


def daft_cfar_threshold(stat_h0_samples=None, p_fa=1e-3, n_sc=None, s2=None):
    """计算 DAFT 域峰值检测的 CFAR 自适应门限。

    支持两种工作模式：

    1. 经验模式：给定 H0（纯噪声）检测统计量样本 stat_h0_samples，
       返回其上侧 p_fa 经验分位数作为门限。该模式不依赖任何分布假设，
       直接由蒙特卡罗仿真控制虚警率。

    2. 解析模式：给定 n_sc（DAFT 子载波数）和 s2（每子载波复噪声方差），
       返回 s2 * log(n_sc / p_fa)。该模式基于以下假设：
       DAFT 域噪声为独立同分布复高斯 CN(0, s2)，每子载波功率 |noise|²
       服从指数分布 Exp(1/s2)；H0 下 n_sc 个独立指数随机变量的最大值
       近似分布给出上述门限公式。

    参数
    ----------
    stat_h0_samples : ndarray 或 None
        (N,) H0（纯噪声）峰值功率样本。提供时使用经验模式。
    p_fa : float
        期望虚警概率（默认 1e-3）。
    n_sc : int 或 None
        DAFT 子载波数（解析模式必需）。
    s2 : float 或 None
        每子载波噪声方差（解析模式必需）。

    返回
    -------
    gamma : float
        CFAR 门限值。当检测统计量 > gamma 时判定目标存在。
    """
    if stat_h0_samples is not None:
        # 经验模式：取 H0 样本的上侧 (1 - p_fa) 分位数
        return float(np.quantile(stat_h0_samples, 1.0 - p_fa))
    elif n_sc is not None and s2 is not None:
        # 解析模式：n_sc 个独立指数分布最大值门限
        # P(max |noise|² < gamma) = (1 - exp(-gamma/s2))^{n_sc} ≈ 1 - p_fa
        # 当 p_fa 较小时，gamma ≈ s2 * log(n_sc / p_fa)
        return s2 * np.log(n_sc / p_fa)
    else:
        raise ValueError(
            "Provide either stat_h0_samples (empirical mode) "
            "or both n_sc and s2 (analytical mode)."
        )


if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from radar_channel import target_delay_doppler, apply_echo, add_awgn, make_observation
    from afdm_waveform import afdm_chirp_params, afdm_modulate, afdm_demodulate

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    n_sc = 512
    cpp_len = 32
    fs_hz = 7.68e6
    fc_hz = 3.5e9
    scs_hz = 15e3
    n_trials = 2000
    snr_db = 0

    # Compute chirp params
    c1, c2 = afdm_chirp_params(n_sc, max_doppler=100.0, doppler_guard=10.0)

    # Known DAFT-domain symbols (pilot at 0)
    rng = np.random.default_rng(42)
    symbols = (2 * (rng.integers(0, 4, n_sc) // 2) - 1) + \
              1j * (2 * (rng.integers(0, 4, n_sc) % 2) - 1)
    symbols = symbols / np.sqrt(2)
    symbols[0] = 2.0  # Stronger pilot

    tx = afdm_modulate(symbols, c1, c2, cpp_len)

    # Target: 300m, 60 m/s
    delay_samples, doppler_norm = target_delay_doppler(300, 60, fc_hz, fs_hz, scs_hz)
    doppler_hz = doppler_norm * scs_hz
    target = dict(delay_samples=delay_samples, doppler_hz=doppler_hz, gain=1.0)

    stat_h0 = np.zeros(n_trials)
    stat_h1 = np.zeros(n_trials)

    for i in range(n_trials):
        trial_rng = np.random.default_rng(i + 2000)

        # H0
        rx_h0 = make_observation(tx, False, target, snr_db, fs_hz, trial_rng)
        y_daft_h0 = afdm_demodulate(rx_h0, n_sc, c1, c2, cpp_len)
        _, stat_h0[i] = daft_peak(y_daft_h0, pilot_idx=0, guard=2)

        # H1
        rx_h1 = make_observation(tx, True, target, snr_db, fs_hz, trial_rng)
        y_daft_h1 = afdm_demodulate(rx_h1, n_sc, c1, c2, cpp_len)
        _, stat_h1[i] = daft_peak(y_daft_h1, pilot_idx=0, guard=2)

    gamma = daft_cfar_threshold(stat_h0_samples=stat_h0, p_fa=1e-2)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(stat_h0, bins=60, alpha=0.6, density=True, label='H0 (noise only)')
    ax.hist(stat_h1, bins=60, alpha=0.6, density=True, label='H1 (target present, 60 m/s)')
    ax.axvline(x=gamma, color='r', linestyle='--', linewidth=2,
               label=f'CFAR threshold (Pfa=1e-2) = {gamma:.3f}')
    ax.set_xlabel('Detection statistic (|DAFT peak|^2)')
    ax.set_ylabel('Probability density')
    ax.set_title(f'AFDM DAFT Peak Detection (SNR={snr_db} dB, v=60 m/s)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 't5_afdm_h0_h1_hist.png'), dpi=150)
    plt.close(fig)

    pd = np.mean(stat_h1 > gamma)
    print(f"AFDM Detector Demo (SNR={snr_db} dB, v=60 m/s, n_trials={n_trials}):")
    print(f"  Pd (CFAR, Pfa=1e-2) = {pd:.4f}")
    print(f"  CFAR threshold = {gamma:.4f}")
    print(f"  c1={c1:.6f}, c2={c2:.6f}")
    print(f"Saved: {out_dir}/t5_afdm_h0_h1_hist.png")
