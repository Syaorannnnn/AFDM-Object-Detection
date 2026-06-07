"""
P10-Janus-v1 T3: OFDM 延迟谱检测器。

提供延迟谱（距离像）计算、峰值检测统计量、Gumbel 极值门限
以及 3-sigma 经验门限。

数学参考：论文式 3-6/3-7（延迟谱峰值）、式 3-13（3-sigma 准则）
以及 Gumbel 极大值域逼近。
"""

import numpy as np
from scipy.stats import gumbel_r


def delay_spectrum(Y, X):
    """
    功能简述：通过对估计 CFR 做 IFFT 得到延迟谱（距离像）。

    延迟谱等价于 OFDM 子载波信道估计的距离像。
    逐子载波 CFR 估计为 H[k] = Y[k] / X[k]（仅在 X[k] 非零的子载波上）。
    延迟谱 s[n] = IFFT{H[k]}，其幅度峰值位置对应目标的延迟 bin。

    参数
    ----------
    Y : (N,) ndarray, complex
        接收频域符号。
    X : (N,) ndarray, complex
        发射频域符号（活跃子载波上均非零）。

    返回
    -------
    (N,) ndarray, complex
        延迟谱（距离像）。
    """
    n_sc = len(Y)
    cfr = np.zeros(n_sc, dtype=complex)
    # 确定有效子载波（幅值高于数值噪声门限的子载波）
    nonzero_mask = np.abs(X) > 1e-15
    if not np.any(nonzero_mask):
        # 无可用子载波，返回零谱
        return np.zeros(n_sc, dtype=complex)
    # CFR 逐子载波估计：H_hat[k] = Y[k] / X[k]
    cfr[nonzero_mask] = Y[nonzero_mask] / X[nonzero_mask]
    # IFFT 将 CFR 从频域变换到延迟域，得到距离像
    return np.fft.ifft(cfr)


def delay_spectrum_peak(Y, X):
    """
    功能简述：OFDM 检测统计量 —— 延迟谱平方幅度的最大值。

    定义：P_dsp = max_n |s[n]|^2，其中 s[n] 为估计 CFR 的 IFFT
    （论文式 3-6/3-7）。
    H0 下该统计量近似服从指数分布；H1 下含有目标能量，使峰值增大。

    参数
    ----------
    Y : (N,) ndarray, complex
        接收频域符号。
    X : (N,) ndarray, complex
        发射频域符号。

    返回
    -------
    float
        max |delay_spectrum|^2。
    """
    spectrum = delay_spectrum(Y, X)
    return float(np.max(np.abs(spectrum) ** 2))


def gumbel_threshold(stat_h0_samples, p_fa):
    """
    功能简述：对 H0 统计量样本拟合 Gumbel 分布，返回上 p_fa 分位点作为门限。

    Gumbel 分布是多个 IID 指数型随机变量最大值的极限分布。
    用 H0 样本拟合后得到门限 γ，使得 P(stat > γ | H0) ≈ p_fa。

    参数
    ----------
    stat_h0_samples : (N,) ndarray
        用于拟合的 H0 检测统计量样本。
    p_fa : float
        期望的虚警概率（0 < p_fa < 1）。

    返回
    -------
    float
        门限 γ。
    """
    # 用 H0 样本拟合 Gumbel 位置参数 loc 和尺度参数 scale
    loc, scale = gumbel_r.fit(stat_h0_samples)
    # PPF（百分点函数）求上尾 1-p_fa 分位点作为检测门限
    return float(gumbel_r.ppf(1.0 - p_fa, loc=loc, scale=scale))


def mean_plus_k_sigma_threshold(stat_h0_samples, k=3):
    """
    功能简述：经验门限 —— 均值 + k 倍标准差。

    对应论文式 3-13（3-sigma 准则）。在 H0 统计量近似正态分布假设下，
    k=3 时对应的理论虚警概率约为 0.0013。

    参数
    ----------
    stat_h0_samples : (N,) ndarray
        H0 检测统计量样本。
    k : float, optional
        sigma 倍数，默认值为 3。

    返回
    -------
    float
        门限值。
    """
    return float(np.mean(stat_h0_samples) + k * np.std(stat_h0_samples))


if __name__ == "__main__":
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from radar_channel import target_delay_doppler, make_observation
    from ofdm_waveform import ofdm_modulate, ofdm_demodulate

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "outputs", "sensing")
    os.makedirs(out_dir, exist_ok=True)

    n_sc = 512
    cp_len = 32
    fs_hz = 7.68e6
    fc_hz = 3.5e9
    scs_hz = 15e3
    n_trials = 2000

    # 生成已知 QPSK 探测符号
    rng = np.random.default_rng(42)
    symbols = (2 * (rng.integers(0, 4, n_sc) // 2) - 1) + \
              1j * (2 * (rng.integers(0, 4, n_sc) % 2) - 1)
    symbols = symbols / np.sqrt(2)

    # OFDM 调制
    tx = ofdm_modulate(symbols, cp_len)

    # 目标参数：300m 静态目标，SNR=0 dB
    delay_samples, doppler_norm = target_delay_doppler(300, 0, fc_hz, fs_hz, scs_hz)
    doppler_hz = doppler_norm * scs_hz
    target = dict(delay_samples=delay_samples, doppler_hz=doppler_hz, gain=1.0)
    snr_db = 0

    stat_h0 = np.zeros(n_trials)
    stat_h1 = np.zeros(n_trials)

    for i in range(n_trials):
        trial_rng = np.random.default_rng(i + 1000)
        # H0: 仅噪声，无目标回波
        rx_h0 = make_observation(tx, False, target, snr_db, fs_hz, trial_rng)
        Y_h0 = ofdm_demodulate(rx_h0, n_sc, cp_len)
        stat_h0[i] = delay_spectrum_peak(Y_h0, symbols)

        # H1: 目标回波 + 噪声
        rx_h1 = make_observation(tx, True, target, snr_db, fs_hz, trial_rng)
        Y_h1 = ofdm_demodulate(rx_h1, n_sc, cp_len)
        stat_h1[i] = delay_spectrum_peak(Y_h1, symbols)

    gamma_gumbel = gumbel_threshold(stat_h0, p_fa=1e-2)
    gamma_3sigma = mean_plus_k_sigma_threshold(stat_h0, k=3)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(stat_h0, bins=60, alpha=0.6, density=True, label="H0 (noise only)")
    ax.hist(stat_h1, bins=60, alpha=0.6, density=True, label="H1 (target present)")
    ax.axvline(x=gamma_gumbel, color="r", linestyle="--", linewidth=2,
               label=f"Gumbel threshold (Pfa=1e-2) = {gamma_gumbel:.3f}")
    ax.axvline(x=gamma_3sigma, color="orange", linestyle=":", linewidth=2,
               label=f"3-sigma threshold = {gamma_3sigma:.3f}")
    ax.set_xlabel("Detection statistic (|delay spectrum peak|^2)")
    ax.set_ylabel("Probability density")
    ax.set_title(f"OFDM Delay Spectrum Detection (SNR={snr_db} dB, static target)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "t3_ofdm_h0_h1_hist.png"), dpi=150)
    plt.close(fig)

    pd_gumbel = np.mean(stat_h1 > gamma_gumbel)
    pd_3sigma = np.mean(stat_h1 > gamma_3sigma)
    print(f"OFDM Detector Demo (SNR={snr_db} dB, n_trials={n_trials}):")
    print(f"  Pd (Gumbel, Pfa=1e-2) = {pd_gumbel:.4f}")
    print(f"  Pd (3-sigma) = {pd_3sigma:.4f}")
    print(f"  Gumbel threshold = {gamma_gumbel:.4f}")
    print(f"  3-sigma threshold = {gamma_3sigma:.4f}")
    print(f"Saved: {out_dir}/t3_ofdm_h0_h1_hist.png")
