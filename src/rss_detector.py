"""
rss_detector.py — 接收信号强度（RSS）检测器。

提供基于时域信号总能量的基线检测统计量，用作 OFDM 延迟谱检测器
等频域方法的性能参照基准。
"""

import numpy as np


def rss_statistic(rx_time):
    """
    功能简述：计算接收时域信号的总能量（平方幅度和）。

    RSS 方法源自论文基线对比，统计量 = sum(|rx_time[n]|^2)。
    其物理含义为接收信号在时域的累积能量。

    参数
    ----------
    rx_time : ndarray, shape (L,), complex
        接收时域信号。

    返回
    -------
    float
        信号总能量 = sum(|rx_time|^2)。
    """
    # 时域能量累加：对每个采样点的模平方求和
    return float(np.sum(np.abs(rx_time) ** 2))


if __name__ == '__main__':
    from radar_channel import target_delay_doppler, apply_echo, add_awgn, make_observation

    # 系统参数
    n_samples = 512       # 时域采样点数
    fs_hz = 7.68e6        # 采样率 (Hz)
    fc_hz = 3.5e9         # 载波频率 (Hz)
    scs_hz = 15e3         # 子载波间隔 (Hz)
    snr_db = 10           # 信噪比 (dB)
    n_trials = 1000       # Monte Carlo 试验次数

    # 发射信号：归一化恒模信号（RSS 基线使用单位能量信号）
    tx = np.ones(n_samples, dtype=complex) / np.sqrt(n_samples)

    # 目标参数：300m 静态目标，单位增益
    delay_samples, doppler_norm = target_delay_doppler(300, 0, fc_hz, fs_hz, scs_hz)
    target = dict(delay_samples=delay_samples, doppler_hz=0.0, gain=1.0)

    rng = np.random.default_rng(42)
    stat_h0 = np.zeros(n_trials)  # H0 统计量
    stat_h1 = np.zeros(n_trials)  # H1 统计量

    for i in range(n_trials):
        trial_rng = np.random.default_rng(i + 7000)
        # H0: 纯噪声，无目标回波
        rx_h0 = make_observation(tx, False, target, snr_db, fs_hz, trial_rng)
        stat_h0[i] = rss_statistic(rx_h0)
        # H1: 目标回波 + 噪声
        rx_h1 = make_observation(tx, True, target, snr_db, fs_hz, trial_rng)
        stat_h1[i] = rss_statistic(rx_h1)

    # 计算给定虚警概率下的检测概率
    from detection_metrics import pd_at_pfa
    pd = pd_at_pfa(stat_h0, stat_h1, p_fa=1e-2)

    print(f"RSS Detector Demo (SNR={snr_db} dB, n_trials={n_trials}):")
    print(f"  Pd @ Pfa=1e-2 = {pd:.4f}")
    print(f"  H0 mean = {np.mean(stat_h0):.4f}")
    print(f"  H1 mean = {np.mean(stat_h1):.4f}")
