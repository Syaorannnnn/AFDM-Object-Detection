"""
ofdm_waveform.py — OFDM 波形发送/接收链路。

提供标准 OFDM 调制（IFFT + 循环前缀）、解调（去 CP + FFT）
以及逐子载波的信道频率响应估计。
"""

import numpy as np


def ofdm_modulate(symbols, cp_len):
    """
    功能简述：OFDM 调制 —— 对频域符号做 IFFT 后添加循环前缀。

    参数
    ----------
    symbols : ndarray, shape (N,), complex
        N 个子载波上的频域符号。
    cp_len : int
        循环前缀长度，单位采样点。

    返回
    -------
    ndarray, shape (N + cp_len,), complex
        带循环前缀的时域 OFDM 信号。
    """
    n_sc = len(symbols)
    time_domain = np.fft.ifft(symbols, n=n_sc)
    # CP = 取末尾 cp_len 个采样点，前置到信号前端
    # CP = last cp_len samples prepended to the front
    cp = time_domain[-cp_len:]
    return np.concatenate([cp, time_domain])


def ofdm_demodulate(rx_time, n_sc, cp_len):
    """
    功能简述：OFDM 解调 —— 去掉循环前缀后做 FFT 恢复频域符号。

    参数
    ----------
    rx_time : ndarray, shape (n_sc + cp_len,), complex
        包含循环前缀的接收时域信号。
    n_sc : int
        子载波数量。
    cp_len : int
        循环前缀长度，单位采样点。

    返回
    -------
    ndarray, shape (n_sc,), complex
        恢复出的频域符号。
    """
    time_domain = rx_time[cp_len:cp_len + n_sc]
    return np.fft.fft(time_domain, n=n_sc)


def estimate_cfr(Y, X):
    """
    功能简述：逐子载波的信道频率响应估计，即接收符号与发射符号的逐元素除法。

    参数
    ----------
    Y : ndarray, shape (N,), complex
        接收频域符号。
    X : ndarray, shape (N,), complex
        发射频域符号（所有元素必须非零）。

    返回
    -------
    ndarray, shape (N,), complex
        估计的信道频率响应 H[k] = Y[k] / X[k]。
    """
    # 逐元素除法估计 CFR: H_hat[k] = Y[k] / X[k]
    return Y / X


# ---------------------------------------------------------------------------
# 演示：单目标回波下的 OFDM CFR 估计与延迟谱可视化
# Demo: OFDM CFR with single-target echo and delay spectrum visualisation
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from radar_channel import target_delay_doppler, apply_echo, add_awgn

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    n_sc = 512
    cp_len = 32
    fs_hz = 7.68e6

    # 已知 QPSK 探测符号（发射端与接收端共享）
    rng = np.random.default_rng(42)
    symbols = (2 * (rng.integers(0, 4, n_sc) // 2) - 1) + \
              1j * (2 * (rng.integers(0, 4, n_sc) % 2) - 1)
    symbols = symbols / np.sqrt(2)

    # 发射 OFDM 信号
    tx = ofdm_modulate(symbols, cp_len)

    # 施加信道与目标回波（延迟约 15.36 个采样点）
    delay_samples, doppler_norm = target_delay_doppler(
        300, 0, 3.5e9, 7.68e6, 15e3)
    # 归一化多普勒转为 Hz（静态目标时为 0）
    doppler_hz = doppler_norm * 15e3
    rx = apply_echo(tx, delay_samples, doppler_hz, 1.0, fs_hz)

    # OFDM 解调
    Y = ofdm_demodulate(rx, n_sc, cp_len)
    cfr = estimate_cfr(Y, symbols)

    # 延迟谱 = CFR 的 IFFT（即距离像）
    delay_spectrum = np.fft.ifft(cfr)

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    # CFR 相位图：延迟导致子载波间的线性相位斜坡
    axes[0].plot(np.angle(cfr), 'b.', markersize=2)
    axes[0].set_xlabel('Subcarrier index')
    axes[0].set_ylabel('CFR Phase (rad)')
    axes[0].set_title('CFR Phase vs Subcarrier (linear ramp from delay)')
    axes[0].grid(True, alpha=0.3)

    # 延迟谱幅度：|IFFT(CFR)| 在真实延迟处出现峰值
    axes[1].plot(np.abs(delay_spectrum), 'r-', linewidth=1)
    axes[1].set_xlabel('Delay bin')
    axes[1].set_ylabel('|Delay Spectrum|')
    axes[1].set_title('Delay Spectrum (IFFT of CFR)')
    axes[1].grid(True, alpha=0.3)
    axes[1].axvline(x=delay_samples, color='g', linestyle='--', alpha=0.5,
                    label=f'True delay={delay_samples:.2f}')
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 't2_ofdm_cfr_phase.png'), dpi=150)
    plt.close(fig)
    print(f"OFDM CFR phase plot saved to {out_dir}/t2_ofdm_cfr_phase.png")
