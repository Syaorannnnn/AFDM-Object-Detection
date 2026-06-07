"""
radar_channel.py — AFDM 目标检测的雷达信道模型。

提供生成雷达观测的基础模块：
- 物理参数到归一化参数的转换（target_delay_doppler）
- 带分数延迟与多普勒的回波施加（apply_echo）
- 复高斯白噪声添加（add_awgn）
- 完整观测序列生成（make_observation）
"""

import numpy as np


def target_delay_doppler(range_m, velocity_mps, fc_hz, bandwidth_hz, scs_hz):
    """
    功能简述：将物理目标几何参数转换为归一化延迟与多普勒参数。

    参数
    ----------
    range_m : float
        目标距离，单位米。
    velocity_mps : float
        目标径向速度，单位 m/s。
    fc_hz : float
        载波频率，单位 Hz。
    bandwidth_hz : float
        系统带宽，单位 Hz。
    scs_hz : float
        子载波间隔，单位 Hz。

    返回
    -------
    tuple[float, float]
        (delay_samples, doppler_norm)
        delay_samples = (2 * range_m / c) * bandwidth_hz
        doppler_norm  = (2 * velocity_mps * fc_hz / c) / scs_hz
        其中 c = 3e8 m/s。
    """
    c = 3e8
    delay_samples = (2 * range_m / c) * bandwidth_hz
    doppler_norm = (2 * velocity_mps * fc_hz / c) / scs_hz
    return delay_samples, doppler_norm


def apply_echo(tx_time, delay_samples, doppler_hz, gain, fs_hz):
    """
    功能简述：对发射信号施加目标回波——分数延迟、多普勒相位斜坡与信道增益。

    分数延迟通过频域相位斜坡实现（避免时域插值）：
        1. 对 tx_time 做 FFT 得到频谱
        2. 每个频点 k 乘以 exp(-j * 2 * pi * k * delay_samples / L)
        3. 若 L 为偶数，Nyquist 频点 (L//2) 使用 exp(-j * pi * delay_samples) 以保持共轭对称性
        4. 再 IFFT 回到时域

    多普勒频移通过逐采样点的相位斜坡施加：
        exp(j * 2 * pi * doppler_hz * n / fs_hz)

    最后信号乘以复增益缩放。

    参数
    ----------
    tx_time : ndarray
        (L,) 复数，发射时域信号。
    delay_samples : float
        以采样点为单位的延迟（允许分数，>= 0）。
    doppler_hz : float
        多普勒频移，单位 Hz。
    gain : complex
        复信道增益。
    fs_hz : float
        采样率，单位 Hz。

    返回
    -------
    ndarray
        (L,) 复数，经过回波效应后的接收时域信号。
    """
    L = len(tx_time)

    # 将延迟拆分为整数部分与分数部分。
    # 整数延迟：前端补零，末尾截断（非循环移位）。
    # 分数延迟：通过频域相位斜坡实现亚采样点精度的循环移位。
    # Split into integer and fractional parts.
    # Integer delay: zero-pad at front, truncate at end (non-circular).
    # Fractional delay: frequency-domain phase ramp (circular for sub-sample).
    int_delay = int(np.floor(delay_samples))
    frac_delay = delay_samples - int_delay

    if int_delay >= L:
        delayed = np.zeros(L, dtype=complex)
    elif int_delay > 0:
        delayed = np.zeros(L, dtype=complex)
        delayed[int_delay:] = tx_time[: L - int_delay]
    else:
        delayed = tx_time.copy()

    # 频域分数延迟：利用 FFT 的时移性质，在频域乘 exp(-j2pi*k*tau/L) 实现亚采样点延迟。
    # Fractional delay via frequency-domain phase ramp
    if frac_delay > 1e-15:
        spectrum = np.fft.fft(delayed)
        k = np.arange(L)
        # 频域相位斜坡：每个频点 k 乘以 exp(-j * 2π * k * τ_frac / L)
        phase_shift = -2j * np.pi * k * frac_delay / L

        # Nyquist bin for even-length signals: force symmetric phase so that
        # real-valued inputs stay real after IFFT.
        # 偶数长度信号的 Nyquist 频点：强制对称相位，使实值输入 IFFT 后仍为实数
        if L % 2 == 0:
            phase_shift[L // 2] = -1j * np.pi * frac_delay

        spectrum = spectrum * np.exp(phase_shift)
        delayed = np.fft.ifft(spectrum)

    # 多普勒：逐采样点的相位斜坡 exp(j * 2π * f_d * n / fs)
    # Doppler: sample-wise phase ramp
    n = np.arange(L)
    doppler_phase = np.exp(2j * np.pi * doppler_hz * n / fs_hz)

    result = delayed * doppler_phase * gain
    return result


def add_awgn(signal, snr_db, rng):
    """
    功能简述：根据目标信噪比向信号添加复高斯白噪声。

    噪声功率由测量到的信号功率和指定 SNR 反推得到。
    复噪声的生成方式为：将总噪声方差均分到 I 路和 Q 路。

    参数
    ----------
    signal : ndarray
        复数值输入信号。
    snr_db : float
        目标信噪比，单位 dB。
    rng : numpy.random.Generator
        带种子的随机数生成器实例。

    返回
    -------
    ndarray
        复数值，signal + noise，形状与输入相同。
    """
    signal_power = np.mean(np.abs(signal) ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    noise_std = np.sqrt(noise_power / 2)  # split between I and Q
    noise = (
        rng.normal(0.0, noise_std, signal.shape)
        + 1j * rng.normal(0.0, noise_std, signal.shape)
    )
    return signal + noise


def make_observation(tx_time, present, target, snr_db, fs_hz, rng):
    """
    功能简述：在 H0（无目标）或 H1（有目标）假设下生成接收观测。

    H1 假设下：先通过 apply_echo 产生回波，再叠加上复高斯白噪声。
    H0 假设下：仅输出复高斯白噪声（噪声功率与 H1 一致，确保公平比较）。

    参数
    ----------
    tx_time : ndarray
        (L,) 复数，发射时域信号。
    present : bool
        True 表示 H1（目标存在），False 表示 H0（无目标）。
    target : dict
        包含键 'delay_samples'、'doppler_hz'、'gain' 的字典。
    snr_db : float
        信噪比，单位 dB。
    fs_hz : float
        采样率，单位 Hz。
    rng : numpy.random.Generator
        带种子的随机数生成器实例。

    返回
    -------
    ndarray
        (L,) 复数，接收观测。
    """
    L = len(tx_time)
    # 计算信号功率并从 SNR(dB) 反推噪声功率与标准差
    signal_power = np.mean(np.abs(tx_time) ** 2)
    noise_power = signal_power / (10 ** (snr_db / 10))
    # 复噪声：I/Q 两路各承担一半噪声功率
    noise_std = np.sqrt(noise_power / 2)

    if present:
        echo = apply_echo(
            tx_time,
            target["delay_samples"],
            target["doppler_hz"],
            target["gain"],
            fs_hz,
        )
        noise = rng.normal(0.0, noise_std, (L,)) + 1j * rng.normal(0.0, noise_std, (L,))
        return echo + noise
    else:
        noise = rng.normal(0.0, noise_std, (L,)) + 1j * rng.normal(0.0, noise_std, (L,))
        return noise


if __name__ == "__main__":
    """演示：五种示例几何参数到归一化延迟/多普勒的转换表。"""
    print("Range(m)  Velocity(m/s)  Delay(samples)  Doppler(norm)")
    print("-" * 56)
    examples = [(100, 0), (300, 30), (500, 60), (1000, 100), (2000, 150)]
    for r, v in examples:
        ds, dn = target_delay_doppler(r, v, 3.5e9, 7.68e6, 15e3)
        print(f"{r:8d}  {v:13d}  {ds:14.4f}  {dn:13.4f}")
