"""AFDM 波形调制解调模块：实现 DAFT/IDAFT 变换及 Chirp 周期前缀（CPP）处理。

基于离散仿射傅里叶变换（DAFT）完成 AFDM 调制与解调，包含 DAFT 矩阵构造、
AFDM 调制器（IDAFT + CPP 附加）、AFDM 解调器（CPP 移除 + DAFT 正变换）
以及基于 FFT 的快速 DAFT/IDAFT 算法。

参考: Bemani et al., "AFDM: A Full Diversity Next Generation Waveform for
High Mobility Communications," IEEE ICC 2021.
"""

import numpy as np


def afdm_chirp_params(n_sc, max_doppler, doppler_guard, c2=None):
    """计算 AFDM 啁啾参数 c1 和 c2。

    c1 控制 DAFT 域可分离性：c1 = (max_doppler + doppler_guard) / (2 * n_sc)，
    确保不同多普勒频移在 DAFT 域中映射到不同子载波索引。
    c2 采用小无理数，依据 AFDM 论文定理 1 保证满分集增益，
    使信道矩阵在 DAFT 域满秩。

    参数
    ----------
    n_sc : int
        子载波数 N。
    max_doppler : float
        最大归一化多普勒索引 k_max。
    doppler_guard : float
        多普勒保护间隔（额外分离余量）。
    c2 : float 或 None
        c2 的可选覆盖值。None 时默认为 (sqrt(5) - 1) / (2 * n_sc)，一个小无理数。

    返回
    -------
    tuple[float, float]
        (c1, c2) 啁啾参数。
    """
    c1 = (max_doppler + doppler_guard) / (2 * n_sc)

    if c2 is None:
        # Small irrational per Theorem 1: ensures full diversity
        c2 = (np.sqrt(5) - 1) / (2 * n_sc)
    else:
        c2 = float(c2)

    return c1, c2


def daft_matrix(n_sc, c1, c2):
    """构造 DAFT 矩阵 A = Λ_{c2} · F · Λ_{c1}。

    Λ_c = diag(exp(-j·2π·c·n²))，n = 0, 1, ..., N-1，为对角 chirp 相位矩阵，
    对应时频平面的仿射（affine）扭曲；F 为归一化 DFT 矩阵：
    F[k, n] = exp(-j·2π·k·n/N) / sqrt(N)。A 为酉矩阵：A · A^H = I。

    参数
    ----------
    n_sc : int
        矩阵维度 N。
    c1 : float
        第一啁啾参数（前 chirp 相位）。
    c2 : float
        第二啁啾参数（后 chirp 相位）。

    返回
    -------
    ndarray
        (n_sc, n_sc) 复数矩阵，DAFT 酉矩阵。
    """
    n = np.arange(n_sc)

    # Λ_{c1} = diag(exp(-j·2π·c1·n²))：对输入符号施加前 chirp 相位旋转
    lam_c1 = np.exp(-2j * np.pi * c1 * n ** 2)

    # Λ_{c2} = diag(exp(-j·2π·c2·n²))：对 DFT 输出施加后 chirp 相位旋转
    lam_c2 = np.exp(-2j * np.pi * c2 * n ** 2)

    # F: 归一化 DFT 矩阵，酉矩阵，F @ F^H = I
    k = n.reshape(-1, 1)
    F = np.exp(-2j * np.pi * k * n / n_sc) / np.sqrt(n_sc)

    # DAFT 三步构造：前 chirp → DFT → 后 chirp
    A = np.diag(lam_c2) @ F @ np.diag(lam_c1)
    return A


def afdm_modulate(symbols, c1, c2, cpp_len):
    """AFDM 调制：IDAFT 变换后附加 Chirp 周期前缀（CPP）。

    对 DAFT 域符号执行 IDAFT（A^H · symbols）得到时域信号，再附加 CPP。
    CPP 复制末尾 cpp_len 个时域样本到前端，但 AFDM 的时域信号不具有普通
    循环周期性——二次啁啾相位打破了循环结构，因此每个复制样本需乘以
    相位校正因子 exp(-j·2π·c1·((N-i)² - N²)) 来补偿相位差，
    使接收端移除 CPP 后等效为循环卷积。

    参数
    ----------
    symbols : ndarray
        (N,) 复数，DAFT 域符号。
    c1 : float
        第一啁啾参数。
    c2 : float
        第二啁啾参数。
    cpp_len : int
        CPP 长度（采样点数）。

    返回
    -------
    ndarray
        (N + cpp_len,) 复数，带 CPP 的时域发送信号。
    """
    n_sc = len(symbols)

    # 步骤 1：IDAFT 变换——将 DAFT 域符号映射到时域
    A = daft_matrix(n_sc, c1, c2)
    time_domain = A.conj().T @ symbols

    # 步骤 2：构造 CPP——复制末尾 cpp_len 个样本并施加 chirp 相位校正。
    # 复制源索引 n_cpp_source = [N-cpp_len, ..., N-1]，
    # 校正因子 exp(-j·2π·c1·(n_cpp_source² - N²)) 补偿 x[N-i] 处的
    # 二次啁啾相位与周期延拓所需相位之间的差异。
    cpp_indices = np.arange(cpp_len)
    n_cpp_source = n_sc - cpp_len + cpp_indices  # N-cpp_len ... N-1
    cpp_correction = np.exp(
        -2j * np.pi * c1 * (n_cpp_source ** 2 - n_sc ** 2)
    )
    cpp = time_domain[-cpp_len:] * cpp_correction

    return np.concatenate([cpp, time_domain])


def afdm_demodulate(rx_time, n_sc, c1, c2, cpp_len):
    """AFDM 解调：移除 CPP 后执行 DAFT 正变换。

    去掉前 cpp_len 个采样点（CPP），取后续 N 个采样点作为时域有效载荷，
    再乘以 DAFT 矩阵 A 完成解调，恢复 DAFT 域符号。

    参数
    ----------
    rx_time : ndarray
        (N + cpp_len,) 复数，接收到的时域信号。
    n_sc : int
        子载波数 N。
    c1 : float
        第一啁啾参数。
    c2 : float
        第二啁啾参数。
    cpp_len : int
        CPP 长度（采样点数）。

    返回
    -------
    ndarray
        (n_sc,) 复数，DAFT 域解调符号。
    """
    # 移除 CPP：丢弃前 cpp_len 个样本，保留后续 N 个有效样本
    time_domain = rx_time[cpp_len: cpp_len + n_sc]

    # DAFT 正变换：A @ time_domain，将时域信号映射回 DAFT 域
    A = daft_matrix(n_sc, c1, c2)
    daft_domain = A @ time_domain

    return daft_domain


def idaft(x, c1, c2):
    """逆 DAFT（IDAFT），基于 FFT 的 O(N log N) 快速实现。

    IDAFT(x) = A^H · x = Λ_{c1}^H · F^H · Λ_{c2}^H · x
    其中 F 为酉 DFT 矩阵，Λ_c = diag(exp(-j·2π·c·n²))。
    不使用显式矩阵乘法，改为三步向量化计算：
    (1) 对输入乘以 Λ_{c2}^H 解 chirp 后相位；
    (2) 执行 IFFT（乘以 sqrt(N) 以匹配酉归一化）；
    (3) 对结果乘以 Λ_{c1}^H 解 chirp 前相位。

    参数
    ----------
    x : ndarray
        (N,) 复数，DAFT 域输入向量。
    c1 : float
        第一啁啾参数。
    c2 : float
        第二啁啾参数。

    返回
    -------
    ndarray
        (N,) 复数，时域输出向量。
    """
    n_sc = len(x)
    n = np.arange(n_sc)
    # 步骤 1：解 chirp 后相位——乘以 Λ_{c2}^H（共轭即取正指数）
    v = x * np.exp(2j * np.pi * c2 * n ** 2)
    # 步骤 2：IFFT——乘以 sqrt(N) 使总变换保持酉性
    u = np.fft.ifft(v) * np.sqrt(n_sc)
    # 步骤 3：解 chirp 前相位——乘以 Λ_{c1}^H
    return u * np.exp(2j * np.pi * c1 * n ** 2)


def daft(x, c1, c2):
    """正 DAFT，基于 FFT 的 O(N log N) 快速实现。

    DAFT(x) = A · x = Λ_{c2} · F · Λ_{c1} · x
    其中 F 为酉 DFT 矩阵。三步向量化计算：
    (1) 乘以 Λ_{c1} 施加前 chirp 相位；
    (2) 执行 FFT（除以 sqrt(N) 保持酉归一化）；
    (3) 乘以 Λ_{c2} 施加后 chirp 相位。

    参数
    ----------
    x : ndarray
        (N,) 复数，时域输入向量。
    c1 : float
        第一啁啾参数。
    c2 : float
        第二啁啾参数。

    返回
    -------
    ndarray
        (N,) 复数，DAFT 域输出向量。
    """
    n_sc = len(x)
    n = np.arange(n_sc)
    # 步骤 1：前 chirp 相位——乘以 Λ_{c1}
    v = x * np.exp(-2j * np.pi * c1 * n ** 2)
    # 步骤 2：FFT——除以 sqrt(N) 以维持酉变换
    u = np.fft.fft(v) / np.sqrt(n_sc)
    # 步骤 3：后 chirp 相位——乘以 Λ_{c2}
    return u * np.exp(-2j * np.pi * c2 * n ** 2)


if __name__ == "__main__":
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from radar_channel import target_delay_doppler, apply_echo

    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs", "sensing")
    os.makedirs(out_dir, exist_ok=True)

    n_sc = 512
    cpp_len = 32
    fs_hz = 7.68e6
    fc_hz = 3.5e9
    scs_hz = 15e3

    # Compute chirp params
    max_doppler_norm = 100.0  # max normalized Doppler
    c1, c2 = afdm_chirp_params(n_sc, max_doppler_norm, 10.0)

    # Known probing symbols in DAFT domain (pilot at m0=0, others QPSK)
    rng = np.random.default_rng(42)
    symbols = (2 * (rng.integers(0, 4, n_sc) // 2) - 1) + \
              1j * (2 * (rng.integers(0, 4, n_sc) % 2) - 1)
    symbols = symbols / np.sqrt(2)
    symbols[0] = 2.0  # Stronger pilot at m0=0

    tx = afdm_modulate(symbols, c1, c2, cpp_len)

    # Target: 300 m range, 60 m/s velocity
    delay_samples, doppler_norm = target_delay_doppler(
        300, 60, fc_hz, fs_hz, scs_hz
    )
    doppler_hz = doppler_norm * scs_hz

    rx = apply_echo(tx, delay_samples, doppler_hz, 1.0, fs_hz)
    y_daft = afdm_demodulate(rx, n_sc, c1, c2, cpp_len)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(np.abs(y_daft), "b-", linewidth=0.8)
    ax.set_xlabel("DAFT bin")
    ax.set_ylabel("|DAFT output|")
    ax.set_title(
        f"AFDM DAFT Domain (delay={delay_samples:.2f} samples, velocity=60 m/s)"
    )

    # Mark pilot position
    ax.axvline(x=0, color="r", linestyle="--", alpha=0.5, label="Pilot (m0=0)")

    # Find and mark peak (exclude pilot region)
    peak_loc = np.argmax(np.abs(y_daft[2:])) + 2
    ax.axvline(
        x=peak_loc, color="g", linestyle="--", alpha=0.5,
        label=f"Peak at bin {peak_loc}"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "t4_afdm_daft_peak.png"), dpi=150)
    plt.close(fig)
    print(
        f"AFDM DAFT peak plot saved to {out_dir}/t4_afdm_daft_peak.png"
    )
    print(f"c1={c1:.6f}, c2={c2:.6f}")
    print(f"delay_samples={delay_samples:.4f}, doppler_norm={doppler_norm:.4f}")
