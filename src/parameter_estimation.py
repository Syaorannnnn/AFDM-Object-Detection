"""目标参数估计模块：时域匹配滤波 + AFDM 多 bin DAFT 相位速度估计 + CRB。

距离估计：时域匹配滤波（发射-接收互相关），适用于任意波形。
速度估计 (AFDM)：利用 DAFT 域全部已知符号的多 bin 加权相位法，
  相位-Doppler 关系 dphi = pi * nu * (N-1) / N，逼近 CRB。
速度估计 (OFDM)：两段匹配滤波相位差法。
CRB 公式基于 Kay 经典推导 (AWGN + 已知信号)。
"""

import numpy as np

C = 3e8  # 光速 m/s


# =========================================================================
# 物理参数转换
# =========================================================================

def delay_to_range_km(delay_samples, bandwidth_hz):
    """将延迟采样点数转换为物理距离 (km)。"""
    return np.asarray(delay_samples) * C / (2.0 * bandwidth_hz * 1000.0)


def doppler_to_velocity_mps(doppler_hz, fc_hz):
    """将多普勒频移 (Hz) 转换为径向速度 (m/s)。"""
    return np.asarray(doppler_hz) * C / (2.0 * fc_hz)


# =========================================================================
# AFDM 结构化参数估计器
# =========================================================================

class AFDMEstimator:
    """AFDM 结构化参数估计器：利用 DAFT 域全部已知符号做联合估计。

    距离估计：时域匹配滤波 → 整数采样延迟。
    速度估计：DAFT 域多 bin 加权相位法，dphi = pi * nu * (N-1) / N。

    参数
    ----------
    n_sc : int, 子载波数。
    c1, c2 : float, 啁啾参数。
    fs_hz, scs_hz, fc_hz : float, 系统参数。
    tx_symbols : ndarray (N,) complex, DAFT 域已知探测符号。
    """

    def __init__(self, n_sc, c1, c2, fs_hz, scs_hz, fc_hz, tx_symbols):
        self.n_sc = n_sc
        self.c1 = c1
        self.c2 = c2
        self.fs_hz = fs_hz
        self.scs_hz = scs_hz
        self.fc_hz = fc_hz
        self.tx_symbols = tx_symbols

        # 2Nc1 耦合因子
        self.twonc1 = int(round(2 * n_sc * c1))

        # 预计算时域参考信号 (IDAFT of known symbols)
        from afdm_waveform import idaft
        self.tx_useful = idaft(tx_symbols, c1, c2)

        # 预计算所有整数延迟的 DAFT 域参考相位
        self._precompute_reference_phases()

    def _precompute_reference_phases(self):
        """预计算所有整数延迟 l 下每个 DAFT bin 的参考相位。"""
        from afdm_waveform import daft
        self._ref_phase = {}  # key: (m, l) -> phase (rad)
        self._symbol_map = {}  # key: (m, l) -> input DAFT index k

        for l in range(self.n_sc):
            td_s = np.roll(self.tx_useful, -l)
            y_ref = daft(td_s, self.c1, self.c2)
            for k in range(self.n_sc):
                m = (k + self.twonc1 * l) % self.n_sc
                if np.abs(self.tx_symbols[k]) > 1e-10:
                    self._ref_phase[(m, l)] = np.angle(
                        y_ref[m] / self.tx_symbols[k])
                    self._symbol_map[(m, l)] = k

    def estimate(self, rx_time):
        """从接收时域信号估计距离 (km) 和速度 (m/s)。

        参数
        ----------
        rx_time : ndarray (N,) complex, 接收时域信号 (无 CP/CPP)。

        返回
        -------
        dict: range_km, velocity_mps, delay_samples, nu_est
        """
        n_sc = self.n_sc

        # 1. 时域匹配滤波 → 整数延迟
        corr = np.correlate(rx_time, self.tx_useful, mode='full')
        peak = int(np.argmax(np.abs(corr)))
        delay_est = abs(peak - (n_sc - 1)) % n_sc
        range_km = delay_to_range_km(delay_est, self.fs_hz)

        # 2. DAFT 域多 bin 加权相位速度估计
        from afdm_waveform import daft
        y = daft(rx_time, self.c1, self.c2)

        dphi_sum = 0.0
        weight_sum = 0.0

        for m in range(n_sc):
            ref_key = (m, delay_est)
            if ref_key not in self._symbol_map:
                continue
            k = self._symbol_map[ref_key]
            if np.abs(self.tx_symbols[k]) < 1e-10:
                continue

            h_meas = y[m] / self.tx_symbols[k]
            phase_ref = self._ref_phase[ref_key]
            dphi = np.angle(h_meas) - phase_ref
            dphi = np.arctan2(np.sin(dphi), np.cos(dphi))

            weight = np.abs(self.tx_symbols[k]) ** 2
            dphi_sum += weight * dphi
            weight_sum += weight

        if weight_sum > 0:
            # dphi = pi * nu * (N-1) / N  →  nu = dphi * N / (pi * (N-1))
            dphi_avg = dphi_sum / weight_sum
            nu_est = dphi_avg * n_sc / (np.pi * (n_sc - 1))
            nu_est = (nu_est + 0.5) % 1.0 - 0.5
        else:
            nu_est = float('nan')

        velocity_mps = (doppler_to_velocity_mps(nu_est * self.scs_hz, self.fc_hz)
                        if not np.isnan(nu_est) else float('nan'))

        return dict(
            range_km=float(range_km),
            velocity_mps=float(velocity_mps) if not np.isnan(velocity_mps) else None,
            delay_samples=delay_est,
            nu_est=float(nu_est) if not np.isnan(nu_est) else None,
        )


# =========================================================================
# 通用波形估计器 (OFDM 回退到两段相位法)
# =========================================================================

def estimate_range_km(rx_time, tx_time, fs_hz):
    """时域匹配滤波距离估计 (km)。"""
    L = len(tx_time)
    corr = np.correlate(rx_time, tx_time, mode='full')
    peak = int(np.argmax(np.abs(corr)))
    delay_samples = abs(peak - (L - 1))
    range_km = float(delay_to_range_km(delay_samples, fs_hz))
    return range_km, delay_samples


def estimate_velocity_mps(rx_time, tx_time, delay_samples, fs_hz, fc_hz):
    """两段匹配滤波相位差速度估计 (OFDM 回退方法, m/s)。"""
    L = len(tx_time)
    int_delay = int(np.round(delay_samples))

    if abs(int_delay) >= L // 2:
        return float('nan')

    if int_delay >= 0:
        rx_aligned = rx_time[int_delay:L]
        tx_ref = tx_time[:L - int_delay]
    else:
        rx_aligned = rx_time[:L + int_delay]
        tx_ref = tx_time[-int_delay:]

    use_len = min(len(rx_aligned), len(tx_ref))
    if use_len < 32:
        return float('nan')

    rx_aligned = rx_aligned[:use_len]
    tx_ref = tx_ref[:use_len]

    half = use_len // 2
    c1 = np.sum(rx_aligned[:half] * np.conj(tx_ref[:half]))
    c2 = np.sum(rx_aligned[half:2 * half] * np.conj(tx_ref[half:2 * half]))

    if abs(c1) < 1e-15 or abs(c2) < 1e-15:
        return float('nan')

    dphi = np.angle(c2 * np.conj(c1))
    fd_hz = dphi * fs_hz / (2.0 * np.pi * half)
    return float(doppler_to_velocity_mps(fd_hz, fc_hz))


def estimate_both(rx_time, tx_time, fs_hz, fc_hz):
    """通用一次性估计：时域 MF 距离 + 两段相位法速度。"""
    range_km, delay_s = estimate_range_km(rx_time, tx_time, fs_hz)
    velocity_mps = estimate_velocity_mps(rx_time, tx_time, delay_s, fs_hz, fc_hz)
    return dict(range_km=range_km, velocity_mps=velocity_mps, delay_samples=delay_s)


# =========================================================================
# Cramér-Rao 下界 (CRB)
# =========================================================================

def crb_range_km(snr_db, n_sc, bandwidth_hz):
    """距离估计的 CRB 下界 (km RMS)。"""
    snr_linear = 10.0 ** (np.asarray(snr_db) / 10.0)
    snr_eff = n_sc * snr_linear
    snr_eff = np.maximum(snr_eff, 1e-30)

    crb_tau_s2 = 3.0 / (2.0 * snr_eff * np.pi ** 2 * bandwidth_hz ** 2)
    crb_range_m2 = (C / 2.0) ** 2 * crb_tau_s2
    crb_range_km_rms = np.sqrt(np.maximum(crb_range_m2, 0.0)) / 1000.0
    return float(crb_range_km_rms) if np.isscalar(snr_db) else crb_range_km_rms


def crb_velocity_mps(snr_db, n_sc, scs_hz, fc_hz):
    """速度估计的 CRB 下界 (m/s RMS)。"""
    snr_linear = 10.0 ** (np.asarray(snr_db) / 10.0)
    snr_eff = n_sc * snr_linear
    snr_eff = np.maximum(snr_eff, 1e-30)

    T_sym = 1.0 / scs_hz
    crb_fd_hz2 = 3.0 / (8.0 * snr_eff * np.pi ** 2 * T_sym ** 2)
    crb_vel_m2s2 = (C / (2.0 * fc_hz)) ** 2 * crb_fd_hz2
    crb_vel_rms = np.sqrt(np.maximum(crb_vel_m2s2, 0.0))
    return float(crb_vel_rms) if np.isscalar(snr_db) else crb_vel_rms


def crb_summary(snr_db, n_sc, bandwidth_hz, scs_hz, fc_hz):
    """一次性返回距离和速度的 CRB 汇总。"""
    return dict(
        crb_range_km_rms=crb_range_km(snr_db, n_sc, bandwidth_hz),
        crb_velocity_mps_rms=crb_velocity_mps(snr_db, n_sc, scs_hz, fc_hz),
    )
