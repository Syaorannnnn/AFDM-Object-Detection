"""高精度 AFDM 分数时延-多普勒联合估计模块。

实现两种超越整数网格的估计算法:

1. fft_phase_slope: FFT 互谱相位斜率法 (分数时延) + DAFT 域相位平均 (多普勒)
   利用 FFT 域的线性相位-时延关系直接回归分数时延, 避免时域相关抛物插值
   在非 sinc 自相关上的系统偏差。然后用精确时延在 DAFT 域做符号对符号的
   参考相位补偿, 消除分数时延引入的多普勒估计偏置。

2. daft_2d_quadratic: DAFT 域 2D 二次曲面插值
   在整数延迟邻域计算 DAFT 域匹配输出, 对峰值 3x3 邻域拟合二元二次曲面,
   闭合解出分数时延与分数多普勒。

参考:
  - Kay, "Fundamentals of Statistical Signal Processing: Estimation Theory"
  - Jacovitti & Scarano, "Discrete time techniques for time delay estimation" (1993)
  - Bemani et al., "AFDM: A Full Diversity Next Generation Waveform" (ICC 2021)
"""

import numpy as np
from parameter_estimation import delay_to_range_km, doppler_to_velocity_mps


class HifiAFDMEstimator:
    """高精度 AFDM 分数时延-多普勒联合估计器。

    参数
    ----------
    n_sc : int, 子载波数 N。
    c1, c2 : float, 啁啾参数。
    fs_hz, scs_hz, fc_hz : float, 系统参数。
    tx_symbols : ndarray (N,) complex, DAFT 域已知探测符号。
    method : str:
        'fft_phase_slope'   — FFT 相位斜率 + DAFT 相位补偿 (推荐)
        'daft_2d_quadratic' — DAFT 域 2D 二次曲面插值
        'both'              — 两种方法均执行
    """

    def __init__(self, n_sc, c1, c2, fs_hz, scs_hz, fc_hz, tx_symbols,
                 method='fft_phase_slope'):
        self.n_sc = n_sc
        self.c1 = c1
        self.c2 = c2
        self.fs_hz = fs_hz
        self.scs_hz = scs_hz
        self.fc_hz = fc_hz
        self.tx_symbols = tx_symbols
        self.method = method

        self.twonc1 = int(round(2 * n_sc * c1))

        from afdm_waveform import idaft
        self.tx_useful = idaft(tx_symbols, c1, c2)

        self._precompute_reference()

    def _precompute_reference(self):
        """预计算所有整数延迟的 DAFT 域参考相位。

        对每个 (l, k) 存储 DAFT(roll(tx, -l))[m] / x[k] 的相位与幅度,
        其中 m = (k + 2Nc1·l) mod N。
        同时为每个符号 k 预计算相位灵敏度 β_k(l) = dφ_ref/dl。
        """
        from afdm_waveform import daft

        self._ref_phase = {}      # (k, l) → phase (rad)
        self._ref_amplitude = {}  # (k, l) → |h_ref|
        self._m_for_kl = {}       # (k, l) → m (output bin)

        for l in range(self.n_sc):
            td_s = np.roll(self.tx_useful, -l)
            y_ref = daft(td_s, self.c1, self.c2)
            for k in range(self.n_sc):
                if np.abs(self.tx_symbols[k]) < 1e-10:
                    continue
                m = (k + self.twonc1 * l) % self.n_sc
                h_ref = y_ref[m] / self.tx_symbols[k]
                self._ref_phase[(k, l)] = np.angle(h_ref)
                self._ref_amplitude[(k, l)] = np.abs(h_ref)
                self._m_for_kl[(k, l)] = m

        # 预计算符号中心的相位灵敏度: β_k(l) = φ_ref(k, l+1) - φ_ref(k, l)
        self._phase_sensitivity = {}
        for k in range(self.n_sc):
            if np.abs(self.tx_symbols[k]) < 1e-10:
                continue
            for l in range(self.n_sc):
                key_curr = (k, l)
                key_next = (k, (l + 1) % self.n_sc)
                if key_curr in self._ref_phase and key_next in self._ref_phase:
                    dphi = self._ref_phase[key_next] - self._ref_phase[key_curr]
                    dphi = np.arctan2(np.sin(dphi), np.cos(dphi))
                    self._phase_sensitivity[(k, l)] = float(dphi)

    # -----------------------------------------------------------------
    # 整数延迟 (时域匹配滤波)
    # -----------------------------------------------------------------

    def _integer_delay(self, rx_time):
        corr = np.correlate(rx_time, self.tx_useful, mode='full')
        peak_idx = int(np.argmax(np.abs(corr)))
        return abs(peak_idx - (self.n_sc - 1)) % self.n_sc

    # -----------------------------------------------------------------
    # 方法 1: FFT 相位斜率 + DAFT 相位补偿
    # -----------------------------------------------------------------

    def _estimate_fft_phase_slope(self, rx_time, tau_init=None, nu_init=None):
        """时域 profile-ML 分数延迟 + Doppler 联合估计。

        方法名沿用 fft_phase_slope，以保持实验脚本兼容。实际估计采用
        与仿真信道一致的连续循环延迟-Doppler 模型。

        参数
        ----------
        rx_time : ndarray
            (N,) 复数，接收时域信号。
        tau_init : float or None
            若提供, 作为 profile-ML 的初始延迟猜测 (跳过粗网格搜索)。
        nu_init : float or None
            若提供, 作为 periodogram 的初始 Doppler 猜测。

        返回
        -------
        tuple[float, float, float]
            (eps_tau, nu_frac, fit_quality)，eps_tau 为相对整数延迟的残差。
        """
        n_sc = self.n_sc
        l_int = self._integer_delay(rx_time)
        tau_est, nu_frac, fit_quality = self._estimate_time_domain_profile_ml(
            rx_time, l_int, tau_init=tau_init, nu_init=nu_init)
        eps_tau = tau_est - float(l_int)
        if eps_tau > 0.5:
            eps_tau -= n_sc
        elif eps_tau < -0.5:
            eps_tau += n_sc
        return float(eps_tau), float(nu_frac), float(fit_quality)

    def _estimate_time_domain_profile_ml(self, rx_time, l_int,
                                          tau_init=None, nu_init=None):
        """用时域 profile likelihood 估计连续延迟和 Doppler。

        参数
        ----------
        rx_time : ndarray
            (N,) 复数，接收时域信号。
        l_int : int
            时域匹配滤波得到的整数延迟。
        tau_init : float or None
            若提供, 直接作为局部细化的初始延迟, 跳过粗网格搜索。
        nu_init : float or None
            若提供, 用于 periodogram 初始搜索中心。

        返回
        -------
        tuple[float, float, float]
            (tau_est, nu_est, fit_quality)，tau_est 为连续延迟采样点。
        """
        n_sc = self.n_sc

        if tau_init is not None and np.isfinite(tau_init):
            # 2dquad 提供初值: 注入为额外候选, 不跳过网格搜索
            tau_init_c = float(np.clip(tau_init, l_int - 0.5, l_int + 0.5))
            extra_candidates = [tau_init_c]
        else:
            extra_candidates = []

        # 粗网格 21 点搜索
        tau_grid = np.linspace(l_int - 0.5, l_int + 0.5, 21)
        best_score = -np.inf
        best_tau = float(l_int)

        for tau_candidate in list(tau_grid) + extra_candidates:
            delayed_ref = self._fractional_cyclic_delay(tau_candidate)
            nu_candidate = self._estimate_nu_periodogram(
                rx_time, delayed_ref)
            score = self._delay_doppler_score(rx_time, tau_candidate,
                                              nu_candidate)
            if score > best_score:
                best_score = score
                best_tau = float(tau_candidate)

        # ---- 低 SNR 多起点保护 ----
        rx_energy = float(np.vdot(rx_time, rx_time).real)
        peak_to_energy = best_score / max(rx_energy, 1e-15)

        if peak_to_energy < 0.1:
            # 噪声主导: 在多个候选峰附近做局部搜索, 取最优
            alt_starts = [float(l_int),
                          float(l_int) + 0.25,
                          float(l_int) - 0.25]
            for alt_tau in alt_starts:
                if abs(alt_tau - best_tau) < 0.05:
                    continue
                alt_tau_c = float(np.clip(alt_tau, l_int - 0.5, l_int + 0.5))
                delayed_ref = self._fractional_cyclic_delay(alt_tau_c)
                nu_alt = self._estimate_nu_periodogram(rx_time, delayed_ref)
                score_alt = self._delay_doppler_score(
                    rx_time, alt_tau_c, nu_alt)
                if score_alt > best_score:
                    best_score = score_alt
                    best_tau = alt_tau_c

        # ---- 局部细化 ----
        tau_lower = max(l_int - 0.5, best_tau - 0.1)
        tau_upper = min(l_int + 0.5, best_tau + 0.1)
        tau_est = best_tau

        try:
            from scipy.optimize import minimize_scalar

            def neg_profile_score(tau_value):
                delayed_ref = self._fractional_cyclic_delay(float(tau_value))
                nu_value = self._estimate_nu_periodogram(rx_time, delayed_ref)
                return -self._delay_doppler_score(rx_time, float(tau_value),
                                                  nu_value)

            opt = minimize_scalar(
                neg_profile_score,
                bounds=(tau_lower, tau_upper),
                method='bounded',
                options={'xatol': 1e-6},
            )
            if opt.success and np.isfinite(opt.x):
                tau_est = float(opt.x)
        except (ImportError, ValueError, RuntimeError, FloatingPointError):
            tau_est = best_tau

        # ---- 最终 Doppler 与 fit_quality ----
        delayed_ref = self._fractional_cyclic_delay(tau_est)
        nu_est = self._estimate_nu_periodogram(rx_time, delayed_ref)
        score = self._delay_doppler_score(rx_time, tau_est, nu_est)
        fit_quality = score / max(rx_energy, 1e-15)
        fit_quality = min(1.0, max(0.0, fit_quality))

        return float(tau_est), float(nu_est), float(fit_quality)

    def _fractional_cyclic_delay(self, delay_samples):
        """按仿真信道约定生成连续循环延迟参考信号。

        参数
        ----------
        delay_samples : float
            延迟采样点，可包含分数部分。

        返回
        -------
        ndarray
            (N,) 复数，施加循环分数延迟后的参考信号。
        """
        n_sc = self.n_sc
        delay_mod = float(delay_samples) % n_sc
        int_delay = int(np.floor(delay_mod))
        frac_delay = delay_mod - int_delay

        delayed = np.roll(self.tx_useful, -int_delay)
        if abs(frac_delay) < 1e-15:
            return delayed

        spectrum = np.fft.fft(delayed)
        k = np.arange(n_sc)
        phase_shift = np.exp(-2j * np.pi * k * frac_delay / n_sc)
        if n_sc % 2 == 0:
            phase_shift[n_sc // 2] = np.exp(-1j * np.pi * frac_delay)
        return np.fft.ifft(spectrum * phase_shift)

    def _estimate_nu_periodogram(self, rx_time, delayed_ref):
        """在给定延迟参考下用一维 periodogram 估计 Doppler。

        参数
        ----------
        rx_time : ndarray
            (N,) 复数，接收时域信号。
        delayed_ref : ndarray
            (N,) 复数，已施加候选分数延迟的参考信号。

        返回
        -------
        float
            归一化 Doppler，范围约束到 [-0.5, 0.5)。
        """
        n_sc = self.n_sc
        sample_idx = np.arange(n_sc)
        product = rx_time * np.conj(delayed_ref)

        nu_grid = np.linspace(-0.5, 0.5, 81, endpoint=False)
        steering = np.exp(
            -2j * np.pi * nu_grid[:, None] * sample_idx[None, :] / n_sc)
        scores = np.abs(steering @ product) ** 2
        best_idx = int(np.argmax(scores))
        best_nu = float(nu_grid[best_idx])
        grid_step = 1.0 / len(nu_grid)
        nu_lower = max(-0.5, best_nu - 2.0 * grid_step)
        nu_upper = min(0.5, best_nu + 2.0 * grid_step)

        try:
            from scipy.optimize import minimize_scalar

            def neg_score(nu_value):
                phase = np.exp(
                    -2j * np.pi * float(nu_value) * sample_idx / n_sc)
                return -float(np.abs(np.sum(product * phase)) ** 2)

            opt = minimize_scalar(
                neg_score,
                bounds=(nu_lower, nu_upper),
                method='bounded',
                options={'xatol': 1e-7},
            )
            if opt.success and np.isfinite(opt.x):
                best_nu = float(opt.x)
        except (ImportError, ValueError, RuntimeError, FloatingPointError):
            pass

        return float((best_nu + 0.5) % 1.0 - 0.5)

    def _delay_doppler_score(self, rx_time, delay_samples, nu_frac):
        """计算消去复增益后的延迟-Doppler 匹配分数。

        参数
        ----------
        rx_time : ndarray
            (N,) 复数，接收时域信号。
        delay_samples : float
            候选连续延迟采样点。
        nu_frac : float
            候选归一化 Doppler。

        返回
        -------
        float
            profile likelihood 分数，数值越大匹配越好。
        """
        n_sc = self.n_sc
        sample_idx = np.arange(n_sc)
        delayed_ref = self._fractional_cyclic_delay(delay_samples)
        doppler_phase = np.exp(2j * np.pi * nu_frac * sample_idx / n_sc)
        reference = delayed_ref * doppler_phase
        ref_energy = float(np.vdot(reference, reference).real)
        matched = np.vdot(reference, rx_time)
        return float(np.abs(matched) ** 2 / max(ref_energy, 1e-15))

    def _apply_fft_advance(self, rx, advance_samples):
        """施加 FFT 相位斜坡实现循环信号提前/延迟。

        advance_samples > 0: 将信号提前 (相当于消除延迟残差)。
        数学: rx[n] → rx[(n + advance) mod N]
        FFT: RX[k] → RX[k] · exp(+j·2π·k·advance/N)
        """
        n_sc = self.n_sc
        if abs(advance_samples) < 1e-15:
            return rx

        spectrum = np.fft.fft(rx)
        k = np.arange(n_sc)
        phase_shift = np.exp(2j * np.pi * k * advance_samples / n_sc)
        if n_sc % 2 == 0:
            phase_shift[n_sc // 2] = np.exp(1j * np.pi * advance_samples)
        return np.fft.ifft(spectrum * phase_shift)

    def _fft_phase_delay(self, rx_time, l_int):
        """FFT 互谱相位线性回归估计总时延 (整数+分数)。

        原理: 对循环时移信号 rx[n] = tx[(n-τ) mod N],
        FFT(rx)[k] / FFT(tx)[k] = exp(-j·2π·k·τ/N)。
        相位 ∠(S[k]) = -2π·k·τ/N + const (mod 2π)。
        加权线性回归给出 τ 的估计。

        参数
        ----------
        rx_time : ndarray, 接收时域信号。
        l_int : int, 整数延迟 (用于限定估计范围, 避免 2π 模糊)。

        返回
        -------
        float, 总时延 (样本), 含分数部分。
        """
        n_sc = self.n_sc
        tx_fft = np.fft.fft(self.tx_useful)
        rx_fft = np.fft.fft(rx_time)

        # 互谱: 用幅度加权抑制噪声频点
        tx_power = np.abs(tx_fft) ** 2
        threshold = np.max(tx_power) * 0.05

        valid = tx_power > threshold
        # 排除 DC 和 Nyquist (相位不可靠)
        valid[0] = False
        if n_sc % 2 == 0:
            valid[n_sc // 2] = False

        if np.sum(valid) < 10:
            return float(l_int)

        k_valid = np.arange(n_sc)[valid]
        weights = tx_power[valid]

        cross_spec = rx_fft[valid] * np.conj(tx_fft[valid])
        phase = np.angle(cross_spec)

        # 手动解相位卷绕: 延迟约定下 rx[n] ≈ tx[(n-τ) mod N]。
        # 互谱相位 = -2π·k·τ/N (mod 2π), 其中 τ = l_int + ε, |ε| < 0.5。
        # 用 -l_int 近似斜率: φ_approx[k] = -2π·k·l_int/N。
        # 卷绕数: n_wraps = round((φ_approx - φ_raw) / 2π)。
        approx_slope = -2.0 * np.pi * float(l_int) / n_sc
        phase_approx = approx_slope * k_valid
        n_wraps = np.round((phase_approx - phase) / (2.0 * np.pi))
        phase_unwrapped = phase + 2.0 * np.pi * n_wraps

        # 加权线性回归: φ = a·k + b,  a = -2π·τ/N  →  τ = -a·N/(2π)
        A = np.column_stack([k_valid, np.ones_like(k_valid)])
        wsqrt = np.sqrt(weights)
        Aw = A * wsqrt[:, None]
        pw = phase_unwrapped * wsqrt
        try:
            coeffs = np.linalg.lstsq(Aw, pw, rcond=None)[0]
        except np.linalg.LinAlgError:
            return float(l_int)

        slope = coeffs[0]
        tau_est = -slope * n_sc / (2.0 * np.pi)

        # 约束在 l_int ± 0.5 范围内, 避免 2π 模糊
        tau_est = np.clip(tau_est, l_int - 0.5, l_int + 0.5)

        return float(tau_est)

    # -----------------------------------------------------------------
    # 方法 2: DAFT 域 2D 二次曲面插值
    # -----------------------------------------------------------------

    def _estimate_2d_quadratic(self, rx_time):
        """DAFT 域 2D 二次曲面插值联合估计。

        步骤:
        1. 时域相关 → l_int
        2. 在 {l-1, l, l+1} 三个延迟上分别计算 DAFT,
           构建 2D |h_meas|² 切片。
        3. 对峰值 3×3 邻域拟合二元二次曲面, 闭合解出
           (ε_τ, ν_frac)。

        返回: (eps_tau, nu_frac, peak_snr)
        """
        from afdm_waveform import daft
        n_sc = self.n_sc

        l_int = self._integer_delay(rx_time)

        # 收集 2D 数据: (l_offset, m, |h_meas|², weight)
        data_points = []
        for dl in [-1, 0, 1]:
            l_c = (l_int + dl) % n_sc
            td_shifted = np.roll(rx_time, -l_c)
            y = daft(td_shifted, self.c1, self.c2)

            for k in range(n_sc):
                if np.abs(self.tx_symbols[k]) < 1e-10:
                    continue
                m = (k + self.twonc1 * l_c) % n_sc
                val = np.abs(y[m] / self.tx_symbols[k]) ** 2
                data_points.append((dl, m, val))

        if len(data_points) < 9:
            return 0.0, 0.0, 0.0

        # 找最大峰值
        best_val = -np.inf
        best_dl = 0
        best_m = 0
        for dl, m, val in data_points:
            if val > best_val:
                best_val = val
                best_dl = dl
                best_m = m

        # 取 3×3 邻域
        xs, ys, zs = [], [], []
        for dl, m, val in data_points:
            dm = m - best_m
            if dm > n_sc // 2:
                dm -= n_sc
            elif dm < -n_sc // 2:
                dm += n_sc
            if abs(dl - best_dl) <= 1 and abs(dm) <= 1:
                xs.append(float(dl))
                ys.append(float(dm))
                zs.append(val)

        if len(xs) < 6:
            return 0.0, 0.0, 0.0

        xs = np.array(xs)
        ys = np.array(ys)
        zs = np.array(zs)

        A = np.column_stack([xs**2, ys**2, xs*ys, xs, ys, np.ones_like(xs)])
        try:
            coeffs = np.linalg.lstsq(A, zs, rcond=None)[0]
        except np.linalg.LinAlgError:
            return 0.0, 0.0, 0.0

        a, b, c, d, e, _f = coeffs
        denom = 4.0 * a * b - c**2
        if abs(denom) < 1e-15:
            return 0.0, 0.0, 0.0

        dx = (c * e - 2.0 * b * d) / denom  # 相对 best_dl 的分数偏移
        dy = (c * d - 2.0 * a * e) / denom  # 相对 best_m 的分数 bin 偏移

        eps_tau = float(np.clip(float(best_dl) + dx, -0.5, 0.5))
        nu_frac = float(np.clip(dy, -0.5, 0.5))

        z_bg = float(np.median(zs))
        peak_snr = float((best_val - z_bg) / max(z_bg, 1e-15))

        return eps_tau, nu_frac, peak_snr

    # -----------------------------------------------------------------
    # 主入口
    # -----------------------------------------------------------------

    def estimate(self, rx_time):
        """从接收时域信号估计距离 (km) 和速度 (m/s)。

        参数
        ----------
        rx_time : ndarray (N,) complex, 接收时域信号 (无 CP/CPP)。

        返回
        -------
        dict: range_km, velocity_mps, eps_tau, nu_frac, method,
              reliable (bool), fit_quality (float)
        """
        n_sc = self.n_sc
        l_int = self._integer_delay(rx_time)

        result = dict(l_int=l_int, reliable=True)

        # ---- 2dquad 先行 (若启用), 为 profile-ML 提供粗初始化 ----
        tau_init = None
        nu_init = None
        if self.method in ('daft_2d_quadratic', 'both'):
            eps_2d, nu_2d, snr_2d = self._estimate_2d_quadratic(rx_time)
            result['daft_2d'] = dict(
                eps_tau=float(eps_2d),
                nu_frac=float(nu_2d),
                peak_snr=float(snr_2d),
            )
            if snr_2d > 1.0:  # 仅当 2dquad 峰值足够显著时用作初始化
                tau_init = float(l_int + eps_2d)
                nu_init = float(nu_2d)

        # ---- profile-ML (fft_phase_slope 或 both) ----
        if self.method in ('fft_phase_slope', 'both'):
            eps_fps, nu_fps, fit_quality = self._estimate_fft_phase_slope(
                rx_time, tau_init=tau_init, nu_init=nu_init)
            result['fft_phase_slope'] = dict(
                eps_tau=float(eps_fps),
                nu_frac=float(nu_fps),
                fit_quality=float(fit_quality),
            )
            # 低拟合质量标记不可靠
            if fit_quality < 0.05:
                result['reliable'] = False
        elif self.method == 'daft_2d_quadratic':
            eps_fps = result['daft_2d']['eps_tau']
            nu_fps = result['daft_2d']['nu_frac']
            fit_quality = result['daft_2d']['peak_snr']
        else:
            eps_fps = 0.0
            nu_fps = 0.0
            fit_quality = 0.0

        result['eps_tau'] = float(eps_fps)
        result['nu_frac'] = float(nu_fps)
        result['fit_quality'] = float(fit_quality)
        result['delay_total'] = float(l_int + eps_fps)

        fine_delay = l_int + eps_fps
        range_km = delay_to_range_km(fine_delay, self.fs_hz)
        result['range_km'] = float(range_km)

        doppler_hz = nu_fps * self.scs_hz
        velocity_mps = doppler_to_velocity_mps(doppler_hz, self.fc_hz)
        result['velocity_mps'] = float(velocity_mps)
        result['method'] = self.method

        return result


def estimate_hifi(rx_time, n_sc, c1, c2, fs_hz, scs_hz, fc_hz,
                  tx_symbols, method='fft_phase_slope'):
    """便捷函数: 单次高精度 AFDM 参数估计。"""
    estimator = HifiAFDMEstimator(
        n_sc, c1, c2, fs_hz, scs_hz, fc_hz, tx_symbols, method=method)
    return estimator.estimate(rx_time)
