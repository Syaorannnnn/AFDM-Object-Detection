"""
目标检测蒙特卡洛仿真核心模块。

提供各波形（OFDM/AFDM/RSS）的探测符号生成与单点 MC 仿真入口函数，
负责在给定 SNR 和目标参数下采集 H0/H1 检测统计量。
"""

import numpy as np
from radar_channel import target_delay_doppler, make_observation
from ofdm_waveform import ofdm_modulate, ofdm_demodulate
from ofdm_detector import delay_spectrum_peak, delay_spectrum
from afdm_waveform import afdm_chirp_params, afdm_modulate, afdm_demodulate
from afdm_detector import daft_peak, afdm_delay_spectrum_peak, afdm_delay_spectrum
from daft_peak_detector import GLRTDAFTDetector
from rss_detector import rss_statistic
from parameter_estimation import estimate_both, AFDMEstimator
from hifi_estimation import HifiAFDMEstimator


def _apply_cyclic_delay_doppler(tx_useful, delay_samples, doppler_nu, n_sc):
    """对 N 点信号施加循环时延与多普勒相位斜坡。

    整数部分通过 np.roll 实现循环移位, 分数部分通过 FFT 相位斜坡
    实现亚采样点精度。多普勒以逐采样点的相位斜坡施加。
    此模型匹配 AFDM CPP 去除后的等效循环卷积信道。

    参数
    ----------
    tx_useful : ndarray (N,) complex, 发射时域信号 (无 CP/CPP)。
    delay_samples : float, 时延 (采样点), 支持分数值。
    doppler_nu : float, 归一化多普勒频移 ν ∈ [-0.5, 0.5)。
    n_sc : int, 子载波数 N。

    返回
    -------
    ndarray (N,) complex, 经循环时延与多普勒后的信号。
    """
    ds_int = int(np.floor(delay_samples))
    ds_frac = delay_samples - ds_int

    # AFDMEstimator 内部约定: np.roll(x, -d) 模拟信号提前 d 点。
    # 配合 FFT 相位斜坡 exp(-j2π·k·frac/N) 抵消部分提前量,
    # 总提前量为 ds_int - ds_frac。所有估计方法与此约定对齐。
    rx = np.roll(tx_useful, -ds_int)

    if ds_frac > 1e-15:
        spectrum = np.fft.fft(rx)
        k = np.arange(n_sc)
        phase_shift = -2j * np.pi * k * ds_frac / n_sc
        if n_sc % 2 == 0:
            phase_shift[n_sc // 2] = -1j * np.pi * ds_frac
        spectrum = spectrum * np.exp(phase_shift)
        rx = np.fft.ifft(spectrum)

    n_arr = np.arange(n_sc)
    rx = rx * np.exp(2j * np.pi * doppler_nu * n_arr / n_sc)

    return rx


DEFAULT_CFG = dict(
    n_sc=512,
    cp_len=32,
    cpp_len=32,
    fs_hz=7.68e6,
    scs_hz=15e3,
    fc_hz=3.5e9,
    c1=None,
    c2=None,
    constellation='16qam',
    # GLRT 参数
    step_a=0.02,
    guard_half=5,
)


def _generate_ofdm_symbols(n_sc, rng):
    """
    生成 OFDM 探测符号（QPSK 星座）。

    参数
    ----------
    n_sc : int
        子载波数量。
    rng : np.random.Generator
        随机数生成器。

    返回
    -------
    (n_sc,) complex ndarray
        归一化 QPSK 符号，单位平均功率。
    """
    sym_I = 2 * (rng.integers(0, 4, n_sc) // 2) - 1
    sym_Q = 2 * (rng.integers(0, 4, n_sc) % 2) - 1
    symbols = (sym_I + 1j * sym_Q) / np.sqrt(2)
    return symbols


def _generate_afdm_symbols(n_sc, rng):
    """
    生成 AFDM 的 DAFT 域探测符号（增强导频 + QPSK 数据）。

    参数
    ----------
    n_sc : int
        DAFT 域 bin 数量。
    rng : np.random.Generator
        随机数生成器。

    返回
    -------
    (n_sc,) complex ndarray
        DAFT 域符号，m0=0 位置放置增强导频（幅度 2.0）。
    """
    symbols = _generate_ofdm_symbols(n_sc, rng)
    symbols[0] = 2.0  # Stronger pilot at m0=0
    return symbols


def _generate_16qam_symbols(n_sc, rng):
    """
    生成归一化 16QAM 探测符号，单位平均功率。

    星座点 I, Q 取值 {+/- 1/sqrt(10), +/- 3/sqrt(10)}。
    平均符号功率 = (4*2 + 8*10 + 4*18) / 16 / 10 = 1.0。

    参数
    ----------
    n_sc : int
        符号数量。
    rng : np.random.Generator
        随机数生成器。

    返回
    -------
    (n_sc,) complex ndarray
        归一化 16QAM 符号。
    """
    d = 1.0 / np.sqrt(10)
    i_vals = rng.integers(0, 4, n_sc)
    q_vals = rng.integers(0, 4, n_sc)
    I = (2 * i_vals - 3) * d
    Q = (2 * q_vals - 3) * d
    return (I + 1j * Q).astype(complex)


def _generate_afdm_dsp_symbols(n_sc, rng, constellation='16qam'):
    """
    生成 AFDM DSP 检测用完整探测帧（全 DAFT bin 已知符号，无增强导频）。

    所有 DAFT bin 均承载已知符号，结构与 OFDM 探测帧一致，确保公平对比。

    参数
    ----------
    n_sc : int
        DAFT bin 数量。
    rng : np.random.Generator
        随机数生成器。
    constellation : str
        星座类型，可选 'qpsk' 或 '16qam'。

    返回
    -------
    (n_sc,) complex ndarray
        归一化符号，单位平均功率。
    """
    if constellation == '16qam':
        return _generate_16qam_symbols(n_sc, rng)
    else:
        return _generate_ofdm_symbols(n_sc, rng)


def run_detection_mc(method, snr_db, target, n_trials, cfg, seed=0):
    """
    单方法在单个 SNR/目标参数点下的蒙特卡洛检测仿真。

    通过方法注册表派发检测统计量计算, 消除逐方法的 if/elif 分支。
    各方法自描述其波形类型、解调器和检测统计量计算函数。

    参数
    ----------
    method : str
        检测方法，可选 'ofdm', 'afdm', 'afdm_dsp', 'daft_glrt', 'rss',
        'afdm_baseline', 'afdm_realistic', 'afdm_hifi_*'。
    snr_db : float, 信噪比 (dB)。
    target : dict, 目标参数字典 (delay_samples, doppler_hz, gain)。
    n_trials : int, 蒙特卡洛试验次数。
    cfg : dict, 系统配置字典。
    seed : int, 随机种子。

    返回
    -------
    dict: stat_h0, stat_h1, range_est_h1, velocity_est_h1, method, snr_db, target
    """
    n_sc = cfg['n_sc']
    cp_len = cfg['cp_len']
    cpp_len = cfg['cpp_len']
    fs_hz = cfg['fs_hz']
    fc_hz = cfg['fc_hz']
    scs_hz = cfg['scs_hz']

    rng = np.random.default_rng(seed)

    stat_h0 = np.zeros(n_trials)
    stat_h1 = np.zeros(n_trials)
    range_est_h1 = np.full(n_trials, np.nan)
    velocity_est_h1 = np.full(n_trials, np.nan)

    # ---- 探测符号生成 ----
    symbols_ofdm = _generate_ofdm_symbols(n_sc, rng)
    symbols_afdm = _generate_afdm_symbols(n_sc, rng)
    constellation = cfg.get('constellation', '16qam')
    symbols_afdm_dsp = _generate_afdm_dsp_symbols(n_sc, rng, constellation)

    # ---- AFDM chirp 参数 ----
    c1 = cfg.get('c1')
    c2 = cfg.get('c2')
    if c1 is None or c2 is None:
        c1, c2 = afdm_chirp_params(n_sc, max_doppler=100.0, doppler_guard=10.0)

    # ---- 方法注册表: 每方法自描述其波形/解调/统计量函数 ----
    _METHODS = _build_method_registry(
        n_sc, cp_len, cpp_len, c1, c2, cfg, symbols_ofdm, symbols_afdm,
        symbols_afdm_dsp, fs_hz, scs_hz, fc_hz)

    if method not in _METHODS:
        raise ValueError(f"Unknown method: {method}")
    m = _METHODS[method]

    # ---- 生成发射波形 ----
    tx = m['modulate'](m['symbols'])

    # ---- 蒙特卡洛主循环 ----
    for i in range(n_trials):
        trial_rng = np.random.default_rng(seed * 10000 + i + 1)

        rx_h0 = make_observation(tx, False, target, snr_db, fs_hz, trial_rng)
        rx_h1 = make_observation(tx, True, target, snr_db, fs_hz, trial_rng)

        # 解调 + 统计量计算: 统一接口
        y0 = m['demodulate'](rx_h0)
        y1 = m['demodulate'](rx_h1)
        stat_h0[i] = m['statistic_fn'](y0)
        stat_h1[i] = m['statistic_fn'](y1)

        # 参数估计 (H1)
        if m['estimator'] is not None:
            range_est_h1[i], velocity_est_h1[i] = m['estimate_fn'](
                rx_h1, target, m['estimator'], snr_db, scs_hz, trial_rng)

    return dict(
        stat_h0=stat_h0, stat_h1=stat_h1,
        range_est_h1=range_est_h1, velocity_est_h1=velocity_est_h1,
        method=method, snr_db=snr_db, target=target,
    )


def _build_method_registry(n_sc, cp_len, cpp_len, c1, c2, cfg,
                           symbols_ofdm, symbols_afdm, symbols_afdm_dsp,
                           fs_hz, scs_hz, fc_hz):
    """构造方法注册表: method → {modulate, demodulate, statistic_fn, ...}。

    每项方法自包含波形生成、解调、检测统计量计算和参数估计,
    消除检测循环中的 if/elif 方法分支。
    """
    # GLRT 检测器 (按需初始化)
    glrt_detector = None

    def _get_glrt():
        nonlocal glrt_detector
        if glrt_detector is None:
            step_a = cfg.get('step_a', 0.02)
            guard_half = cfg.get('guard_half', 5)
            glrt_detector = GLRTDAFTDetector(
                n_sc=n_sc, step_a=step_a, c1=c1, c2=c2,
                pilot_idx=0, guard_half=guard_half, sigma2_mode='median')
        return glrt_detector

    # AFDM 估计器
    afdm_estimator = AFDMEstimator(
        n_sc=n_sc, c1=c1, c2=c2,
        fs_hz=fs_hz, scs_hz=scs_hz, fc_hz=fc_hz,
        tx_symbols=symbols_afdm)

    def _identity_demod(rx):
        return rx

    def _ofdm_demod(rx):
        return ofdm_demodulate(rx, n_sc, cp_len)

    def _afdm_demod(rx):
        return afdm_demodulate(rx, n_sc, c1, c2, cpp_len)

    def _ofdm_stat(y):
        return delay_spectrum_peak(y, symbols_ofdm)

    def _daft_peak_stat(y):
        _, val = daft_peak(y, pilot_idx=0, guard=2)
        return val

    def _daft_dsp_stat(y):
        return afdm_delay_spectrum_peak(y, symbols_afdm_dsp, c1, c2)

    def _daft_glrt_stat(y):
        return _get_glrt().detect(y)['statistic']

    def _rss_stat(y):
        return rss_statistic(y)

    def _no_est(rx_h1, target, est, snr_db, scs_hz, rng):
        return np.nan, np.nan

    def _afdm_int_est(rx_h1, target, est, snr_db, scs_hz, rng):
        n_sc_local = est.n_sc
        ds_est = target['delay_samples']
        ds_int = int(np.floor(ds_est))
        td_s = np.roll(est.tx_useful, -ds_int)
        n_arr = np.arange(n_sc_local)
        nu_est = target['doppler_hz'] / scs_hz
        td_s = td_s * np.exp(2j * np.pi * nu_est * n_arr / n_sc_local)
        noise_pwr = np.mean(np.abs(td_s)**2) / (10**(snr_db/10))
        noise_std = np.sqrt(noise_pwr / 2)
        noise = (rng.normal(0, noise_std, n_sc_local)
                 + 1j * rng.normal(0, noise_std, n_sc_local))
        params = est.estimate(td_s + noise)
        return params['range_km'], params.get('velocity_mps')

    def _afdm_cyclic_est(rx_h1, target, est, snr_db, scs_hz, rng):
        n_sc_local = est.n_sc
        ds_true = target['delay_samples']
        nu_true = target['doppler_hz'] / scs_hz
        rx_time = _apply_cyclic_delay_doppler(est.tx_useful, ds_true, nu_true, n_sc_local)
        noise_pwr = np.mean(np.abs(rx_time)**2) / (10**(snr_db/10))
        noise_std = np.sqrt(noise_pwr / 2)
        rx_time = rx_time + (rng.normal(0, noise_std, n_sc_local)
                             + 1j * rng.normal(0, noise_std, n_sc_local))
        params = est.estimate(rx_time)
        return params['range_km'], params.get('velocity_mps')

    def _ofdm_est(rx_h1, target, est, snr_db, scs_hz, rng):
        # est 是 (tx_modulated, fs_hz, fc_hz) 元组
        tx_mod, fs, fc = est
        params = estimate_both(rx_h1, tx_mod, fs, fc)
        return params['range_km'], params.get('velocity_mps')

    # 预调制 OFDM 信号用于估计
    ofdm_tx_mod = ofdm_modulate(symbols_ofdm, cp_len)

    # 构造注册表
    methods = {
        'ofdm': dict(
            symbols=symbols_ofdm,
            modulate=lambda s: ofdm_modulate(s, cp_len),
            demodulate=_ofdm_demod,
            statistic_fn=_ofdm_stat,
            estimator=(ofdm_tx_mod, fs_hz, fc_hz),
            estimate_fn=_ofdm_est,
        ),
        'afdm': dict(
            symbols=symbols_afdm,
            modulate=lambda s: afdm_modulate(s, c1, c2, cpp_len),
            demodulate=_afdm_demod,
            statistic_fn=_daft_peak_stat,
            estimator=afdm_estimator,
            estimate_fn=_afdm_int_est,
        ),
        'afdm_baseline': dict(
            symbols=symbols_afdm,
            modulate=lambda s: afdm_modulate(s, c1, c2, cpp_len),
            demodulate=_afdm_demod,
            statistic_fn=_daft_peak_stat,
            estimator=afdm_estimator,
            estimate_fn=_afdm_int_est,
        ),
        'daft_glrt': dict(
            symbols=symbols_afdm,
            modulate=lambda s: afdm_modulate(s, c1, c2, cpp_len),
            demodulate=_afdm_demod,
            statistic_fn=_daft_glrt_stat,
            estimator=afdm_estimator,
            estimate_fn=_afdm_int_est,
        ),
        'afdm_dsp': dict(
            symbols=symbols_afdm_dsp,
            modulate=lambda s: afdm_modulate(s, c1, c2, cpp_len),
            demodulate=_afdm_demod,
            statistic_fn=_daft_dsp_stat,
            estimator=AFDMEstimator(n_sc=n_sc, c1=c1, c2=c2,
                                    fs_hz=fs_hz, scs_hz=scs_hz, fc_hz=fc_hz,
                                    tx_symbols=symbols_afdm_dsp),
            estimate_fn=_afdm_int_est,
        ),
        'rss': dict(
            symbols=symbols_ofdm,
            modulate=lambda s: ofdm_modulate(s, cp_len),
            demodulate=_identity_demod,
            statistic_fn=_rss_stat,
            estimator=None,
            estimate_fn=_no_est,
        ),
        'afdm_realistic': dict(
            symbols=symbols_afdm,
            modulate=lambda s: afdm_modulate(s, c1, c2, cpp_len),
            demodulate=_afdm_demod,
            statistic_fn=_daft_peak_stat,
            estimator=afdm_estimator,
            estimate_fn=_afdm_cyclic_est,
        ),
    }

    # 高保真方法
    for tag, hifi_method in [('afdm_hifi_2dquad', 'daft_2d_quadratic'),
                              ('afdm_hifi_phase', 'fft_phase_slope'),
                              ('afdm_hifi_both', 'both')]:
        hifi_est = HifiAFDMEstimator(
            n_sc=n_sc, c1=c1, c2=c2,
            fs_hz=fs_hz, scs_hz=scs_hz, fc_hz=fc_hz,
            tx_symbols=symbols_afdm, method=hifi_method)
        methods[tag] = dict(
            symbols=symbols_afdm,
            modulate=lambda s: afdm_modulate(s, c1, c2, cpp_len),
            demodulate=_afdm_demod,
            statistic_fn=_daft_peak_stat,
            estimator=hifi_est,
            estimate_fn=_afdm_cyclic_est,
        )

    return methods


if __name__ == '__main__':
    from detection_metrics import pd_at_pfa

    # Compute chirp params
    c1, c2 = afdm_chirp_params(DEFAULT_CFG['n_sc'], max_doppler=100.0, doppler_guard=10.0)
    cfg = DEFAULT_CFG.copy()
    cfg['c1'] = c1
    cfg['c2'] = c2

    # Target: 300m range, 0 m/s velocity
    delay_samples, doppler_norm = target_delay_doppler(300, 0, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
    doppler_hz = doppler_norm * cfg['scs_hz']
    target = dict(delay_samples=delay_samples, doppler_hz=doppler_hz, gain=1.0)

    snr_db = 10
    n_trials = 500
    p_fa = 1e-2

    from estimation_metrics import rmse
    from parameter_estimation import crb_range_km, crb_velocity_mps, delay_to_range_km, doppler_to_velocity_mps

    range_true_km = delay_to_range_km(target['delay_samples'], cfg['fs_hz'])
    vel_true_mps = doppler_to_velocity_mps(
        target['doppler_hz'], cfg['fc_hz'])
    crb_r = crb_range_km(snr_db, cfg['n_sc'], cfg['fs_hz'])
    crb_v = crb_velocity_mps(snr_db, cfg['n_sc'], cfg['scs_hz'], cfg['fc_hz'])

    print(f"Ground truth: range={range_true_km:.4f} km, velocity={vel_true_mps:.1f} m/s")
    print(f"CRB (SNR={snr_db} dB): range={crb_r:.6f} km RMS, velocity={crb_v:.4f} m/s RMS")
    print()
    print(f"{'Method':<10} {'Pd':<8} {'Range RMSE(km)':<16} {'Vel RMSE(m/s)':<16}")
    print("-" * 52)

    for method in ['ofdm', 'afdm', 'afdm_dsp', 'daft_glrt', 'rss']:
        result = run_detection_mc(method, snr_db, target, n_trials, cfg, seed=42)
        pd = pd_at_pfa(result['stat_h0'], result['stat_h1'], p_fa)
        r_rmse = rmse(result['range_est_h1'], range_true_km)
        v_rmse = rmse(result['velocity_est_h1'], vel_true_mps)
        r_rmse_str = f"{r_rmse:.6f}" if not np.isnan(r_rmse) else "N/A"
        v_rmse_str = f"{v_rmse:.4f}" if not np.isnan(v_rmse) else "N/A"
        print(f"{method:<10} {pd:<8.4f} {r_rmse_str:<16} {v_rmse_str:<16}")
