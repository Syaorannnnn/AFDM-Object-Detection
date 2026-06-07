"""参数估计性能评估指标模块。

提供 RMSE（均方根误差）计算、估计偏差分析，以及
将检测指标 (Pd/Pfa) 与估计指标 (RMSE/CRB) 联合汇总的工具函数。
"""

import numpy as np


def rmse(estimates, ground_truth):
    """计算均方根误差 RMSE = sqrt(mean((est - gt)²))。

    参数
    ----------
    estimates : ndarray, shape (N,)
        估计值序列。
    ground_truth : float
        真实值。

    返回
    -------
    float
        RMSE 值。若 estimates 为 None 或全为 NaN，返回 NaN。
    """
    if estimates is None:
        return float('nan')
    est = np.asarray(estimates)
    valid = ~np.isnan(est)
    if not np.any(valid):
        return float('nan')
    return float(np.sqrt(np.mean((est[valid] - ground_truth) ** 2)))


def bias(estimates, ground_truth):
    """计算估计偏差 = mean(est) - gt。

    参数
    ----------
    estimates : ndarray
        估计值序列。
    ground_truth : float
        真实值。

    返回
    -------
    float
        偏差值。
    """
    if estimates is None:
        return float('nan')
    est = np.asarray(estimates)
    valid = ~np.isnan(est)
    if not np.any(valid):
        return float('nan')
    return float(np.mean(est[valid]) - ground_truth)


def estimation_summary(range_estimates, velocity_estimates,
                       range_true_km, velocity_true_mps):
    """汇总参数估计性能指标。

    计算距离和速度估计的 RMSE 与偏差。

    参数
    ----------
    range_estimates : ndarray or None
        距离估计值序列 (km)。
    velocity_estimates : ndarray or None
        速度估计值序列 (m/s)。
    range_true_km : float
        真实距离 (km)。
    velocity_true_mps : float
        真实速度 (m/s)。

    返回
    -------
    dict
        range_rmse_km, range_bias_km,
        velocity_rmse_mps, velocity_bias_mps
    """
    return dict(
        range_rmse_km=rmse(range_estimates, range_true_km),
        range_bias_km=bias(range_estimates, range_true_km),
        velocity_rmse_mps=rmse(velocity_estimates, velocity_true_mps),
        velocity_bias_mps=bias(velocity_estimates, velocity_true_mps),
    )


def full_metrics_summary(stat_h0, stat_h1, p_fa,
                         range_estimates, velocity_estimates,
                         range_true_km, velocity_true_mps,
                         crb_range_km_rms, crb_velocity_mps_rms):
    """联合检测与估计指标的完整汇总。

    在一次调用中输出 Pd、Pfa（验证）、RMSE、CRB 四项核心指标。

    参数
    ----------
    stat_h0, stat_h1 : ndarray
        H0 / H1 检测统计量样本。
    p_fa : float
        期望虚警概率。
    range_estimates, velocity_estimates : ndarray or None
        距离 (km) / 速度 (m/s) 估计值序列。
    range_true_km : float
        真实距离 (km)。
    velocity_true_mps : float
        真实速度 (m/s)。
    crb_range_km_rms : float
        CRB 距离估计 RMS (km)。
    crb_velocity_mps_rms : float
        CRB 速度估计 RMS (m/s)。

    返回
    -------
    dict
        pd, pfa_actual, range_rmse_km, range_crb_km,
        velocity_rmse_mps, velocity_crb_mps,
        range_bias_km, velocity_bias_mps
    """
    from detection_metrics import empirical_threshold, detection_probability

    gamma = empirical_threshold(stat_h0, p_fa)
    pd = detection_probability(stat_h1, gamma)
    pfa_actual = detection_probability(stat_h0, gamma)

    est = estimation_summary(range_estimates, velocity_estimates,
                             range_true_km, velocity_true_mps)

    return dict(
        pd=pd,
        pfa_target=p_fa,
        pfa_actual=pfa_actual,
        threshold=float(gamma),
        range_rmse_km=est['range_rmse_km'],
        range_crb_km=crb_range_km_rms,
        range_bias_km=est['range_bias_km'],
        velocity_rmse_mps=est['velocity_rmse_mps'],
        velocity_crb_mps=crb_velocity_mps_rms,
        velocity_bias_mps=est['velocity_bias_mps'],
    )
