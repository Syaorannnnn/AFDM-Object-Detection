"""
目标检测性能评估指标模块。

提供经验门限计算、检测概率估计、ROC 曲线生成、AUC 计算及
Clopper-Pearson 精确二项置信区间等检测性能评估工具。
"""

import numpy as np
from scipy.stats import beta


def clopper_pearson_ci(k, n, alpha=0.05):
    """
    计算 Clopper-Pearson 精确二项置信区间。

    功能简述
    ----------
    基于 Beta 分布分位数给出二项比例 p = k/n 的精确置信区间，
    适用于小样本或极端概率（Pd 接近 0/1）场景。

    参数
    ----------
    k : int
        检测成功次数。
    n : int
        试验总次数。
    alpha : float
        显著性水平，默认 0.05 对应 95% 置信区间。

    返回
    -------
    tuple[float, float]
        (lower, upper) 置信下界与上界。

    实现说明
    ----------
    - 下界：Beta(alpha/2; k, n-k+1) 分位数，k=0 时取 0。
    - 上界：Beta(1-alpha/2; k+1, n-k) 分位数，k=n 时取 1。
    该区间覆盖概率 >= 1-alpha（保守性保证）。
    """
    if n == 0:
        return (0.0, 1.0)
    # Clopper-Pearson 公式：下界 = Beta(alpha/2; k, n-k+1)，上界 = Beta(1-alpha/2; k+1, n-k)
    lower = float(beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0
    upper = float(beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0
    return (lower, upper)


def empirical_threshold(stat_h0, p_fa):
    """
    根据 H0 统计量样本计算经验检测门限。

    功能简述
    ----------
    取 H0 统计量样本的上侧 p_fa 经验分位数作为门限 gamma，
    使得 P(stat > gamma | H0) 约等于 p_fa。

    参数
    ----------
    stat_h0 : ndarray, shape (N,)
        H0 下的检测统计量样本。
    p_fa : float
        期望虚警概率，取值范围 (0, 1)。

    返回
    -------
    float
        检测门限 gamma。
    """
    # 取 H0 统计量的上侧 (1-p_fa) 分位数作为经验门限
    return np.quantile(stat_h0, 1.0 - p_fa)


def detection_probability(stat_h1, gamma):
    """
    计算给定门限下的经验检测概率。

    功能简述
    ----------
    统计 H1 样本中超过门限 gamma 的比例作为检测概率 Pd。

    参数
    ----------
    stat_h1 : ndarray, shape (N,)
        H1 下的检测统计量样本。
    gamma : float
        检测门限。

    返回
    -------
    float
        Pd = H1 样本中 stat > gamma 的比例。
    """
    return float(np.mean(stat_h1 > gamma))


def pd_at_pfa(stat_h0, stat_h1, p_fa):
    """
    在指定虚警概率 Pfa 下计算检测概率 Pd。

    功能简述
    ----------
    先用 H0 样本计算对应 Pfa 的经验门限，再在 H1 样本上计算超门限比例。

    参数
    ----------
    stat_h0 : ndarray, shape (N,)
        H0 统计量样本。
    stat_h1 : ndarray, shape (N,)
        H1 统计量样本。
    p_fa : float
        期望虚警概率。

    返回
    -------
    float
        给定 Pfa 下的检测概率 Pd。
    """
    gamma = empirical_threshold(stat_h0, p_fa)
    return detection_probability(stat_h1, gamma)


def roc_curve(stat_h0, stat_h1, n_points=64):
    """
    在对数均匀 Pfa 网格上计算 ROC 曲线。

    功能简述
    ----------
    在 logspace(-3, 0, n_points) 即 1e-3 到 1 的 Pfa 范围内，
    逐点计算经验门限及对应的 Pd，生成 ROC 曲线。

    参数
    ----------
    stat_h0 : ndarray, shape (N,)
        H0 统计量样本。
    stat_h1 : ndarray, shape (N,)
        H1 统计量样本。
    n_points : int
        Pfa 采样点数。

    返回
    -------
    pfa_array : ndarray, shape (n_points,)
        Pfa 值，从 1e-3 到 1 的对数均匀网格。
    pd_array : ndarray, shape (n_points,)
        各 Pfa 点对应的 Pd 值。
    """
    # 对数均匀网格覆盖 1e-3 到 1 的 Pfa 范围，逐点计算 Pd 构建 ROC
    pfa_grid = np.logspace(-3, 0, n_points)
    pd_grid = np.array([pd_at_pfa(stat_h0, stat_h1, pfa) for pfa in pfa_grid])
    return pfa_grid, pd_grid


def roc_auc(stat_h0, stat_h1):
    """
    通过梯形积分计算 ROC 曲线下面积（AUC）。

    功能简述
    ----------
    调用 roc_curve 获取 (Pfa, Pd) 点集后，使用梯形法则数值积分计算 AUC。

    参数
    ----------
    stat_h0 : ndarray, shape (N,)
        H0 统计量样本。
    stat_h1 : ndarray, shape (N,)
        H1 统计量样本。

    返回
    -------
    float
        ROC 曲线下面积，取值范围 [0, 1]。
    """
    pfa, pd = roc_curve(stat_h0, stat_h1)
    return float(np.trapezoid(pd, pfa))


if __name__ == '__main__':
    import os
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    rng = np.random.default_rng(42)
    h0 = rng.normal(0, 1, 10000)
    h1 = rng.normal(3, 1, 10000)

    pfa, pd = roc_curve(h0, h1)
    auc = roc_auc(h0, h1)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(pfa, pd, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax.set_xscale('log')
    ax.set_xlabel('Pfa')
    ax.set_ylabel('Pd')
    ax.set_title('ROC Demo — Separable Distributions')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 't6_roc_demo.png'), dpi=150)
    plt.close(fig)
    print(f"ROC demo saved to {out_dir}/t6_roc_demo.png")
    print(f"AUC = {auc:.4f}")
