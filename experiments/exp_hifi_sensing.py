"""
P10-Janus-v1: HiFi OFDM vs AFDM 目标检测对比实验（高保真版）。

相比 exp_sensing_ofdm_vs_afdm.py 的升级项：
  - n_sc = 1024, 2048（从 512 提升）
  - 16QAM 探测符号（从 QPSK 提升）
  - 每点 2000 次 MC 试验（从 500 提升）
  - 多个 Pfa 等级：1e-2, 1e-3, 1e-4
  - 四方法对比：OFDM+DSP / AFDM+DAFT-Peak / AFDM+DSP / RSS
  - Clopper-Pearson 95% 置信区间

输出文件（写入 outputs/sensing/）：
  - hifi_pd_vs_snr_{n_sc}.png
  - hifi_pd_vs_doppler_{n_sc}.png
  - hifi_roc_{n_sc}.png
  - hifi_results.csv
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from sensing_mc import run_detection_mc, DEFAULT_CFG
from detection_metrics import pd_at_pfa, roc_curve, roc_auc, clopper_pearson_ci
from radar_channel import target_delay_doppler
from afdm_waveform import afdm_chirp_params


HI_FI_CFG_BASE = dict(
    fs_hz=7.68e6,
    scs_hz=15e3,
    fc_hz=3.5e9,
    constellation='16qam',
)

METHOD_LABELS = {
    'ofdm':     'OFDM + DSP',
    'afdm':     'AFDM + DAFT-Peak',
    'afdm_dsp': 'AFDM + DSP',
    'rss':      'RSS',
}

METHOD_STYLE = {
    'ofdm':     ('blue',   'o', '-'),
    'afdm':     ('red',    's', '--'),
    'afdm_dsp': ('green',  'D', '-.'),
    'rss':      ('gray',   '^', ':'),
}


def _build_method_cfg(n_sc, cpp_len_frac=16, max_doppler=200.0):
    """
    根据子载波数量构建完整配置字典。

    参数
    ----------
    n_sc : int
        子载波 / DAFT bin 数量。
    cpp_len_frac : int
        CP 长度为 n_sc 的 1/cpp_len_frac，默认 16。
    max_doppler : float
        最大多普勒频率（Hz），用于 chirp 参数计算。

    返回
    -------
    dict
        包含 n_sc, cp_len, cpp_len, fs_hz, scs_hz, fc_hz, constellation, c1, c2 的配置字典。
    """
    cp_len = n_sc // cpp_len_frac
    cpp_len = cp_len
    c1, c2 = afdm_chirp_params(n_sc, max_doppler=max_doppler,
                               doppler_guard=20.0, c2=None)
    return dict(
        n_sc=n_sc,
        cp_len=cp_len,
        cpp_len=cpp_len,
        fs_hz=HI_FI_CFG_BASE['fs_hz'],
        scs_hz=HI_FI_CFG_BASE['scs_hz'],
        fc_hz=HI_FI_CFG_BASE['fc_hz'],
        constellation=HI_FI_CFG_BASE['constellation'],
        c1=c1, c2=c2,
    )


def _run_scan_snr(cfg, target, snr_grid, methods, n_trials, pfa_levels, seed):
    """
    Pd vs SNR 扫描：在 SNR 网格上对所有方法计算 Pd 及 Clopper-Pearson CI。

    参数
    ----------
    cfg : dict
        系统配置字典。
    target : dict
        静态目标参数字典。
    snr_grid : list[float]
        SNR 扫描点列表，单位 dB。
    methods : list[str]
        检测方法名列表。
    n_trials : int
        每个点的 MC 试验次数。
    pfa_levels : list[float]
        Pfa 目标等级列表。
    seed : int
        随机种子。

    返回
    -------
    dict[method] -> dict
        每个方法对应一个字典，包含键 'snr'（ndarray）、'pd'（dict[pfa]->ndarray）、
        'ci'（dict[pfa]->ndarray，每行 [lower, upper]）。
    """
    results = {}
    for method in methods:
        pd_data = {pfa: [] for pfa in pfa_levels}
        ci_data = {pfa: [] for pfa in pfa_levels}
        for snr in snr_grid:
            result = run_detection_mc(method, snr, target, n_trials, cfg, seed=seed)
            # 对每个 Pfa 等级独立计算经验门限、Pd 及 Clopper-Pearson 95% CI
            for pfa in pfa_levels:
                gamma = float(np.quantile(result['stat_h0'], 1.0 - pfa))
                k = int(np.sum(result['stat_h1'] > gamma))
                pd = k / n_trials
                ci = clopper_pearson_ci(k, n_trials)
                pd_data[pfa].append(pd)
                ci_data[pfa].append(ci)
        results[method] = {
            'snr': np.array(snr_grid, dtype=float),
            'pd': {pfa: np.array(pd_data[pfa]) for pfa in pfa_levels},
            'ci': {pfa: np.array(ci_data[pfa]) for pfa in pfa_levels},
        }
    return results


def _run_scan_velocity(cfg, fixed_snr, vel_grid, methods, n_trials, pfa_levels, seed):
    """
    Pd vs 速度扫描：在速度网格上对所有方法计算 Pd 及 Clopper-Pearson CI。

    参数
    ----------
    cfg : dict
        系统配置字典。
    fixed_snr : float
        固定 SNR，单位 dB。
    vel_grid : list[float]
        速度扫描点列表，单位 m/s。
    methods : list[str]
        检测方法名列表。
    n_trials : int
        每个点的 MC 试验次数。
    pfa_levels : list[float]
        Pfa 目标等级列表。
    seed : int
        随机种子。

    返回
    -------
    dict[method] -> dict
        每个方法对应字典，含键 'vel'（ndarray）、'pd'（dict[pfa]->ndarray）、
        'ci'（dict[pfa]->ndarray）。
    """
    results = {}
    for method in methods:
        pd_data = {pfa: [] for pfa in pfa_levels}
        ci_data = {pfa: [] for pfa in pfa_levels}
        for vel in vel_grid:
            delay_samples, doppler_norm = target_delay_doppler(
                300, vel, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
            doppler_hz = doppler_norm * cfg['scs_hz']
            tgt = dict(delay_samples=delay_samples, doppler_hz=doppler_hz, gain=1.0)
            result = run_detection_mc(method, fixed_snr, tgt, n_trials, cfg, seed=seed)
            # 对每个 Pfa 等级独立计算经验门限、Pd 及 Clopper-Pearson 95% CI
            for pfa in pfa_levels:
                gamma = float(np.quantile(result['stat_h0'], 1.0 - pfa))
                k = int(np.sum(result['stat_h1'] > gamma))
                pd = k / n_trials
                ci = clopper_pearson_ci(k, n_trials)
                pd_data[pfa].append(pd)
                ci_data[pfa].append(ci)
        results[method] = {
            'vel': np.array(vel_grid, dtype=float),
            'pd': {pfa: np.array(pd_data[pfa]) for pfa in pfa_levels},
            'ci': {pfa: np.array(ci_data[pfa]) for pfa in pfa_levels},
        }
    return results


def _run_scan_roc(cfg, roc_snr, roc_vel, methods, n_trials, seed):
    """
    固定 SNR 和速度下的 ROC 扫描：计算各方法的 ROC 曲线与 AUC。

    参数
    ----------
    cfg : dict
        系统配置字典。
    roc_snr : float
        ROC 曲线对应的固定 SNR，单位 dB。
    roc_vel : float
        ROC 曲线对应的固定目标速度，单位 m/s。
    methods : list[str]
        检测方法名列表。
    n_trials : int
        MC 试验次数。
    seed : int
        随机种子。

    返回
    -------
    dict[method] -> dict
        每个方法对应字典，含键 'pfa'（ndarray）、'pd'（ndarray）、'auc'（float）。
    """
    delay_samples, doppler_norm = target_delay_doppler(
        300, roc_vel, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
    doppler_hz = doppler_norm * cfg['scs_hz']
    tgt = dict(delay_samples=delay_samples, doppler_hz=doppler_hz, gain=1.0)

    roc_data = {}
    for method in methods:
        result = run_detection_mc(method, roc_snr, tgt, n_trials, cfg, seed=seed + 100)
        # roc_curve 在对数均匀 Pfa 网格上计算 Pd；roc_auc 用梯形积分求 AUC
        pfa_vals, pd_vals = roc_curve(result['stat_h0'], result['stat_h1'])
        auc_val = roc_auc(result['stat_h0'], result['stat_h1'])
        roc_data[method] = {'pfa': pfa_vals, 'pd': pd_vals, 'auc': auc_val}
    return roc_data


def _plot_pd_vs_snr(results, n_sc, pfa_levels, out_dir):
    """
    绘制 Pd vs SNR 子图（每 Pfa 等级一列），含 Clopper-Pearson 误差棒。

    参数
    ----------
    results : dict
        _run_scan_snr 的返回结果。
    n_sc : int
        子载波数量，用于图表标题和文件名。
    pfa_levels : list[float]
        Pfa 等级列表。
    out_dir : str
        输出目录路径。

    返回
    -------
    None
    """
    methods = list(results.keys())
    n_pfa = len(pfa_levels)
    fig, axes = plt.subplots(1, n_pfa, figsize=(6 * n_pfa, 5), squeeze=False)
    fig.suptitle(f'Pd vs SNR (N={n_sc}, 16QAM, 2000 trials)', fontsize=13)

    for pi, pfa in enumerate(pfa_levels):
        ax = axes[0, pi]
        for method in methods:
            color, marker, ls = METHOD_STYLE[method]
            r = results[method]
            snr_vals = r['snr']
            pd_vals = r['pd'][pfa]
            ci_vals = r['ci'][pfa]
            # 计算 Clopper-Pearson CI 误差棒：ci_vals 每行 [lower, upper]
            yerr = np.abs(ci_vals - pd_vals.reshape(-1, 1)).T
            ax.errorbar(snr_vals, pd_vals, yerr=yerr,
                        color=color, marker=marker, linestyle=ls,
                        linewidth=1.8, markersize=6, capsize=3,
                        label=METHOD_LABELS[method])
        ax.set_xlabel('SNR (dB)')
        ax.set_ylabel('Pd')
        ax.set_title(f'Pfa = {pfa:.0e}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.05, 1.05])

    fig.tight_layout()
    path = os.path.join(out_dir, f'hifi_pd_vs_snr_N{n_sc}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def _plot_pd_vs_velocity(results, n_sc, fixed_snr, pfa_levels, out_dir):
    """
    绘制 Pd vs 速度子图（每 Pfa 等级一列），含 Clopper-Pearson 误差棒。

    参数
    ----------
    results : dict
        _run_scan_velocity 的返回结果。
    n_sc : int
        子载波数量。
    fixed_snr : float
        固定 SNR 值，用于图表标题。
    pfa_levels : list[float]
        Pfa 等级列表。
    out_dir : str
        输出目录路径。

    返回
    -------
    None
    """
    methods = list(results.keys())
    n_pfa = len(pfa_levels)
    fig, axes = plt.subplots(1, n_pfa, figsize=(6 * n_pfa, 5), squeeze=False)
    fig.suptitle(f'Pd vs Velocity (N={n_sc}, SNR={fixed_snr} dB, 16QAM, 2000 trials)', fontsize=13)

    for pi, pfa in enumerate(pfa_levels):
        ax = axes[0, pi]
        for method in methods:
            color, marker, ls = METHOD_STYLE[method]
            r = results[method]
            vel_vals = r['vel']
            pd_vals = r['pd'][pfa]
            ci_vals = r['ci'][pfa]
            # 计算 Clopper-Pearson CI 误差棒：ci_vals 每行 [lower, upper]
            yerr = np.abs(ci_vals - pd_vals.reshape(-1, 1)).T
            ax.errorbar(vel_vals, pd_vals, yerr=yerr,
                        color=color, marker=marker, linestyle=ls,
                        linewidth=1.8, markersize=6, capsize=3,
                        label=METHOD_LABELS[method])
        ax.set_xlabel('Velocity (m/s)')
        ax.set_ylabel('Pd')
        ax.set_title(f'Pfa = {pfa:.0e}')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.05, 1.05])

    fig.tight_layout()
    path = os.path.join(out_dir, f'hifi_pd_vs_doppler_N{n_sc}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def _plot_roc(roc_data, n_sc, roc_snr, roc_vel, out_dir):
    """
    绘制各方法的 ROC 曲线对比图，标注 AUC 值。

    参数
    ----------
    roc_data : dict
        _run_scan_roc 的返回结果。
    n_sc : int
        子载波数量。
    roc_snr : float
        ROC 对应的 SNR。
    roc_vel : float
        ROC 对应的目标速度。
    out_dir : str
        输出目录路径。

    返回
    -------
    None
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    for method, data in roc_data.items():
        color, _, _ = METHOD_STYLE[method]
        ax.plot(data['pfa'], data['pd'], color=color, linewidth=2,
                label=f"{METHOD_LABELS[method]} (AUC={data['auc']:.4f})")
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax.set_xscale('log')
    ax.set_xlabel('Pfa')
    ax.set_ylabel('Pd')
    ax.set_title(f'ROC Curves (N={n_sc}, SNR={roc_snr} dB, v={roc_vel} m/s, 16QAM)')
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, f'hifi_roc_N{n_sc}.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def _write_csv(all_snr, all_vel, all_roc, out_dir, n_trials):
    """
    将所有实验结果汇总写入单个 CSV 文件。

    包含 Pd vs SNR、Pd vs 速度（含 Clopper-Pearson CI 上下界）及 ROC AUC 数据。

    参数
    ----------
    all_snr : dict
        Pd vs SNR 结果，键为 n_sc，值为 _run_scan_snr 返回的字典。
    all_vel : dict
        Pd vs 速度结果，键为 n_sc，值为 _run_scan_velocity 返回的字典。
    all_roc : dict
        ROC 结果，键为 n_sc，值为 _run_scan_roc 返回的字典。
    out_dir : str
        输出目录路径。
    n_trials : int
        MC 试验次数，写入 CSV 以便记录。

    返回
    -------
    None
    """
    csv_path = os.path.join(out_dir, 'hifi_results.csv')
    with open(csv_path, 'w', newline='') as f:
        f.write('experiment,n_sc,method,pfa,param,pd,pd_lower,pd_upper,n_trials\n')

        for n_sc, results in all_snr.items():
            for method, r in results.items():
                for pfa in r['pd']:
                    snr_arr = r['snr']
                    pd_arr = r['pd'][pfa]
                    ci_arr = r['ci'][pfa]
                    for s, p, (lo, hi) in zip(snr_arr, pd_arr, ci_arr):
                        f.write(f'pd_vs_snr,{n_sc},{method},{pfa},{s},{p},{lo},{hi},{n_trials}\n')

        for n_sc, results in all_vel.items():
            for method, r in results.items():
                for pfa in r['pd']:
                    vel_arr = r['vel']
                    pd_arr = r['pd'][pfa]
                    ci_arr = r['ci'][pfa]
                    for v, p, (lo, hi) in zip(vel_arr, pd_arr, ci_arr):
                        f.write(f'pd_vs_vel,{n_sc},{method},{pfa},{v},{p},{lo},{hi},{n_trials}\n')

        for n_sc, roc_data in all_roc.items():
            for method, data in roc_data.items():
                f.write(f'roc_auc,{n_sc},{method},N/A,N/A,{data["auc"]},0,0,{n_trials}\n')

    print(f"Saved: {csv_path}")


def run_hifi_experiment(quick=False, n_sc_list=None, n_trials=None,
                        pfa_levels=None, snr_grid=None, vel_grid=None):
    """
    HiFi 实验主入口：遍历多 n_sc 值，运行 Pd vs SNR、Pd vs 速度、ROC 三项扫描。

    功能简述
    ----------
    对每个 n_sc 构建配置，执行三个维度的 MC 扫描：
      1. 静态目标 Pd vs SNR（多 Pfa 等级，含 Clopper-Pearson CI）
      2. 固定 SNR 下 Pd vs 速度（多 Pfa 等级，含 CI）
      3. 固定 SNR/速度下 ROC 曲线与 AUC
    输出图表和汇总 CSV。

    参数
    ----------
    quick : bool
        若为 True，使用缩减的网格和试验次数进行快速冒烟测试。
    n_sc_list : list[int] or None
        子载波数量列表，默认 [1024, 2048]。
    n_trials : int or None
        每点 MC 试验次数，默认 2000（quick 模式 200）。
    pfa_levels : list[float] or None
        Pfa 目标等级列表，默认 [1e-2, 1e-3, 1e-4]。
    snr_grid : list[float] or None
        SNR 扫描点，单位 dB，默认 [-10, -5, 0, 5, 10, 15, 20]。
    vel_grid : list[float] or None
        速度扫描点，单位 m/s，默认 [0, 20, 40, 60, 80, 100, 120]。

    返回
    -------
    dict
        包含键 'all_snr', 'all_vel', 'all_roc'，每个为 dict[n_sc] -> 对应扫描结果。
    """
    if n_sc_list is None:
        n_sc_list = [1024, 2048]
    if pfa_levels is None:
        pfa_levels = [1e-2, 1e-3, 1e-4]
    if snr_grid is None:
        snr_grid = [-10, -5, 0, 5, 10, 15, 20]
    if vel_grid is None:
        vel_grid = [0, 20, 40, 60, 80, 100, 120]

    if quick:
        n_trials = n_trials or 200
        snr_grid = snr_grid[:4]
        vel_grid = vel_grid[:3]
        pfa_levels = [1e-2]
        n_sc_list = n_sc_list[:1]
    else:
        n_trials = n_trials or 2000

    methods = ['ofdm', 'afdm', 'afdm_dsp', 'rss']
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    # ---- Static target for Pd vs SNR ----
    all_snr = {}
    all_vel = {}
    all_roc = {}

    for n_sc in n_sc_list:
        cfg = _build_method_cfg(n_sc)
        # quick 模式下可跳过 RSS 以加速
        methods_effective = [m for m in methods
                             if not (m == 'rss' and quick)]

        delay_static, doppler_norm_static = target_delay_doppler(
            300, 0, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
        doppler_hz_static = doppler_norm_static * cfg['scs_hz']
        target_static = dict(delay_samples=delay_static,
                             doppler_hz=doppler_hz_static, gain=1.0)

        # ---- Pd vs SNR ----
        print(f"\n{'='*60}")
        print(f"N_sc={n_sc} | Pd vs SNR (static target)")
        print(f"{'='*60}")
        snr_results = _run_scan_snr(cfg, target_static, snr_grid,
                                    methods_effective, n_trials, pfa_levels, seed=42)
        all_snr[n_sc] = snr_results
        _plot_pd_vs_snr(snr_results, n_sc, pfa_levels, out_dir)

        # ---- Pd vs Velocity ----
        fixed_snr = 10
        print(f"\nN_sc={n_sc} | Pd vs Velocity (SNR={fixed_snr} dB)")
        print(f"{'='*60}")
        vel_results = _run_scan_velocity(cfg, fixed_snr, vel_grid,
                                         methods_effective, n_trials, pfa_levels, seed=42)
        all_vel[n_sc] = vel_results
        _plot_pd_vs_velocity(vel_results, n_sc, fixed_snr, pfa_levels, out_dir)

        # ---- ROC ----
        roc_snr = 5
        roc_vel = 40
        print(f"\nN_sc={n_sc} | ROC (SNR={roc_snr} dB, v={roc_vel} m/s)")
        print(f"{'='*60}")
        roc_results = _run_scan_roc(cfg, roc_snr, roc_vel,
                                    methods_effective, n_trials, seed=42)
        all_roc[n_sc] = roc_results
        _plot_roc(roc_results, n_sc, roc_snr, roc_vel, out_dir)

        # Print summary table
        print(f"\n{'Method':<12} {'Pfa':<10} {'Pd@SNR=10dB':<14} "
              f"{'Pd@SNR=20dB':<14} {'ROC AUC':<10}")
        print("-" * 60)
        for method in methods_effective:
            r_snr = snr_results[method]
            r_roc = roc_results[method]
            for pfa in pfa_levels:
                pd10_idx = np.searchsorted(snr_grid, 10)
                pd20_idx = np.searchsorted(snr_grid, 20)
                if pd10_idx < len(snr_grid):
                    pd10 = r_snr['pd'][pfa][pd10_idx]
                else:
                    pd10 = float('nan')
                if pd20_idx < len(snr_grid):
                    pd20 = r_snr['pd'][pfa][pd20_idx]
                else:
                    pd20 = float('nan')
                print(f"{METHOD_LABELS[method]:<12} {pfa:<10.0e} {pd10:<14.4f} "
                      f"{pd20:<14.4f} {r_roc['auc']:<10.4f}")

    # ---- Consolidated CSV ----
    _write_csv(all_snr, all_vel, all_roc, out_dir, n_trials)

    return dict(all_snr=all_snr, all_vel=all_vel, all_roc=all_roc)


def main(argv=None):
    """
    解析命令行参数（--quick, --n-sc, --trials, --pfa, --snr, --vel）并运行 HiFi 实验。

    参数
    ----------
    argv : list[str] or None
        命令行参数列表，None 时使用 sys.argv。

    返回
    -------
    int
        退出码，0 表示成功。
    """
    import argparse
    parser = argparse.ArgumentParser(
        description='HiFi OFDM vs AFDM target detection comparison')
    parser.add_argument('--quick', action='store_true',
                        help='Quick smoke-test mode')
    parser.add_argument('--n-sc', type=int, nargs='+', default=None,
                        help='Subcarrier counts (default: 1024 2048)')
    parser.add_argument('--trials', type=int, default=None,
                        help='MC trials per point (default: 2000)')
    parser.add_argument('--pfa', type=float, nargs='+', default=None,
                        help='Pfa levels (default: 1e-2 1e-3 1e-4)')
    parser.add_argument('--snr', type=float, nargs='+', default=None,
                        help='SNR grid in dB')
    parser.add_argument('--vel', type=float, nargs='+', default=None,
                        help='Velocity grid in m/s')
    args = parser.parse_args(argv)

    print("P10-Janus-v1: HiFi OFDM vs AFDM Target Detection Comparison")
    print("=" * 60)
    print(f"Mode: {'quick' if args.quick else 'full'}")
    print(f"N_sc: {args.n_sc if args.n_sc else [1024, 2048]}")
    print(f"Trials: {args.trials or 2000}")
    print(f"Constellation: 16QAM")
    print()

    run_hifi_experiment(
        quick=args.quick,
        n_sc_list=args.n_sc,
        n_trials=args.trials,
        pfa_levels=args.pfa,
        snr_grid=args.snr,
        vel_grid=args.vel,
    )
    print("\nExperiment complete.")
    return 0


if __name__ == '__main__':
    main()
