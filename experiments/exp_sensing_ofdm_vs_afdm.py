"""
P10-Janus-v1 Task 9: OFDM vs AFDM vs RSS 目标检测对比主实验。

生成三组基准视图：
  1. Pd vs SNR（静态目标）—— 检测性能随噪声的退化。
  2. Pd vs 目标速度（固定 SNR）—— 不同波形对多普勒的处理能力差异。
  3. ROC 曲线（固定 SNR、中等速度）—— 完整的检测权衡曲线。

输出文件（写入 outputs/sensing/）：
  - pd_vs_snr.png
  - pd_vs_doppler.png
  - roc_compare.png
  - sensing_results.csv
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sensing_mc import run_detection_mc, DEFAULT_CFG
from detection_metrics import pd_at_pfa, roc_curve, roc_auc
from radar_channel import target_delay_doppler
from afdm_waveform import afdm_chirp_params


def run_experiment(quick=False):
    """
    运行 OFDM vs AFDM vs RSS 目标检测对比主实验。

    功能简述
    ----------
    在静态目标和不同速度目标上分别扫描 SNR 与速度，生成 Pd 曲线与 ROC 曲线，
    并输出图表和 CSV 结果文件。

    参数
    ----------
    quick : bool
        若为 True，使用较少的试验次数和扫描点进行快速冒烟测试。

    返回
    -------
    dict
        包含以下键的字典：
        - pd_vs_snr : dict[str, (ndarray, ndarray)]，各方法 SNR 扫描 (snr_vals, pd_vals)。
        - pd_vs_doppler : dict[str, (ndarray, ndarray)]，各方法速度扫描 (vel_vals, pd_vals)。
        - roc : dict[str, (ndarray, ndarray)]，各方法 ROC 曲线 (pfa_vals, pd_vals)。
    """
    cfg = DEFAULT_CFG.copy()
    c1, c2 = afdm_chirp_params(cfg['n_sc'], max_doppler=200.0, doppler_guard=20.0)
    cfg['c1'] = c1
    cfg['c2'] = c2

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    p_fa = 1e-2
    methods = ['ofdm', 'afdm', 'rss']

    if quick:
        snr_grid = [0, 10]
        vel_grid = [0, 60]
        n_trials = 50
    else:
        snr_grid = [-10, -5, 0, 5, 10, 15, 20]
        vel_grid = [0, 20, 40, 60, 80, 100, 120]
        n_trials = 500

    # ----------------------------------------------------------------
    # 1. Pd vs SNR（静态目标）
    # 固定距离 300m / 速度 0 m/s，在 SNR 网格上扫描各方法的检测概率
    # ----------------------------------------------------------------
    print("=== Pd vs SNR (static target) ===")

    delay_samples_static, doppler_norm_static = target_delay_doppler(
        300, 0, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
    doppler_hz_static = doppler_norm_static * cfg['scs_hz']
    target_static = dict(delay_samples=delay_samples_static, doppler_hz=doppler_hz_static, gain=1.0)

    pd_vs_snr = {m: ([], []) for m in methods}

    # 双层循环：SNR 外层、方法内层，逐点运行 MC 仿真并计算 Pd
    for snr in snr_grid:
        for method in methods:
            result = run_detection_mc(method, snr, target_static, n_trials, cfg, seed=42)
            pd = pd_at_pfa(result['stat_h0'], result['stat_h1'], p_fa)
            pd_vs_snr[method][0].append(snr)
            pd_vs_snr[method][1].append(pd)
            print(f"  SNR={snr:3d} dB  {method:<6s}  Pd={pd:.4f}")

    # 转换为 numpy 数组以便后续绘图
    for m in methods:
        pd_vs_snr[m] = (np.array(pd_vs_snr[m][0]), np.array(pd_vs_snr[m][1]))

    # Plot Pd vs SNR
    fig, ax = plt.subplots(figsize=(8, 5))
    style = [('ofdm', 'OFDM', 'blue', 'o'),
             ('afdm', 'AFDM', 'red', 's'),
             ('rss', 'RSS', 'gray', '^')]
    for method, label, color, marker in style:
        snr_vals, pd_vals = pd_vs_snr[method]
        ax.plot(snr_vals, pd_vals, color=color, marker=marker, linewidth=2, label=label)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Pd @ Pfa=1e-2')
    ax.set_title('Detection Probability vs SNR (static target)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.05, 1.05])
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'pd_vs_snr.png'), dpi=150)
    plt.close(fig)
    print("Saved: pd_vs_snr.png")

    # ----------------------------------------------------------------
    # 2. Pd vs 目标速度（固定 SNR=10 dB）
    # 在速度网格上扫描，考察各波形对多普勒频移的鲁棒性
    # ----------------------------------------------------------------
    fixed_snr = 10
    print(f"\n=== Pd vs Doppler (SNR={fixed_snr} dB) ===")

    pd_vs_doppler = {m: ([], []) for m in methods}

    # 双层循环：速度外层、方法内层，逐点运行 MC 仿真
    for vel in vel_grid:
        delay_samples, doppler_norm = target_delay_doppler(
            300, vel, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
        doppler_hz = doppler_norm * cfg['scs_hz']
        target = dict(delay_samples=delay_samples, doppler_hz=doppler_hz, gain=1.0)

        for method in methods:
            result = run_detection_mc(method, fixed_snr, target, n_trials, cfg, seed=42)
            pd = pd_at_pfa(result['stat_h0'], result['stat_h1'], p_fa)
            pd_vs_doppler[method][0].append(vel)
            pd_vs_doppler[method][1].append(pd)
            print(f"  Velocity={vel:3d} m/s  {method:<6s}  Pd={pd:.4f}")

    for m in methods:
        pd_vs_doppler[m] = (np.array(pd_vs_doppler[m][0]), np.array(pd_vs_doppler[m][1]))

    # Plot Pd vs Doppler
    fig, ax = plt.subplots(figsize=(8, 5))
    for method, label, color, marker in style:
        vel_vals, pd_vals = pd_vs_doppler[method]
        ax.plot(vel_vals, pd_vals, color=color, marker=marker, linewidth=2, label=label)
    ax.set_xlabel('Target Velocity (m/s)')
    ax.set_ylabel(f'Pd @ Pfa=1e-2 (SNR={fixed_snr} dB)')
    ax.set_title('Detection Probability vs Target Velocity')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.05, 1.05])
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'pd_vs_doppler.png'), dpi=150)
    plt.close(fig)
    print("Saved: pd_vs_doppler.png")

    # ----------------------------------------------------------------
    # 3. ROC 曲线（固定 SNR=5 dB，中等速度 40 m/s）
    # 在对数均匀 Pfa 网格上生成各方法的完整 ROC 曲线并计算 AUC
    # ----------------------------------------------------------------
    roc_snr = 5
    roc_vel = 40
    print(f"\n=== ROC Curves (SNR={roc_snr} dB, velocity={roc_vel} m/s) ===")

    delay_samples_roc, doppler_norm_roc = target_delay_doppler(
        300, roc_vel, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
    doppler_hz_roc = doppler_norm_roc * cfg['scs_hz']
    target_roc = dict(delay_samples=delay_samples_roc, doppler_hz=doppler_hz_roc, gain=1.0)

    roc_data = {}
    for method in methods:
        result = run_detection_mc(method, roc_snr, target_roc, n_trials, cfg, seed=123)
        # roc_curve 在对数均匀 Pfa 网格上计算 Pd；roc_auc 用梯形积分求 AUC
        pfa, pd = roc_curve(result['stat_h0'], result['stat_h1'])
        auc = roc_auc(result['stat_h0'], result['stat_h1'])
        roc_data[method] = (pfa, pd)
        print(f"  {method:<6s}  AUC={auc:.4f}")

    # Plot ROC
    fig, ax = plt.subplots(figsize=(7, 6))
    roc_style = [('ofdm', 'OFDM', 'blue'),
                 ('afdm', 'AFDM', 'red'),
                 ('rss', 'RSS', 'gray')]
    for method, label, color in roc_style:
        pfa, pd = roc_data[method]
        ax.plot(pfa, pd, color=color, linewidth=2, label=label)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax.set_xscale('log')
    ax.set_xlabel('Pfa')
    ax.set_ylabel('Pd')
    ax.set_title(f'ROC Curves (SNR={roc_snr} dB, v={roc_vel} m/s)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'roc_compare.png'), dpi=150)
    plt.close(fig)
    print("Saved: roc_compare.png")

    # ----------------------------------------------------------------
    # 4. 保存 CSV 汇总结果
    # ----------------------------------------------------------------
    csv_path = os.path.join(out_dir, 'sensing_results.csv')
    with open(csv_path, 'w') as f:
        f.write("experiment,method,param,pd\n")
        for method in methods:
            snr_vals, pd_vals = pd_vs_snr[method]
            for s, p in zip(snr_vals, pd_vals):
                f.write(f"pd_vs_snr,{method},{s},{p}\n")
        for method in methods:
            vel_vals, pd_vals = pd_vs_doppler[method]
            for v, p in zip(vel_vals, pd_vals):
                f.write(f"pd_vs_doppler,{method},{v},{p}\n")
    print("Saved: sensing_results.csv")

    return dict(
        pd_vs_snr=pd_vs_snr,
        pd_vs_doppler=pd_vs_doppler,
        roc=roc_data,
    )


def main(argv=None):
    """
    解析命令行参数（--quick, --mc, --pfa）并运行实验。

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
    parser = argparse.ArgumentParser(description='OFDM vs AFDM target detection comparison')
    parser.add_argument('--quick', action='store_true', help='Quick mode: fewer trials and scan points')
    parser.add_argument('--mc', type=int, default=None, help='Override number of MC trials')
    parser.add_argument('--pfa', type=float, default=1e-2, help='Target Pfa')
    args = parser.parse_args(argv)

    print("P10-Janus-v1: OFDM vs AFDM vs RSS Target Detection Comparison")
    print("=" * 60)
    print(f"Mode: {'quick' if args.quick else 'full'}")
    print()

    result = run_experiment(quick=args.quick)
    print("\nExperiment complete.")
    return 0


if __name__ == '__main__':
    main()
