"""P10-Janus-v1: 高精度参数估计 RMSE vs CRB 对比实验。

对比 AFDM 基线估计器与两种创新高精度估计方法在分数延迟信道下的
距离和速度估计 RMSE, 评估其逼近 CRB 下界的能力。

方法:
  - afdm_baseline:   AFDMEstimator 在理想化整数延迟信道上的性能 (上界参考)
  - afdm_realistic:  AFDMEstimator 在真实分数延迟信道上的性能 (暴露整数网格限制)
  - afdm_hifi_2dquad: HifiAFDMEstimator (daft_2d_quadratic) — DAFT 域 2D 二次插值
  - afdm_hifi_phase:  HifiAFDMEstimator (fft_phase_slope) — FFT 相位斜率 + 补偿相位平均

输出文件 (outputs/sensing/):
  - hifi_estimation_rmse_vs_snr.png
  - hifi_estimation_results.csv
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sensing_mc import run_detection_mc

from afdm_waveform import afdm_chirp_params
from radar_channel import target_delay_doppler
from estimation_metrics import rmse, bias
from parameter_estimation import (
    delay_to_range_km, doppler_to_velocity_mps,
    crb_range_km, crb_velocity_mps,
)

CFG = dict(
    n_sc=512,
    cp_len=32,
    cpp_len=32,
    fs_hz=7.68e6,
    scs_hz=15e3,
    fc_hz=3.5e9,
    constellation='16qam',
    step_a=0.02,
    guard_half=5,
)

P_FA = 1e-2
DEFAULT_N_TRIALS = 500
DEFAULT_SNR_RANGE = np.arange(-15, 26, 5)


def compute_target(range_m, velocity_mps, cfg):
    """构造目标参数字典, 含物理距离与速度对应的分数延迟/多普勒。"""
    ds, dn = target_delay_doppler(
        range_m, velocity_mps, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
    doppler_hz = dn * cfg['scs_hz']
    return dict(delay_samples=ds, doppler_hz=doppler_hz, gain=1.0)


def run_rmse_scan(methods, snr_vals, range_m, velocity_mps, cfg,
                  n_trials, out_dir, seed=42):
    """对所有方法在所有 SNR 点上运行参数估计 MC, 计算 RMSE 与偏差。

    参数
    ----------
    methods : list[str]
        方法名列表。
    snr_vals : ndarray
        SNR 扫描点 (dB)。
    range_m, velocity_mps : float
        目标物理参数。
    cfg : dict
        系统配置。
    n_trials : int
        每点 MC 试验次数。
    out_dir : str
        输出目录。
    seed : int
        随机种子。

    返回
    -------
    dict[method] -> dict, 含 snr, range_rmse, vel_rmse, range_bias, vel_bias 数组。
    """
    c1, c2 = afdm_chirp_params(cfg['n_sc'], max_doppler=200.0, doppler_guard=20.0)
    run_cfg = cfg.copy()
    run_cfg['c1'] = c1
    run_cfg['c2'] = c2

    target = compute_target(range_m, velocity_mps, run_cfg)
    range_true_km = delay_to_range_km(target['delay_samples'], cfg['fs_hz'])
    vel_true_mps = doppler_to_velocity_mps(target['doppler_hz'], cfg['fc_hz'])

    print(f"Ground truth: range={range_m} m ({range_true_km:.6f} km), "
          f"velocity={velocity_mps} m/s ({vel_true_mps:.4f} m/s)")
    print(f"Fractional delay={target['delay_samples']:.4f} samples, "
          f"normalized Doppler={target['doppler_hz']/cfg['scs_hz']:.4f}")
    print()

    results = {}
    for m in methods:
        results[m] = {
            'snr': [], 'range_rmse': [], 'vel_rmse': [],
            'range_bias': [], 'vel_bias': [],
        }

    crb_r_vals = np.array([crb_range_km(s, cfg['n_sc'], cfg['fs_hz'])
                           for s in snr_vals])
    crb_v_vals = np.array([crb_velocity_mps(s, cfg['n_sc'], cfg['scs_hz'], cfg['fc_hz'])
                           for s in snr_vals])

    for snr_db in snr_vals:
        crb_r = crb_range_km(snr_db, cfg['n_sc'], cfg['fs_hz'])
        crb_v = crb_velocity_mps(snr_db, cfg['n_sc'], cfg['scs_hz'], cfg['fc_hz'])
        print(f"SNR={snr_db:+3d} dB | CRB: range={crb_r:.6f} km, vel={crb_v:.4f} m/s")

        for method in methods:
            mc = run_detection_mc(method, snr_db, target, n_trials, run_cfg, seed=seed)

            r_rmse = rmse(mc['range_est_h1'], range_true_km)
            v_rmse = rmse(mc['velocity_est_h1'], vel_true_mps)
            r_bias = bias(mc['range_est_h1'], range_true_km)
            v_bias = bias(mc['velocity_est_h1'], vel_true_mps)

            results[method]['snr'].append(snr_db)
            results[method]['range_rmse'].append(r_rmse)
            results[method]['vel_rmse'].append(v_rmse)
            results[method]['range_bias'].append(r_bias)
            results[method]['vel_bias'].append(v_bias)

            r_str = f"{r_rmse:.6f}" if not np.isnan(r_rmse) else "N/A"
            v_str = f"{v_rmse:.4f}" if not np.isnan(v_rmse) else "N/A"
            rb_str = f"{r_bias:+.6f}" if not np.isnan(r_bias) else "N/A"
            vb_str = f"{v_bias:+.4f}" if not np.isnan(v_bias) else "N/A"
            print(f"  {method:<20} R-RMSE={r_str} (bias={rb_str})  "
                  f"V-RMSE={v_str} (bias={vb_str})")

        print()

    # 转换为 ndarray
    for m in methods:
        for k in ['snr', 'range_rmse', 'vel_rmse', 'range_bias', 'vel_bias']:
            results[m][k] = np.array(results[m][k], dtype=float)

    return results, crb_r_vals, crb_v_vals, range_true_km, vel_true_mps


def plot_rmse_vs_snr(results, snr_vals, crb_r, crb_v, out_dir):
    """绘制四面板图: 距离 RMSE、距离偏差、速度 RMSE、速度偏差 vs SNR。

    面板布局: 2x2
      (0,0) 距离 RMSE (log)  (0,1) 距离偏差
      (1,0) 速度 RMSE (log)  (1,1) 速度偏差
    """
    method_labels = {
        'afdm_baseline':    'AFDM Baseline (idealized)',
        'afdm_realistic':   'AFDM Baseline (realistic)',
        'afdm_hifi_2dquad': 'AFDM HiFi (DAFT 2D Quad)',
        'afdm_hifi_phase':  'AFDM HiFi (Phase Refined)',
    }
    method_colors = {
        'afdm_baseline':    '#7f7f7f',
        'afdm_realistic':   '#d62728',
        'afdm_hifi_2dquad': '#2ca02c',
        'afdm_hifi_phase':  '#1f77b4',
    }
    method_markers = {
        'afdm_baseline':    's',
        'afdm_realistic':   'o',
        'afdm_hifi_2dquad': '^',
        'afdm_hifi_phase':  'D',
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # (0,0) 距离 RMSE
    ax = axes[0, 0]
    for method, r in results.items():
        valid = ~np.isnan(r['range_rmse'])
        if np.any(valid):
            ax.semilogy(r['snr'][valid], r['range_rmse'][valid],
                       color=method_colors.get(method, 'gray'),
                       marker=method_markers.get(method, 'o'),
                       label=method_labels.get(method, method),
                       linewidth=2, markersize=6)
    ax.semilogy(snr_vals, crb_r, 'k--', linewidth=1.5, label='CRB')
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Range RMSE (km)')
    ax.set_title('Range RMSE vs SNR')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (0,1) 距离偏差
    ax = axes[0, 1]
    for method, r in results.items():
        valid = ~np.isnan(r['range_bias'])
        if np.any(valid):
            ax.plot(r['snr'][valid], np.abs(r['range_bias'][valid]),
                   color=method_colors.get(method, 'gray'),
                   marker=method_markers.get(method, 'o'),
                   label=method_labels.get(method, method),
                   linewidth=2, markersize=6)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('|Range Bias| (km)')
    ax.set_title('Range Bias vs SNR')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (1,0) 速度 RMSE
    ax = axes[1, 0]
    for method, r in results.items():
        valid = ~np.isnan(r['vel_rmse'])
        if np.any(valid):
            ax.semilogy(r['snr'][valid], r['vel_rmse'][valid],
                       color=method_colors.get(method, 'gray'),
                       marker=method_markers.get(method, 'o'),
                       label=method_labels.get(method, method),
                       linewidth=2, markersize=6)
    ax.semilogy(snr_vals, crb_v, 'k--', linewidth=1.5, label='CRB')
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('Velocity RMSE (m/s)')
    ax.set_title('Velocity RMSE vs SNR')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # (1,1) 速度偏差
    ax = axes[1, 1]
    for method, r in results.items():
        valid = ~np.isnan(r['vel_bias'])
        if np.any(valid):
            ax.plot(r['snr'][valid], np.abs(r['vel_bias'][valid]),
                   color=method_colors.get(method, 'gray'),
                   marker=method_markers.get(method, 'o'),
                   label=method_labels.get(method, method),
                   linewidth=2, markersize=6)
    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel('|Velocity Bias| (m/s)')
    ax.set_title('Velocity Bias vs SNR')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    fig.suptitle('AFDM Parameter Estimation: RMSE & Bias vs SNR', fontsize=14)
    fig.tight_layout()
    path = os.path.join(out_dir, 'hifi_estimation_rmse_vs_snr.png')
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved: {path}")


def print_summary_table(results, snr_vals, crb_r, crb_v, range_true_km, vel_true_mps):
    """打印 SNR=0dB 处的汇总对比表。"""
    idx0 = np.searchsorted(snr_vals, 0)
    if idx0 >= len(snr_vals):
        idx0 = len(snr_vals) - 1
    snr_ref = snr_vals[idx0]

    print()
    print(f"=" * 90)
    print(f"汇总: SNR={snr_ref:.0f} dB 处各方法估计精度对比")
    print(f"Ground truth: range={range_true_km:.6f} km, velocity={vel_true_mps:.4f} m/s")
    print(f"=" * 90)

    header = (f"{'Method':<22} {'R-RMSE(km)':<14} {'R-RMSE/CRB':<12} "
              f"{'V-RMSE(m/s)':<14} {'V-RMSE/CRB':<12} "
              f"{'R-Bias(km)':<14} {'V-Bias(m/s)':<14}")
    print(header)
    print("-" * len(header))

    for method, r in results.items():
        if idx0 >= len(r['range_rmse']):
            continue
        rr = r['range_rmse'][idx0]
        vr = r['vel_rmse'][idx0]
        rb = r['range_bias'][idx0]
        vb = r['vel_bias'][idx0]
        cr = crb_r[idx0]
        cv = crb_v[idx0]

        rr_str = f"{rr:.6f}" if not np.isnan(rr) else "N/A"
        vr_str = f"{vr:.4f}" if not np.isnan(vr) else "N/A"
        rb_str = f"{rb:+.6f}" if not np.isnan(rb) else "N/A"
        vb_str = f"{vb:+.4f}" if not np.isnan(vb) else "N/A"

        if not np.isnan(rr) and cr > 1e-15:
            ratio_r = rr / cr
            rr_ratio = f"{ratio_r:.2f}x"
        else:
            rr_ratio = "N/A"

        if not np.isnan(vr) and cv > 1e-15:
            ratio_v = vr / cv
            vr_ratio = f"{ratio_v:.2f}x"
        else:
            vr_ratio = "N/A"

        print(f"{method:<22} {rr_str:<14} {rr_ratio:<12} "
              f"{vr_str:<14} {vr_ratio:<12} "
              f"{rb_str:<14} {vb_str:<14}")


def save_results_csv(results, snr_vals, out_dir):
    """保存所有实验结果到 CSV。"""
    import csv
    csv_path = os.path.join(out_dir, 'hifi_estimation_results.csv')
    rows = []
    for method, r in results.items():
        for i in range(len(r['snr'])):
            rows.append({
                'method': method,
                'snr_db': f"{r['snr'][i]:.0f}",
                'range_rmse_km': f"{r['range_rmse'][i]:.6f}",
                'velocity_rmse_mps': f"{r['vel_rmse'][i]:.6f}",
                'range_bias_km': f"{r['range_bias'][i]:.6f}",
                'velocity_bias_mps': f"{r['vel_bias'][i]:.6f}",
            })

    if rows:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {csv_path}")


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(
        description='AFDM 高精度参数估计 RMSE vs CRB 实验')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: fewer trials and SNR points')
    parser.add_argument('--mc', type=int, default=None,
                        help='Override MC trials per point')
    parser.add_argument('--range', type=float, default=300.0,
                        help='Target range in meters')
    parser.add_argument('--velocity', type=float, default=60.0,
                        help='Target velocity in m/s')
    parser.add_argument('--n-sc', type=int, default=512,
                        help='Number of subcarriers')
    args = parser.parse_args(argv)

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    n_trials = args.mc or (200 if args.quick else DEFAULT_N_TRIALS)
    snr_vals = (np.arange(-10, 21, 10) if args.quick
                else DEFAULT_SNR_RANGE)

    cfg = CFG.copy()
    cfg['n_sc'] = args.n_sc
    cfg['cp_len'] = args.n_sc // 16
    cfg['cpp_len'] = args.n_sc // 16

    # 方法列表: 基线(理想化), 基线(真实), HiFi LS, HiFi Newton
    methods = ['afdm_baseline', 'afdm_realistic',
               'afdm_hifi_2dquad', 'afdm_hifi_phase']

    print("P10-Janus-v1: 高精度参数估计 RMSE vs CRB 对比实验")
    print(f"  配置: N={cfg['n_sc']}, fc={cfg['fc_hz']/1e9:.1f} GHz, "
          f"SCS={cfg['scs_hz']/1e3:.0f} kHz, BW={cfg['fs_hz']/1e6:.0f} MHz")
    print(f"  目标: range={args.range} m, velocity={args.velocity} m/s")
    print(f"  n_trials={n_trials}, SNR range=[{snr_vals[0]}, {snr_vals[-1]}] dB")
    print()

    results, crb_r, crb_v, range_true_km, vel_true_mps = run_rmse_scan(
        methods, snr_vals, args.range, args.velocity, cfg,
        n_trials, out_dir, seed=42)

    plot_rmse_vs_snr(results, snr_vals, crb_r, crb_v, out_dir)

    print_summary_table(results, snr_vals, crb_r, crb_v,
                        range_true_km, vel_true_mps)

    save_results_csv(results, snr_vals, out_dir)

    print()
    print("高精度参数估计实验完成。")
    return 0


if __name__ == '__main__':
    main()
