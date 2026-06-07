"""P10-Janus-v1: 目标参数估计性能对比实验。

在 SISO 模型下评估各检测方法的参数估计精度，
对比 Pd、Pfa、RMSE（距离/速度）与 CRB 下界。

实验:
  1. RMSE vs SNR — 距离和速度估计精度随 SNR 变化
  2. Pd + RMSE 联合报告 — 检测与估计指标一张表
  3. CRB 对比 — 实际 RMSE 与理论下界的差距分析

输出文件 (outputs/sensing/):
  - param_rmse_vs_snr.png
  - param_estimation_results.csv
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
from detection_metrics import pd_at_pfa, clopper_pearson_ci
from estimation_metrics import rmse, full_metrics_summary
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
N_TRIALS = 1000
SNR_RANGE = np.arange(-15, 21, 5)


def compute_target(range_m, velocity_mps, cfg):
    """构造目标参数字典。"""
    ds, dn = target_delay_doppler(
        range_m, velocity_mps, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz'])
    doppler_hz = dn * cfg['scs_hz']
    return dict(delay_samples=ds, doppler_hz=doppler_hz, gain=1.0)


def run_rmse_vs_snr(cfg, methods, snr_vals, range_m, velocity_mps, out_dir):
    """实验 1: RMSE vs SNR 扫描。

    固定目标参数，扫描 SNR，输出各方法的距离/速度 RMSE
    及对应 CRB 理论下界。
    """
    print("=" * 60)
    print(f"实验 1: RMSE vs SNR (range={range_m}m, velocity={velocity_mps}m/s)")
    print("=" * 60)

    c1, c2 = afdm_chirp_params(cfg['n_sc'], max_doppler=200.0, doppler_guard=20.0)
    run_cfg = cfg.copy()
    run_cfg['c1'] = c1
    run_cfg['c2'] = c2

    target = compute_target(range_m, velocity_mps, run_cfg)
    range_true_km = delay_to_range_km(target['delay_samples'], cfg['fs_hz'])
    vel_true_mps = doppler_to_velocity_mps(
        target['doppler_hz'], cfg['fc_hz'])

    print(f"Ground truth: range={range_true_km:.4f} km, velocity={vel_true_mps:.2f} m/s")

    results = {m: {'snr': [], 'pd': [], 'range_rmse': [], 'vel_rmse': []}
               for m in methods}

    crb_range_vals = []
    crb_vel_vals = []

    for snr_db in snr_vals:
        crb_r = crb_range_km(snr_db, cfg['n_sc'], cfg['fs_hz'])
        crb_v = crb_velocity_mps(snr_db, cfg['n_sc'], cfg['scs_hz'], cfg['fc_hz'])
        crb_range_vals.append(crb_r)
        crb_vel_vals.append(crb_v)

        print(f"\n  SNR={snr_db:+3d} dB | CRB range={crb_r:.6f} km, CRB vel={crb_v:.4f} m/s")

        for method in methods:
            mc = run_detection_mc(method, snr_db, target, N_TRIALS, run_cfg, seed=42)
            pd = pd_at_pfa(mc['stat_h0'], mc['stat_h1'], P_FA)
            r_rmse = rmse(mc['range_est_h1'], range_true_km)
            v_rmse = rmse(mc['velocity_est_h1'], vel_true_mps)

            results[method]['snr'].append(snr_db)
            results[method]['pd'].append(pd)
            results[method]['range_rmse'].append(r_rmse)
            results[method]['vel_rmse'].append(v_rmse)

            r_str = f"{r_rmse:.6f}" if not np.isnan(r_rmse) else "N/A"
            v_str = f"{v_rmse:.4f}" if not np.isnan(v_rmse) else "N/A"
            print(f"    {method:<12} Pd={pd:.4f}  R-RMSE={r_str}  V-RMSE={v_str}")

    # ---- 绘图: 距离 RMSE vs SNR ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    colors = {'ofdm': 'C0', 'afdm': 'C1', 'afdm_dsp': 'C2', 'daft_glrt': 'C3'}
    markers = {'ofdm': 'o', 'afdm': 's', 'afdm_dsp': '^', 'daft_glrt': 'D'}
    labels = {'ofdm': 'OFDM-DSP', 'afdm': 'AFDM DAFT-Peak',
              'afdm_dsp': 'AFDM-DSP', 'daft_glrt': 'DAFT-GLRT'}

    for method in methods:
        ax1.semilogy(results[method]['snr'], results[method]['range_rmse'],
                     color=colors.get(method, 'gray'),
                     marker=markers.get(method, 'o'),
                     label=labels.get(method, method), linewidth=2, markersize=6)
    ax1.semilogy(snr_vals, crb_range_vals, 'k--', linewidth=1.5, label='CRB')
    ax1.set_xlabel('SNR (dB)')
    ax1.set_ylabel('Range RMSE (km)')
    ax1.set_title(f'Range RMSE vs SNR (Pfa={P_FA})')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    for method in methods:
        vel_data = results[method]['vel_rmse']
        valid = ~np.isnan(vel_data)
        if np.any(valid):
            ax2.semilogy(np.array(results[method]['snr'])[valid],
                         np.array(vel_data)[valid],
                         color=colors.get(method, 'gray'),
                         marker=markers.get(method, 'o'),
                         label=labels.get(method, method), linewidth=2, markersize=6)
    ax2.semilogy(snr_vals, crb_vel_vals, 'k--', linewidth=1.5, label='CRB')
    ax2.set_xlabel('SNR (dB)')
    ax2.set_ylabel('Velocity RMSE (m/s)')
    ax2.set_title(f'Velocity RMSE vs SNR (Pfa={P_FA})')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'param_rmse_vs_snr.png'), dpi=150)
    plt.close(fig)
    print(f"\nSaved: {out_dir}/param_rmse_vs_snr.png")

    return results, crb_range_vals, crb_vel_vals


def run_joint_metrics_table(cfg, methods, snr_db, range_m, velocity_mps, out_dir):
    """实验 2: 单 SNR 点的联合指标表。

    Pd, Pfa, Range RMSE, Range CRB, Velocity RMSE, Velocity CRB 一张表汇总。
    """
    print()
    print("=" * 60)
    print(f"实验 2: 联合检测+估计指标 (SNR={snr_db} dB)")
    print("=" * 60)

    c1, c2 = afdm_chirp_params(cfg['n_sc'], max_doppler=200.0, doppler_guard=20.0)
    run_cfg = cfg.copy()
    run_cfg['c1'] = c1
    run_cfg['c2'] = c2

    target = compute_target(range_m, velocity_mps, run_cfg)
    range_true_km = delay_to_range_km(target['delay_samples'], cfg['fs_hz'])
    vel_true_mps = doppler_to_velocity_mps(
        target['doppler_hz'], cfg['fc_hz'])

    crb_r = crb_range_km(snr_db, cfg['n_sc'], cfg['fs_hz'])
    crb_v = crb_velocity_mps(snr_db, cfg['n_sc'], cfg['scs_hz'], cfg['fc_hz'])

    print(f"Target: range={range_m} m ({range_true_km:.4f} km), "
          f"velocity={velocity_mps} m/s ({vel_true_mps:.2f} m/s)")
    print(f"CRB: range={crb_r:.6f} km RMS, velocity={crb_v:.4f} m/s RMS")
    print()

    header = (f"{'Method':<14} {'Pd':<8} {'Pfa_act':<10} "
              f"{'R-RMSE(km)':<14} {'R-CRB(km)':<12} "
              f"{'V-RMSE(m/s)':<14} {'V-CRB(m/s)':<14}")
    print(header)
    print("-" * len(header))

    for method in methods:
        mc = run_detection_mc(method, snr_db, target, N_TRIALS, run_cfg, seed=42)
        summary = full_metrics_summary(
            mc['stat_h0'], mc['stat_h1'], P_FA,
            mc['range_est_h1'], mc['velocity_est_h1'],
            range_true_km, vel_true_mps, crb_r, crb_v)

        r_rmse_str = f"{summary['range_rmse_km']:.6f}" if not np.isnan(summary['range_rmse_km']) else "N/A"
        v_rmse_str = f"{summary['velocity_rmse_mps']:.4f}" if not np.isnan(summary['velocity_rmse_mps']) else "N/A"

        print(f"{method:<14} {summary['pd']:<8.4f} {summary['pfa_actual']:<10.4f} "
              f"{r_rmse_str:<14} {summary['range_crb_km']:<12.6f} "
              f"{v_rmse_str:<14} {summary['velocity_crb_mps']:<12.4f}")


def save_results_csv(all_results, methods, snr_vals, out_dir):
    """保存所有实验结果到 CSV。"""
    import csv
    csv_path = os.path.join(out_dir, 'param_estimation_results.csv')
    rows = []

    for method in methods:
        r = all_results[method]
        for i, snr in enumerate(snr_vals):
            rows.append({
                'method': method,
                'snr_db': f'{snr:.0f}',
                'pd': f'{r["pd"][i]:.6f}',
                'range_rmse_km': f'{r["range_rmse"][i]:.6f}',
                'velocity_rmse_mps': f'{r["vel_rmse"][i]:.6f}',
            })

    if rows:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {csv_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(
        description='AFDM 参数估计性能对比实验')
    parser.add_argument('--quick', action='store_true',
                        help='Quick mode: fewer trials and SNR points')
    parser.add_argument('--mc', type=int, default=None,
                        help='Override MC trials')
    parser.add_argument('--pfa', type=float, default=1e-2,
                        help='Target Pfa')
    parser.add_argument('--snr', type=float, default=None,
                        help='Single SNR for joint metrics table')
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    if args.mc:
        N_TRIALS = args.mc
    if args.pfa:
        P_FA = args.pfa

    methods = ['ofdm', 'afdm', 'afdm_dsp', 'daft_glrt']

    print("P10-Janus-v1: 参数估计性能对比实验")
    print(f"  配置: N={CFG['n_sc']}, fc={CFG['fc_hz']/1e9:.1f} GHz, "
          f"SCS={CFG['scs_hz']/1e3:.0f} kHz")
    print(f"  n_trials={N_TRIALS}, Pfa={P_FA}")
    print()

    # 目标: 300m, 60 m/s (归一化多普勒 ≈ 0.093 @ 3.5GHz, 15kHz SCS)
    target_range_m = 300
    target_vel_mps = 60

    snr_vals = np.arange(-15, 21, 5) if not args.quick else np.array([-10, 0, 10])

    # 实验 1: RMSE vs SNR
    all_results, crb_r, crb_v = run_rmse_vs_snr(
        CFG, methods, snr_vals, target_range_m, target_vel_mps, out_dir)

    # 实验 2: 联合指标表 (默认 SNR=0 dB)
    joint_snr = args.snr if args.snr is not None else 0
    run_joint_metrics_table(
        CFG, methods, joint_snr, target_range_m, target_vel_mps, out_dir)

    # 保存 CSV
    save_results_csv(all_results, methods, snr_vals, out_dir)

    print()
    print("参数估计实验完成。")
