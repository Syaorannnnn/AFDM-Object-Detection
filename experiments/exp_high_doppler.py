"""高多普勒环境下 GLRT-DAFT 峰值检测性能对比实验。

对比四种方法在分数多普勒 ν ∈ [0, 2] 范围内的检测性能:
  - DAFT-GLRT:  二维 GLRT 匹配滤波（新方法）
  - DAFT-Peak:  简单 DAFT 单 bin 峰值（现有基线）
  - AFDM-DSP:   AFDM 延迟谱检测
  - OFDM-DSP:   OFDM 延迟谱检测

实验:
  1. Pd vs ν: 固定 SNR=0dB，扫描归一化多普勒 ν
  2. Pd vs SNR: 固定高多普勒 ν=1.5
  3. ROC: 固定 SNR=0dB, ν=1.5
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
from detection_metrics import (
    pd_at_pfa, roc_curve, clopper_pearson_ci,
    empirical_threshold
)

# 系统参数（高多普勒优化）
CFG = dict(
    n_sc=512,
    cp_len=32,
    cpp_len=32,
    fs_hz=7.68e6,
    scs_hz=15e3,
    fc_hz=4e9,          # 4 GHz 载频
    constellation='qpsk',
    step_a=0.02,        # GLRT 分数多普勒步长
    guard_half=5,       # GLRT 导频保护半宽
)

P_FA = 1e-2
N_TRIALS = 2000
SNR_DB_VSNR = 0        # Pd vs nu 实验用 SNR
SNR_RANGE_VSNR = np.arange(-20, 11, 2)


def compute_target_params(velocity_mps, cfg):
    """根据速度计算目标延迟/多普勒参数。

    固定距离 300m，仅变化速度以扫描多普勒。
    """
    from radar_channel import target_delay_doppler
    delay_samples, doppler_norm = target_delay_doppler(
        300, velocity_mps, cfg['fc_hz'], cfg['fs_hz'], cfg['scs_hz']
    )
    doppler_hz = doppler_norm * cfg['scs_hz']
    return dict(delay_samples=delay_samples, doppler_hz=doppler_hz, gain=1.0)


def compute_chirp_params(cfg, k_max=2.0):
    """计算 chirp 参数。"""
    c1, c2 = afdm_chirp_params(
        cfg['n_sc'], max_doppler=k_max, doppler_guard=1.0
    )
    return c1, c2


def run_pd_vs_nu(cfg, methods, nu_vals, out_dir):
    """实验 1: Pd 随归一化多普勒 ν 的变化。

    SNR 固定，扫描 ν ∈ [0, k_max]。
    """
    print("=" * 60)
    print(f"实验 1: Pd vs nu (SNR={SNR_DB_VSNR} dB)")
    print("=" * 60)

    c1, c2 = compute_chirp_params(cfg)
    run_cfg = cfg.copy()
    run_cfg['c1'] = c1
    run_cfg['c2'] = c2

    results = {m: {'pd': [], 'nu': []} for m in methods}

    for nu in nu_vals:
        # 根据归一化多普勒 nu 反推物理速度
        # nu = 2*v*fc*T/c → v = nu*c/(2*fc*T)
        # T = 1/scs_hz = 1/scs, c/2fc = lambda/2
        # doppler_hz = nu * scs_hz
        # v = doppler_hz * c / (2 * fc)
        doppler_hz = nu * cfg['scs_hz']
        velocity_mps = doppler_hz * 3e8 / (2 * cfg['fc_hz'])

        target = compute_target_params(velocity_mps, run_cfg)
        actual_nu = target['doppler_hz'] / cfg['scs_hz']

        print(f"  nu={nu:.2f} (v={velocity_mps:.1f} m/s, "
              f"actual_nu={actual_nu:.4f})")

        for method in methods:
            result = run_detection_mc(
                method, SNR_DB_VSNR, target, N_TRIALS, run_cfg, seed=42
            )
            pd = pd_at_pfa(result['stat_h0'], result['stat_h1'], P_FA)
            results[method]['pd'].append(pd)
            results[method]['nu'].append(actual_nu)
            print(f"    {method:<12}: Pd={pd:.4f}")

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'daft_glrt': 'C0', 'afdm': 'C1', 'afdm_dsp': 'C2', 'ofdm': 'C3'}
    labels = {'daft_glrt': 'DAFT-GLRT', 'afdm': 'DAFT-Peak',
              'afdm_dsp': 'AFDM-DSP', 'ofdm': 'OFDM-DSP'}
    markers = {'daft_glrt': 'o', 'afdm': 's', 'afdm_dsp': '^', 'ofdm': 'D'}

    for method in methods:
        ax.plot(results[method]['nu'], results[method]['pd'],
                color=colors.get(method), marker=markers.get(method),
                label=labels.get(method, method), linewidth=2, markersize=6)

    ax.set_xlabel('Normalized Doppler $\\nu$')
    ax.set_ylabel(f'Pd @ Pfa={P_FA}')
    ax.set_title(f'Pd vs Normalized Doppler (SNR={SNR_DB_VSNR} dB, N={cfg["n_sc"]})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'high_doppler_pd_vs_nu.png'), dpi=150)
    plt.close(fig)
    print(f"Saved: {out_dir}/high_doppler_pd_vs_nu.png")

    return results


def run_pd_vs_snr(cfg, methods, snr_vals, nu_high, out_dir):
    """实验 2: 高多普勒下 Pd 随 SNR 的变化。

    固定 ν=nu_high，扫描 SNR。
    """
    print()
    print("=" * 60)
    print(f"实验 2: Pd vs SNR (nu={nu_high})")
    print("=" * 60)

    c1, c2 = compute_chirp_params(cfg)
    run_cfg = cfg.copy()
    run_cfg['c1'] = c1
    run_cfg['c2'] = c2

    doppler_hz = nu_high * cfg['scs_hz']
    velocity_mps = doppler_hz * 3e8 / (2 * cfg['fc_hz'])
    target = compute_target_params(velocity_mps, run_cfg)
    actual_nu = target['doppler_hz'] / cfg['scs_hz']
    print(f"  Target: velocity={velocity_mps:.1f} m/s, actual_nu={actual_nu:.4f}")

    results = {m: {'pd': [], 'snr': snr_vals.tolist()} for m in methods}

    for snr_db in snr_vals:
        print(f"  SNR={snr_db:+.0f} dB")
        for method in methods:
            result = run_detection_mc(
                method, snr_db, target, N_TRIALS, run_cfg, seed=42
            )
            pd = pd_at_pfa(result['stat_h0'], result['stat_h1'], P_FA)
            results[method]['pd'].append(pd)
            print(f"    {method:<12}: Pd={pd:.4f}")

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {'daft_glrt': 'C0', 'afdm': 'C1', 'afdm_dsp': 'C2', 'ofdm': 'C3'}
    labels = {'daft_glrt': 'DAFT-GLRT', 'afdm': 'DAFT-Peak',
              'afdm_dsp': 'AFDM-DSP', 'ofdm': 'OFDM-DSP'}
    markers = {'daft_glrt': 'o', 'afdm': 's', 'afdm_dsp': '^', 'ofdm': 'D'}

    for method in methods:
        ax.plot(snr_vals, results[method]['pd'],
                color=colors.get(method), marker=markers.get(method),
                label=labels.get(method, method), linewidth=2, markersize=6)

    ax.set_xlabel('SNR (dB)')
    ax.set_ylabel(f'Pd @ Pfa={P_FA}')
    ax.set_title(f'Pd vs SNR at High Doppler ($\\nu$={nu_high}, N={cfg["n_sc"]})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 1.05)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'high_doppler_pd_vs_snr.png'), dpi=150)
    plt.close(fig)
    print(f"Saved: {out_dir}/high_doppler_pd_vs_snr.png")

    return results


def run_roc(cfg, methods, snr_db, nu_high, out_dir):
    """实验 3: 高多普勒下 ROC 曲线对比。"""
    print()
    print("=" * 60)
    print(f"实验 3: ROC (SNR={snr_db} dB, nu={nu_high})")
    print("=" * 60)

    c1, c2 = compute_chirp_params(cfg)
    run_cfg = cfg.copy()
    run_cfg['c1'] = c1
    run_cfg['c2'] = c2

    doppler_hz = nu_high * cfg['scs_hz']
    velocity_mps = doppler_hz * 3e8 / (2 * cfg['fc_hz'])
    target = compute_target_params(velocity_mps, run_cfg)

    roc_data = {}

    for method in methods:
        print(f"  Running {method}...")
        result = run_detection_mc(
            method, snr_db, target, N_TRIALS, run_cfg, seed=42
        )
        pfa_vals, pd_vals = roc_curve(
            result['stat_h0'], result['stat_h1'], n_points=64
        )
        roc_data[method] = {'pfa': pfa_vals, 'pd': pd_vals}
        print(f"    AUC={np.trapz(pd_vals, pfa_vals):.4f}")

    # 绘图
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = {'daft_glrt': 'C0', 'afdm': 'C1', 'afdm_dsp': 'C2', 'ofdm': 'C3'}
    labels = {'daft_glrt': 'DAFT-GLRT', 'afdm': 'DAFT-Peak',
              'afdm_dsp': 'AFDM-DSP', 'ofdm': 'OFDM-DSP'}

    for method in methods:
        ax.semilogx(roc_data[method]['pfa'], roc_data[method]['pd'],
                     color=colors.get(method), label=labels.get(method, method),
                     linewidth=2)

    ax.set_xlabel('Pfa')
    ax.set_ylabel('Pd')
    ax.set_title(f'ROC at High Doppler (SNR={snr_db} dB, $\\nu$={nu_high}, N={cfg["n_sc"]})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1e-4, 1)
    ax.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'high_doppler_roc.png'), dpi=150)
    plt.close(fig)
    print(f"Saved: {out_dir}/high_doppler_roc.png")

    return roc_data


def save_results_csv(results, out_dir):
    """保存所有实验结果到 CSV。"""
    import csv
    csv_path = os.path.join(out_dir, 'high_doppler_results.csv')
    rows = []

    for exp_name, exp_data in results.items():
        for method, method_data in exp_data.items():
            if 'snr' in method_data:
                for snr, pd in zip(method_data['snr'], method_data['pd']):
                    rows.append({
                        'experiment': exp_name,
                        'method': method,
                        'x_type': 'snr_db',
                        'x_value': f'{snr:.1f}',
                        'pd': f'{pd:.6f}',
                    })
            elif 'nu' in method_data:
                for nu, pd in zip(method_data['nu'], method_data['pd']):
                    rows.append({
                        'experiment': exp_name,
                        'method': method,
                        'x_type': 'nu',
                        'x_value': f'{nu:.6f}',
                        'pd': f'{pd:.6f}',
                    })
            elif 'pfa' in method_data:
                for pfa, pd in zip(method_data['pfa'], method_data['pd']):
                    rows.append({
                        'experiment': exp_name,
                        'method': method,
                        'x_type': 'pfa',
                        'x_value': f'{pfa:.6e}',
                        'pd': f'{pd:.6f}',
                    })

    if rows:
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved: {csv_path}")


if __name__ == '__main__':
    out_dir = os.path.join(os.path.dirname(__file__), '..', 'outputs', 'sensing')
    os.makedirs(out_dir, exist_ok=True)

    methods = ['daft_glrt', 'afdm', 'afdm_dsp', 'ofdm']

    # 打印配置
    print("高多普勒 GLRT 检测性能对比实验")
    print(f"  配置: N={CFG['n_sc']}, fc={CFG['fc_hz']/1e9:.1f} GHz, "
          f"SCS={CFG['scs_hz']/1e3:.0f} kHz")
    print(f"  step_a={CFG['step_a']}, guard_half={CFG['guard_half']}, "
          f"n_trials={N_TRIALS}, Pfa={P_FA}")
    print()

    all_results = {}

    # 实验 1: Pd vs nu (扫描归一化多普勒)
    nu_vals = np.arange(0, 2.1, 0.1)
    all_results['pd_vs_nu'] = run_pd_vs_nu(CFG, methods, nu_vals, out_dir)

    # 实验 2: Pd vs SNR (高多普勒)
    all_results['pd_vs_snr'] = run_pd_vs_snr(
        CFG, methods, SNR_RANGE_VSNR, nu_high=1.5, out_dir=out_dir
    )

    # 实验 3: ROC (高多普勒)
    all_results['roc'] = run_roc(
        CFG, methods, snr_db=0, nu_high=1.5, out_dir=out_dir
    )

    # 保存 CSV
    save_results_csv(all_results, out_dir)

    print()
    print("高多普勒实验完成。")
