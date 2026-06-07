---
name: afdm-sensing-detection
description: AFDM DAFT 峰值检测可行性结论与模块入口
metadata:
  type: project
---

# AFDM 目标检测 (P10-Janus-v1)

## 结论
将本科论文的 OFDM 延迟频谱峰值检测迁移到 AFDM DAFT 域，在相同双色散信道下用蒙特卡洛仿真验证。核心发现：AFDM 在高多普勒场景下检测概率显著优于 OFDM，优势来自 DAFT 对延迟-多普勒耦合的对角化。

## 模块入口

| 模块 | 功能 | 关键函数 |
|---|---|---|
| radar_channel.py | 共享物理信道模型 | target_delay_doppler, apply_echo, make_observation |
| ofdm_waveform.py | OFDM 收发链 | ofdm_modulate, ofdm_demodulate, estimate_cfr |
| ofdm_detector.py | OFDM 延迟频谱检测 | delay_spectrum, delay_spectrum_peak, gumbel_threshold |
| afdm_waveform.py | AFDM DAFT 收发链 | afdm_chirp_params, daft_matrix, afdm_modulate, afdm_demodulate |
| afdm_detector.py | AFDM DAFT 峰值检测 | daft_peak, daft_cfar_threshold |
| detection_metrics.py | 统一指标层 | empirical_threshold, pd_at_pfa, roc_curve, roc_auc |
| rss_detector.py | RSS 能量基线 | rss_statistic |
| sensing_mc.py | 蒙特卡洛驱动 | run_detection_mc |
| exp_sensing_ofdm_vs_afdm.py | 主对比实验 | run_experiment, main |

## 运行方式
```bash
cd e:/AidenFiles/AFDM目标检测
python experiments/exp_sensing_ofdm_vs_afdm.py --quick  # 快速验证
python experiments/exp_sensing_ofdm_vs_afdm.py          # 全量运行
pytest tests/ -v                                          # 全测试
```

## 关键参数
- N=512 子载波, scs=15 kHz, B=7.68 MHz, fc=3.5 GHz
- CP/CPP 长度 = 32
- 默认 Pfa = 1e-2
