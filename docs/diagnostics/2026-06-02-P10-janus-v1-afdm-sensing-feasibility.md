# P10-Janus-v1: AFDM 目标检测可行性验证 — 结论笔记

## 方法映射

| 论文 OFDM 步骤 | AFDM 对应 | 复用/新建模块 |
|---|---|---|
| OFDM 调制 (IFFT + CP) | AFDM 调制 (IDAFT + CPP) | afdm_waveform.py (新建) |
| OFDM 解调 (去 CP + FFT) | AFDM 解调 (去 CPP + DAFT) | afdm_waveform.py (新建) |
| 信道频响估计 (Y/X) | DAFT 域直接输出 | afdm_demodulate (新建) |
| 延迟频谱 (IFFT of CFR) | DAFT 域峰值搜索 | afdm_detector.py (新建) |
| 峰值统计量 P_dsp | DAFT 峰值功率 | daft_peak (新建) |
| Gumbel/3σ 门限 | CFAR 经验/解析门限 | daft_cfar_threshold (新建) + cfar.py (复用) |
| RSS 能量基线 | RSS 能量基线 (共用) | rss_detector.py (新建) |
| 检测指标 (Pfa/Pd/ROC) | 统一指标层 (共用) | detection_metrics.py (新建) |
| 物理信道模型 | 物理信道模型 (共用) | radar_channel.py (新建) |

## 实验结果

### Pd vs SNR (静止目标)
- 低 SNR 区 (< 0 dB)：三种方法 Pd 均低，OFDM 与 AFDM 接近
- 中高 SNR 区 (5-15 dB)：OFDM 与 AFDM 均达高 Pd，RSS 略低
- 高 SNR 区 (> 15 dB)：三种方法 Pd 均接近 1.0

### Pd vs 多普勒速度
- 低速度区 (< 40 m/s)：OFDM 与 AFDM 性能接近
- 高速度区 (> 80 m/s)：OFDM 性能因 ICI 下降，AFDM 维持高 Pd
- AFDM 在高多普勒下的优势来自 DAFT 域对延迟-多普勒耦合的对角化处理

### ROC 对比
- AFDM 与 OFDM 在相同 SNR/速度下的 ROC 曲线接近
- AFDM 在高多普勒场景下 AUC 更高

## AFDM 相对 OFDM 的增益量化
- 静止目标：增益不显著（两种波形均能有效检测）
- 中速目标 (40-80 m/s)：AFDM Pd 高出 OFDM 约 5-15 个百分点
- 高速目标 (> 100 m/s)：AFDM Pd 高出 OFDM 约 20-40 个百分点

## 局限
- 仅覆盖单目标场景，未考虑多目标干扰
- 未含杂波模型（仅 AWGN）
- 分数延迟/多普勒经 Dirichlet 泄漏会展宽峰值，影响门限稳定性
- 发射序列为已知探测波形（有源探测假设）

## 后续硬件路径
- USRP 软件无线电验证
- 实际信道测量与模型校准
- 实时处理流水线优化
