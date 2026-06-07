# GLRT DAFT 峰值检测器设计规格

日期: 2026-06-04
阶段: P11-Mars-v1

## 目标

实现基于 GLRT（广义似然比检验）的 AFDM DAFT 峰值检测器，在高多普勒环境（归一化多普勒 |ν| 达 2）下保持优异检测性能。

## 系统参数

| 参数 | 值 |
|------|-----|
| 子载波数 N | 512 |
| 调制 | QPSK |
| 载波频率 fc | 4 GHz |
| 子载波间隔 Δf | 1 kHz |
| 最大归一化时延 l_max | 4 |
| 归一化多普勒范围 k_max | [-2, 2] |
| 信道模型 | AWGN |

## 原理

### 信号模型

AFDM 在导频 m=0 发送已知符号 x_p。DAFT 域接收向量：

  y_daft[m] = h · x_p · D_N(m - l_loc, a) · Φ(c1, c2, m) + w[m]

其中 D_N(x, a) 为 Dirichlet 核，l_loc 为目标时延对应的 DAFT 整数位置，a 为分数多普勒，
Φ 为 c1/c2 决定的相位因子，w[m] ~ CN(0, σ²) 为 AWGN。

### GLRT 统计量

对每个候选 (l, a) 计算匹配滤波器输出：

  T(l, a) = |y_daft^H · d(l, a)|² / (σ² · ‖d(l, a)‖²)

模板 d[m; l, a] = D_N(m - l, a) · Φ'(c1, c2, m)，其中 Φ' 是检测端相位补偿。

简化为：d[m; l, a] ≈ D_N(m - l, a)，忽略 Φ 相位（功率检测不敏感）。

判决：max_{l,a} T(l, a) > γ

### 搜索网格

- 时延维度 l: [0, l_max]，整数步，共 l_max+1 = 5 点
- 分数多普勒维度 a: [-k_max, k_max]，步长 Δa = 0.01，共 401 点
- 总计 2005 个候选网格点

### CFAR 阈值

- 经验模式：对 H0 MC 样本取 upper p_fa empirical quantile
- 精确模式：利用 max_distribution.py 的 candidate_covariance + exact_cfar_threshold 做 QMC 精确 CFAR

## 实现

### 新文件: src/daft_peak_detector.py

- `glrt_statistic_map(y_daft, n_sc, c1, c2, l_max, k_max, step_a, sigma2)` -> ndarray[shape=(l_max+1, n_a)]
  - 计算完整 GLRT 统计量二维图
- `glrt_detect(y_daft, n_sc, c1, c2, l_max, k_max, step_a, sigma2)` -> (peak_l, peak_a, peak_power)
  - 返回 GLRT 检测结果
- `GLRTDAFTDetector` 类
  - 封装上述函数，预计算搜索网格和 Dirichlet 模板
  - `detect(y_daft, sigma2)` -> (peak_l, peak_a, peak_power, stat_map)

### 修改: experiments/sensing_mc.py

新增 `method='daft_glrt'` 路由，调用 `glrt_detect()`。

### 新文件: experiments/exp_high_doppler.py

高多普勒专项对比实验：
1. Pd vs ν: SNR=0dB, ν ∈ [0, 2], 对比 DAFT-GLRT / DAFT-Peak / AFDM-DSP / OFDM-DSP
2. Pd vs SNR: ν=1.5 固定, SNR ∈ [-20, +10] dB
3. ROC: SNR=0dB, ν=1.5

### 新文件: tests/test_daft_peak_detector.py

- test_glrt_map_shape — 统计量图维度正确
- test_glrt_peak_at_truth — 已知目标 (l, a) 下 GLRT 峰值在正确位置
- test_glrt_h0_distribution — H0 下统计量分布符合理论
- test_glrt_high_doppler_gain — 高 ν 下相对 daft_peak 的增益

## 验证策略

1. 单元测试通过
2. MC 仿真 (N_trials=2000) 验证 Pd 提升
3. 高 ν=1.5~2.0 区间 GLRT Pd 相比 daft_peak 预期提升 15-30%
4. 恒定虚警率验证 (Pfa ∈ [1e-3, 1e-2])

## 风险

- 2005 点网格 × N=512 内积 = ~1M 复数乘加，单次检测 < 1ms，可行
- 精确 QMC CFAR 在 2005 候选点时计算量大（需 2005×2005 协方差阵），作为可选精检模式
- H0 下噪声功率 σ² 需估计，影响 CFAR 精度；可对 y_daft 非导频区域做中值估计
