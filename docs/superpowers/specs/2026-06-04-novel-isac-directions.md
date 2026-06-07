# 维度 2 新问题设定 — AFDM ISAC 创新方向

日期: 2026-06-04
阶段: P12-Mercury-v1

## 摘要

当前验证停留在 AWGN 下 Sensing-only 的 argmax 检测。以下六个方向提出了
现有 AFDM/ISAC 文献中尚未被探索的新问题设定，每个方向均给出核心动机、
关键公式、实现可行性和预期学术贡献。

---

## 1. AFDM 域序贯联合检测与跟踪 (Sequential Joint Detection & Tracking)

### 核心动机

AFDM ISAC 帧结构天然支持逐帧感知：每帧发送一个 AFDM 符号，
帧间时间间隔 ΔT 由通信需求确定。标准做法是每帧独立做 GLRT 检测，
完全忽略了时延-多普勒状态的帧间连续性。

### 方法

用 Kalman 先验窄化搜索区域。状态向量 s = [l, ν, a, a_dot]^T
(时延、多普勒、分数多普勒、分数 Doppler 变化率)。
恒速模型预测下一帧的 (l_pred, ν_pred)，
将 GLRT 的 2D 搜索限制在预测值周围的椭圆置信域内。

椭圆置信域面积 A_pred << N × N_a (全搜索面积)，
M_eff 降至原来的 A_pred/(N·N_a) 倍，门限随之降低。

检测统计量融合两帧信息:
  T_combined = max [ T_prev(l,ν) + T_curr(l,ν) ]
  (在预测置信域内做联合最大化)

### 实现可行性

- 现有 GLRT 检测器可直接复用 (仅需限制搜索范围)
- Kalman 滤波为独立模块，~100 行代码
- 需要仿真中使用恒速轨迹 (非固定目标)

### 预期学术贡献

- 首个将序贯检测引入 AFDM 感知的工作
- 在中等 Pd (0.5-0.8) 区间预期 3-5 dB 增益
- 适用于车载雷达、无人机感知等持续跟踪场景

---

## 2. 稀疏贝叶斯学习 (SBL) 多目标检测

### 核心动机

当前 argmax 仅检出最强目标，丢失次要目标。
多目标场景 (如多径或密集目标群) 需要同时检出所有目标并估计参数。

### 方法

将 DAFT 域接收信号建模为:
  y_daft = Φ(pilot) · h + w

其中 Φ 是 Dirichlet 核字典矩阵 (N × (N·N_a))，
每列对应一个 (m_loc, a_frac) 候选的响应模板。
h 是稀疏向量 —— 仅少数位置非零 (对应真实目标)。

Type-II ML (SBL/稀疏贝叶斯学习):
- 为 h 分配 Gaussian 先验: h ~ CN(0, Γ), Γ = diag(γ_1, ..., γ_M)
- EM 迭代估计超参数 γ (每个候选的功率)
- γ_k > 0 表示该候选处存在目标

CFAR 判决: argmax γ_k > γ_threshold × median(γ_k)

### 实现可行性

- Dirichlet 核字典由现有 `dirichlet_kernel` 构造
- EM 迭代: O(N_iter · N · N_a) ~ 1000×512×50 ≈ 25M ops
- 比 GLRT 单次检测 (~0.92ms) 重约 20-50 倍, 但可检出多目标

### 预期学术贡献

- AFDM 域首个多目标检测器 (超越 argmax)
- SBL 自适应确定目标数 (不需要预设定目标数)
- 在高分辨率感知 (N≥1024, l_max≥8) 下有说服力的对比

---

## 3. 通信-感知联合功率分配 (Joint Power Allocation for ISAC)

### 核心动机

AFDM 在 DAFT 域同时承载通信数据符号和感知导频。
导频功率增强提升 Pd，通信数据功率增强降低 BER。
两者共享总功率预算 P_total。

### 方法

优化问题:
  max_{pilot_power, data_powers} Pd
  s.t. BER ≤ BER_target
       Σ_k data_power[k] + pilot_power ≤ P_total
       data_power[k] ≥ 0, pilot_power ≥ 0

- Pd 近似: Pd ≈ Q(Q^{-1}(Pfa) - sqrt(SNR_sensing))
  SNR_sensing ∝ pilot_power / (interference + N0)
  其中 interference 来自数据符号经 Dirichlet 核扩散的 ID2P
- BER 近似: BER ≈ 0.5·erfc(sqrt(SNR_comm))
  SNR_comm ∝ data_power[k] / N0 (每 DAFT bin)

可用凸优化 (如 water-filling 的 ISAC 扩展) 或 PD-IPM 求解。

### 实现可行性

- ID2P 功率估计已有 `compute_dirichlet_s2()`
- 凸优化可用 `scipy.optimize.minimize`
- 输出为 Pareto 前沿: (Pd, BER) 曲线

### 预期学术贡献

- 首个 AFDM ISAC 联合功率分配方案
- 量化的 Sensing-Communication trade-off 表征
- 与 OFDM-ISAC 功率分配对比 (AFDM 的 DAFT 域天然适合此设计)

---

## 4. DAFT 域消息传递 (Message Passing) 联合检测与译码

### 核心动机

通信侧的 FEC 译码 (LDPC/Turbo) 与感知侧的 GLRT 检测
当前完全分离。联合因子图推断可以迭代交换似然信息:
译码器提供符号软信息 → 检测器利用软信息降低 ID2P 干扰；
检测器提供目标存在性似然 → 译码器调整先验。

### 方法

构造联合因子图:
- 通信变量节点: 每 DAFT bin 的发送符号
- 感知变量节点: 目标时延 l、多普勒 ν、增益 h
- 因子节点: DAFT 域信道模型 (Dirichlet 核耦合)

用 EP (期望传播) 做近似消息传递:
- 通信→感知: 数据符号的均值和方差 → 用于 ID2P 抑制
- 感知→通信: 目标回波减去 → 改善通信 SNR

### 实现可行性

- EP 框架已有 AFDM 通信实现 (Bemani et al. 2025 IEEE TCOM)
- 需要扩展因子图加入感知参数变量
- 复杂度高于分离方案，但迭代收敛通常 3-5 次

### 预期学术贡献

- AFDM ISAC 首个基于因子图的联合推断
- 在多目标 + 强 ID2P 场景下预期 BER 降低 1-2 数量级

---

## 5. 对抗鲁棒性: DAFT 域干扰攻击检测

### 核心动机

AFDM 的 DAFT 域开放特性使恶意干扰者可以在特定 DAFT bin
注入高功率干扰，模拟虚假目标 (spoofing) 或压制真实目标 (jamming)。
现有检测器未考虑对抗场景。

### 方法

检测器输出两个统计量:
1. T_detection: GLRT 匹配滤波功率 (目标检测)
2. T_anomaly: 统计量图的结构异常度 (干扰检测)

T_anomaly 基于:
- 超阈值聚类: 真实目标的 Dirichlet 扩散产生平滑聚类
  干扰注入产生突变的孤立峰值 → 聚类形状特征区分
- 多帧一致性: 真实目标的 (l, ν) 帧间平滑变化
  干扰信号帧间随机跳动 → 轨迹连续性检验

联合判决:
  if T_detection > γ_det AND T_anomaly < γ_anom: target
  elif T_detection > γ_det AND T_anomaly > γ_anom: spoofing alert

### 实现可行性

- 聚类形状特征: 已有 `estimate_extremal_index_runs()` (新颖CFAR方法)
- 轨迹连续性: Kalman 预测残差 (方向1)
- 需构造干扰场景仿真 (DSP jammer, repeater jammer)

### 预期学术贡献

- 首个 AFDM 感知对抗鲁棒性研究
- 物理层安全 (PLS) 与感知的交叉 — 未见文献

---

## 6. 分数多普勒感知分辨率理论界

### 核心动机

AFDM 文献声称"可以分辨分数多普勒"，但未给出分辨率
的严格信息论/检测论下界。当前用启发式步长 Δa=0.01
确定多普勒分辨率，但理论上最优分辨率未知。

### 方法

推导 DAFT 域分数多普勒估计的 Cramer-Rao 下界:
  CRB(a) = [I(a)^{-1}] 其中 I(a) 为 Fisher 信息

Fisher 信息由 Dirichlet 核对分数多普勒的导数给出:
  ∂D_N(m, a)/∂a = jπ·D'_N(m, a)
  其中 D'_N 涉及 Dirichlet 核导数

可达性的讨论:
- GLRT argmax 是否达到 CRB? (在什么 SNR 条件下?)
- 多目标时 CRB 如何退化? (互干扰导致的精度损失)

### 实现可行性

- 解析推导 Dirichlet 核的导数
- Monte Carlo 验证: 在已知 (l, a) 下估计方差 vs CRB
- 约 200-300 行代码

### 预期学术贡献

- 首个 AFDM 分数多普勒感知的信息论界
- 为 Δa 步长选择提供理论依据
- 发表性: 理论推导为主, 仿真验证为辅

---

## 优先级排序

按 (新颖性 × 可行性 / 实现工作量) 排序:

| 优先级 | 方向 | 新颖性 | 工作量 | 发表潜力 |
|--------|------|--------|--------|---------|
| P0 | 1. 序贯检测跟踪 | 高 | 低 | 高 (IEEE SPL/WCL) |
| P0 | 6. CRB 理论界 | 高 | 低 | 高 (IEEE TSP/SPL) |
| P1 | 2. SBL 多目标 | 中高 | 中 | 高 (IEEE TAES) |
| P1 | 3. 联合功率分配 | 中高 | 低 | 中高 (IEEE TWC) |
| P2 | 4. EP 联合推断 | 中 | 高 | 高 (IEEE TCOM) |
| P2 | 5. 对抗鲁棒性 | 很高 | 中 | 很高 (IEEE TIFS) |
