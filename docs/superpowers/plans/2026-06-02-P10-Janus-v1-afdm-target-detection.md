# P10-Janus-v1: AFDM 目标检测可行性验证 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把本科论文《基于 OFDM 波形的目标检测技术研究与实现》的"延迟频谱峰值检测"迁移到 AFDM 波形，在同一双色散信道下用仿真量化对比 OFDM 与 AFDM 的检测概率，给出"AFDM 能不能做、做了好不好"的可验证结论。

**Architecture:** 让 OFDM 与 AFDM 两种波形穿过同一时域双色散信道（同一目标的延迟+多普勒），各自在本征域（OFDM 子载波 IFFT 得延迟频谱，AFDM 得 DAFT 时延-多普勒像）提取峰值作为检测统计量，再用统一的 Pfa/Pd/ROC 指标层比较。AFDM 侧最大限度复用已有 `channel.py`、`detection_frontends.py`、`cfar.py`、`max_distribution.py`；OFDM 基线和雷达二元检测指标层为新建。论文的 RSS（接收信号强度）法作为第三条对比基线。

**Tech Stack:** Python 3 + NumPy + SciPy + Matplotlib；pytest 单元测试；现有 `Sim/experiments/py_correlated/` 实验框架（裸名导入 + `sys.path` 注入）。

**命名与路径约定：**
- 新模块放在 `Sim/experiments/py_correlated/`，扁平结构，裸名导入，与现有模块一致。
- 测试放在 `Tests/python/test_*.py`，复用现有 `sys.path.insert(ROOT/"Sim"/"experiments"/"py_correlated")` 模式。
- 图与 CSV 产物输出到 `Sim/experiments/py_correlated/out_sensing/`（运行时自动创建，不入库大文件）。
- commit 前缀统一为 `feat(P10-Janus-v1): ...`。

**关键物理约定（全计划共用，避免后续任务口径漂移）：**
- 单基地有源探测：时延 τ = 2R/c，多普勒 fd = 2·v·fc/c。
- 采样率 fs ≈ 带宽 B；延迟样本数 `delay_samples = τ·fs`；归一化多普勒 `doppler_norm = fd / scs`（scs 为子载波间隔）。
- H1（有目标）= 已知发射波形经目标回波信道 + AWGN；H0（无目标）= 仅 AWGN。
- 两种波形发射等能量、等时间带宽积的已知探测序列，保证对比公平。
- 默认实验参数：N=512 子载波，scs=15 kHz，B=7.68 MHz，fc=3.5 GHz，CP/CPP 长度 = 32。

---

### Task 1: 共享物理信道与回波模型 `radar_channel.py`

把"目标 → 延迟/多普勒 → 时域回波"建成两种波形共用的物理层。这是公平对比的基础，必须先有。

**Files:**
- Create: `Sim/experiments/py_correlated/radar_channel.py`
- Test: `Tests/python/test_radar_channel.py`

- [ ] **Step 1: 指定失败测试场景**

测试 `test_target_delay_doppler_known_geometry`：输入 range=300 m、velocity=60 m/s、fc=3.5e9、B=7.68e6、scs=15e3。断言 `delay_samples` 约等于 `(2*300/3e8)*7.68e6 ≈ 15.36`（容差 1e-6），`doppler_norm` 约等于 `(2*60*3.5e9/3e8)/15e3 ≈ 93.3`（容差 1e-3）。
测试 `test_apply_echo_pure_delay_integer`：对长度 64 的全 1 复序列，施加 delay_samples=4、doppler_hz=0、gain=1，断言输出在前 4 个样本为 0（线性延迟、补零），第 5 个样本起等于输入对应位置。
测试 `test_apply_echo_doppler_only_phase_ramp`：delay=0、doppler_hz=fd、gain=1，断言输出第 n 个样本相位等于 `2π·fd·n/fs`（容差 1e-9）。
测试 `test_add_awgn_snr_matches`：对单位功率信号施加 snr_db=10，统计 1e5 样本噪声功率，断言实测 SNR 在 [9.5, 10.5] dB。

- [ ] **Step 2: 定义最小接口契约**

```
def target_delay_doppler(range_m, velocity_mps, fc_hz, bandwidth_hz, scs_hz) -> tuple[float, float]
    返回 (delay_samples, doppler_norm)。delay_samples = (2*range_m/3e8)*bandwidth_hz；
    doppler_norm = (2*velocity_mps*fc_hz/3e8)/scs_hz。纯函数，无副作用。

def apply_echo(tx_time, delay_samples, doppler_hz, gain, fs_hz) -> np.ndarray
    输入 tx_time:(L,) complex。先施加分数延迟（频域相位斜坡 exp(-j2π k·delay_samples/L)），
    再乘多普勒时变相位 exp(j2π·doppler_hz·n/fs_hz)，最后乘复增益 gain。返回 (L,) complex。
    前置条件：delay_samples >= 0。整数延迟时等价于循环移位补零。

def add_awgn(signal, snr_db, rng) -> np.ndarray
    按 signal 的平均功率与 snr_db 生成复高斯噪声并叠加。rng 为 np.random.Generator。返回同形状。

def make_observation(tx_time, present, target, snr_db, fs_hz, rng) -> np.ndarray
    target = dict(delay_samples, doppler_hz, gain)。present=True 时返回 apply_echo(...) 后再 add_awgn；
    present=False 时返回对 tx_time 同等长度的纯噪声（功率口径与 H1 一致）。返回 (L,) complex。
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_radar_channel.py -v`
Expected: FAIL（模块未实现）。

- [ ] **Step 4: 实现以满足契约**

分数延迟用 FFT 相位斜坡实现，注意 N 偶数时奈奎斯特 bin 的处理；多普勒为时域逐样本复指数。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_radar_channel.py -v`
Expected: PASS（4 个测试全绿）。

- [ ] **Step 6: 产出可见物 + 提交**

新增一个 `__main__` 块：打印一张 (range, velocity)→(delay_samples, doppler_norm) 的换算表（5 行示例），让人肉眼确认物理量纲正确。
Run: `python Sim/experiments/py_correlated/radar_channel.py` → 终端可见换算表。

```bash
git add Sim/experiments/py_correlated/radar_channel.py Tests/python/test_radar_channel.py
git commit -m "feat(P10-Janus-v1): T1 共享目标回波物理信道模型 + 延迟多普勒换算"
```

---

### Task 2: OFDM 波形收发 `ofdm_waveform.py`

实现论文的 OFDM 发射/接收链（加 CP、IFFT/FFT、去 CP），先保证理想信道下符号可无损还原。

**Files:**
- Create: `Sim/experiments/py_correlated/ofdm_waveform.py`
- Test: `Tests/python/test_ofdm_waveform.py`

- [ ] **Step 1: 指定失败测试场景**

测试 `test_ofdm_roundtrip_ideal_channel`：随机 QPSK 符号 (N=64,)，`ofdm_modulate` 后直接 `ofdm_demodulate`，断言还原符号与原符号最大绝对误差 < 1e-9。
测试 `test_ofdm_cp_length_in_output`：N=64、cp_len=16，断言调制输出长度为 80。
测试 `test_ofdm_single_tap_delay_recovers_phase`：理想信道加 integer 延迟 d=3（CP 内），断言去 CP+FFT 后各子载波相位等于 `-2π·k·d/N`（容差 1e-6）。

- [ ] **Step 2: 定义最小接口契约**

```
def ofdm_modulate(symbols, cp_len) -> np.ndarray
    symbols:(N,) complex → IFFT 得 (N,) 时域 → 前置末 cp_len 个样本作 CP → 返回 (N+cp_len,)。

def ofdm_demodulate(rx_time, n_sc, cp_len) -> np.ndarray
    rx_time:(n_sc+cp_len,) → 去前 cp_len 样本 → FFT → 返回 (n_sc,) 频域。

def estimate_cfr(Y, X) -> np.ndarray
    逐子载波信道频响 Y/X。前置：X 各元素非零。返回 (N,) complex。
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_ofdm_waveform.py -v`
Expected: FAIL。

- [ ] **Step 4: 实现以满足契约**

CP 为循环前缀（复制 IFFT 输出末尾 cp_len 样本到开头）。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_ofdm_waveform.py -v`
Expected: PASS。

- [ ] **Step 6: 产出可见物 + 提交**

`__main__` 块：用 N=512、单目标 delay_samples=15.36，画 `|delay_spectrum|`（见 Task 3 函数可先内联一个临时 ifft）并保存到 `out_sensing/t2_ofdm_cfr_phase.png`，肉眼确认相位随子载波线性。
Run: `python Sim/experiments/py_correlated/ofdm_waveform.py` → 生成 PNG。

```bash
git add Sim/experiments/py_correlated/ofdm_waveform.py Tests/python/test_ofdm_waveform.py
git commit -m "feat(P10-Janus-v1): T2 OFDM 收发链 + 子载波信道频响估计"
```

---

### Task 3: OFDM 延迟频谱峰值检测统计量 `ofdm_detector.py`

实现论文式 3-4 至 3-7（延迟频谱、峰值统计量）与式 3-13（Gumbel/3σ 门限）。

**Files:**
- Create: `Sim/experiments/py_correlated/ofdm_detector.py`
- Test: `Tests/python/test_ofdm_detector.py`

- [ ] **Step 1: 指定失败测试场景**

测试 `test_delay_spectrum_peak_at_target_bin`：CFR = `exp(-j2π·k·d/N)`（d=20 整数延迟），断言 `delay_spectrum` 的最大模值位于第 20 个 bin。
测试 `test_delay_spectrum_peak_scalar_monotone_in_gain`：增益 a=2 的峰值统计量是 a=1 的约 4 倍（功率平方关系，容差 5%）。
测试 `test_gumbel_threshold_controls_pfa`：对 1e5 个 H0（纯噪声）统计量样本，用 `gumbel_threshold(p_fa=1e-2)` 得门限，实测超门限比例在 [0.005, 0.02]。

- [ ] **Step 2: 定义最小接口契约**

```
def delay_spectrum(Y, X) -> np.ndarray
    对 estimate_cfr(Y,X) 沿子载波维做 IFFT，返回 (N,) complex 距离像（论文式 3-5）。

def delay_spectrum_peak(Y, X) -> float
    返回 max_m |delay_spectrum(Y,X)[m]|²（论文式 3-6/3-7 的检测统计量 P_dsp）。

def gumbel_threshold(stat_h0_samples, p_fa) -> float
    对 H0 统计量样本拟合 Gumbel(loc,scale)，返回上 p_fa 分位点。复用 scipy.stats.gumbel_r.fit。

def mean_plus_k_sigma_threshold(stat_h0_samples, k=3) -> float
    返回 mean + k·std（论文式 3-13 的 3σ 经验门限）。
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_ofdm_detector.py -v`
Expected: FAIL。

- [ ] **Step 4: 实现以满足契约**

无新增算法难点；注意统计量取模平方。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_ofdm_detector.py -v`
Expected: PASS。

- [ ] **Step 6: 产出可见物 + 提交**

`__main__` 块：各跑 2000 次 H0 与 H1（SNR=0 dB、静止目标），画两组统计量直方图并叠加 Gumbel 门限竖线，保存 `out_sensing/t3_ofdm_h0_h1_hist.png`。肉眼确认 H1 分布右移、门限位于尾部。
Run: `python Sim/experiments/py_correlated/ofdm_detector.py` → PNG。

```bash
git add Sim/experiments/py_correlated/ofdm_detector.py Tests/python/test_ofdm_detector.py
git commit -m "feat(P10-Janus-v1): T3 OFDM 延迟频谱峰值检测 + Gumbel/3σ 门限"
```

---

### Task 4: AFDM 波形收发 `afdm_waveform.py`

实现 DAFT/IDAFT 时域收发（含 CPP），与 OFDM 走同一物理信道。复用 `channel.py` 的 `compute_chirp_params`。

**Files:**
- Create: `Sim/experiments/py_correlated/afdm_waveform.py`
- Test: `Tests/python/test_afdm_waveform.py`

- [ ] **Step 1: 指定失败测试场景**

测试 `test_afdm_roundtrip_ideal_channel`：随机 QPSK (N=64,)，`afdm_modulate` 后 `afdm_demodulate`，最大绝对误差 < 1e-9。
测试 `test_daft_matrix_is_unitary`：N=64、给定 c1、c2，`daft_matrix` 满足 `A·Aᴴ ≈ I`（容差 1e-9，对应 afdm_theory_core §1.2 酉性）。
测试 `test_afdm_pilot_impulse_peak_position`：DAFT 域放单导频于 m0=0，经整数延迟 l=2 的回波（doppler=0），断言去 CPP + DAFT 后峰值落在 `loc = mod(m0 - 0 - 2*c1*l*N, N)`（与 afdm_theory_core §2.2 的 loc 公式一致，容差 0 bin）。

- [ ] **Step 2: 定义最小接口契约**

```
def afdm_chirp_params(n_sc, max_doppler, doppler_guard, c2=None) -> tuple[float, float]
    c1 复用 channel.compute_chirp_params；c2 缺省取满足 Theorem-1 的小无理数（如 (sqrt(5)-1)/(2*n_sc)）。

def daft_matrix(n_sc, c1, c2) -> np.ndarray
    返回 A = Λ_c2 · F · Λ_c1，(N,N) complex 酉矩阵。

def afdm_modulate(symbols, c1, c2, cpp_len) -> np.ndarray
    symbols:(N,) → IDAFT（Aᴴ·symbols）得时域 → 加 chirp 周期前缀 CPP（长度 cpp_len）→ (N+cpp_len,)。

def afdm_demodulate(rx_time, n_sc, c1, c2, cpp_len) -> np.ndarray
    去 CPP → DAFT（A··）→ 返回 (N,) DAFT 域。
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_afdm_waveform.py -v`
Expected: FAIL。

- [ ] **Step 4: 实现以满足契约**

CPP 与普通 CP 的差异：前缀样本要乘上 chirp 相位修正项（见 Bemani 2023 CPP 定义）。如首版先用 cpp_len ≥ 最大整数延迟并验证 roundtrip，CPP 相位修正可在 Step 4 内补齐到通过第三个测试。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_afdm_waveform.py -v`
Expected: PASS（3 个测试全绿）。

- [ ] **Step 6: 产出可见物 + 提交**

`__main__` 块：N=512、单目标（delay_samples=15.36、velocity=60 m/s），画 `|afdm_demodulate 输出|` 的 DAFT 域功率，保存 `out_sensing/t4_afdm_daft_peak.png`，肉眼确认目标处单峰、位置随 c1·延迟移动。
Run: `python Sim/experiments/py_correlated/afdm_waveform.py` → PNG。

```bash
git add Sim/experiments/py_correlated/afdm_waveform.py Tests/python/test_afdm_waveform.py
git commit -m "feat(P10-Janus-v1): T4 AFDM DAFT 收发链 + CPP + 酉性/峰位验证"
```

---

### Task 5: AFDM DAFT 峰值检测统计量 `afdm_detector.py`

实现 AFDM 侧的检测统计量（DAFT 域峰值），门限复用现有 `cfar.py` / `DAFTPeakCFAR` / `max_distribution.py`。

**Files:**
- Create: `Sim/experiments/py_correlated/afdm_detector.py`
- Modify: 无（仅复用导入）
- Test: `Tests/python/test_afdm_detector.py`

- [ ] **Step 1: 指定失败测试场景**

测试 `test_daft_peak_excludes_pilot_bin`：DAFT 域导频在 m0=0 且能量最大，但目标峰在 m=loc；`daft_peak` 必须返回 m≠m0 的最大功率，断言其位于 loc 而非 0。
测试 `test_daft_peak_threshold_controls_pfa`：1e5 个 H0 统计量样本，经 `daft_cfar_threshold(p_fa=1e-2)`，实测超门限比例在 [0.005, 0.02]。
测试 `test_daft_peak_consistent_with_frontend`：同一 DAFT 域 y 下，`daft_peak` 给出的峰位与 `DAFTPeakCFAR.detect` 返回的最强检测位置一致（验证与既有前端口径不冲突）。

- [ ] **Step 2: 定义最小接口契约**

```
def daft_peak(y_daft, pilot_idx=0, guard=2) -> tuple[int, float]
    在排除 pilot_idx ± guard 的 bin 后，返回 (argmax 位置, max |y_daft|²)。

def daft_cfar_threshold(stat_h0_samples=None, p_fa=1e-3, n_sc=None, s2=None) -> float
    两种模式：给 H0 样本时取经验上 p_fa 分位点（与 OFDM 侧 gumbel_threshold 对齐口径）；
    给 (n_sc, s2) 时返回解析门限 s2·log(n_sc/p_fa)（复用 detection_frontends 的门限式）。
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_afdm_detector.py -v`
Expected: FAIL。

- [ ] **Step 4: 实现以满足契约**

复用 `cfar.compute_effective_candidates` 做相关候选修正（可选增强，先用经验门限保证 Pfa 受控）。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_afdm_detector.py -v`
Expected: PASS。

- [ ] **Step 6: 产出可见物 + 提交**

`__main__` 块：与 Task 3 同条件画 AFDM 的 H0/H1 统计量直方图 + 门限竖线，保存 `out_sensing/t5_afdm_h0_h1_hist.png`。
Run: `python Sim/experiments/py_correlated/afdm_detector.py` → PNG。

```bash
git add Sim/experiments/py_correlated/afdm_detector.py Tests/python/test_afdm_detector.py
git commit -m "feat(P10-Janus-v1): T5 AFDM DAFT 峰值检测统计量 + CFAR 门限"
```

---

### Task 6: 统一检测指标层 `detection_metrics.py`

把 H0/H1 统计量样本转成 Pfa/Pd/ROC，供两种波形共用，保证对比口径一致。

**Files:**
- Create: `Sim/experiments/py_correlated/detection_metrics.py`
- Test: `Tests/python/test_detection_metrics.py`

- [ ] **Step 1: 指定失败测试场景**

测试 `test_empirical_threshold_quantile`：H0 取标准指数分布 1e5 样本，`empirical_threshold(p_fa=0.1)` 约等于 `-ln(0.1)≈2.303`（容差 0.05）。
测试 `test_pd_at_pfa_separated_distributions`：H0~N(0,1)、H1~N(5,1) 各 1e4 样本，`pd_at_pfa(p_fa=1e-3)` > 0.97。
测试 `test_roc_monotone_and_endpoints`：同上分布，`roc_curve` 返回的 pd 随 pfa 单调不减，且端点近似 (0,0) 与 (1,1)。
测试 `test_auc_separated_near_one`：上述可分分布 AUC > 0.99。

- [ ] **Step 2: 定义最小接口契约**

```
def empirical_threshold(stat_h0, p_fa) -> float
    返回 stat_h0 的上 p_fa 经验分位点。

def detection_probability(stat_h1, gamma) -> float
    返回 mean(stat_h1 > gamma)。

def pd_at_pfa(stat_h0, stat_h1, p_fa) -> float
    gamma = empirical_threshold(stat_h0, p_fa)；返回 detection_probability(stat_h1, gamma)。

def roc_curve(stat_h0, stat_h1, n_points=64) -> tuple[np.ndarray, np.ndarray]
    在 log 间隔的 pfa 网格上返回 (pfa_array, pd_array)。

def roc_auc(stat_h0, stat_h1) -> float
    对 roc_curve 数值积分返回 AUC ∈ [0,1]。
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_detection_metrics.py -v`
Expected: FAIL。

- [ ] **Step 4: 实现以满足契约**

ROC 用经验分位点扫 pfa；AUC 用梯形积分。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_detection_metrics.py -v`
Expected: PASS（4 个测试全绿）。

- [ ] **Step 6: 产出可见物 + 提交**

`__main__` 块：用合成可分分布画一条 ROC，保存 `out_sensing/t6_roc_demo.png`。
Run: `python Sim/experiments/py_correlated/detection_metrics.py` → PNG。

```bash
git add Sim/experiments/py_correlated/detection_metrics.py Tests/python/test_detection_metrics.py
git commit -m "feat(P10-Janus-v1): T6 统一 Pfa/Pd/ROC/AUC 指标层"
```

---

### Task 7: RSS 能量基线检测器 `rss_detector.py`

实现论文用作对比的 RSS（接收信号强度）检测，作为第三条基线，验证延迟频谱/DAFT 峰值优于纯能量法。

**Files:**
- Create: `Sim/experiments/py_correlated/rss_detector.py`
- Test: `Tests/python/test_rss_detector.py`

- [ ] **Step 1: 指定失败测试场景**

测试 `test_rss_statistic_is_total_power`：对已知复序列，`rss_statistic` 等于 `sum(|x|²)`（容差 1e-9）。
测试 `test_rss_threshold_controls_pfa`：1e5 个 H0 样本，`empirical_threshold(p_fa=1e-2)` 后超门限比例在 [0.005, 0.02]。

- [ ] **Step 2: 定义最小接口契约**

```
def rss_statistic(rx_time) -> float
    返回接收时域信号总能量 sum(|rx_time|²)（论文 RSS 法）。
```

复用 Task 6 的 `empirical_threshold` / `pd_at_pfa` 出指标。

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_rss_detector.py -v`
Expected: FAIL。

- [ ] **Step 4: 实现以满足契约**

单函数，无算法难点。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_rss_detector.py -v`
Expected: PASS。

- [ ] **Step 6: 提交**

```bash
git add Sim/experiments/py_correlated/rss_detector.py Tests/python/test_rss_detector.py
git commit -m "feat(P10-Janus-v1): T7 RSS 能量基线检测器"
```

---

### Task 8: 蒙特卡洛检测驱动 `sensing_mc.py`

把信道、三种波形/检测器、指标层串成单点蒙特卡洛，输出某一配置下的 Pd@Pfa。

**Files:**
- Create: `Sim/experiments/py_correlated/sensing_mc.py`
- Test: `Tests/python/test_sensing_mc.py`

- [ ] **Step 1: 指定失败测试场景**

测试 `test_mc_returns_h0_h1_arrays`：`run_detection_mc(method='ofdm', snr_db=10, target=..., n_trials=200)` 返回 dict，含 `stat_h0`、`stat_h1` 均为 (200,) 数组。
测试 `test_mc_high_snr_high_pd`：SNR=20 dB、静止目标、n_trials=500，三种 method 的 `pd_at_pfa(p_fa=1e-2)` 均 > 0.9。
测试 `test_mc_reproducible_with_seed`：同 seed 两次调用 `stat_h1` 完全相等。

- [ ] **Step 2: 定义最小接口契约**

```
def run_detection_mc(method, snr_db, target, n_trials, cfg, seed=0) -> dict
    method ∈ {'ofdm','afdm','rss'}。每次 trial：生成已知探测波形 → make_observation(present=True/False)
    → 对应检测器统计量。返回 dict(stat_h0:(T,), stat_h1:(T,), method, snr_db, target)。
    cfg 含 n_sc, cp_len, cpp_len, fs_hz, scs_hz, fc_hz, chirp 参数等（见全计划物理约定）。
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_sensing_mc.py -v`
Expected: FAIL。

- [ ] **Step 4: 实现以满足契约**

OFDM/AFDM 探测波形用固定已知随机序列（同 seed 跨 method 复用同一目标几何，保证公平）。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_sensing_mc.py -v`
Expected: PASS。

- [ ] **Step 6: 产出可见物 + 提交**

`__main__` 块：对 SNR=10 dB、静止目标，打印 OFDM/AFDM/RSS 三行 `Pd@Pfa=1e-2` 对比表到终端。
Run: `python Sim/experiments/py_correlated/sensing_mc.py` → 终端三行对比表。

```bash
git add Sim/experiments/py_correlated/sensing_mc.py Tests/python/test_sensing_mc.py
git commit -m "feat(P10-Janus-v1): T8 蒙特卡洛检测驱动 + 单点三法对比"
```

---

### Task 9: 主对比实验 `exp_sensing_ofdm_vs_afdm.py`（核心交付物）

扫 SNR 与目标多普勒，画出 OFDM/AFDM/RSS 的 Pd 曲线与 ROC。这是回答老师"能不能做、好不好"的图。

**Files:**
- Create: `Sim/experiments/py_correlated/exp_sensing_ofdm_vs_afdm.py`
- Test: `Tests/python/test_exp_sensing_smoke.py`

- [ ] **Step 1: 指定失败测试场景（冒烟）**

测试 `test_exp_quick_runs_and_outputs`：以 `--quick`（每点 50 trials、SNR=[0,10]、2 个多普勒点）调用主流程，断言返回的结果字典含 `pd_vs_snr`、`pd_vs_doppler`、`roc` 三个键，且每条曲线长度与扫描点数一致。
测试 `test_exp_afdm_beats_ofdm_at_high_doppler`：在 velocity=120 m/s（高多普勒）、SNR=10 dB 下，AFDM 的 `pd_at_pfa(1e-2)` ≥ OFDM 的 `pd_at_pfa(1e-2)`（核心论点的回归保护）。

- [ ] **Step 2: 定义最小接口契约**

```
def run_experiment(cfg, quick=False) -> dict
    扫 SNR 网格（静止目标）得 pd_vs_snr；扫 velocity 网格（固定 SNR）得 pd_vs_doppler；
    固定一配置得 roc。每个条目对 ofdm/afdm/rss 三法并列。返回嵌套 dict + 同时存 CSV/PNG。

def main(argv=None) -> int
    解析 --quick / --mc / --pfa，调用 run_experiment，保存图与 CSV，返回 0。
```

输出产物：
- `out_sensing/pd_vs_snr.png`（静止目标，三法）
- `out_sensing/pd_vs_doppler.png`（固定 SNR，三法，突出 AFDM 高多普勒优势）
- `out_sensing/roc_compare.png`
- `out_sensing/sensing_results.csv`

- [ ] **Step 3: 运行测试确认失败**

Run: `pytest Tests/python/test_exp_sensing_smoke.py -v`
Expected: FAIL。

- [ ] **Step 4: 实现以满足契约**

复用 Task 8 的 `run_detection_mc` + Task 6 指标层；多普勒扫描是体现 AFDM 优势的关键维度，务必覆盖到 OFDM 明显退化的速度区间。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest Tests/python/test_exp_sensing_smoke.py -v`
Expected: PASS。

- [ ] **Step 6: 产出可见物 + 提交**

Run: `python Sim/experiments/py_correlated/exp_sensing_ofdm_vs_afdm.py --quick` → 4 个产物文件生成；人工查看 `pd_vs_doppler.png` 确认 AFDM 曲线在高多普勒区高于 OFDM。

```bash
git add Sim/experiments/py_correlated/exp_sensing_ofdm_vs_afdm.py Tests/python/test_exp_sensing_smoke.py
git commit -m "feat(P10-Janus-v1): T9 OFDM/AFDM/RSS 主对比实验 + Pd/ROC 图"
```

---

### Task 10: 全量运行、结论笔记与记忆更新

把 quick 之外的全量结果跑出来，沉淀成可向老师汇报的结论文档，并更新项目记忆。

**Files:**
- Create: `docs/diagnostics/2026-06-02-P10-janus-v1-afdm-sensing-feasibility.md`
- Create: `docs/memory/afdm_sensing_detection.md`
- Modify: `docs/memory/MEMORY.md`（新增一行索引）

- [ ] **Step 1: 全量运行**

Run: `python Sim/experiments/py_correlated/exp_sensing_ofdm_vs_afdm.py --mc 500`
产物：`out_sensing/` 下 3 张 PNG + CSV（全量统计）。

- [ ] **Step 2: 全测试回归**

Run: `pytest Tests/python/test_radar_channel.py Tests/python/test_ofdm_waveform.py Tests/python/test_ofdm_detector.py Tests/python/test_afdm_waveform.py Tests/python/test_afdm_detector.py Tests/python/test_detection_metrics.py Tests/python/test_rss_detector.py Tests/python/test_sensing_mc.py Tests/python/test_exp_sensing_smoke.py -v`
Expected: 全绿。

- [ ] **Step 3: 写结论笔记**

`docs/diagnostics/2026-06-02-P10-janus-v1-afdm-sensing-feasibility.md` 内容：方法映射表（论文 OFDM 各步 → AFDM 对应件 → 复用模块）、三法 Pd-SNR/Pd-Doppler/ROC 结果数值、AFDM 相对 OFDM 在高多普勒的增益量化、局限（分数延迟泄漏、单目标假设、未含杂波）、后续硬件（USRP）路径。

- [ ] **Step 4: 更新记忆**

`docs/memory/afdm_sensing_detection.md`：记录本阶段把 OFDM 延迟频谱检测迁移到 AFDM DAFT 峰值检测的结论与模块入口；`MEMORY.md` 加一行索引指向它。

- [ ] **Step 5: 提交**

```bash
git add docs/diagnostics/2026-06-02-P10-janus-v1-afdm-sensing-feasibility.md docs/memory/afdm_sensing_detection.md docs/memory/MEMORY.md
git commit -m "feat(P10-Janus-v1): T10 全量结果 + 可行性结论笔记 + 记忆更新"
```

---

## 验收标准（Definition of Done）

- 9 个测试文件在 `pytest` 下全绿。
- `out_sensing/` 下存在 `pd_vs_snr.png`、`pd_vs_doppler.png`、`roc_compare.png`、`sensing_results.csv`。
- `pd_vs_doppler.png` 显示：随目标多普勒增大，OFDM 的 Pd 明显下降，AFDM 的 Pd 维持，二者差距随多普勒拉大；RSS 在所有点最低。
- 结论笔记给出 AFDM 相对 OFDM 在高多普勒下 Pd 增益的具体数值与适用范围。

## 风险与边界

- 分数延迟/多普勒经 Dirichlet 泄漏会展宽峰，影响门限稳定性；Task 5 用经验门限兜住 Pfa，必要时启用 `cfar.py` 的 M_eff 修正。
- 本计划只覆盖单目标、无杂波、已知发射序列的有源探测，与论文范围对齐；多目标与杂波留作 P10 后续 v2。
- USRP 硬件复现不在本计划范围，作为后续阶段；`detection_frontends.py` 的硬件友好设计为其预留接口。

## 自检结果

- Spec 覆盖：论文延迟频谱（T2/T3）、峰值统计量（T3）、Gumbel/3σ 门限（T3）、RSS 对比（T7）、检测指标（T6）、AFDM 迁移（T4/T5）、对比实验（T9）均有对应任务。
- 签名一致性：`empirical_threshold`/`pd_at_pfa`（T6）被 T7/T8/T9 复用，命名统一；`compute_chirp_params`（既有）被 T4 复用，未改名。
- 无占位符、无实现代码片段（仅命令与签名）。
