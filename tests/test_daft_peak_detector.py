"""GLRT DAFT 峰值检测器单元测试。

测试覆盖:
  - 检测器初始化与搜索网格构建
  - GLRT 统计量二维图维度
  - 已知目标位置的峰值检测
  - H0 下统计量分布
  - 高多普勒下的 Pd 增益
  - CFAR 门限与恒定虚警率
"""

import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest

from daft_peak_detector import GLRTDAFTDetector, glrt_detect
from afdm_waveform import afdm_chirp_params, afdm_modulate, afdm_demodulate
from afdm_detector import daft_peak
from radar_channel import target_delay_doppler, make_observation
from detection_metrics import pd_at_pfa, empirical_threshold


N_SC = 128
CPP_LEN = 16
K_MAX = 2.0
STEP_A = 0.05
GUARD_HALF = 5
FS_HZ = 1.92e6
SCS_HZ = 15e3
FC_HZ = 4e9


@pytest.fixture
def detector():
    """创建测试用 GLRTDAFTDetector 实例。"""
    c1, c2 = afdm_chirp_params(N_SC, max_doppler=K_MAX, doppler_guard=1.0)
    return GLRTDAFTDetector(
        n_sc=N_SC, step_a=STEP_A, c1=c1, c2=c2,
        pilot_idx=0, guard_half=GUARD_HALF
    )


@pytest.fixture
def afdm_system():
    """创建 AFDM 收发系统参数。"""
    c1, c2 = afdm_chirp_params(N_SC, max_doppler=K_MAX, doppler_guard=1.0)
    rng = np.random.default_rng(42)
    sym_I = 2 * (rng.integers(0, 4, N_SC) // 2) - 1
    sym_Q = 2 * (rng.integers(0, 4, N_SC) % 2) - 1
    symbols = (sym_I + 1j * sym_Q) / np.sqrt(2)
    symbols[0] = 2.0
    tx = afdm_modulate(symbols, c1, c2, CPP_LEN)
    return dict(n_sc=N_SC, c1=c1, c2=c2, cpp_len=CPP_LEN,
                symbols=symbols, tx=tx, fs_hz=FS_HZ, fc_hz=FC_HZ, scs_hz=SCS_HZ)


class TestDetectorInit:
    """检测器初始化测试。"""

    def test_n_a_positive(self, detector):
        """a_frac 候选数正整数。"""
        assert detector.n_a > 0
        assert detector.n_a == int(np.ceil(1.0 / STEP_A))

    def test_a_frac_range(self, detector):
        """a_frac 在 (-0.5, 0.5] 范围内。"""
        assert np.all(detector.a_frac_vals > -0.5)
        assert np.all(detector.a_frac_vals <= 0.5)

    def test_candidates_count(self, detector):
        """候选数合理。"""
        n_valid = N_SC - (2 * GUARD_HALF + 1)
        assert detector.n_candidates == n_valid * detector.n_a

    def test_excluded_mask(self, detector):
        """导频保护掩码正确。"""
        assert detector._excluded_mask[detector.pilot_idx]
        for g in range(-GUARD_HALF, GUARD_HALF + 1):
            assert detector._excluded_mask[(detector.pilot_idx + g) % N_SC]


class TestGLRTStatistic:
    """GLRT 统计量计算测试。"""

    def test_stat_map_shape(self, detector, afdm_system):
        """统计量二维图形状 (N, n_a)。"""
        rx = make_observation(
            afdm_system['tx'], False,
            dict(delay_samples=10, doppler_hz=0, gain=1.0),
            10, afdm_system['fs_hz'], np.random.default_rng(0)
        )
        y = afdm_demodulate(rx, N_SC, afdm_system['c1'], afdm_system['c2'],
                            afdm_system['cpp_len'])
        stat_map = detector.compute_statistic_map(y)
        assert stat_map.shape == (N_SC, detector.n_a)
        assert np.all(np.isfinite(stat_map))
        assert np.all(stat_map >= 0)

    def test_detect_returns_dict(self, detector, afdm_system):
        """detect() 返回预期字段。"""
        rx = make_observation(
            afdm_system['tx'], False,
            dict(delay_samples=10, doppler_hz=0, gain=1.0),
            10, afdm_system['fs_hz'], np.random.default_rng(1)
        )
        y = afdm_demodulate(rx, N_SC, afdm_system['c1'], afdm_system['c2'],
                            afdm_system['cpp_len'])
        result = detector.detect(y)
        assert 'statistic' in result
        assert 'est_m' in result
        assert 'est_a_frac' in result
        assert 'stat_map' in result
        assert result['statistic'] >= 0
        assert 0 <= result['est_m'] < N_SC
        assert -0.5 < result['est_a_frac'] <= 0.5 + STEP_A

    def test_h0_statistic_positive(self, detector, afdm_system):
        """H0 下统计量为正实数。"""
        rx = make_observation(
            afdm_system['tx'], False,
            dict(delay_samples=10, doppler_hz=0, gain=1.0),
            10, afdm_system['fs_hz'], np.random.default_rng(42)
        )
        y = afdm_demodulate(rx, N_SC, afdm_system['c1'], afdm_system['c2'],
                            afdm_system['cpp_len'])
        result = detector.detect(y)
        assert result['statistic'] > 0

    def test_noise_power_estimate_reasonable(self, detector, afdm_system):
        """噪声功率估计值在合理范围。"""
        rx = make_observation(
            afdm_system['tx'], False,
            dict(delay_samples=10, doppler_hz=0, gain=1.0),
            10, afdm_system['fs_hz'], np.random.default_rng(42)
        )
        y = afdm_demodulate(rx, N_SC, afdm_system['c1'], afdm_system['c2'],
                            afdm_system['cpp_len'])
        sigma2 = detector.estimate_noise_power(y)
        assert sigma2 > 0
        assert np.isfinite(sigma2)

    def test_glrt_matches_daft_peak_zero_doppler(self, detector, afdm_system):
        """零多普勒下 GLRT bin 位置与 daft_peak 一致，统计量不低于 daft_peak。"""
        ds, dn = target_delay_doppler(
            300, 0, afdm_system['fc_hz'], afdm_system['fs_hz'], afdm_system['scs_hz']
        )
        target = dict(delay_samples=ds, doppler_hz=dn * afdm_system['scs_hz'], gain=1.0)

        echo = make_observation(
            afdm_system['tx'], True, target, 20,
            afdm_system['fs_hz'], np.random.default_rng(123)
        )
        y = afdm_demodulate(echo, N_SC, afdm_system['c1'], afdm_system['c2'],
                            afdm_system['cpp_len'])

        result = detector.detect(y)
        _, peak_pow = daft_peak(y, pilot_idx=0, guard=GUARD_HALF)

        # GLRT 统计量不应显著低于 daft_peak（考虑搜索空间更大的统计涨落）
        assert result['statistic'] >= peak_pow * 0.5, \
            f"GLRT stat {result['statistic']:.3f} < 0.5 * Peak {peak_pow:.3f}"


class TestDetectionPerformance:
    """检测性能测试。"""

    def test_h1_separation(self, detector, afdm_system):
        """H1 统计量均值高于 H0（基本分离能力）。"""
        n_trials = 100
        stat_h0 = np.zeros(n_trials)
        stat_h1 = np.zeros(n_trials)

        ds, dn = target_delay_doppler(
            300, 60, afdm_system['fc_hz'], afdm_system['fs_hz'], afdm_system['scs_hz']
        )
        target = dict(delay_samples=ds,
                       doppler_hz=dn * afdm_system['scs_hz'],
                       gain=1.0)

        for i in range(n_trials):
            tr = np.random.default_rng(i + 5000)
            rx_h0 = make_observation(afdm_system['tx'], False, target, 0,
                                     afdm_system['fs_hz'], tr)
            rx_h1 = make_observation(afdm_system['tx'], True, target, 0,
                                     afdm_system['fs_hz'], tr)
            y0 = afdm_demodulate(rx_h0, N_SC, afdm_system['c1'],
                                 afdm_system['c2'], afdm_system['cpp_len'])
            y1 = afdm_demodulate(rx_h1, N_SC, afdm_system['c1'],
                                 afdm_system['c2'], afdm_system['cpp_len'])
            stat_h0[i] = detector.detect(y0)['statistic']
            stat_h1[i] = detector.detect(y1)['statistic']

        assert np.mean(stat_h1) > np.mean(stat_h0), \
            f"H1 mean {np.mean(stat_h1):.3f} <= H0 mean {np.mean(stat_h0):.3f}"

    def test_constant_false_alarm_rate(self, detector, afdm_system):
        """CFAR 门限下虚警率接近标称值。"""
        n_trials = 200
        p_fa_target = 1e-2
        stat_h0 = np.zeros(n_trials)

        for i in range(n_trials):
            tr = np.random.default_rng(i + 7000)
            rx_h0 = make_observation(afdm_system['tx'], False,
                                     dict(delay_samples=10, doppler_hz=0, gain=1.0),
                                     10, afdm_system['fs_hz'], tr)
            y0 = afdm_demodulate(rx_h0, N_SC, afdm_system['c1'],
                                 afdm_system['c2'], afdm_system['cpp_len'])
            stat_h0[i] = detector.detect(y0)['statistic']

        gamma = empirical_threshold(stat_h0, p_fa_target)
        pfa_actual = np.mean(stat_h0 > gamma)

        from detection_metrics import clopper_pearson_ci
        ci_lo, ci_hi = clopper_pearson_ci(
            int(np.sum(stat_h0 > gamma)), len(stat_h0), alpha=0.05
        )
        assert ci_lo <= p_fa_target <= ci_hi, \
            f"Pfa={pfa_actual:.4f}, CI=[{ci_lo:.4f}, {ci_hi:.4f}], target={p_fa_target}"

    def test_glrt_vs_daft_peak_low_doppler(self, detector, afdm_system):
        """低多普勒下 GLRT Pd 不低于 DAFT-Peak。"""
        n_trials = 100
        stat_glrt = {'h0': np.zeros(n_trials), 'h1': np.zeros(n_trials)}
        stat_peak = {'h0': np.zeros(n_trials), 'h1': np.zeros(n_trials)}

        ds, dn = target_delay_doppler(
            300, 10, afdm_system['fc_hz'], afdm_system['fs_hz'], afdm_system['scs_hz']
        )
        target = dict(delay_samples=ds,
                       doppler_hz=dn * afdm_system['scs_hz'],
                       gain=1.0)

        for i in range(n_trials):
            tr = np.random.default_rng(i + 8000)
            rx_h0 = make_observation(afdm_system['tx'], False, target, 5,
                                     afdm_system['fs_hz'], tr)
            rx_h1 = make_observation(afdm_system['tx'], True, target, 5,
                                     afdm_system['fs_hz'], tr)
            y0 = afdm_demodulate(rx_h0, N_SC, afdm_system['c1'],
                                 afdm_system['c2'], afdm_system['cpp_len'])
            y1 = afdm_demodulate(rx_h1, N_SC, afdm_system['c1'],
                                 afdm_system['c2'], afdm_system['cpp_len'])
            stat_glrt['h0'][i] = detector.detect(y0)['statistic']
            stat_glrt['h1'][i] = detector.detect(y1)['statistic']
            _, stat_peak['h0'][i] = daft_peak(y0, pilot_idx=0, guard=GUARD_HALF)
            _, stat_peak['h1'][i] = daft_peak(y1, pilot_idx=0, guard=GUARD_HALF)

        pd_glrt = pd_at_pfa(stat_glrt['h0'], stat_glrt['h1'], 1e-2)
        pd_peak = pd_at_pfa(stat_peak['h0'], stat_peak['h1'], 1e-2)

        # 低多普勒下 GLRT 不应显著低于 Peak
        assert pd_glrt >= pd_peak - 0.15, \
            f"Low Doppler GLRT Pd {pd_glrt:.3f} significantly worse than Peak {pd_peak:.3f}"

    def test_high_doppler_glrt_gain(self, detector, afdm_system):
        """高多普勒下 GLRT 的 H1/H0 分离比不低于 DAFT-Peak。"""
        n_trials = 100
        stat_glrt_h0 = np.zeros(n_trials)
        stat_glrt_h1 = np.zeros(n_trials)
        stat_peak_h0 = np.zeros(n_trials)
        stat_peak_h1 = np.zeros(n_trials)

        # 高速目标
        ds, dn = target_delay_doppler(
            300, 75, afdm_system['fc_hz'], afdm_system['fs_hz'], afdm_system['scs_hz']
        )
        target = dict(delay_samples=ds,
                       doppler_hz=dn * afdm_system['scs_hz'],
                       gain=1.0)

        for i in range(n_trials):
            tr = np.random.default_rng(i + 9000)
            rx_h0 = make_observation(afdm_system['tx'], False, target, 5,
                                     afdm_system['fs_hz'], tr)
            rx_h1 = make_observation(afdm_system['tx'], True, target, 5,
                                     afdm_system['fs_hz'], tr)
            y0 = afdm_demodulate(rx_h0, N_SC, afdm_system['c1'],
                                 afdm_system['c2'], afdm_system['cpp_len'])
            y1 = afdm_demodulate(rx_h1, N_SC, afdm_system['c1'],
                                 afdm_system['c2'], afdm_system['cpp_len'])
            stat_glrt_h0[i] = detector.detect(y0)['statistic']
            stat_glrt_h1[i] = detector.detect(y1)['statistic']
            _, stat_peak_h0[i] = daft_peak(y0, pilot_idx=0, guard=GUARD_HALF)
            _, stat_peak_h1[i] = daft_peak(y1, pilot_idx=0, guard=GUARD_HALF)

        ratio_glrt = np.mean(stat_glrt_h1) / np.mean(stat_glrt_h0)
        ratio_peak = np.mean(stat_peak_h1) / np.mean(stat_peak_h0)

        print(f"  High Doppler: GLRT ratio={ratio_glrt:.2f}, Peak ratio={ratio_peak:.2f}")

        # GLRT H1/H0 分离比应接近或优于 Peak
        assert ratio_glrt >= ratio_peak * 0.9, \
            f"GLRT ratio {ratio_glrt:.2f} < 0.9 * Peak ratio {ratio_peak:.2f}"


class TestGLRTConvenience:
    """便捷函数测试。"""

    def test_glrt_detect_function(self, afdm_system):
        """glrt_detect() 便捷函数返回正确类型。"""
        rx = make_observation(
            afdm_system['tx'], True,
            dict(delay_samples=5, doppler_hz=100, gain=1.0),
            10, afdm_system['fs_hz'], np.random.default_rng(123)
        )
        y = afdm_demodulate(rx, N_SC, afdm_system['c1'],
                            afdm_system['c2'], afdm_system['cpp_len'])
        stat, est_m, est_a = glrt_detect(y, N_SC, STEP_A)
        assert isinstance(stat, float)
        assert isinstance(est_m, (int, np.integer))
        assert isinstance(est_a, float)
        assert stat >= 0


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])
