import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np

from afdm_waveform import afdm_chirp_params
from hifi_estimation import HifiAFDMEstimator
from radar_channel import target_delay_doppler
from sensing_mc import _apply_cyclic_delay_doppler, _generate_afdm_symbols


def test_hifi_phase_recovers_fractional_delay_and_doppler_without_noise():
    """验证高精度估计器在无噪声分数延迟信道下恢复目标参数。"""
    n_sc = 512
    fs_hz = 7.68e6
    scs_hz = 15e3
    fc_hz = 3.5e9
    c1, c2 = afdm_chirp_params(n_sc, max_doppler=200.0, doppler_guard=20.0)

    rng = np.random.default_rng(42)
    tx_symbols = _generate_afdm_symbols(n_sc, rng)
    estimator = HifiAFDMEstimator(
        n_sc=n_sc,
        c1=c1,
        c2=c2,
        fs_hz=fs_hz,
        scs_hz=scs_hz,
        fc_hz=fc_hz,
        tx_symbols=tx_symbols,
        method="fft_phase_slope",
    )

    true_delay, true_doppler_norm = target_delay_doppler(
        300.0, 60.0, fc_hz, fs_hz, scs_hz)
    rx_time = _apply_cyclic_delay_doppler(
        estimator.tx_useful, true_delay, true_doppler_norm, n_sc)

    result = estimator.estimate(rx_time)

    assert abs(result["delay_total"] - true_delay) < 1e-3
    assert abs(result["nu_frac"] - true_doppler_norm) < 1e-4
    assert abs(result["velocity_mps"] - 60.0) < 0.1
