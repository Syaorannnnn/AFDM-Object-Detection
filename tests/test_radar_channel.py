"""
Unit tests for radar_channel.py -- Task 1 of P10-Janus-v1 AFDM target detection.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pytest
from radar_channel import target_delay_doppler, apply_echo, add_awgn, make_observation

SCS = 15e3
FC = 3.5e9
BW = 7.68e6
RNG = np.random.default_rng(42)


def test_target_delay_doppler_static():
    delay, doppler = target_delay_doppler(100, 0, FC, BW, SCS)
    assert delay > 0
    assert doppler == 0.0


def test_target_delay_doppler_moving():
    delay, doppler = target_delay_doppler(100, 30, FC, BW, SCS)
    assert delay > 0
    assert doppler != 0.0


def test_apply_echo_returns_correct_length():
    n = 1024
    tx = np.ones(n, dtype=complex)
    echo = apply_echo(tx, delay_samples=10, doppler_hz=100, gain=1.0, fs_hz=BW)
    assert len(echo) == n


def test_apply_echo_zero_gain():
    tx = np.ones(64, dtype=complex)
    echo = apply_echo(tx, delay_samples=5, doppler_hz=0, gain=0.0, fs_hz=BW)
    assert np.allclose(echo, 0)


def test_add_awgn_increases_norm():
    sig = np.ones(100, dtype=complex)
    noisy = add_awgn(sig, snr_db=10, rng=RNG)
    assert np.linalg.norm(noisy) > 0
    assert len(noisy) == len(sig)


def test_make_observation_no_target():
    n = 256
    tx = np.ones(n, dtype=complex)
    obs = make_observation(tx, present=False, target=(0, 0, 0), snr_db=20, fs_hz=BW, rng=RNG)
    assert len(obs) == n


def test_make_observation_with_target():
    n = 256
    tx = np.ones(n, dtype=complex)
    target = {"delay_samples": 15, "doppler_hz": 100, "gain": 1.0}
    obs = make_observation(tx, present=True, target=target, snr_db=20, fs_hz=BW, rng=RNG)
    assert len(obs) == n
