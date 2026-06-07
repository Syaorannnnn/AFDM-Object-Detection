import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import pytest
from sensing_mc import run_detection_mc, DEFAULT_CFG

# Get a default cfg with chirp params computed
from afdm_waveform import afdm_chirp_params


@pytest.fixture
def cfg():
    c = DEFAULT_CFG.copy()
    c1, c2 = afdm_chirp_params(c['n_sc'], max_doppler=200.0, doppler_guard=20.0)
    c['c1'] = c1
    c['c2'] = c2
    return c


DEFAULT_TARGET = {"delay_samples": 15, "doppler_hz": 100, "gain": 1.0}


def test_run_detection_mc_ofdm(cfg):
    result = run_detection_mc('ofdm', snr_db=10, target=DEFAULT_TARGET, n_trials=10, cfg=cfg, seed=0)
    assert 'stat_h0' in result and 'stat_h1' in result
    assert len(result['stat_h0']) == len(result['stat_h1']) == 10


def test_run_detection_mc_afdm(cfg):
    result = run_detection_mc('afdm', snr_db=10, target=DEFAULT_TARGET, n_trials=10, cfg=cfg, seed=0)
    assert 'stat_h0' in result and 'stat_h1' in result


def test_run_detection_mc_rss(cfg):
    result = run_detection_mc('rss', snr_db=10, target=DEFAULT_TARGET, n_trials=10, cfg=cfg, seed=0)
    assert 'stat_h0' in result and 'stat_h1' in result
