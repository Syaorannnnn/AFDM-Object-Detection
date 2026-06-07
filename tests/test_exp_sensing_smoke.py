"""Smoke tests for the main OFDM vs AFDM vs RSS comparison experiment (T9-P10-Janus-v1)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import pytest
from exp_sensing_ofdm_vs_afdm import run_experiment


def test_run_experiment_quick():
    """Quick smoke test: run with --quick flag and verify output dict structure."""
    result = run_experiment(quick=True)
    assert isinstance(result, dict)
    for key in ['pd_vs_snr', 'pd_vs_doppler', 'roc']:
        assert key in result
