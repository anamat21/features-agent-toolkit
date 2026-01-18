"""
Tests for scaling module.
"""

import numpy as np
from numpy.testing import assert_allclose
import pytest
from pvlib import scaling


def test_wvm_smooth_basic():
    # Test with simple sinusoidal input
    t = np.linspace(0, 24, 289)  # 5-min data for one day
    clearsky_index = 0.5 * np.sin(2*np.pi*t/24) + 1
    timestep = 300  # 5 minutes in seconds
    plant_size_mw = 100
    
    result = scaling.wvm_smooth(clearsky_index, timestep, plant_size_mw)
    
    assert isinstance(result, np.ndarray)
    assert len(result) == len(clearsky_index)
    assert np.all(np.isfinite(result))
    # Smoothed signal should have less variation
    assert np.std(result) < np.std(clearsky_index)


def test_wvm_smooth_input_validation():
    # Test invalid inputs
    with pytest.raises(ValueError):
        scaling.wvm_smooth([1, 2, np.nan], 300, 100)
    
    with pytest.raises(ValueError):
        scaling.wvm_smooth([1, 2, 3], -1, 100)
        
    with pytest.raises(ValueError):
        scaling.wvm_smooth([1, 2, 3], 300, -1)


def test_wvm_smooth_edge_cases():
    # Test constant input
    clearsky_index = np.ones(100)
    result = scaling.wvm_smooth(clearsky_index, 300, 100)
    assert_allclose(result, clearsky_index, atol=1e-10)
    
    # Test very small plant
    result_small = scaling.wvm_smooth([1, 0.5, 1], 300, 0.001)
    # Small plants should show minimal smoothing
    assert_allclose(result_small, [1, 0.5, 1], atol=0.1)
    
    # Test very large plant
    csi = np.array([1, 0.5, 1])
    result_large = scaling.wvm_smooth(csi, 300, 1000)
    # Large plants should show significant smoothing
    assert np.std(result_large) < np.std(csi)