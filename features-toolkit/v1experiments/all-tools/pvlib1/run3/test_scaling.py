"""
Tests for scaling module.
"""

import numpy as np
import pytest
from .. import scaling


def test_calculate_vr():
    """Test the VR factor calculation."""
    plant_size = 10  # 10 MW
    timescale = 300  # 5 minutes in seconds
    vr = scaling.calculate_vr(plant_size, timescale)
    assert 0 < vr <= 1  # VR should be between 0 and 1


def test_calculate_wavelet_variability():
    """Test the wavelet variability calculation."""
    # Create sample clear sky index data
    rng = np.random.default_rng(seed=42)
    csi = 0.8 + 0.2 * rng.random(128)  # Random CSI around 0.8
    plant_size = 10  # 10 MW
    timedelta = 60  # 1-minute data
    
    smoothed = scaling.calculate_wavelet_variability(csi, plant_size, timedelta)
    
    # Check output properties
    assert len(smoothed) == len(csi)
    assert np.all(smoothed >= 0)  # CSI should be non-negative
    
    # Smoothed data should have lower variance
    assert np.var(smoothed) <= np.var(csi)


def test_wavelet_variability_input_validation():
    """Test input validation for wavelet variability calculation."""
    with pytest.raises(ValueError):
        # Test with invalid plant size
        csi = np.ones(128)
        scaling.calculate_wavelet_variability(csi, -1, 60)
    
    with pytest.raises(ValueError):
        # Test with invalid timedelta
        csi = np.ones(128)
        scaling.calculate_wavelet_variability(csi, 10, -60)