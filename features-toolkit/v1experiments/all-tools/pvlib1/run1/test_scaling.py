"""Tests for the Wavelet Variability Model implementation."""

import numpy as np
import pytest

from .. import scaling


def test_wvm_init():
    """Test WVM initialization."""
    kt = np.array([1.0, 0.8, 0.6, 0.9, 1.1])
    wvm = scaling.WaveletVariabilityModel(kt, 10.0, 300)
    assert isinstance(wvm, scaling.WaveletVariabilityModel)
    assert np.allclose(wvm.kt, kt)
    assert wvm.plant_size_mw == 10.0
    assert wvm.timedelta == 300.0
    assert wvm.wavelet == 'haar'


def test_wvm_smoothing():
    """Test that spatial smoothing reduces variability."""
    # Create synthetic clear sky index with high variability
    t = np.linspace(0, 2*np.pi, 100)
    kt = 1.0 + 0.3*np.sin(10*t)
    
    wvm = scaling.WaveletVariabilityModel(kt, 100.0, 60)
    smoothed_kt = wvm.calculate_spatial_smoothing()
    
    # Check that smoothing reduces variability
    original_var = np.var(kt)
    smoothed_var = np.var(smoothed_kt)
    assert smoothed_var < original_var
    
    # Check that mean is approximately preserved
    assert np.isclose(np.mean(kt), np.mean(smoothed_kt), rtol=0.01)
    
    # Check that values remain physical
    assert np.all(smoothed_kt >= 0)


def test_wvm_vr_scaling():
    """Test that variability reduction scales with plant size."""
    kt = np.random.normal(1.0, 0.2, 100)
    
    # Compare smoothing for different plant sizes
    wvm_small = scaling.WaveletVariabilityModel(kt, 1.0, 60)
    wvm_large = scaling.WaveletVariabilityModel(kt, 100.0, 60)
    
    smoothed_small = wvm_small.calculate_spatial_smoothing()
    smoothed_large = wvm_large.calculate_spatial_smoothing()
    
    # Larger plant should have more smoothing
    var_small = np.var(smoothed_small)
    var_large = np.var(smoothed_large)
    assert var_large < var_small