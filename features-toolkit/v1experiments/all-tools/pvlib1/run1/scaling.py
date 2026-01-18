"""
Wavelet Variability Model (WVM) for calculating spatial smoothing of irradiance.

The WVM implementation is based on the work of M. Lave et al. and is used to
simulate the spatial smoothing of irradiance over a large PV plant area.
"""

import numpy as np
import pywt


class WaveletVariabilityModel:
    """
    Implementation of the Wavelet Variability Model (WVM) for spatial smoothing
    of clear sky index time series data.
    
    Parameters
    ----------
    clear_sky_index : array-like
        Clear sky index time series
    plant_size_mw : float
        Size of the PV plant in megawatts
    timedelta : float
        Time step of the data in seconds
    wavelet : str, optional
        Wavelet type to use for the decomposition (default: 'haar')
        
    References
    ----------
    [1] M. Lave, J. Kleissl and J.S. Stein, "A Wavelet-Based Variability Model
    (WVM) for Solar PV Power Plants," IEEE Transactions on Sustainable Energy
    """
    
    def __init__(self, clear_sky_index, plant_size_mw, timedelta, wavelet='haar'):
        self.kt = np.array(clear_sky_index)
        self.plant_size_mw = float(plant_size_mw)
        self.timedelta = float(timedelta)
        self.wavelet = wavelet
        
        # Calculate plant dimensions assuming square layout
        self.plant_length = np.sqrt(self.plant_size_mw * 10000)  # in meters
        
    def _calculate_vr(self, wavelet_level):
        """
        Calculate the variability reduction (VR) for a given wavelet decomposition level.
        
        Parameters
        ----------
        wavelet_level : int
            The wavelet decomposition level
            
        Returns
        -------
        float
            Variability reduction factor
        """
        # Time period represented by this wavelet level
        period = self.timedelta * 2**wavelet_level
        
        # Calculate correlation length based on Lave's equations
        if period < 600:  # Less than 10 minutes
            correlation_length = 200
        else:
            correlation_length = 2000
            
        # Calculate VR using Lave's equation
        vr = np.sqrt(1 / (1 + (self.plant_length / correlation_length)**2))
        return vr
    
    def calculate_spatial_smoothing(self):
        """
        Apply the WVM to calculate spatially smoothed clear sky index.
        
        Returns
        -------
        array-like
            Smoothed clear sky index time series
        """
        # Perform wavelet decomposition
        coeffs = pywt.wavedec(self.kt, self.wavelet)
        
        # Apply smoothing to each level except the approximation coefficients
        for level in range(1, len(coeffs)):
            vr = self._calculate_vr(level)
            coeffs[level] *= vr
            
        # Reconstruct the signal
        smoothed_kt = pywt.waverec(coeffs, self.wavelet)
        
        # Ensure the output length matches input length
        smoothed_kt = smoothed_kt[:len(self.kt)]
        
        return smoothed_kt