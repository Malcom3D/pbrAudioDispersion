# Copyright (C) 2025 Malcom3D <malcom3d.gpl@gmail.com>
#
# This file is part of pbrAudio.
#
# pbrAudio is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# pbrAudio is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with pbrAudio.  If not, see <https://www.gnu.org/licenses/>.
# SPDX-License-Identifier: GPL-3.0-or-later

import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field

@dataclass
class ModalRadiator:
    """
    Represents a single modal radiator with its dispersion characteristics.
    Each mode radiates sound with a specific directivity pattern based on
    the mode shape and the object's geometry.
    """
    mode_idx: int
    frequency: float  # Hz
    t60: float  # Decay time in seconds
    gain: float  # Mode gain at reference vertex
    radiation_pattern: np.ndarray  # Shape (n_directions, 2) - azimuth, elevation pairs
    radiation_strength: np.ndarray  # Shape (n_directions,) - relative radiation strength
    
    # Modal shape information
    mode_order: Tuple[int, int, int]  # (l, m, n) for rectangular, or (l, m) for spherical
    nodal_lines: List[np.ndarray]  # Lines of zero displacement
    
    # Frequency-dependent directivity
    directivity_center: float  # Hz - frequency of maximum directivity

    def get_init_radiation_at_direction(self, azimuth: float, elevation: float) -> float:
        """
        Get radiation strength for a specific direction using interpolation.
        """
        from scipy.interpolate import griddata

        points = self.radiation_pattern
        values = self.radiation_strength

        # Interpolate at the requested direction
        result = griddata(points, values, np.array([[azimuth, elevation]]),
                         method='linear', fill_value=0.0)

        return float(result[0])
    
    def get_radiation_at_direction(self, ray_origins: np.ndarray, ray_directions: np.ndarray, mesh_center: np.ndarray, sound_speed: float) -> np.ndarray:
        """
        Get radiation strength for a specific direction using interpolation.

        Args:
            ray_origins: Shape (n_rays, 3) - mesh centroids in world/local coords
            ray_directions: Shape (n_rays, 3) - face normals (unit vectors)
            mesh_center: Shape (1,3) - reference center of the original mesh
            sound_speed: float - outside medium sound speed

        Returns:
            strengths: Shape (n_rays,) - radiation strength per ray (0-1)
        """
        from scipy.interpolate import griddata

        n_rays = ray_origins.shape[0]

        # Normalize ray directions to be safe
        dirs = ray_directions / np.linalg.norm(ray_directions, axis=1, keepdims=True)

        # Compute vector from mesh center to each ray origin
        rel_positions = ray_origins - mesh_center  # (n_rays, 3)

        # Convert direction vectors to spherical coordinates (azimuth, elevation)
        azimuths = np.arctan2(dirs[:, 1], dirs[:, 0])
        elevations = np.arcsin(np.clip(dirs[:, 2], -1.0, 1.0))

        # Query the radiator's sampled radiation pattern at these directions
        query_points = np.column_stack([azimuths, elevations])  # (n_rays, 2)

        # Interpolate the radiator's radiation strength at each ray direction
        strengths = griddata(
            self.radiation_pattern,
            self.radiation_strength,
            query_points,
            method='linear',
            fill_value=0.0,
        )

        # Handle any NaNs from interpolation (e.g., outside convex hull)
        strengths = np.nan_to_num(strengths, nan=0.0)

        # Position-dependent phase/amplitude weighting.
        k = 2.0 * np.pi * self.frequency / sound_speed  # wavenumber

        # Projection of relative position onto radiation direction
        projection = np.sum(rel_positions * dirs, axis=1)  # (n_rays,)

        # Phase factor (real part)
        phase_weight = np.cos(k * projection)

        # Clamp to avoid sign flips dominating; use absolute or rectified
        phase_weight = np.abs(phase_weight)

        # Normalize phase_weight to [0, 1] range for stability
        if np.max(phase_weight) > 0:
            phase_weight = phase_weight / np.max(phase_weight)

        # Combine: interpolation strength * position weighting
        strengths = strengths * phase_weight

        # Final normalization to [0, 1] per mode
        max_s = np.max(np.abs(strengths))
        if max_s > 0:
            strengths = strengths / max_s

        return strengths
        
@dataclass
class ObjectDispersionPattern:
    """
    Complete dispersion pattern for an object, combining all modal radiators.
    """
    obj_idx: int
    obj_name: str
    n_modes: int
    n_vertices: int

    # Modal radiators
    radiators: List[ModalRadiator]
    
    # Overall radiation characteristics
    center_of_radiation: np.ndarray  # 3D position (world coordinates)
    radiation_radius: float  # Effective radius for radiation
    
    # Frequency-dependent dispersion
    frequency_response: np.ndarray  # Shape (n_freq_bins,)
    frequency_bins: np.ndarray  # Hz
    
    # Spatial dispersion (spherical harmonics decomposition)
    spatial_harmonics: np.ndarray  # Shape (n_harmonics, n_freq_bins)
    
    # Energy distribution
    energy_per_mode: np.ndarray  # Shape (n_modes,)
    total_radiated_energy: float

    # Asked number of rays for rebuild check
    asked_rays: int = None

    # Cached rays data
    mesh_center: np.ndarray = None
    ray_origins: np.ndarray = None
    ray_directions: np.ndarray = None

    def get_radiation_pattern(self, frequency: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get radiation pattern at a specific frequency.
        Returns (directions, strengths)
        """
        # Find nearest frequency bin
        freq_idx = np.argmin(np.abs(self.frequency_bins - frequency))
        
        # Combine spatial harmonics with frequency response
        directions = np.array([r.radiation_pattern for r in self.radiators])
        strengths = np.array([r.radiation_strength for r in self.radiators])
        
        # Weight by frequency response
        freq_weight = self.frequency_response[freq_idx]
        
        return directions, strengths * freq_weight
    
    def get_directivity_index(self, frequency: float) -> float:
        """
        Calculate directivity index (DI) at a given frequency.
        DI = 10 * log10(Q), where Q is the directivity factor.
        """
        directions, strengths = self.get_radiation_pattern(frequency)
        
        # Calculate directivity factor
        mean_strength = np.mean(strengths)
        max_strength = np.max(strengths)
        
        if mean_strength > 0:
            Q = max_strength / mean_strength
            DI = 10 * np.log10(Q)
        else:
            DI = 0.0
        
        return DI
