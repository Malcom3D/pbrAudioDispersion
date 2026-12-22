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

import os
import copy
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pbrAudioCommon import EntityManager

from ..lib.object_dispersion import ObjectDispersion
from ..lib.dispersion_data import ObjectDispersionPattern

@dataclass
class RayDispersion:
    """ 
    Extension of the ray tracer that uses dispersion patterns
    for more accurate source modeling.
    This version is adapted to work with pbrAudioRay's AcousticEngine.
    """ 
    entity_manager: EntityManager

    def __post_init__(self):
        self.dispersion_calculator = ObjectDispersion(self.entity_manager)
        self.dispersion_cache: Dict[int, ObjectDispersionPattern] = {}

        # Get config
        self.config = self.entity_manager.get('config')
        self.cache_path = self.config.system.cache_path

        # Get frequency bands
        self.frequency_bands = self.entity_manager.get('frequency_bands')
        self.n_bands = len(self.frequency_bands.get_bands())

    def compute(self, obj_idx: int) -> ObjectDispersionPattern:
        """
        Compute dispersion pattern for an object.
        Called by AcousticEngine._add_objects.

        Args:
            obj_idx: Object index

        Returns:
            ObjectDispersionPattern with dispersion information
        """
        # Get or compute dispersion pattern
        if obj_idx not in self.dispersion_cache:
            dispersion = self.dispersion_calculator.compute(obj_idx)
            self.dispersion_cache[obj_idx] = dispersion
        else:
            dispersion = self.dispersion_cache[obj_idx]

        return dispersion

    def get_source_radiation(self, obj_idx: int, frequency: float, direction: np.ndarray, sample_idx: float) -> float:
        """
        Get radiation from an object in a specific direction.

        This is called by the ray tracer when initializing rays.
        """
        # Get or compute dispersion pattern
        if obj_idx not in self.dispersion_cache:
            dispersion = self.compute_for_object(obj_idx)
        else:
            dispersion = self.dispersion_cache[obj_idx]

        # Get radiation strength
        radiation = self.dispersion_calculator.get_radiation_for_ray_tracer(dispersion=dispersion, frequency=frequency, direction=direction)

        return radiation

    def get_initial_ray_distribution(self, obj_idx: int, sample_idx: float, n_rays: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get optimal ray distribution for an object based on its dispersion pattern.

        Returns:
            Tuple of (directions, intensities) for initial rays
        """
        # Get dispersion pattern
        if obj_idx not in self.dispersion_cache:
            dispersion = self.compute_for_object(obj_idx)
        else:
            dispersion = self.dispersion_cache[obj_idx]

        # Generate rays weighted by radiation pattern
        directions = np.zeros((n_rays, 3))
        intensities = np.zeros(n_rays)

        # Use importance sampling based on radiation pattern
        for i in range(n_rays):
            # Random direction
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.arccos(2 * np.random.random() - 1)

            direction = np.array([
                np.sin(phi) * np.cos(theta),
                np.sin(phi) * np.sin(theta),
                np.cos(phi)
            ])

            # Get radiation in this direction
            radiation = 0.0
            for mode_idx, radiator in enumerate(dispersion.radiators):
                mode_radiation = dispersion.get_radiation_pattern(radiator.frequency)
                # Simplified: use the mode's radiation pattern
                radiation += radiator.get_radiation_at_direction(theta, phi - np.pi/2)

            directions[i] = direction
            intensities[i] = max(radiation, 0.0)

        # Normalize intensities
        total_intensity = np.sum(intensities)
        if total_intensity > 0:
            intensities /= total_intensity

        return directions, intensities

    def get_source_positions_and_rays(self, obj_idx: int, sample_idx: float, n_rays: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get source positions and ray directions at object boundaries.

        This is the main function called by AcousticEngine to get
        the initial ray distribution for acoustic propagation.

        Accounts for occluded faces from contact areas (ScoreTrack).

        Args:
            obj_idx: Object index
            sample_idx: Sample index
            n_rays: Number of rays to generate

        Returns:
            Tuple of (source_positions, ray_directions, ray_intensities)
        """
        # Get dispersion pattern
        dispersion = self.compute_for_object(obj_idx)

        # Get trajectory data
        trajectories = self.physics_entity_manager.get('trajectories')
        trajectory = None
        for t_idx, traj in trajectories.items():
            if hasattr(traj, 'obj_idx') and traj.obj_idx == obj_idx:
                trajectory = traj

        if trajectory is None:
            # Fallback: use dispersion center
            source_pos = dispersion.center_of_radiation
        else:
            # Get object position at this sample
            source_pos = trajectory.get_position(sample_idx)
            # Add center of radiation offset
            source_pos = source_pos + dispersion.center_of_radiation

        # Get occluded faces from ScoreTrack (contact areas)
        occluded_vertices = self._get_occluded_vertices(obj_idx, sample_idx)

        # Get ray directions and intensities
        directions, intensities = self.get_initial_ray_distribution(
            obj_idx, sample_idx, n_rays
        )

        # Filter rays that would be occluded by contact areas
        valid_rays = self._filter_occluded_rays(
            source_pos, directions, occluded_vertices, trajectory
        )

        # Apply filtering
        source_positions = np.tile(source_pos, (len(valid_rays), 1))
        ray_directions = directions[valid_rays]
        ray_intensities = intensities[valid_rays]

        # Normalize intensities again
        total_intensity = np.sum(ray_intensities)
        if total_intensity > 0:
            ray_intensities /= total_intensity

        return source_positions, ray_directions, ray_intensities

    def _get_occluded_vertices(
        self,
        obj_idx: int,
        sample_idx: float
    ) -> np.ndarray:
        """
        Get vertices that are occluded by contact areas.

        Args:
            obj_idx: Object index
            sample_idx: Sample index

        Returns:
            Array of occluded vertex indices
        """
#from pbrAudioCommon import SharedTextStorageReader
#r = SharedTextStorageReader(config.storage.shared_storage.shared_path)
#occluded_vertices = r.read(config_obj.hash, "OccludedVertices")



        occluded_vertices = np.array([], dtype=np.int32)

        # Get score tracks
        score_tracks = self.physics_entity_manager.get('score_tracks')

        for s_idx, track in score_tracks.items():
            if track.obj_idx == obj_idx:
                # Check each event for contact at this sample
                for event in track.events:
                    # Get event at this sample
                    sample_idx_int = int(sample_idx)
                    if sample_idx_int < len(event.type):
                        event_type = event.type[sample_idx_int]

                        # If there's contact (type > 0), get occluded vertices
                        if event_type > 0:
                            # Get vertices in contact
                            contact_vertices = np.where(
                                event.vertex_ids[sample_idx_int]
                            )[0]
                            occluded_vertices = np.unique(
                                np.concatenate([occluded_vertices, contact_vertices])
                            )

        return occluded_vertices


    def _filter_occluded_rays(
        self,
        source_pos: np.ndarray,
        directions: np.ndarray,
        occluded_vertices: np.ndarray,
        trajectory: Optional[TrajectoryData]
    ) -> np.ndarray:
        """
        Filter rays that would be occluded by contact areas.

        Args:
            source_pos: Source position
            directions: Ray directions
            occluded_vertices: Indices of occluded vertices
            trajectory: Object trajectory data

        Returns:
            Boolean mask of valid rays
        """
        if len(occluded_vertices) == 0 or trajectory is None:
            # No occlusion, all rays are valid
            return np.ones(len(directions), dtype=bool)

        # Get vertex positions
        vertices = trajectory.get_vertices(0)  # Use static vertices for direction check

        # For each occluded vertex, compute its direction from source
        occluded_directions = []
        for v_idx in occluded_vertices:
            if v_idx < len(vertices):
                v_dir = vertices[v_idx] - source_pos
                v_dir = v_dir / np.linalg.norm(v_dir)
                occluded_directions.append(v_dir)

        if len(occluded_directions) == 0:
            return np.ones(len(directions), dtype=bool)

        occluded_directions = np.array(occluded_directions)

        # Check each ray direction against occluded directions
        valid_rays = np.ones(len(directions), dtype=bool)

        for i, direction in enumerate(directions):
            # Check if this direction is close to any occluded direction
            for occluded_dir in occluded_directions:
                # Compute angular distance
                cos_angle = np.dot(direction, occluded_dir)
                cos_angle = np.clip(cos_angle, -1.0, 1.0)
                angle = np.arccos(cos_angle)

                # If angle is small, this ray is occluded
                if angle < np.pi / 6:  # 30 degree cone of occlusion
                    valid_rays[i] = False
                    break

        return valid_rays
