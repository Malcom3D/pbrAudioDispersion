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
import trimesh
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pbrAudioCommon import EntityManager, SharedTextStorageReader
from pbrAudioCommon import _load_pose, _load_mesh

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
        config = self.entity_manager.get('config')
        self.cache_path = config.system.cache_path

        # Get frequency bands
        self.frequency_bands = self.entity_manager.get('frequency_bands')
        self.n_bands = len(self.frequency_bands.get_bands())

    def compute(self, obj_idx: int, frame_idx: int = 0) -> ObjectDispersionPattern:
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
            dispersion = self.dispersion_calculator.compute(obj_idx, frame_idx)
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
            dispersion = self.compute(obj_idx)
        else:
            dispersion = self.dispersion_cache[obj_idx]

        # Get radiation strength
        radiation = self.dispersion_calculator.get_radiation_for_ray_tracer(dispersion=dispersion, frequency=frequency, direction=direction)

        return radiation

    def get_initial_ray_distribution(self, obj_idx: int, frame_idx: float, n_rays: int = 64) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get optimal ray distribution for an object based on its dispersion pattern.

        Returns:
            Tuple of (directions, intensities) for initial rays
        """
        # Get dispersion pattern
        if obj_idx not in self.dispersion_cache:
            dispersion = self.compute(obj_idx, frame_idx)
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

    def get_source_positions_and_rays(self, obj_idx: int, frame_idx: float, n_rays: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get source positions and ray directions at object boundaries.

        This is the main function called by AcousticEngine to get
        the initial ray distribution for acoustic propagation.

        Accounts for occluded faces from OccludedVertices from SharedTextStorage.

        Args:
            obj_idx: Object index
            frame_idx: Frame index
            n_rays: Number of rays to generate

        Returns:
            Tuple of (source_positions, ray_directions, ray_intensities)
        """
        config = self.entity_manager.get('config')

        # Get subframe per sample
        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = config.system.sample_rate
        sfps = ( fps / fps_base ) * subframes # subframes per seconds
        sfp_sample = sfps / sample_rate # subframe per sample

        sample_idx = frame_idx  / sfp_sample

        # Get dispersion pattern
        dispersion = self.compute(obj_idx)

        for config_obj in config.objects:
            if config_obj.idx == obj_idx:
                break

        # Get object position
        positions, rotations = _load_pose(config_obj)

        if config_obj.static:
            source_pos = positions
        else:
            source_pos = positions[frame_idx]

        # Get object geometry
        vertices, normals, faces = _load_mesh(config_obj, frame_idx)

        # Add center of radiation offset
#        source_pos = source_pos + dispersion.center_of_radiation

        # Get occluded faces from SharedTextStorage
        occluded_vertices = self._get_occluded_vertices(config_obj.hash, sample_idx)

        # Get ray directions and intensities
        directions, intensities = self.get_initial_ray_distribution(obj_idx, sample_idx, n_rays)

        # Filter rays that would be occluded by contact areas
        valid_rays = self._filter_occluded_rays(source_pos, directions, occluded_vertices, vertices)

        # Apply filtering
#        source_positions = np.tile(source_pos, (len(valid_rays), 1))
        ray_directions = directions[valid_rays]
        ray_intensities = intensities[valid_rays]

        # Move source outside the mesh object
#        distance = max(np.linalg.norm(vertices - source_pos, axis=1))
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_normals=normals)
        source_positions = self._sources_outside_mesh(ray_directions, source_pos, mesh)

        # Normalize intensities again
        total_intensity = np.sum(ray_intensities)
        if total_intensity > 0:
            ray_intensities /= total_intensity

        return source_positions, ray_directions, ray_intensities.reshape(-1,1)

    def _sources_outside_mesh(self, ray_directions, source_position, mesh, margin=1e-3, normalize=True):
        """
        For each ray direction, move the source position along that direction
        until it is outside the mesh boundary.

        Parameters
        ----------
        ray_directions : (n_rays, 3) np.ndarray
            Ray direction vectors.
        source_position : (1, 3) or (3,) np.ndarray
            Original source position.
        mesh : trimesh.Trimesh
            The mesh whose boundary we want to exit.
        margin : float
            Small offset past the last intersection so points are strictly outside.
        normalize : bool
            If True, ray_directions are treated as unit directions and `margin`
            is in world units. If False, `margin` is a fraction of the
            intersection distance (t parameter).

        Returns
        -------
        new_positions : (n_rays, 3) np.ndarray
            New source positions, one per ray, all outside the mesh.
        """
        ray_directions = np.asarray(ray_directions, dtype=np.float64)
        source_position = np.asarray(source_position, dtype=np.float64).reshape(3)

        if normalize:
            ray_directions = ray_directions / np.linalg.norm(ray_directions, axis=1, keepdims=True)

        n_rays = ray_directions.shape[0]

        # Broadcast the origin to (n_rays, 3)
        origins = np.broadcast_to(source_position, (n_rays, 3)).copy()

        # ray.intersects_location returns (locations, index_ray, index_tri)
        locations, index_ray, _ = mesh.ray.intersects_location(
            ray_origins=origins,
            ray_directions=ray_directions,
            multiple_hits=True,
        )

        # Compute the parameter t = dot(loc - origin, dir) for each hit.
        # Since directions are normalized (when normalize=True), t is the
        # distance along the ray.
        new_positions = origins.copy()

        if len(index_ray) > 0:
            hit_origins = origins[index_ray]
            hit_dirs = ray_directions[index_ray]
            deltas = locations - hit_origins
            t_vals = np.einsum("ij,ij->i", deltas, hit_dirs)

            # Find the maximum t per ray (the farthest exit point)
            t_max = np.zeros(n_rays)
            np.maximum.at(t_max, index_ray, t_vals)

            # Move each origin past the farthest intersection
            if normalize:
                new_positions = origins + ray_directions * (t_max[:, None] + margin)
            else:
                # margin is a fraction of t_max
                new_positions = origins + ray_directions * (t_max[:, None] * (1.0 + margin))

        return new_positions

    def _get_occluded_vertices(self, obj_hash: str, sample_idx: float) -> np.ndarray:
        """
        Get vertices that are occluded by contact areas.

        Args:
            obj_hash: Object hash
            sample_idx: Sample index

        Returns:
            Array of occluded vertex indices
        """
        config = self.entity_manager.get('config')
        r = SharedTextStorageReader(config.storage.shared_storage.shared_path)

        for config_obj in config.objects:
            if config_obj.hash == obj_hash:
                break

        occluded_vertices = r.read(obj_hash, "OccludedVertices")
        occluded_vertices = occluded_vertices[sample_idx] if sample_idx in occluded_vertices.keys() else []
        occluded_vertices = np.array(occluded_vertices, dtype=np.int32)

        return occluded_vertices


    def _filter_occluded_rays(self, source_pos: np.ndarray, directions: np.ndarray, occluded_vertices: np.ndarray, vertices: np.ndarray) -> np.ndarray:
        """
        Filter rays that would be occluded by contact areas.

        Args:
            source_pos: Source position
            directions: Ray directions
            occluded_vertices: Indices of occluded vertices
            vertices: Object vertex positions

        Returns:
            Boolean mask of valid rays
        """
        if len(occluded_vertices) == 0:
            # No occlusion, all rays are valid
            return np.ones(len(directions), dtype=bool)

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
