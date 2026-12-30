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
import trimesh
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from pbrAudioCommon import EntityManager, SharedTextStorageReader
from pbrAudioCommon import _load_pose, _load_mesh, _world_to_local
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix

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
    dispersion: ObjectDispersionPattern = None

    def __post_init__(self):
        # Get config
        config = self.entity_manager.get('config')
        self.cache_path = config.system.cache_path

        set_debug(config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        # Init ObjectDispersion calculator
        self.dispersion_calculator = ObjectDispersion(self.entity_manager)

        # Get frequency bands
        self.frequency_bands = self.entity_manager.get('frequency_bands')
        self.n_bands = len(self.frequency_bands.get_bands())

    def compute(self, obj_idx: int, frame_idx: int = 0, n_rays = 64) -> ObjectDispersionPattern:
        """
        Compute dispersion pattern for an object.
        Called by AcousticEngine._add_objects.

        Args:
            obj_idx: Object index

        Returns:
            ObjectDispersionPattern with dispersion information
        """
        config = self.entity_manager.get('config')

        if self.dispersion is not None:
            return

        # Get or compute dispersion pattern
        dispersion_patterns = self.entity_manager.get('dispersion_patterns')

        for dispersion_idx in dispersion_patterns.keys():
            if dispersion_patterns[dispersion_idx].obj_idx == obj_idx:
                if dispersion_patterns[dispersion_idx].ray_origins.shape[0] == config.system.number_of_rays:
                    self.dispersion = dispersion_patterns[dispersion_idx]
                    debug_print('Dispersion_patterns found in EntityManager')
                    return
                else:
                    self.entity_manager.unregister('dispersion_patterns', dispersion_idx)
                    break
            self.dispersion = None

        
        self.dispersion = self.dispersion_calculator.compute(obj_idx, frame_idx, n_rays)
        _ = self.entity_manager.register('dispersion_patterns', self.dispersion)
        debug_print('Dispersion_patterns builded')

    def get_source_positions_and_rays(self, obj_idx: int, listener_position: np.ndarray, frame_idx: int, bands_idx: int, n_rays: int = 64) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Get source positions and ray directions at object boundaries.

        This is the main function called by AcousticEngine to get
        the initial ray distribution for acoustic propagation.

        Accounts for listener position, for direct ray
        Accounts for occluded faces from OccludedVertices from SharedTextStorage.

        Args:
            obj_idx: Object index
            frame_idx: Frame index
            n_rays: Number of rays to generate

        Returns:
            Tuple of (source_positions, ray_directions, ray_intensities)
        """
        # Get dispersion pattern
        if self.dispersion is None:
            self.compute(obj_idx, frame_idx, n_rays)

        config = self.entity_manager.get('config')

        # Get subframe per sample
        fps = config.system.fps
        fps_base = config.system.fps_base
        subframes = config.system.subframes
        sample_rate = config.system.sample_rate
        sfps = ( fps / fps_base ) * subframes # subframes per seconds
        sfp_sample = sfps / sample_rate # subframe per sample

        sample_idx = int(frame_idx  / sfp_sample)

        for config_obj in config.objects:
            if config_obj.idx == obj_idx:
                break

        # Get object position
        positions, rotations = _load_pose(config_obj)

        if config_obj.static:
            source_pos = positions
            source_rot = rotations
        else:
            source_pos = positions[frame_idx]
            source_rot = rotations[frame_idx]

        # Get rays data
        obj_center = self.dispersion_calculator.mesh_center
        source_positions = self.dispersion_calculator.ray_origins
        ray_directions = self.dispersion_calculator.ray_directions

        # Rigid trasform source_positions and ray_directions to match positions, rotations
        sound_speed = config.acoustic_domain.acoustic_shader.sound_speed
        ray_origins, ray_directions, ray_intensities = self.dispersion_calculator.get_initial_rays(self.dispersion, listener_position, source_pos, source_rot, sound_speed, bands_idx)

        # Get object geometry
        vertices, normals, faces = _load_mesh(config_obj, frame_idx)

        # Get occluded faces from SharedTextStorage
        occluded_vertices = self._get_occluded_vertices(config_obj.hash, sample_idx)

        # Filter rays that would be occluded by contact areas
        valid_rays = self._filter_occluded_rays(source_pos, ray_origins, ray_directions, occluded_vertices, vertices)

        # Apply filtering
        ray_origins = ray_origins[valid_rays]
        ray_directions = ray_directions[valid_rays]
        ray_intensities = ray_intensities[valid_rays]

        return ray_origins, ray_directions, ray_intensities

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
        for config_obj in config.objects:
            if config_obj.hash == obj_hash:
                break

        r = SharedTextStorageReader(config.storage.shared_storage.shared_path)

        occluded_vertices = r.read(obj_hash, "OccludedVertices")
        occluded_vertices = [] if occluded_vertices is None or sample_idx not in occluded_vertices.keys() else occluded_vertices[sample_idx]
        occluded_vertices = np.array(occluded_vertices, dtype=np.int32)

        return occluded_vertices

    def _filter_occluded_rays(self, source_pos: np.ndarray, ray_origins: np.ndarray, ray_directions: np.ndarray, occluded_vertices: np.ndarray, vertices: np.ndarray) -> np.ndarray:
        """
        Filter rays that would be occluded by contact areas.

        Args:
            source_pos: Mesh center position (reference point for occlusion geometry)
            ray_origins: Ray origins, shape (n_rays, 3) — mesh face centroids
            ray_directions: Ray directions, shape (n_rays, 3) — face normals
            occluded_vertices: Indices of occluded vertices
            vertices: Object vertex positions

        Returns:
            Boolean mask of valid rays (True = valid, False = occluded)
        """
        n_rays = ray_origins.shape[0]

        if len(occluded_vertices) == 0:
            return np.ones(n_rays, dtype=bool)

        # Gather the positions of occluded vertices
        occluded_positions = []
        for v_idx in occluded_vertices:
            if v_idx < len(vertices):
                occluded_positions.append(vertices[v_idx])

        if len(occluded_positions) == 0:
            return np.ones(n_rays, dtype=bool)

        occluded_positions = np.asarray(occluded_positions)  # (n_occluded, 3)

        # Vector from source (mesh center) to each occluded vertex
        occ_vecs = occluded_positions - source_pos          # (n_occluded, 3)
        occ_dist = np.linalg.norm(occ_vecs, axis=1)
        # Avoid division by zero for vertices at the source
        valid_occ = occ_dist > 1e-12
        occ_vecs = occ_vecs[valid_occ]
        occ_dist = occ_dist[valid_occ]

        if len(occ_vecs) == 0:
            return np.ones(n_rays, dtype=bool)

        occ_dirs = occ_vecs / occ_dist[:, None]             # unit directions
        # Occlusion cone half-angle: 30 degrees
        cos_threshold = np.cos(np.pi / 6.0)

        # Normalize ray directions
        ray_norms = np.linalg.norm(ray_directions, axis=1)
        safe_norms = np.where(ray_norms > 1e-12, ray_norms, 1.0)
        ray_dirs = ray_directions / safe_norms[:, None]

        # Vector from source to each ray origin
        origin_vecs = ray_origins - source_pos              # (n_rays, 3)
        origin_dist = np.linalg.norm(origin_vecs, axis=1)
        safe_origin_dist = np.where(origin_dist > 1e-12, origin_dist, 1.0)
        origin_dirs = origin_vecs / safe_origin_dist[:, None]

        # A ray is occluded if:
        # 1) Its origin lies inside the occlusion cone from the source, OR
        # 2) Its direction points into the occlusion cone (for origins near the source)
        #
        # Cosine similarity between each ray-origin direction and each occlusion direction
        cos_origin_occ = origin_dirs @ occ_dirs.T           # (n_rays, n_occluded)
        origin_occluded = np.any(cos_origin_occ >= cos_threshold, axis=1)

        # Cosine similarity between each ray direction and each occlusion direction
        cos_ray_occ = ray_dirs @ occ_dirs.T                 # (n_rays, n_occluded)
        dir_occluded = np.any(cos_ray_occ >= cos_threshold, axis=1)

        # Origin near the source: direction test is meaningful;
        # Origin far from source: rely on origin-position test.
        near_source = origin_dist < np.mean(occ_dist) * 0.5
        occluded = np.where(near_source, dir_occluded, origin_occluded)

        return ~occluded
