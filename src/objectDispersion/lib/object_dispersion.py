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
import numpy as np
import trimesh
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field
from scipy.spatial import ConvexHull
from scipy.spatial import cKDTree

from pbrAudioCommon import EntityManager
from pbrAudioCommon import debug_print, set_debug, set_debug_prefix
from pbrAudioCommon import _parse_lib, _load_mesh, _load_pose, _world_to_local, _euler_to_rotation_matrix, _points_in_mesh, _any_triangle_contact, _is_inside_wn

from .dispersion_data import ObjectDispersionPattern, ModalRadiator

@dataclass
class ObjectDispersion:
    """
    Main class for computing object dispersion patterns.
    Bridges modal synthesis with acoustic propagation.

    Adapted to work with pbrAudioRay's AcousticEngine.
    """
    entity_manager: EntityManager
    mesh_center: np.ndarray = None
    ray_origins: np.ndarray = None
    ray_directions: np.ndarray = None

    def __post_init__(self):
        self.config = self.entity_manager.get('config')
#        self.cache_path = self.config.system.cache_path
#        os.makedirs(self.cache_path, exist_ok=True)

        set_debug(self.config.system.debug)
        set_debug_prefix(self.__class__.__name__)

        # Get frequency bands from pbrAudioRay config
        self.frequency_bands = self.entity_manager.get('frequency_bands')
        self.n_bands = len(self.frequency_bands.get_bands())

#        # Initialize Approx2Faust for fallback
#        self.approx2faust = Approx2Faust()

        # Initialize spherical harmonics for radiation pattern decomposition
        self._init_spherical_harmonics()

    def _init_spherical_harmonics(self, max_order: int = 4):
        """Initialize spherical harmonics basis functions."""
        self.sh_max_order = max_order
        self.n_harmonics = (max_order + 1) ** 2

        # Generate sampling directions on sphere
        n_samples = 1000
        phi = np.pi * (3. - np.sqrt(5.))  # Golden angle
        theta = phi * np.arange(n_samples)
        z = np.linspace(1 - 1/n_samples, 1/n_samples - 1, n_samples)
        radius = np.sqrt(1 - z * z)

        self.sample_azimuths = np.arctan2(radius * np.sin(theta), radius * np.cos(theta))
        self.sample_elevations = np.arcsin(z)

    def compute(self, obj_idx: int, frame_idx: int, n_rays: int = 64) -> ObjectDispersionPattern:
        """
        Compute dispersion pattern for an object.

        Args:
            obj_idx: Object index
            n_rays:

        Returns:
            ObjectDispersionPattern containing all dispersion information
        """
        asked_rays = n_rays
        config = self.config

        # Find object config
        config_obj = None
        for obj in config.objects:
            if obj.idx == obj_idx:
                config_obj = obj
                break

        if not config_obj:
            raise ValueError(f"Object {obj_idx} not found")

        # Get modal model parameters
        modal_data = self._load_modal_data(config_obj)

        # Get object geometry
        vertices, normals, faces = _load_mesh(config_obj, 0)

        # Get object position
        positions, rotations = _load_pose(config_obj)

        if not config_obj.static:
            positions = positions[frame_idx]
            rotations = rotations[frame_idx]

        # Compute local vertices
        vertices = _world_to_local(vertices, positions, rotations)

        # Rebuild vertex_normals
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True, validate=True)

        # Get mesh center
        self.mesh_center = np.mean(vertices, axis=0)

        # Compute acoustic wavefront for ray origins/directions
        mesh = mesh.apply_scale(1.15)
        mesh.fix_normals()
        mesh.process(validate=True)

        # Check for inlet/concavity
        cavities_origins, cavities_directions = (np.zeros((0,3), dtype=np.float32) for _ in range(2))
        cavities = self._analyze_cavities_and_inlets(mesh=mesh)
        if not len(cavities['inlets']) == 0:
            for cavity in cavities['inlets']:
                cavities_origin = cavity.triangles_center
                cavities_origins = np.append(cavities_origin, cavities_origins, axis=0)
                cavities_center = np.mean(cavities_origin, axis=0)
                cavities_direction = -(cavities_origins - cavities_center)
                cavities_directions = np.append(cavities_direction, cavities_directions, axis=0)

        debug_print(config_obj.name, 'Check for inlet/concavity: cavities_origins', cavities_origins.shape, 'cavities_directions', cavities_directions.shape)

        n_rays = n_rays - cavities_origins.shape[0] if not cavities_origins.shape[0] == 0 else n_rays

#        mesh_hull = mesh.convex_hull
#        mesh_hull = mesh_hull.apply_scale(1.05)
#        mesh_hull.process(validate=True)
#        n_tris = mesh_hull.faces.shape[0]
#        n_verts = mesh_hull.vertices.shape[0]

        n_tris = mesh.convex_hull.faces.shape[0]
        n_verts = mesh.convex_hull.vertices.shape[0]

        debug_print(config_obj.name, 'n_tris', n_tris, 'n_verts', n_verts)

        # Less than 1/2 n_rays
        if n_tris < n_rays * 1/6 and n_verts < n_rays * 1/2 and n_tris + n_verts < n_rays * 1/2:
            sampled_points, _ = trimesh.sample.sample_surface_even(mesh=mesh, count=n_rays)
            ray_origins = sampled_points
            directions = ray_origins - mesh.centroid
            norm = np.linalg.norm(directions, axis=1, keepdims=True)
            ray_directions = np.divide(directions, norm, out=np.zeros_like(directions), where=norm != 0)
            debug_print(config_obj.name, 'less than 1/2 n_rays', 'ray_origins', ray_origins.shape, 'ray_directions', ray_directions.shape)

        # Less than n_rays
        elif n_tris < n_rays * 1/3 and n_verts < n_rays * 2/3 and n_rays * 1/2 <= n_tris + n_verts <= n_rays:
            ray_origins = mesh.convex_hull.vertices
            directions = ray_origins - mesh.centroid
            norm = np.linalg.norm(directions, axis=1, keepdims=True)
            ray_directions = np.divide(directions, norm, out=np.zeros_like(directions), where=norm != 0)
            debug_print(config_obj.name, 'less than n_rays', 'ray_origins', ray_origins.shape, 'ray_directions', ray_directions.shape)

        # close to n_rays
        elif n_rays < n_tris <= n_rays * 2:
            mesh = mesh.convex_hull.simplify_quadric_decimation(face_count=n_rays/3)
            ray_origins = np.append(mesh.triangles_center, mesh.vertices, axis=0)
            ray_directions = np.append(mesh.face_normals, mesh.vertex_normals, axis=0)
            debug_print(config_obj.name, 'close to n_rays', 'ray_origins', ray_origins.shape, 'ray_directions', ray_directions.shape)

        # none of before
        else:
            sampled_points, face_index = trimesh.sample.sample_surface_even(mesh=mesh, count=n_rays)
            mesh = mesh.submesh([face_index])[0]
            mesh.fix_normals()
            mesh.process(validate=True)
            ray_origins = mesh.triangles_center
            ray_directions = mesh.face_normals
            debug_print(config_obj.name, 'none of before', 'ray_origins', ray_origins.shape, 'ray_directions', ray_directions.shape)

        self.ray_origins = np.append(ray_origins, cavities_origins, axis=0)
        self.ray_directions = np.append(ray_directions, cavities_directions, axis=0)

        debug_print('Final ray data:', config_obj.name, 'self.ray_origins', self.ray_origins.shape, 'self.ray_directions', self.ray_directions.shape)

        # Get frequency bands from pbrAudioRay config
        freq_bands = self.frequency_bands.get_bands()

        # Compute dispersion pattern
        dispersion_pattern = self._compute_dispersion(
            config_obj=config_obj,
            modal_data=modal_data,
            vertices=vertices,
            normals=normals,
            faces=faces,
            freq_bands=freq_bands,
            asked_rays=n_rays
        )

#        # Save to cache
#        self._save_dispersion(dispersion_pattern, config_obj.name)

        return dispersion_pattern

    def _load_modal_data(self, config_obj: Any) -> Dict[str, Any]:
        """Load modal model data from .lib file."""
        modal_path = self.config.system.modal_path
        lib_name = config_obj.hash

#        if config_obj.proxy_type is not False:
#            lib_name = f"{lib_name}_proxy_{config_obj.proxy_type}"

        lib_file = f"{modal_path}/{lib_name}.lib"

        if not os.path.exists(lib_file):
            debug_print(f"Warning: Modal model not found for {config_obj.name}, using fallback")
            return self._create_fallback_modal_data(config_obj)

        return _parse_lib(lib_file)


    def _create_fallback_modal_data(self, config_obj: Any) -> Dict[str, Any]:
        """
        Create fallback modal data using rigidBody PyMesh2Faust.

        Args:
            config_obj: Object configuration

        Returns:
            Dictionary with modal data
        """
        from rigidBody import Pym2f
            
        py_m2f = Pym2f(self.entity_manager)
        py_m2f.compute(config_obj.idx)
            
        return self._load_modal_data(config_obj)

    def _analyze_cavities_and_inlets(self, mesh: trimesh.Trimesh, tol: float = 1e-6):
        """
        Detect internal cavities and externally-open inlets in a watertight mesh.

        Parameters
        ----------
        mesh : trimesh.Trimesh
            Input mesh, must be watertight.
        tol : float
            Tolerance for judging whether intersection mesh surface lies on convex hull.

        Returns
        -------
        dict
            {
                "cavities": list[trimesh.Trimesh],   # Internal cavities (intersection completely inside)
                "inlets": list[trimesh.Trimesh],      # Externally-open inlets (intersection touches convex hull)
                "convex_hull": trimesh.Trimesh
            }
        """
        if not mesh.is_watertight:
            raise ValueError("Input mesh must be watertight. Repair it first.")

        # 1. Compute convex hull
        hull = mesh.convex_hull

        # 2. Boolean difference: convex_hull - mesh
        # Each component represents a "gap" between mesh and convex hull.
        # - If a gap component is inside the mesh can be an internal cavity or inlet
        # - If a gap component's surface lies on the convex hull → it's an externally-open inlet/concavity
        # - If a gap component is completely inside the mesh (does not touch convex hull) → it's an internal cavity

        diff = trimesh.boolean.difference([hull, mesh], engine="manifold")

        if diff is None or len(diff.faces) == 0:
            return {"cavities": [], "inlets": [], "convex_hull": hull}

        # 3. Split difference mesh into connected components
        components = diff.split(only_watertight=False)

        cavities = []
        inlets = []

        # Check which components is inside the original mesh
        for component in components:
            if len(component.faces) == 0:
                continue
            is_inside = _points_in_mesh(component.vertices, mesh.vertices, mesh.faces)
            if np.all(is_inside):
                # check if any face of component lies the convex hull surface
                touch_hull, _ = _any_triangle_contact(component.vertices, component.faces, hull.vertices, hull.faces)
                if touch_hull:
                    inlets += [component]
                else:
                    cavities += [component]

        return {
            "cavities": cavities,
            "inlets": inlets,
            "convex_hull": hull,
        }

    def _compute_dispersion(self, config_obj: Any, modal_data: Dict[str, Any], vertices: np.ndarray, normals: np.ndarray, faces: np.ndarray, freq_bands: List[Tuple[float, float]], asked_rays: int) -> ObjectDispersionPattern:
        """
        Compute the complete dispersion pattern for an object.

        This is the core algorithm that bridges modal synthesis with propagation.

        Args:
            config_obj: Object configuration
            modal_data: Modal model data
            vertices: Vertex local positions
            normals: Vertex local normals
            faces: Face indices
            freq_bands: Frequency bands from pbrAudioRay config

        Returns:
            ObjectDispersionPattern
        """
        n_modes = modal_data['nModes']
        n_vertices = len(vertices)

        # 1. Compute mode shapes and radiation patterns
        radiators = []
        mode_energies = []

        gains = np.zeros((n_vertices, n_modes), dtype=np.float32)
        for vertex_idx in range(n_vertices):
            gains[vertex_idx] = modal_data['gains'][vertex_idx]

        for mode_idx in range(n_modes):
            frequency = modal_data['frequencies'][mode_idx]
            t60 = modal_data['t60s'][mode_idx]

            # Compute mode shape from gains
            mode_gains = gains[:,mode_idx].reshape(-1,1)
            mode_shape = self._compute_mode_shape(mode_gains, vertices, normals)

            # Compute radiation pattern for this mode
            radiation_pattern, radiation_strength = self._compute_mode_radiation(
                mode_shape=mode_shape,
                frequency=frequency,
                vertices=vertices,
                normals=normals,
                faces=faces
            )

            # Estimate mode order from frequency
            mode_order = self._estimate_mode_order(mode_idx, frequency)

            # Create radiator
            radiator = ModalRadiator(
                mode_idx=mode_idx,
                frequency=frequency,
                t60=t60,
                gain=np.mean(np.abs(gains)),
                radiation_pattern=radiation_pattern,
                radiation_strength=radiation_strength,
                mode_order=mode_order,
                nodal_lines=[],  # Can be computed from mode shape
                directivity_center=frequency
            )

            radiators.append(radiator)
            mode_energies.append(np.sum(gains ** 2))

        # 2. Compute overall radiation characteristics
        center_of_radiation = np.mean(vertices, axis=0)

        # Compute effective radiation radius
        hull = ConvexHull(vertices)
        radiation_radius = np.mean([np.linalg.norm(v - center_of_radiation) for v in vertices[hull.vertices]])

        # 3. Compute frequency response using pbrAudioRay's frequency bands
#        # Use linear band center frequencies
#        freq_bins = np.array([(band[0] + band[1]) / 2.0 for band in freq_bands])
        # Use logarithmic band center frequencies
        freq_bins = np.array([(np.sqrt(band[0] * band[1])) for band in freq_bands])

        frequency_response = self._compute_frequency_response(radiators=radiators, freq_bins=freq_bins)

        # 4. Compute spatial harmonics decomposition
        spatial_harmonics = self._compute_spatial_harmonics(radiators=radiators, freq_bins=freq_bins)

        # 5. Normalize energies
        mode_energies = np.array(mode_energies)
        total_energy = np.sum(mode_energies)
        if total_energy > 0:
            mode_energies /= total_energy

        # Create dispersion pattern
        dispersion_pattern = ObjectDispersionPattern(
            obj_idx=config_obj.idx,
            obj_name=config_obj.name,
            n_modes=n_modes,
            n_vertices=n_vertices,
            radiators=radiators,
            center_of_radiation=center_of_radiation,
            radiation_radius=radiation_radius,
            frequency_response=frequency_response,
            frequency_bins=freq_bins,
            spatial_harmonics=spatial_harmonics,
            energy_per_mode=mode_energies,
            total_radiated_energy=total_energy,
            mesh_center=self.mesh_center,
            ray_origins=self.ray_origins,
            ray_directions=self.ray_directions,
            asked_rays=asked_rays
        )

        return dispersion_pattern

    def get_initial_rays(self, dispersion: ObjectDispersionPattern, listener_position: np.ndarray, position: np.ndarray, rotation: np.ndarray, sound_speed: float, bands_idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Get rays data
        if self.mesh_center is None or self.ray_origins is None or self.ray_directions is None:
            self.mesh_center = dispersion.mesh_center
            self.ray_origins = dispersion.ray_origins
            self.ray_directions = dispersion.ray_directions
        debug_print('get_initial_rays', 'self.ray_origins', self.ray_origins.shape, 'self.ray_directions', self.ray_directions.shape, 'listener_position', listener_position.shape)
        
        # Get frequency bands from pbrAudioRay config
        freq_bands = self.frequency_bands.get_bands()[bands_idx]

        # Use logarithmic band center frequencies
        frequency = np.sqrt(freq_bands[0] * freq_bands[1])

        # compute listener ray origin and direction
        for obj in self.config.objects:
            if obj.idx == dispersion.obj_idx:
                config_obj = obj
                break

        vertices, normals, faces = _load_mesh(config_obj, 0)
        vertices = _world_to_local(vertices, position, rotation)

        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=True, validate=True)
        mesh = mesh.apply_scale(1.15)

        # Get listener position in mesh local coordinates
        listener_position = _world_to_local(listener_position, position, rotation)

        # Get listener ray origin in mesh local coordinates
        listener_origin = self._find_outside_point(mesh, self.mesh_center, listener_position)
        debug_print('get_initial_rays', config_obj.name, 'listener_origin', listener_origin.shape)

        # Get listener ray direction in mesh local coordinates
        listener_direction = listener_position - listener_origin
        debug_print('get_initial_rays', config_obj.name, 'listener_origin', listener_origin.shape, 'listener_direction', listener_direction.shape)

        # Get rays intensity
        ray_intensities = self._get_rays_radiation(dispersion, listener_origin, listener_direction, frequency, sound_speed)

        # Rigid transform rays data by position and rotation
        ray_origins, ray_directions = self._transform_rays(position, rotation)

        debug_print('get_initial_rays final', config_obj.name, 'listener_origin', listener_origin.shape, 'listener_direction', listener_direction.shape, 'ray_origins', ray_origins.shape, 'ray_directions', ray_directions.shape, 'ray_intensities', ray_intensities.shape)
        debug_print('get_initial_rays final', config_obj.name, 'position', position)
        debug_print('get_initial_rays final', config_obj.name, 'listener_position', listener_position[0])
        return ray_origins, ray_directions, ray_intensities

    def _transform_rays(self, position: np.ndarray, rotation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        position: (3,) world-space translation
        rotation: (3,) rotation in radians (rx, ry, rz)
        Rigidly transform local-space rays into world space.

        world_origin    = R @ local_origin    + position
        world_direction = R @ local_direction          (no translation)

        Directions are re-normalized after rotation to guard against
        accumulated floating-point drift.
        """
        R = _euler_to_rotation_matrix(rotation)

        # Row-vector form: (n,3) @ (3,3) == (R @ v.T).T
        world_origins = self.ray_origins @ R.T + position
        world_directions = self.ray_directions @ R.T

        # Re-normalize directions (rotation preserves length, but be safe)
        norms = np.linalg.norm(world_directions, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        world_directions = world_directions / norms

        return world_origins, world_directions

    def _find_outside_point(self, mesh: trimesh.Trimesh, p1: np.ndarray, p2: np.ndarray, n_steps: int = 200, safety: float = 1e-3) -> np.ndarray:
        """
        March from p1 toward p2 and return the first point that is outside
        the mesh (plus a small margin). No ray casting used.
        """
        p1 = p1.ravel().astype(float)
        p2 = p2.ravel().astype(float)
        direction = p2 - p1
        length = np.linalg.norm(direction)
        direction /= length

        # Sample along the segment [p1, p2]
        ts = np.linspace(0.0, length, n_steps)
        samples = p1[None, :] + ts[:, None] * direction[None, :]

        # Find first sample classified as outside
        for i, s in enumerate(samples):
            if not _is_inside_wn(mesh.vertices, mesh.faces, s):
                # Bisect between previous (inside) and this (outside) for precision
                lo, hi = (samples[i - 1], s) if i > 0 else (p1, s)
                for _ in range(30):
                    mid = 0.5 * (lo + hi)
                    if _is_inside_wn(mesh.vertices, mesh.faces, mid):
                        lo = mid
                    else:
                        hi = mid
                # hi is just outside the surface -> push out a bit for safety
                return (hi + safety * direction).reshape(1, 3)

        raise RuntimeError("No outside point found along the segment.")

    def _get_rays_radiation(self, dispersion: ObjectDispersionPattern, listener_origin: np.ndarray, listener_direction: np.ndarray, frequency: float, sound_speed: float) -> np.ndarray:
        """
        Get radiation strength per ray at a given frequency.
        Returns shape (n_rays,).
        """
        n_rays = self.ray_origins.shape[0]
        total_intensities = np.zeros(n_rays)

        ray_origins = self.ray_origins
        ray_origins[-1] = listener_origin
        ray_directions = self.ray_directions
        ray_directions[-1] = listener_direction

        for radiator in dispersion.radiators:
            # Frequency weight (Lorentzian)
            f0 = radiator.frequency
            Q = 2 * np.pi * f0 * radiator.t60 / (3 * np.log(10))
            weight = 1.0 / (1.0 + ((frequency - f0) / (f0 / (2 * Q))) ** 2)

            strengths = radiator.get_radiation_at_direction(ray_origins=ray_origins, ray_directions=ray_directions, mesh_center=self.mesh_center, sound_speed=sound_speed)
            total_intensities += weight * radiator.gain * strengths

        # Normalize to [0, 1]
        max_total = np.max(np.abs(total_intensities))
        if max_total > 0:
            total_intensities /= max_total
        return total_intensities.reshape(-1,1)
        
    def _compute_mode_shape(self, gains: np.ndarray, vertices: np.ndarray, normals: np.ndarray) -> np.ndarray:
        """
        Compute mode shape (displacement pattern) from modal gains.

        The mode shape describes how the object deforms in this mode.
        """
        n_vertices = len(vertices)
#        mode_shape = np.zeros((n_vertices, 3))

#        debug_print('_compute_mode_shape n_vertices', n_vertices, 'gains', gains.shape)

        # Gains represent displacement amplitude at each vertex
        # The direction is along the vertex normal (for bending modes)
        # or radial (for breathing modes)
#        for i in range(n_vertices):
            # Displacement is proportional to gain along normal direction
#            mode_shape[i] = gains[i] * normals[i]
        mode_shape = gains * normals

        return mode_shape

    def _compute_mode_radiation(self, mode_shape: np.ndarray, frequency: float, vertices: np.ndarray, normals: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute radiation pattern for a single mode.

        Uses the mode shape to determine how sound radiates from the object.

        Returns:
            Tuple of (directions, strengths) for radiation pattern
        """
        # Generate sampling directions on sphere
        n_directions = 100
        phi = np.pi * (3. - np.sqrt(5.))
        theta = phi * np.arange(n_directions)
        z = np.linspace(1 - 1/n_directions, 1/n_directions - 1, n_directions)
        radius = np.sqrt(1 - z * z)

        directions = np.zeros((n_directions, 2))
        directions[:, 0] = np.arctan2(radius * np.sin(theta), radius * np.cos(theta))
        directions[:, 1] = np.arcsin(z)

        # Compute radiation strength for each direction
        strengths = np.zeros(n_directions)

        # For each vertex, compute its contribution to each direction
        # Based on the Rayleigh integral approximation
        center = np.mean(vertices, axis=0)
        k = 2 * np.pi * frequency / 343.0  # Wavenumber

        for i, (az, el) in enumerate(directions):
            # Direction vector
            dir_vec = np.array([
                np.cos(el) * np.cos(az),
                np.cos(el) * np.sin(az),
                np.sin(el)
            ])

            # Sum contributions from all vertices
            for j in range(len(vertices)):
                # Position relative to center
                r = vertices[j] - center

                # Phase factor
                phase = k * np.dot(r, dir_vec)

                # Amplitude from mode shape projected onto normal
                amplitude = np.dot(mode_shape[j], normals[j])

                # Add contribution with phase
                strengths[i] += amplitude * np.cos(phase)

        # Normalize
        max_strength = np.max(np.abs(strengths))
        if max_strength > 0:
            strengths /= max_strength

        return directions, strengths

    def _estimate_mode_order(self, mode_idx: int, frequency: float) -> Tuple[int, int, int]:
        """
        Estimate the mode order (l, m, n) from frequency and index.

        For simple geometries, this can be derived analytically.
        For complex geometries, we use heuristic based on frequency.
        """
        # Simple heuristic: higher modes have higher orders
        l = (mode_idx // 4) + 1
        m = ((mode_idx % 4) // 2) + 1
        n = (mode_idx % 2) + 1

        return (l, m, n)

    def _compute_frequency_response(self, radiators: List[ModalRadiator], freq_bins: np.ndarray) -> np.ndarray:
        """
        Compute overall frequency response by combining all modal radiators.

        Uses the frequency bands from pbrAudioRay config.
        """
        frequency_response = np.zeros(len(freq_bins))

        for radiator in radiators:
            # Each mode contributes a resonant peak
            f0 = radiator.frequency
            Q = 2 * np.pi * f0 * radiator.t60 / (3 * np.log(10))

            # Lorentzian resonance curve
            contribution = 1.0 / (1.0 + ((freq_bins - f0) / (f0 / (2 * Q))) ** 2)

            # Weight by mode gain
            frequency_response += radiator.gain * contribution

        # Normalize
        max_response = np.max(frequency_response)
        if max_response > 0:
            frequency_response /= max_response

        return frequency_response

    def _compute_spatial_harmonics(self, radiators: List[ModalRadiator], freq_bins: np.ndarray) -> np.ndarray:
        """
        Decompose radiation patterns into spherical harmonics.

        This provides a compact representation of the dispersion pattern
        that can be efficiently used in the ray tracer.
        """
        n_harmonics = self.n_harmonics
        n_freq_bins = len(freq_bins)

        spatial_harmonics = np.zeros((n_harmonics, n_freq_bins))

        # For each frequency bin, decompose the combined radiation pattern
        for freq_idx in range(n_freq_bins):
            frequency = freq_bins[freq_idx]

            # Get combined radiation pattern at this frequency
            directions, strengths = self._get_combined_radiation(radiators=radiators, frequency=frequency)

            # Decompose into spherical harmonics
            harmonics = self._spherical_harmonic_decomposition(directions=directions, strengths=strengths, max_order=self.sh_max_order)

            spatial_harmonics[:, freq_idx] = harmonics

        return spatial_harmonics

    def _get_combined_radiation(self, radiators: List[ModalRadiator], frequency: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get combined radiation pattern from all radiators at a given frequency.
        """
        # Use a dense sampling of directions
        n_samples = 500
        phi = np.pi * (3. - np.sqrt(5.))
        theta = phi * np.arange(n_samples)
        z = np.linspace(1 - 1/n_samples, 1/n_samples - 1, n_samples)
        radius = np.sqrt(1 - z * z)

        directions = np.zeros((n_samples, 2))
        directions[:, 0] = np.arctan2(radius * np.sin(theta), radius * np.cos(theta))
        directions[:, 1] = np.arcsin(z)

        strengths = np.zeros(n_samples)

        # Sum contributions from all radiators
        for radiator in radiators:
            # Frequency-dependent weighting
            f0 = radiator.frequency
            Q = 2 * np.pi * f0 * radiator.t60 / (3 * np.log(10))

            # Lorentzian weight
            weight = 1.0 / (1.0 + ((frequency - f0) / (f0 / (2 * Q))) ** 2)

            # Interpolate radiator's pattern at our sampling directions
            for i, (az, el) in enumerate(directions):
                pattern_strength = radiator.get_init_radiation_at_direction(az, el)
                strengths[i] += weight * radiator.gain * pattern_strength

        # Normalize
        max_strength = np.max(np.abs(strengths))
        if max_strength > 0:
            strengths /= max_strength

        return directions, strengths

    def _spherical_harmonic_decomposition(self, directions: np.ndarray, strengths: np.ndarray, max_order: int = 4) -> np.ndarray:
        """
        Decompose a radiation pattern into spherical harmonics coefficients.

        Uses the real spherical harmonics basis.
        """
        from scipy.special import sph_harm_y

        n_harmonics = (max_order + 1) ** 2
        coefficients = np.zeros(n_harmonics)

        # Convert directions to spherical coordinates
        azimuths = directions[:, 0]
        elevations = directions[:, 1]

        # Compute spherical harmonics for each direction
        for l in range(max_order + 1):
            for m in range(-l, l + 1):
                idx = l * (l + 1) + m

                # Compute spherical harmonic values
                Y_lm = sph_harm_y(l, m, np.pi/2 - elevations, azimuths)

                # Project strength onto this harmonic
                coefficients[idx] = np.real(np.sum(strengths * np.conj(Y_lm)))

        # Normalize coefficients
        norm = np.sqrt(np.sum(coefficients ** 2))
        if norm > 0:
            coefficients /= norm

        return coefficients

    def _save_dispersion(self, dispersion: ObjectDispersionPattern, name: str):
        """Save dispersion pattern to cache."""
        import pickle

        filepath = f"{self.cache_path}/{name}_dispersion.pkl"
        with open(filepath, 'wb') as f:
            pickle.dump(dispersion, f)

        debug_print(f"Saved dispersion pattern for {name} to {filepath}")

    def load_dispersion(self, obj_name: str) -> Optional[ObjectDispersionPattern]:
        """Load dispersion pattern from cache."""
        import pickle

        filepath = f"{self.cache_path}/{obj_name}_dispersion.pkl"
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                return pickle.load(f)

        return None
