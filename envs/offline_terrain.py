"""Terrain helpers that do not depend on assets hosted on Nucleus.

Isaac Lab's ``terrain_type="plane"`` normally references
``default_environment.usd`` from ``ISAAC_NUCLEUS_DIR``.  That reference can
take minutes to time out (and may leave an invalid prim behind) when the
machine has no network connection.  The importer below creates the same
flat collision surface directly on the USD stage instead.
"""

from __future__ import annotations

import numpy as np
import trimesh

from isaaclab.terrains import TerrainImporter


class OfflinePlaneTerrainImporter(TerrainImporter):
    """Terrain importer whose plane is generated locally as two triangles."""

    def import_ground_plane(
        self, name: str, size: tuple[float, float] = (2.0e6, 2.0e6)
    ) -> None:
        """Create a flat, upward-facing collision mesh without loading a USD."""
        half_x = float(size[0]) / 2.0
        half_y = float(size[1]) / 2.0
        vertices = np.array(
            [
                [-half_x, -half_y, 0.0],
                [half_x, -half_y, 0.0],
                [half_x, half_y, 0.0],
                [-half_x, half_y, 0.0],
            ],
            dtype=np.float64,
        )
        faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        self.import_mesh(name, mesh)
