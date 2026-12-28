import numpy as np


def grid_mesh(points, colors, valid, edge_scale=5.0):
    points = np.asarray(points, dtype=np.float32)
    colors = np.asarray(colors, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError("Expected grid points [H, W, 3]")
    height, width = points.shape[:2]
    top_left = (np.arange(height - 1)[:, None] * width + np.arange(width - 1)[None, :]).reshape(-1)
    triangles = np.concatenate([
        np.stack([top_left, top_left + 1, top_left + width], axis=1),
        np.stack([top_left + 1, top_left + width + 1, top_left + width], axis=1),
    ])
    valid_triangles = valid.reshape(-1)[triangles].all(axis=1)
    triangles = triangles[valid_triangles]
    if not len(triangles):
        return {"vertices": points.reshape(-1, 3), "faces": np.empty((0, 3), dtype=np.int32), "colors": colors.reshape(-1, 3)}
    adjacent = np.linalg.norm(points[:, 1:] - points[:, :-1], axis=-1)
    valid_adjacent = valid[:, 1:] & valid[:, :-1] & np.isfinite(adjacent)
    spacing = float(np.median(adjacent[valid_adjacent])) if valid_adjacent.any() else 0.0
    threshold = max(spacing * edge_scale, 1e-5)
    vertices = points.reshape(-1, 3)[triangles]
    longest_edge = np.stack([
        np.linalg.norm(vertices[:, 0] - vertices[:, 1], axis=1),
        np.linalg.norm(vertices[:, 1] - vertices[:, 2], axis=1),
        np.linalg.norm(vertices[:, 2] - vertices[:, 0], axis=1),
    ], axis=1).max(axis=1)
    triangles = triangles[longest_edge <= threshold]
    return {
        "vertices": points.reshape(-1, 3), "faces": triangles,
        "colors": colors.reshape(-1, 3),
    }


class MeshRenderer:
    def __init__(self, image_size=(336, 336)):
        try:
            import pyrender
            import trimesh
        except ImportError as error:
            raise RuntimeError(
                "Mesh rendering requires global_nbv/requirements_renderer.txt"
            ) from error
        self.pyrender = pyrender
        self.trimesh = trimesh
        self.renderer = None
        self.image_size = tuple(image_size)

    def render(self, panels, view):
        height, width = view.image_size
        if not panels:
            return np.ones((height, width, 3), dtype=np.float32)
        if self.renderer is None or self.image_size != (height, width):
            if self.renderer is not None:
                self.renderer.delete()
            self.renderer = self.pyrender.OffscreenRenderer(width, height)
            self.image_size = (height, width)
        scene = self.pyrender.Scene(
            bg_color=[1.0, 1.0, 1.0, 1.0], ambient_light=[1.0, 1.0, 1.0]
        )
        for panel in panels:
            if not len(panel["faces"]):
                continue
            mesh = panel.get("_pyrender_mesh")
            if mesh is None:
                colors = np.clip(panel["colors"], 0.0, 1.0)
                colors = np.where(
                    colors <= 0.04045, colors / 12.92,
                    ((colors + 0.055) / 1.055) ** 2.4,
                )
                mesh = self.trimesh.Trimesh(
                    vertices=panel["vertices"], faces=panel["faces"],
                    vertex_colors=(colors * 255).astype(np.uint8), process=False,
                )
                mesh = self.pyrender.Mesh.from_trimesh(mesh, smooth=False)
                panel["_pyrender_mesh"] = mesh
            scene.add(mesh)
        fov_y = 2.0 * np.arctan(height / (2.0 * view.intrinsics[1, 1]))
        camera = self.pyrender.PerspectiveCamera(
            yfov=float(fov_y), aspectRatio=width / height,
            znear=0.01, zfar=100.0,
        )
        pose = view.camera_to_world @ np.diag([1.0, -1.0, -1.0, 1.0])
        scene.add(camera, pose=pose)
        color, _ = self.renderer.render(
            scene, flags=self.pyrender.RenderFlags.SKIP_CULL_FACES
        )
        return np.asarray(color, dtype=np.float32) / 255.0

    def close(self):
        if self.renderer is not None:
            self.renderer.delete()
            self.renderer = None
