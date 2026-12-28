import numpy as np
from .scene import sample_hemisphere_views


def camera_search_center(replay):
    camera = replay["camera_metadata"]
    camera_to_world = np.asarray(camera["mat44"], dtype=np.float64)
    distance = float(camera["dist"])
    return camera_to_world[:3, 3] + distance * camera_to_world[:3, 0]


def teacher_candidate_views(replay, observation):
    camera = replay["camera_metadata"]
    distance = float(observation.metadata["distance"])
    theta = float(camera["theta"])
    phi = float(camera["phi"])
    center = camera_search_center(replay)
    views = sample_hemisphere_views(
        center=center,
        radii=[distance],
        azimuths=[theta - np.pi / 3, theta, theta + np.pi / 3],
        elevations=[
            np.clip(phi - np.pi / 9, 0.05, np.pi / 2 - 0.05),
            np.clip(phi, 0.05, np.pi / 2 - 0.05),
            np.clip(phi + np.pi / 9, 0.05, np.pi / 2 - 0.05),
        ],
        intrinsics=observation.intrinsics,
        image_size=observation.rgb.shape[:2],
    )
    views.extend(sample_hemisphere_views(
        center=center,
        radii=[distance * 0.75, distance * 1.25],
        azimuths=[theta],
        elevations=[np.clip(phi, 0.05, np.pi / 2 - 0.05)],
        intrinsics=observation.intrinsics,
        image_size=observation.rgb.shape[:2],
    ))
    if len(views) != 11:
        raise RuntimeError("Expected eleven teacher candidates")
    return views
