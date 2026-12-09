#!/usr/bin/env python3
"""ArUco marker generation + monocular 6D pose (no depth sensor involved).

Route 2 of the grasp plan: one RGB camera, one marker on the object's top face,
``solvePnP`` with the *known* marker size -> full 6D pose in the camera frame.

Everything here is deliberately small and dependency-light: OpenCV's ArUco
detector for the corners, IPPE-square PnP for the pose.
"""

from __future__ import annotations

import json
import os

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.dirname(HERE)

# --- geometry constants (metres) ------------------------------------------- #
IMAGE_PX = 512               # texture resolution
MARKER_PX = 400              # marker inside the texture (rest is the quiet zone)
MARKER_RATIO = MARKER_PX / IMAGE_PX
STICKER_SIZE = 0.050         # physical size of the printed sticker
MARKER_SIZE = STICKER_SIZE * MARKER_RATIO   # 0.0390625 m
DICT = cv2.aruco.DICT_4X4_50
MARKER_ID = 0

PNG = os.path.join(SIM, "assets", "markers", "aruco_4x4_0.png")
JSON = os.path.join(SIM, "assets", "markers", "aruco_4x4_0.json")


def write_marker(path: str = PNG, marker_id: int = MARKER_ID, dict_id: int = DICT) -> str:
    """White sticker with a black-bordered ArUco marker centred on it."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    dictionary = cv2.aruco.getPredefinedDictionary(dict_id)
    marker = cv2.aruco.generateImageMarker(dictionary, marker_id, MARKER_PX)
    canvas = np.full((IMAGE_PX, IMAGE_PX, 3), 255, np.uint8)
    off = (IMAGE_PX - MARKER_PX) // 2
    canvas[off:off + MARKER_PX, off:off + MARKER_PX] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
    cv2.imwrite(path, canvas)
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump(
            {
                "dict": "DICT_4X4_50",
                "id": marker_id,
                "image_px": IMAGE_PX,
                "marker_px": MARKER_PX,
                "sticker_size_m": STICKER_SIZE,
                "marker_size_m": MARKER_SIZE,
            },
            f,
            indent=2,
        )
    return path


# --------------------------------------------------------------------------- #
# detection + pose
# --------------------------------------------------------------------------- #
def marker_object_points(size: float = MARKER_SIZE) -> np.ndarray:
    """Marker corners in the marker frame (x right, y up, z out of the face)."""
    h = size / 2.0
    return np.array(
        [[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]], dtype=np.float64
    )


class ArucoLocator:
    """Detect the marker in an RGB frame and recover its 6D pose."""

    def __init__(self, K: np.ndarray, dist: np.ndarray | None = None, size: float = MARKER_SIZE):
        self.K = np.asarray(K, dtype=np.float64)
        self.dist = np.zeros(5) if dist is None else np.asarray(dist, dtype=np.float64)
        self.obj = marker_object_points(size)
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(DICT), params)

    def detect(self, frame: np.ndarray) -> dict | None:
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        corners, ids, _ = self.detector.detectMarkers(gray)
        # OpenCV >= 5 returns an empty array instead of None when nothing is found.
        if ids is None or len(ids) == 0:
            return None
        idx = int(np.argmin(np.abs(ids.ravel() - MARKER_ID)))
        img_pts = corners[idx].reshape(4, 2).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(
            self.obj, img_pts, self.K, self.dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        proj, _ = cv2.projectPoints(self.obj, rvec, tvec, self.K, self.dist)
        err = float(np.mean(np.linalg.norm(proj.reshape(4, 2) - img_pts, axis=1)))
        return {"R": R, "t": tvec.ravel(), "corners": img_pts, "reproj_px": err}


# --------------------------------------------------------------------------- #
# camera conventions
# --------------------------------------------------------------------------- #
#: MuJoCo cameras look down -z with +y up; OpenCV looks down +z with +y down.
MJ_CAM_TO_CV = np.diag([1.0, -1.0, -1.0])


def mujoco_camera(K: np.ndarray, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Nominal intrinsics of a MuJoCo camera rendered at width x height."""
    return K, np.zeros(5)


def camera_intrinsics(model, cam_id: int, width: int, height: int) -> np.ndarray:
    """Pinhole intrinsics from MuJoCo's fovy (square pixels, principal point centred)."""
    fovy = np.deg2rad(model.cam_fovy[cam_id])
    fy = 0.5 * height / np.tan(fovy / 2)
    fx = fy
    return np.array([[fx, 0, width / 2], [0, fy, height / 2], [0, 0, 1]], dtype=np.float64)


def pose_in_base(model, cam_id: int, R_cv_marker: np.ndarray, t_cv_marker: np.ndarray):
    """Marker pose in the world/base frame, from the camera pose known in the model."""
    cam_mat = getattr(model, "cam_mat0", None)
    if cam_mat is None:  # older MuJoCo
        cam_mat = model.cam_mat
    R_world_mj = np.asarray(cam_mat[cam_id]).reshape(3, 3)
    p_world_mj = model.cam_pos[cam_id]
    R_world_cv = R_world_mj @ MJ_CAM_TO_CV
    R = R_world_cv @ R_cv_marker
    p = p_world_mj + R_world_cv @ t_cv_marker
    return R, p


def yaw_of(R: np.ndarray) -> float:
    return float(np.arctan2(R[1, 0], R[0, 0]))


if __name__ == "__main__":
    path = write_marker()
    print(f"wrote {os.path.relpath(path, SIM)} ({IMAGE_PX}px, marker {MARKER_SIZE*1000:.1f} mm)")
