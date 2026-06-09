import numpy as np
import cv2

from tennis_stats.config import COURT


def project_point(homography: np.ndarray, point: tuple[float, float]) -> tuple[float, float]:
    """Apply a 3x3 homography to a single (x, y) point.

    Args:
        homography: (3, 3) float array, e.g. from cv2.findHomography.
        point: (x, y) in the source coordinate system.

    Returns:
        (x, y) in the destination coordinate system.
    """
    src = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float64)
    dst = cv2.perspectiveTransform(src, np.asarray(homography, dtype=np.float64))
    return float(dst[0, 0, 0]), float(dst[0, 0, 1])


def in_singles(x: float, y: float) -> bool:
    """True if (x, y) court-meter point is inside the singles court (lines count)."""
    return abs(x) <= COURT.singles_half_width and abs(y) <= COURT.half_length
