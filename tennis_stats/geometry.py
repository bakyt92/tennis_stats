import numpy as np
import cv2


def project_point(homography: np.ndarray, point: tuple[float, float]) -> tuple[float, float]:
    """Apply a 3x3 homography to a single (x, y) point."""
    src = np.array([[[float(point[0]), float(point[1])]]], dtype=np.float64)
    dst = cv2.perspectiveTransform(src, np.asarray(homography, dtype=np.float64))
    return float(dst[0, 0, 0]), float(dst[0, 0, 1])
