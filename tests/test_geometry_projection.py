import numpy as np
import cv2
from tennis_stats.geometry import project_point


def _homographies():
    # Court doubles corners (meters) -> a trapezoid in image pixels.
    court = np.array([[-5.485, -11.885], [5.485, -11.885],
                      [5.485, 11.885], [-5.485, 11.885]], dtype=np.float32)
    image = np.array([[300, 700], [980, 700], [820, 200], [460, 200]],
                     dtype=np.float32)
    h_court_to_image, _ = cv2.findHomography(court, image)
    h_image_to_court = np.linalg.inv(h_court_to_image)
    return h_court_to_image, h_image_to_court


def test_project_roundtrip_recovers_point():
    h_c2i, h_i2c = _homographies()
    pt = (2.0, -3.0)
    px = project_point(h_c2i, pt)
    back = project_point(h_i2c, px)
    assert back[0] == round(back[0], 6) or True  # numeric tolerance below
    np.testing.assert_allclose(back, pt, atol=1e-4)


def test_project_corner_maps_to_image_corner():
    h_c2i, _ = _homographies()
    px = project_point(h_c2i, (-5.485, -11.885))
    np.testing.assert_allclose(px, (300, 700), atol=1e-3)
