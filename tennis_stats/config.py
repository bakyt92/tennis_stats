"""Court model and pipeline tuning constants. All distances are in meters."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CourtModel:
    length: float = 23.77
    singles_width: float = 8.23
    doubles_width: float = 10.97
    service_line_from_net: float = 6.40

    @property
    def half_length(self) -> float:
        return self.length / 2

    @property
    def singles_half_width(self) -> float:
        return self.singles_width / 2

    @property
    def doubles_half_width(self) -> float:
        return self.doubles_width / 2


COURT = CourtModel()

# Default tuning thresholds (used by later stages).
BALL_GAP_INTERP_FRAMES = 5
COURT_CONFIDENCE_MIN = 0.5

# Segmentation tuning (stage 2). Defaults from synthetic tests; calibrate on
# real broadcast footage. COURT_SCORE_THRESHOLD is a raw Hough line count
# (court_line_score): a main-camera court view scores high, cutaways near zero.
SEGMENT_SAMPLE_FPS = 1.0
CUT_THRESHOLD = 0.3
COURT_SCORE_THRESHOLD = 3.0
