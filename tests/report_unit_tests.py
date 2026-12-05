"""Unit test cases for Chapter 5 test plan. Prints actual outputs for each case."""
import sys
sys.path.insert(0, r"C:\Code\fyp-profile-driver-behaviour")
import numpy as np
import pandas as pd
from src import ingest, features, classify, labels, cues

rows = []
def case(module, tc, inp, expected, fn):
    try:
        actual = fn()
    except Exception as e:  # noqa
        actual = f"{type(e).__name__}"
    status = "Passed" if str(actual) == str(expected) else "Failed"
    rows.append((module, tc, inp, expected, actual, status))

# ingest.parse_key
case("ingest.parse_key", "TC1", "beta/P04/20261109-110537_trip1.mp4",
     ("P04", "beta_P04_20261109-110537_trip1"), lambda: ingest.parse_key("beta/P04/20261109-110537_trip1.mp4"))
case("ingest.parse_key", "TC2", "test/P04/20261109-110537_trip1.mp4 (old prefix)", "ValueError",
     lambda: ingest.parse_key("test/P04/20261109-110537_trip1.mp4"))
case("ingest.parse_key", "TC3", "beta/../secret/20261109-110537_trip1.mp4", "ValueError",
     lambda: ingest.parse_key("beta/../secret/20261109-110537_trip1.mp4"))
case("ingest.parse_key", "TC4", "beta/P04/20261109-110537_trip1.mov", "ValueError",
     lambda: ingest.parse_key("beta/P04/20261109-110537_trip1.mov"))

# features.excursion_times (mirror glance detection), 10 Hz
hz = 10
def yaw_with_turn(seconds, deg=20.0, total=60):
    x = np.zeros(int(total * hz)); x[100:100 + int(seconds * hz)] = deg; return x
case("features.excursion_times", "TC5", "yaw +20 deg held 1.0 s", 1,
     lambda: len(features.excursion_times(yaw_with_turn(1.0), hz, +1)))
case("features.excursion_times", "TC6", "yaw +20 deg held 0.1 s (jitter)", 0,
     lambda: len(features.excursion_times(yaw_with_turn(0.1), hz, +1)))
case("features.excursion_times", "TC7", "yaw +20 deg held 5 s (looking away)", 0,
     lambda: len(features.excursion_times(yaw_with_turn(5.0), hz, +1)))
case("features.excursion_times", "TC8", "yaw +10 deg held 1 s (below 15 deg)", 0,
     lambda: len(features.excursion_times(yaw_with_turn(1.0, deg=10.0), hz, +1)))
case("features.excursion_times", "TC9", "yaw -20 deg held 1 s, right side counter", 0,
     lambda: len(features.excursion_times(-yaw_with_turn(1.0), hz, +1)))

# features.spread_ratio
case("features.spread_ratio", "TC10", "glances at 5,20,35,50 s, 15 s blocks", 1.0,
     lambda: features.spread_ratio([5, 20, 35, 50], 60, 15))
case("features.spread_ratio", "TC11", "glances at 1,2,3 s (one junction), 15 s blocks", 0.25,
     lambda: features.spread_ratio([1, 2, 3], 60, 15))
case("features.spread_ratio", "TC12", "no glances", 0.0,
     lambda: features.spread_ratio([], 60, 15))

# features.drop_flipped_pose
def flipped():
    f = pd.DataFrame({"yaw": [5.0, 25.0], "pitch": [1.0, 18.0], "roll": [3.0, 175.0]})
    out = features.drop_flipped_pose(f)
    return [bool(np.isnan(v)) for v in out["yaw"]]
case("features.drop_flipped_pose", "TC13", "roll 3 deg and roll 175 deg", [False, True], flipped)

# classify.combine_dual_predictions
case("classify.combine_dual_predictions", "TC14", "pE 0.20, pV 0.30",
     (["Calm and Reserved"], [0.7]), lambda: classify.combine_dual_predictions([0.2], [0.3]))
case("classify.combine_dual_predictions", "TC15", "pE 0.80, pV 0.10",
     (["Expressive"], [0.8]), lambda: classify.combine_dual_predictions([0.8], [0.1]))
case("classify.combine_dual_predictions", "TC16", "pE 0.60, pV 0.90 (both fire)",
     (["Vigilant"], [0.9]), lambda: classify.combine_dual_predictions([0.6], [0.9]))

# labels.half_flag
case("labels.half_flag", "TC17", "code 12, first half", True, lambda: bool(labels.half_flag("12", 1)))
case("labels.half_flag", "TC18", "code 1, second half", False, lambda: bool(labels.half_flag("1", 2)))
case("labels.half_flag", "TC19", "code 0, first half", False, lambda: bool(labels.half_flag("0", 1)))

# cues.ear_of on a synthetic open eye (width 4, two heights of 1.2)
def ear():
    pts = np.array([[0, 0], [1, 0.6], [3, 0.6], [4, 0], [3, -0.6], [1, -0.6]], float)
    return round(cues.ear_of(pts, [0, 1, 2, 3, 4, 5]), 3)
case("cues.ear_of", "TC20", "synthetic eye, width 4, height 1.2", 0.3, ear)

for r in rows:
    print(" | ".join(str(x) for x in r))
print("passed", sum(r[5] == "Passed" for r in rows), "of", len(rows))
