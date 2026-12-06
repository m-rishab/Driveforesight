"""Report what the app emitted around hand-marked dashcam moments."""

import argparse
import json
from pathlib import Path

import numpy as np

from driveforesight.perception import overlap

CONTACT_INTERVAL = (3.5, 3.6)
CUT_IN_BOXES = {
    2.4: (0.57, 0.52, 0.80, 0.75),
    3.2: (0.52, 0.43, 1.00, 0.86),
    3.4: (0.54, 0.42, 1.00, 0.82),
}


def report(collision, lane_change, late_start=None):
    rows = [json.loads(line) for line in collision.read_text().splitlines()]
    observations = []
    for timestamp, box in CUT_IN_BOXES.items():
        row = min(rows, key=lambda item: abs(item["timestamp"] - timestamp))
        if abs(row["timestamp"] - timestamp) > 0.11:
            raise ValueError(f"Collision log does not cover {timestamp} s")
        matches = [
            (overlap(np.asarray(box), np.asarray(actor["box"])), actor)
            for actor in row["objects"]
        ]
        iou, actor = max(matches, key=lambda pair: pair[0], default=(0, None))
        observations.append(
            {
                "time_s": row["timestamp"],
                "target_match_iou": round(float(iou), 2),
                "track": actor["id"] if iou >= 0.45 else None,
                "assessment": actor["assessment"] if iou >= 0.45 else None,
            }
        )
    first = next(
        (
            item
            for item in observations
            if item["assessment"] and item["assessment"]["overlap"] == "possible"
        ),
        None,
    )
    lane_rows = [json.loads(line) for line in lane_change.read_text().splitlines()]
    lane_flags = sum(
        any(actor["assessment"]["overlap"] == "possible" for actor in row["objects"])
        for row in lane_rows
    )
    result = {
        "manual_contact_interval_s": CONTACT_INTERVAL,
        "matched_cut_in_observations": observations,
        "first_flag_in_marked_frames_s": first["time_s"] if first else None,
        "lead_time_in_marked_frames_s": [
            round(contact - first["time_s"], 2) for contact in CONTACT_INTERVAL
        ]
        if first
        else None,
        "lane_change_flagged_frames": lane_flags,
        "lane_change_total_frames": len(lane_rows),
    }
    if late_start:
        late_rows = [json.loads(line) for line in late_start.read_text().splitlines()]
        pre_contact = [
            row for row in late_rows if row["timestamp"] + 3 < CONTACT_INTERVAL[0]
        ]
        result["late_start_stress_check"] = {
            "seconds_removed_from_collision_clip": 3,
            "pre_contact_sample_count": len(pre_contact),
            "pre_contact_flagged_frames": sum(
                any(
                    actor["assessment"]["overlap"] == "possible"
                    for actor in row["objects"]
                )
                for row in pre_contact
            ),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collision", type=Path)
    parser.add_argument("lane_change", type=Path)
    parser.add_argument("--late-start", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(report(args.collision, args.lane_change, args.late_start), indent=2)
    )
