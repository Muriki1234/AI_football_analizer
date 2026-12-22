"""Optional image-space pitch boundary evidence; never establishes ball identity.

A boundary must be verified on the exact source frame. This helper preserves
outside detections: an aerial match ball may project outside the ground region.
Consumers may exclude an outside candidate from *ground-control* association,
not discard it from airborne-ball tracking or label it as a spare ball.
"""
import math


def classify_ball_pitch_region(bbox, boundary, *, source_sha256, frame, margin_px=15.):
    unknown = dict(region='unknown', eligible_for_ground_control=True,
                   discard_detection=False, ball_identity='unverified')
    try:
        if (not source_sha256 or not isinstance(boundary, dict)
                or boundary.get('verified') is not True
                or boundary.get('source_sha256') != source_sha256
                or boundary.get('frame') != frame
                or boundary.get('scene_cut')):
            return dict(unknown, reason='unverified_or_stale_boundary')
        a, b = boundary['line']
        interior = boundary['interior_point']
        x1, y1, x2, y2 = map(float, bbox)
        ax, ay, bx, by, ix, iy = map(float, (*a, *b, *interior))
        margin = float(margin_px)
        if (not all(math.isfinite(v) for v in (x1,y1,x2,y2,ax,ay,bx,by,ix,iy,margin))
                or x2 <= x1 or y2 <= y1 or margin < 0):
            return dict(unknown, reason='invalid_geometry')
        dx, dy = bx-ax, by-ay
        length = math.hypot(dx,dy)
        sign = dx*(iy-ay)-dy*(ix-ax)
        if length < 1 or abs(sign)/length <= margin:
            return dict(unknown, reason='ambiguous_boundary_side')
        orient = 1 if sign > 0 else -1
        distances = [orient*(dx*(y-ay)-dy*(x-ax))/length
                     for x,y in ((x1,y1),(x1,y2),(x2,y1),(x2,y2))]
        # The whole detection box must be outside the buffered boundary.
        outside = max(distances) < -margin
        inside = min(distances) > margin
        return dict(region='outside' if outside else 'inside' if inside else 'boundary_band',
                    eligible_for_ground_control=not outside,
                    discard_detection=False, ball_identity='unverified',
                    signed_distance_range_px=[min(distances),max(distances)],
                    reason='verified_image_boundary_only')
    except (TypeError, ValueError, KeyError, OverflowError):
        return dict(unknown, reason='invalid_geometry')


def screen_ground_ball_candidates(candidates, boundary, *, source_sha256, frame, margin_px=15.):
    """Keep original detector evidence and return a separate ground-control pool.

    No winner is selected: inside the touchline does not prove match-ball identity.
    """
    annotated, eligible = [], []
    for index, candidate in enumerate(candidates):
        evidence = classify_ball_pitch_region(candidate.get('bbox'), boundary,
            source_sha256=source_sha256, frame=frame, margin_px=margin_px)
        annotated.append(dict(candidate, pitch_region=evidence))
        if evidence['eligible_for_ground_control']:
            eligible.append(index)
    return dict(candidates=annotated, ground_candidate_indices=eligible,
                selected_match_ball_index=None,
                reason='boundary_only_does_not_resolve_match_ball_identity')
