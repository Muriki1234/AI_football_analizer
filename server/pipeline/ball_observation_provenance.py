"""Describe observation evidence; never recover scores lost in old caches."""
import math
from numbers import Integral, Real


def detector_ball_record(bbox, confidence, frame):
    box = [float(v) for v in bbox]
    if (len(box) != 4 or not all(math.isfinite(v) for v in box)
            or box[2] <= box[0] or box[3] <= box[1]):
        raise ValueError('Invalid detector football box')
    if (isinstance(confidence, bool) or not isinstance(confidence, Real)
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        raise ValueError('Invalid detector confidence')
    if isinstance(frame, bool) or not isinstance(frame, Integral) or frame < 0:
        raise ValueError('Invalid source frame')
    return dict(bbox=box, confidence=float(confidence), source_frame=int(frame),
                observation_source='detector', interpolated=False,
                is_estimated=False, match_ball_identity='unverified')


def ball_observation_kind(ball, frame):
    if not ball:
        return 'missing'
    if (ball.get('interpolated') or ball.get('is_estimated')
            or ball.get('observation_source') == 'image_curve_estimate'):
        return 'estimated'
    score = ball.get('confidence')
    source_frame = ball.get('source_frame')
    observed = (ball.get('observation_source') == 'detector'
                and isinstance(source_frame, Integral)
                and not isinstance(source_frame, bool) and source_frame == frame
                and isinstance(score, Real) and not isinstance(score, bool)
                and math.isfinite(score) and 0 <= score <= 1)
    return 'detector' if observed else 'legacy_unverified'


def ball_observation_receipt(ball_tracks):
    counts = dict(detector_frames=0, estimated_frames=0,
                  legacy_unverified_frames=0, missing_frames=0)
    for frame, rows in enumerate(ball_tracks):
        kind = ball_observation_kind(rows.get(1) if rows else None, frame)
        counts[kind + '_frames'] += 1
    return dict(version=1, total_frames=len(ball_tracks), **counts,
                scope='observation provenance only, not detection accuracy',
                match_ball_identity_verified=False,
                lost_confidence_reconstructed=False,
                estimates_counted_as_detection=False)


def offset_ball_source_frames(segment_rows, start_frame):
    """Translate a subprocess's local detector clock exactly once at merge."""
    if isinstance(start_frame, bool) or not isinstance(start_frame, Integral) or start_frame < 0:
        raise ValueError('Invalid segment start')
    result=[]
    for local_frame, rows in enumerate(segment_rows):
        copied={key:dict(item) for key,item in rows.items()}
        item=copied.get(1)
        if item and item.get('observation_source')=='detector' and not (
                item.get('interpolated') or item.get('is_estimated')):
            # An old cache without a clock remains unverified; never invent it.
            if 'source_frame' in item:
                if item['source_frame'] != local_frame:
                    raise ValueError('Segment detector clock is not local')
                item['source_frame']=int(start_frame)+local_frame
        result.append(copied)
    return result
