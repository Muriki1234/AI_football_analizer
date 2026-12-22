"""Build a fixed-camera field panorama without demo media or host-specific paths."""

import base64
from itertools import combinations

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

PREVIEW_WIDTH = 960
PREVIEW_HEIGHT = 540


def project(matrix, points):
    return cv.perspectiveTransform(
        np.ascontiguousarray(points, dtype=np.float64).reshape(-1, 1, 2), matrix
    )[:, 0]


class FieldPanorama:
    def __init__(self, image, metadata, keyframes, transforms):
        self.image = image
        self.metadata = metadata
        self.keyframes = keyframes
        self.transforms = transforms

    def register(self, frame, players, frame_index=None):
        """Return a preview-plane transform, or None when matching fails."""
        view = describe_frame(frame, players)
        candidates = []
        keys = self.keyframes
        if frame_index is not None:
            keys = sorted(keys, key=lambda index: abs(index - frame_index))
        for index in keys:
            result = match(view, self.keyframes[index])
            if result is not None:
                matrix, points, _ = result
                candidates.append((len(points), index, matrix))
                if frame_index is not None and len(candidates) >= 2 and max(row[0] for row in candidates) >= 120:
                    break
        if not candidates:
            return None
        _, index, matrix = max(candidates, key=lambda row: row[0])
        combined = self.transforms[index] @ matrix
        corners = np.array([[0, 0], [960, 0], [0, 540], [960, 540]])
        denominators = np.c_[corners, np.ones(4)] @ combined[2]
        if not (np.all(denominators > 0) or np.all(denominators < 0)):
            return None
        return combined


def describe_frame(frame, players):
    h, w = PREVIEW_HEIGHT, PREVIEW_WIDTH
    scale = np.array([w/frame.shape[1], h/frame.shape[0]])
    image = cv.resize(frame, (w, h), interpolation=cv.INTER_AREA)
    detector = cv.SIFT_create(nfeatures=2200, contrastThreshold=.018)
    mask=np.full((h,w),255,np.uint8)
    mask[:85]=0
    for player in players.values():
        x0,y0,x1,y1=(np.array(player['bbox'])*np.tile(scale,2)).astype(int)
        cv.rectangle(mask,(x0-8,y0-6),(x1+8,y1+10),0,-1)
    points, descriptors = detector.detectAndCompute(cv.cvtColor(image, cv.COLOR_BGR2GRAY), mask)
    return image, np.array([point.pt for point in points]), descriptors


def match(a,b):
    matcher = cv.BFMatcher()
    pa,da=a[1:]
    pb,db=b[1:]
    if da is None or db is None: return None
    matches=[m for pair in matcher.knnMatch(da,db,k=2) if len(pair)==2 for m,n in [pair] if m.distance<.72*n.distance]
    if len(matches)<20: return None
    src=np.array([pa[m.queryIdx] for m in matches])
    dst=np.array([pb[m.trainIdx] for m in matches])
    transform,good=cv.findHomography(src,dst,cv.USAC_MAGSAC,2.7)
    if transform is None: return None
    good=good.ravel().astype(bool)
    n=int(good.sum())
    if n<20 or n/len(src)<.42: return None
    src,dst=src[good],dst[good]
    if min(cv.contourArea(cv.convexHull(v.astype(np.float32))) for v in (src,dst))<8500: return None
    return transform,src,dst

def build_field_panorama(frames, tracks):
    """Fit a shared reference from bounded, already decoded keyframes."""
    if not 3 <= len(frames) <= 15:
        raise ValueError("Expected between 3 and 15 panorama keyframes")
    w, h = PREVIEW_WIDTH, PREVIEW_HEIGHT
    keys = sorted(frames)
    root = keys[len(keys)//2]
    scale = np.array([w/frames[root].shape[1], h/frames[root].shape[0]])
    if any(frame.shape != frames[root].shape for frame in frames.values()):
        raise ValueError("Panorama keyframes must have the same dimensions")
    norm = np.array([[1/480, 0, -1], [0, 1/480, -.5625], [0, 0, 1.]])
    denorm = np.linalg.inv(norm)
    key_frames = {k: describe_frame(frames[k], tracks.get(k, {})) for k in keys}
    edges={}
    for i,j in combinations(keys,2):
        m=match(key_frames[i],key_frames[j])
        if m: edges[i,j]=m
    paths={root:np.eye(3)}
    while len(paths)<len(keys):
        options=[(len(a),i,j,m) for (i,j),(m,a,b) in edges.items() if (i in paths)!=(j in paths)]
        if not options:
            raise ValueError("Insufficient overlap between panorama keyframes")
        _,i,j,m=max(options,key=lambda row:row[0])
        if i in paths: paths[j]=paths[i]@np.linalg.inv(m)
        else: paths[i]=paths[j]@m
    order=[k for k in keys if k!=root]
    rng=np.random.default_rng(12)
    constraints=[]
    for (i,j),(m,a,b) in edges.items():
        ix=rng.choice(len(a),min(len(a),52),replace=False)
        constraints.append((i,j,project(norm,a[ix]),project(norm,b[ix])))
    initial=[]
    for i in order:
        matrix=norm@paths[i]@denorm
        initial.extend((matrix/matrix[2,2]).ravel()[:8])
    graph=lil_matrix((sum(len(a)*2 for _,_,a,_ in constraints),len(initial)),dtype=int)
    start=0
    for i,j,a,b in constraints:
        stop=start+2*len(a)
        for v in (i,j):
            if v!=root:
                col=order.index(v)*8
                graph[start:stop,col:col+8]=1
        start=stop

    def unpack(params):
        return {root:np.eye(3),**{k:np.r_[params[8*i:8*i+8],1].reshape(3,3) for i,k in enumerate(order)}}

    def residual(params):
        transforms=unpack(params)
        return np.concatenate([(project(transforms[i],a)-project(transforms[j],b)).ravel()*480 for i,j,a,b in constraints])

    result=least_squares(residual,initial,jac_sparsity=graph.tocsr(),loss='soft_l1',
                         f_scale=2,x_scale='jac',max_nfev=110)
    if (not np.isfinite(result.x).all() or
            not np.isfinite(result.fun).all() or np.median(np.abs(result.fun)) > 1.5):
        raise ValueError('Panorama fit did not converge')
    fixed={k:denorm@m@norm for k,m in unpack(result.x).items()}
    def corners(m):
        points=np.array([[0,0],[w,0],[w,h],[0,h]])
        v=np.c_[points,np.ones(4)]@m[2]
        if not (np.all(v>0) or np.all(v<0)):
            raise ValueError("Panorama projection crosses the horizon")
        return project(m,points)
    # Use a cylindrical display so distant view edges do not expand excessively.
    focal=700.
    principal=np.array([w/2,h/2])
    def cylinder(points):
        x,y=(points-principal).T
        return np.c_[focal*np.arctan(x/focal),focal*y/np.hypot(x,focal)]
    extents=np.vstack([cylinder(corners(m)) for m in fixed.values()])
    floor=np.floor(extents.min(axis=0)).astype(int)
    ceil=np.ceil(extents.max(axis=0)).astype(int)
    size=tuple((ceil-floor).tolist())
    if not 0 < min(size) or max(size) >= 4000:
        raise ValueError("Panorama dimensions are outside the supported range")
    canvas=np.zeros((size[1],size[0],3),np.uint8)
    weight=np.zeros(canvas.shape[:2],np.float32)
    yy,xx=np.indices(canvas.shape[:2])
    angle=(xx.ravel()+floor[0])/focal
    plane=np.c_[focal*np.tan(angle),(yy.ravel()+floor[1])/np.cos(angle)]+principal
    y0,x0=np.indices((h,w))
    per_pixel=(1+np.minimum.reduce([x0,w-1-x0,y0,h-1-y0])).astype(np.float32)
    for k in keys:
        confidence=per_pixel.copy()
        for player in tracks.get(k, {}).values():
            x1,y1,x2,y2=(np.array(player['bbox'])*np.tile(scale,2)).astype(int)
            confidence[max(y1-4,0):y2+5,max(x1-4,0):x2+5]*=.12
        local=project(np.linalg.inv(fixed[k]),plane).reshape((*canvas.shape[:2],2)).astype(np.float32)
        warped=cv.remap(key_frames[k][0],local,None,cv.INTER_LINEAR)
        candidate=cv.remap(confidence,local,None,cv.INTER_LINEAR)
        take=candidate>weight
        canvas[take]=warped[take]
        weight[take]=candidate[take]
    return FieldPanorama(canvas, {
        "panoramaSize": list(size), "floor": floor.tolist(),
        "principal": principal.tolist(), "focal": focal,
    }, key_frames, fixed)


def _read_keyframes(reader, indices):
    frames = {}
    for index in indices:
        reader.set(cv.CAP_PROP_POS_FRAMES, index)
        ok, frame = reader.read()
        if ok:
            frames[index] = frame
    return frames


def _display_panorama(panorama):
    ok, jpeg = cv.imencode(".jpg", panorama.image, [cv.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        raise ValueError("Could not encode panorama preview")
    return {
        **panorama.metadata,
        "image": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"),
    }


def prepare_field_panorama(video_path, periods):
    """Prepare a display and a compact reference usable by another worker."""
    reader = cv.VideoCapture(str(video_path))
    try:
        total = int(reader.get(cv.CAP_PROP_FRAME_COUNT))
        fps = reader.get(cv.CAP_PROP_FPS)
        ranges = [(0, total)]
        if isinstance(periods, list) and 0 < len(periods) <= 12:
            ranges = [(max(0, round(start * fps)), min(total, round(end * fps)))
                      for start, end in periods]
        ranges = [(start, end) for start, end in ranges if start < end]
        lengths = np.cumsum([end - start for start, end in ranges])
        if not len(lengths) or lengths[-1] < 3:
            raise ValueError("Not enough match frames for panorama")
        indices = []
        for offset in np.linspace(0, lengths[-1] - 1, min(15, lengths[-1]), dtype=int):
            part = int(np.searchsorted(lengths, offset, side="right"))
            indices.append(ranges[part][0] + int(offset - (lengths[part - 1] if part else 0)))
        panorama = build_field_panorama(_read_keyframes(reader, sorted(set(indices))), {})
        return {
            "preview": _display_panorama(panorama),
            "reference": {
                "total": total,
                "transforms": {str(index): matrix.tolist() for index, matrix in panorama.transforms.items()},
            },
        }
    finally:
        reader.release()


def _prepared_reference(reader, prepared, players):
    total = int(reader.get(cv.CAP_PROP_FRAME_COUNT))
    reference = prepared["reference"]
    matrices = {int(key): np.asarray(value, dtype=float) for key, value in reference["transforms"].items()}
    if (reference["total"] != total or not 3 <= len(matrices) <= 15
            or any(not 0 <= key < total or matrix.shape != (3, 3)
                   or not np.isfinite(matrix).all() or np.max(np.abs(matrix)) > 1e6
                   or abs(np.linalg.det(matrix)) < 1e-12 for key, matrix in matrices.items())):
        raise ValueError("Invalid panorama reference")
    fit = prepared["fit"]
    for name in ("forward", "inverse"):
        matrix = np.asarray(fit[name], dtype=float)
        if matrix.shape != (9,) or not np.isfinite(matrix).all() or np.max(np.abs(matrix)) > 1e6:
            raise ValueError("Invalid panorama calibration")
    frames = _read_keyframes(reader, sorted(matrices))
    if len(frames) != len(matrices):
        raise ValueError("Could not recover the panorama keyframes")
    descriptions = {index: describe_frame(frame, players[index] if index < len(players) else {})
                    for index, frame in frames.items()}
    return FieldPanorama(None, {}, descriptions, matrices), fit


def compose_panorama_homography_cm(reg_matrix, fit_inverse, frame_w, frame_h):
    """Compose preview registration + user panorama calibration into a 3x3
    full-resolution video-pixel -> Soccana pitch-cm homography.

    Matches samurai_kinematics.project_target_positions:
        px_m = x_cm / 100.0 - 7.5   (FIFA 0..105 m)
        py_m = y_cm / 100.0 - 1.0   (FIFA 0..68 m)
    """
    if frame_w <= 0 or frame_h <= 0:
        return None
    m_reg = np.asarray(reg_matrix, dtype=np.float64)
    m_inv = np.asarray(fit_inverse, dtype=np.float64).reshape(3, 3)
    if m_reg.shape != (3, 3) or not np.isfinite(m_reg).all() or not np.isfinite(m_inv).all():
        return None
    s_prev = np.array([
        [PREVIEW_WIDTH / float(frame_w), 0.0, 0.0],
        [0.0, PREVIEW_HEIGHT / float(frame_h), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    s_norm = np.array([
        [1.0 / PREVIEW_WIDTH, 0.0, 0.0],
        [0.0, 1.0 / PREVIEW_WIDTH, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    s_soccana = np.array([
        [10500.0, 0.0, 750.0],
        [0.0, 6800.0, 100.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    h_cm = s_soccana @ m_inv @ s_norm @ m_reg @ s_prev
    if not np.isfinite(h_cm).all() or abs(h_cm[2, 2]) < 1e-12:
        return None
    h_cm = h_cm / h_cm[2, 2]
    if abs(np.linalg.det(h_cm)) < 1e-12:
        return None
    return h_cm


def merge_pitch_homographies(manual, automatic, players):
    """Fill manual gaps only if adjacent overlap supports the same orientation and scale."""
    result = list(manual)
    if automatic is None or len(automatic) != len(manual):
        return result

    def agrees(i):
        if automatic[i] is None:
            return False
        feet = []
        for row in players[i].values():
            if row.get("on_pitch") is False or row.get("homography_stale"):
                continue
            box = row.get("bbox")
            if box is not None and len(box) == 4:
                feet.append(((box[0]+box[2])/2, box[3]))
        if len(feet) < 3:
            return False
        a = project(np.asarray(automatic[i], dtype=float), feet)
        b = project(np.asarray(manual[i], dtype=float), feet)
        # Require spatial spread so a mirrored pitch cannot agree just at midfield.
        return (np.ptp(b[:, 0]) >= 1000 and np.ptp(b[:, 1]) >= 500
                and np.percentile(np.linalg.norm(a-b, axis=1), 75) <= 150)

    i = 0
    while i < len(manual):
        if manual[i] is not None:
            i += 1
            continue
        start = i
        while i < len(manual) and manual[i] is None:
            i += 1
        boundaries = [j for j in (start-1, i) if 0 <= j < len(manual)]
        if boundaries and all(agrees(j) for j in boundaries):
            result[start:i] = automatic[start:i]
    return result


def interpolate_registration(left, right, fraction):
    """Interpolate in the image plane before projection to metric space."""
    corners = np.array([[0,0], [PREVIEW_WIDTH,0], [PREVIEW_WIDTH,PREVIEW_HEIGHT],
                        [0,PREVIEW_HEIGHT]], dtype=np.float32)
    start, end = project(left, corners), project(right, corners)
    # Reject abrupt jumps, reversals and views too close to a projection pole.
    relative = project(np.linalg.inv(left) @ right, corners)
    if (not np.isfinite(relative).all()
            or np.max(np.linalg.norm(relative-corners, axis=1)) > PREVIEW_WIDTH * .15):
        return None
    target = (start + fraction * (end - start)).astype(np.float32)
    if not cv.isContourConvex(target):
        return None
    return cv.getPerspectiveTransform(corners, target)


def apply_prepared_panorama_calibration(
    video_path,
    tracks,
    prepared,
    stride=3,
    max_stale_frames=3,
    min_coverage=0.30,
):
    """Project all tracked players/ball/referees and build per-frame Soccana-cm
    homographies from the user's manual panorama calibration (8-10 FIFA points).

    When registration succeeds on >= min_coverage of frames, writes canonical
    `position_transformed` (0..120 x 0..70 m) and `position_minimap` (0..12000 x
    0..7000 cm) onto `tracks` so speed, distance, heatmaps, pass networks, and
    SAMURAI target kinematics all use the user's manual calibration directly.
    """
    if not prepared or not isinstance(prepared, dict) or not prepared.get("fit"):
        return {"applied": False, "frame_homographies": [], "registered_samples": 0, "covered_frames": 0, "coverage": 0.0}

    players = tracks.get("players") or []
    total_tracks = len(players)
    if total_tracks == 0:
        return {"applied": False, "frame_homographies": [], "registered_samples": 0, "covered_frames": 0, "coverage": 0.0}

    reader = cv.VideoCapture(str(video_path))
    try:
        if not reader.isOpened():
            return {"applied": False, "frame_homographies": [], "registered_samples": 0, "covered_frames": 0, "coverage": 0.0}
        vid_w = int(reader.get(cv.CAP_PROP_FRAME_WIDTH))
        vid_h = int(reader.get(cv.CAP_PROP_FRAME_HEIGHT))
        panorama, fit = _prepared_reference(reader, prepared, players)
        fit_inv = fit["inverse"]

        stride = max(1, int(stride))
        sampled_h = {}
        registrations = {}
        reader.set(cv.CAP_PROP_POS_FRAMES, 0)
        for idx in range(total_tracks):
            if not reader.grab():
                break
            if idx % stride != 0 and idx != total_tracks - 1:
                continue
            ok, frame = reader.retrieve()
            if not ok or frame is None:
                continue
            dets = players[idx] if idx < len(players) else {}
            m_reg = panorama.register(frame, dets, frame_index=idx)
            if m_reg is None:
                continue
            h_cm = compose_panorama_homography_cm(m_reg, fit_inv, vid_w, vid_h)
            if h_cm is not None:
                sampled_h[idx] = h_cm
                registrations[idx] = m_reg
    finally:
        reader.release()

    if not sampled_h:
        return {"applied": False, "frame_homographies": [None] * total_tracks, "registered_samples": 0, "covered_frames": 0, "coverage": 0.0}

    reg_indices = sorted(sampled_h.keys())
    frame_homographies = [None] * total_tracks
    n_reg = len(reg_indices)
    for idx in reg_indices:
        frame_homographies[idx] = sampled_h[idx]
    for left, right in zip(reg_indices, reg_indices[1:]):
        if right - left > min(stride, max_stale_frames):
            continue
        for i in range(left + 1, right):
            matrix = interpolate_registration(registrations[left], registrations[right],
                                               (i-left)/(right-left))
            if matrix is not None:
                frame_homographies[i] = compose_panorama_homography_cm(matrix, fit_inv, vid_w, vid_h)
    covered = sum(matrix is not None for matrix in frame_homographies)
    coverage = covered / float(total_tracks)
    if coverage < min_coverage:
        return {
            "applied": False,
            "frame_homographies": frame_homographies,
            "registered_samples": n_reg,
            "covered_frames": covered,
            "coverage": coverage,
        }

    for fnum in range(total_tracks):
        h_cm = frame_homographies[fnum]
        if h_cm is None:
            continue
        pos_targets = []
        pos_points = []
        for obj in ("players", "ball", "referees"):
            otracks = tracks.get(obj)
            if not isinstance(otracks, list) or fnum >= len(otracks):
                continue
            for info in otracks[fnum].values():
                # The registration already compensates camera motion, so use original pixels.
                pos = info.get("position")
                if obj == "ball" and info.get("bbox"):
                    x1, _, x2, y2 = info["bbox"]
                    pos = [(x1 + x2) / 2.0, y2]
                if not pos:
                    bbox = info.get("bbox")
                    if bbox and len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        pos = [(x1 + x2) / 2.0, (y1 + y2) / 2.0 if obj == "ball" else y2]
                if pos:
                    pos_targets.append(info)
                    pos_points.append(pos)
        if not pos_points:
            continue
        pts_arr = np.asarray(pos_points, dtype=np.float64)
        hom = np.c_[pts_arr, np.ones(len(pts_arr), dtype=np.float64)] @ h_cm.T
        denom = hom[:, 2]
        for info, hx, hy, hz in zip(pos_targets, hom[:, 0], hom[:, 1], denom):
            if not (np.isfinite(hx) and np.isfinite(hy) and np.isfinite(hz)) or abs(hz) < 1e-8:
                continue
            tx = float(hx / hz) * 0.01
            ty = float(hy / hz) * 0.01
            tx_c = max(0.0, min(tx, 120.0))
            ty_c = max(0.0, min(ty, 70.0))
            info["raw_pitch_position"] = [tx, ty]
            # FIFA playing area inside the padded 120 x 70 m coordinate system.
            info["on_pitch"] = bool(6.5 <= tx <= 113.5 and 0.0 <= ty <= 70.0)
            info["panorama_outside"] = not info["on_pitch"]
            info["homography_stale"] = False
            info["position_transformed"] = [tx_c, ty_c]
            info["position_minimap"] = [tx_c * 100.0, ty_c * 100.0]

    return {
        "applied": True,
        "frame_homographies": frame_homographies,
        "registered_samples": n_reg,
        "covered_frames": covered,
        "coverage": coverage,
    }


def add_panorama_samples(payload, video_path, players, tracked_bboxes, prepared=None, ball=None):
    """Attach optional panorama positions (players, target, and ball) for minimap display."""
    indices = payload["sample_indices"]
    if len(indices) < 3:
        return
    reader = cv.VideoCapture(str(video_path))
    display = {}
    fit = None
    try:
        if not reader.isOpened():
            return
        if prepared:
            panorama, fit = _prepared_reference(reader, prepared, players)
        else:
            keys = [indices[i] for i in np.linspace(0, len(indices) - 1, min(15, len(indices)), dtype=int)]
            frames = _read_keyframes(reader, keys)
            panorama = build_field_panorama(frames, {i: players[i] for i in frames if i < len(players)})
            display = _display_panorama(panorama)

        reader.set(cv.CAP_PROP_POS_FRAMES, 0)
        previous_index = -1
        registered = []
        ball_registered = []
        for index in indices:
            for _ in range(previous_index + 1, index + 1):
                if not reader.grab():
                    break
            else:
                readable, frame = reader.retrieve()
                if not readable:
                    registered.append(None)
                    ball_registered.append(None)
                    previous_index = index
                    continue
                previous_index = index
                detections = players[index] if index < len(players) else {}
                matrix = panorama.register(frame, detections, index)
                if matrix is None:
                    registered.append(None)
                    ball_registered.append(None)
                    continue

                height, width = frame.shape[:2]
                scale_xy = np.array([PREVIEW_WIDTH / width, PREVIEW_HEIGHT / height], dtype=np.float64)

                dots, feet = [], []
                for player_id, info in detections.items():
                    x1, _, x2, y2 = info["bbox"]
                    feet.append([(x1 + x2) / 2, y2])
                    dots.append({"id": int(player_id), "t": int(info.get("team") or 0)})
                if index in tracked_bboxes:
                    x, y, width_b, height_b = tracked_bboxes[index]
                    feet.append([x + width_b / 2, y + height_b])
                    dots.append({"id": -1, "t": 0, "tr": 1})
                if feet:
                    projected = project(matrix, np.array(feet) * scale_xy)
                    for dot, (x, y) in zip(dots, projected):
                        dot.update(x=round(float(x), 2), y=round(float(y), 2))
                    registered.append([dot for dot in dots if np.isfinite([dot["x"], dot["y"]]).all()])
                else:
                    registered.append(None)

                ball_pt = None
                if ball and index < len(ball) and ball[index]:
                    binfo = ball[index].get(1) or next(iter(ball[index].values()), None)
                    if isinstance(binfo, dict) and binfo.get("bbox") and len(binfo["bbox"]) == 4:
                        bx1, by1, bx2, by2 = binfo["bbox"]
                        bproj = project(matrix, np.array([[(bx1 + bx2) / 2.0, by2]]) * scale_xy)[0]
                        if np.isfinite(bproj).all():
                            ball_pt = [round(float(bproj[0]), 2), round(float(bproj[1]), 2)]
                ball_registered.append(ball_pt)
                continue
            missing = len(indices) - len(registered)
            registered.extend([None] * missing)
            ball_registered.extend([None] * missing)
            break
    finally:
        reader.release()

    if any(registered):
        payload["panorama"] = {
            **display,
            "frames": registered,
            **({"ball": ball_registered} if any(ball_registered) else {}),
            **({"calibration": fit} if fit else {}),
        }
