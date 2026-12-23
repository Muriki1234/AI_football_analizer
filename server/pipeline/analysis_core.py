"""
analysis_core.py - 核心 CV/ML 类库（Flask 版）

在你的 Colab 代码基础上做了以下改动：
  1. 移除所有 Colab/Jupyter 专用调用（files.download 等）
  2. 新增 render_minimap_frame() 供 minimap 回放任务使用
  3. matplotlib 统一用 Agg 后端（在 tasks.py 开头设置）
"""

import os
import logging
import math
import cv2

try:
    import numpy as np
except ImportError:
    np = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    from scipy.interpolate import interp1d, UnivariateSpline
except ImportError:
    interp1d = None
    UnivariateSpline = None

try:
    from sklearn.cluster import KMeans
except ImportError:
    KMeans = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    Image = ImageDraw = ImageFont = None

try:
    from ultralytics import YOLO
except ImportError:
    YOLO = None

try:
    import supervision as sv
except ImportError:
    sv = None

try:
    from sports.common.view import ViewTransformer as SportsViewTransformer
    from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
    from sports.configs.soccer import SoccerPitchConfiguration
    HAS_SPORTS = True
except ImportError:
    HAS_SPORTS = False

# ── 配置 ────────────────────────────────────────────────────────────────────
YOLO_DETECTION_STRIDE = 3    # 每3帧检测一次（原2）
YOLO_BATCH_SIZE       = 240  # 单批处理帧数（240 = 彻底填满剩余的24GB VRAM以换取极速吞吐）
KEYPOINT_STRIDE       = int(os.environ.get("KEYPOINT_STRIDE", "10"))   # 每10帧检测一次关键点（避免快速平移期间线性插值滞后导致全员幽灵冲刺）
MINIMAP_SMOOTH_WINDOW = 25
SPEED_SMOOTH_WINDOW   = 5    # 速度计算用的 2D 坐标平滑窗口（避免过度抹平真实冲刺）
PLAYER_CONF           = float(os.environ.get("PLAYER_CONF", "0.28"))  # 球员检测置信度（草根远端球员召回优化）
BALL_CONF             = float(os.environ.get("BALL_CONF", "0.20"))    # 足球检测主置信度（初始化/重捕获）
BALL_CONFIRM_CONF     = float(os.environ.get("BALL_CONFIRM_CONF", "0.10"))  # 连续轨迹内的时空门控确认阈值
BASE_INFERENCE_CONF   = min(PLAYER_CONF, BALL_CONF, BALL_CONFIRM_CONF, 0.10)  # retain ByteTrack's second-pass candidates


# ═══════════════════════════════════════════════════════════════════════
# 基础工具
# ═══════════════════════════════════════════════════════════════════════

def get_center_of_bbox(bbox):
    return int((bbox[0]+bbox[2])/2), int((bbox[1]+bbox[3])/2)

def get_foot_position(bbox):
    return int((bbox[0]+bbox[2])/2), int(bbox[3])

def measure_distance(p1, p2):
    return ((p1[0]-p2[0])**2 + (p1[1]-p2[1])**2) ** 0.5

def measure_xy_distance(p1, p2):
    return p1[0]-p2[0], p1[1]-p2[1]

def bgr_to_hex(bgr) -> str:
    b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
    return f"#{r:02x}{g:02x}{b:02x}"


def clamp_pitch_position(x: float, y: float,
                          x_max: float = 120.0, y_max: float = 70.0):
    """Clamp a transformed pitch coordinate to valid field bounds.
    SOCCANA coords ÷100 → 0-120×0-70, must match _PITCH_LEN/WID."""
    return (max(0.0, min(float(x), x_max)),
            max(0.0, min(float(y), y_max)))


def _linear_fill_keypoints(sampled: dict, total_frames: int, max_gap: int = 50) -> list:
    """
    Fill un-sampled frames by linearly interpolating each keypoint ID
    ONLY between consecutive detections when the frame gap <= max_gap.
    Never extrapolate before the first detection or after the last detection,
    and never interpolate across large gaps (e.g. camera panning/cutting).

    Args:
        sampled: {frame_idx: {keypoint_id: [x, y]}} — only sampled frames
        total_frames: total number of frames in the video
        max_gap: maximum frame distance between two detections to interpolate

    Returns:
        list of length total_frames, each element is {keypoint_id: [x, y]}
    """
    if not sampled or total_frames <= 0:
        return [{} for _ in range(total_frames)]

    result = [{} for _ in range(total_frames)]

    # 1. Insert directly detected keypoints at sampled frames
    for fi, kps in sampled.items():
        if 0 <= fi < total_frames and kps:
            result[fi] = dict(kps)

    # 2. Collect detection timelines per keypoint ID
    kid_detections = {}
    for fi in sorted(sampled.keys()):
        if 0 <= fi < total_frames:
            for kid, pt in sampled[fi].items():
                if kid not in kid_detections:
                    kid_detections[kid] = []
                kid_detections[kid].append((fi, pt))

    # 3. Interpolate ONLY between consecutive detections if gap <= max_gap
    # (Strictly no extrapolation before first detection or after last detection)
    for kid, dets in kid_detections.items():
        if len(dets) < 2:
            continue
        for idx in range(len(dets) - 1):
            f_start, p_start = dets[idx]
            f_end, p_end = dets[idx + 1]
            gap = f_end - f_start
            if 1 < gap <= max_gap:
                dx = (p_end[0] - p_start[0]) / float(gap)
                dy = (p_end[1] - p_start[1]) / float(gap)
                for f_cur in range(f_start + 1, f_end):
                    step = f_cur - f_start
                    result[f_cur][kid] = [
                        float(p_start[0] + dx * step),
                        float(p_start[1] + dy * step),
                    ]

    return result


def read_video(video_path: str) -> list:
    """Read all frames from a video file. Uses CAP_FFMPEG backend for reliability."""
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames

def stream_video_chunks(video_path: str, chunk_size: int = 500):
    """Generator: yields (start_frame_idx, frames_chunk) without loading full video into RAM."""
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    start_idx = 0
    while True:
        chunk = []
        for _ in range(chunk_size):
            ret, frame = cap.read()
            if not ret:
                break
            chunk.append(frame)
        if not chunk:
            break
        yield start_idx, chunk
        start_idx += len(chunk)
        if len(chunk) < chunk_size:
            break
    cap.release()


def stream_video_chunks_range(video_path: str, start_frame: int, end_frame: int,
                               chunk_size: int = 150):
    """Like stream_video_chunks but only reads [start_frame, end_frame)."""
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
        actual_pos = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if 0 <= actual_pos < start_frame:
            for _ in range(start_frame - actual_pos):
                cap.grab()
    cur = start_frame
    while cur < end_frame:
        chunk = []
        for _ in range(chunk_size):
            if cur >= end_frame:
                break
            ret, frame = cap.read()
            if not ret:
                break
            chunk.append(frame)
            cur += 1
        if not chunk:
            break
        yield cur - len(chunk), chunk
    cap.release()


def _check_memory_and_gc(threshold_pct: float = 85.0) -> float:
    """检查内存使用率（%），超阈值时强制 GC。返回当前使用率（无 psutil 返回 -1）。"""
    try:
        import psutil, gc
        mem = psutil.virtual_memory()
        used_pct = mem.percent
        used_mb  = mem.used  // 1024 // 1024
        total_mb = mem.total // 1024 // 1024
        print(f"[MEM] RAM {used_pct:.1f}%  {used_mb}MB / {total_mb}MB")
        if used_pct > threshold_pct:
            print(f"[MEM] ⚠ usage > {threshold_pct:.0f}% — forcing gc.collect()")
            gc.collect()
        return used_pct
    except ImportError:
        return -1.0


# ═══════════════════════════════════════════════════════════════════════
# SceneChangeDetector — 基于球员数统计的比赛分段
# ═══════════════════════════════════════════════════════════════════════

class SceneChangeDetector:
    """
    检测比赛中的非比赛段（中场休息、回放、广告等）。

    核心思路：正常比赛画面每帧应有 10+ 球员；中场/回放时球员数会骤降。
    连续 N 秒（window）球员数 < threshold → 标记为 non-match 段。

    用法：
        det = SceneChangeDetector(fps=24)
        segments = det.detect_segments(tracks, total_frames)
        # → [{"type": "first_half", "start_frame": 0, "end_frame": 67200, ...},
        #    {"type": "halftime",   "start_frame": 67200, "end_frame": 89000, ...},
        #    {"type": "second_half","start_frame": 89000, "end_frame": 156000, ...}]
    """

    def __init__(self, fps: float = 24.0,
                 min_players_match: int = 5,
                 min_non_match_seconds: float = 30.0,
                 smooth_window_seconds: float = 3.0):
        """
        Args:
            fps: 视频帧率
            min_players_match: 单帧球员数 ≥ 此值视为"比赛中"
            min_non_match_seconds: 连续多少秒非比赛才判为中场（避免短暂遮挡）
            smooth_window_seconds: 球员数平滑窗口（避免单帧抖动）
        """
        self.fps = max(1.0, float(fps))
        self.min_players_match = min_players_match
        self.min_non_match_seconds = min_non_match_seconds
        self.smooth_window = max(1, int(smooth_window_seconds * self.fps))

    def detect_segments(self, tracks: dict, total_frames: int) -> list:
        """返回比赛分段列表。保证覆盖 [0, total_frames) 且无重叠。"""
        if total_frames <= 0:
            return []

        # ── 1. 每帧球员数 ───────────────────────────────────────────
        counts = np.zeros(total_frames, dtype=np.int32)
        players = tracks.get("players", [])
        for fi in range(min(total_frames, len(players))):
            pd = players[fi]
            if pd:
                counts[fi] = len(pd)

        # ── 2. 滑窗平均平滑（抑制单帧抖动） ─────────────────────────
        if self.smooth_window > 1:
            kernel = np.ones(self.smooth_window) / self.smooth_window
            smoothed = np.convolve(counts, kernel, mode="same")
        else:
            smoothed = counts.astype(np.float32)

        # ── 3. 每帧 in-match 布尔序列 ────────────────────────────────
        in_match = smoothed >= self.min_players_match

        # ── 4. 找连续的 non-match 段（长度 ≥ min_non_match_seconds 才算）
        min_gap = int(self.min_non_match_seconds * self.fps)
        non_match_spans = []  # [(start, end)] 左闭右开
        i = 0
        while i < total_frames:
            if not in_match[i]:
                j = i
                while j < total_frames and not in_match[j]:
                    j += 1
                if (j - i) >= min_gap:
                    non_match_spans.append((i, j))
                i = j
            else:
                i += 1

        # ── 5. 合成分段列表 ─────────────────────────────────────────
        segments = []
        cursor = 0
        # 找"主中场"：只从视频中段 [25%, 75%] 的候选里挑最长那个。
        # 这样可以避免把开场/终场的非比赛段（广告、球员入场、赛后采访）误判为中场，
        # 防止统计把开场 10 分钟+真正比赛 60 分钟切成莫名其妙的"上半场 10min/下半场 60min"。
        mid_low  = int(total_frames * 0.25)
        mid_high = int(total_frames * 0.75)
        halftime_candidates = [
            s for s in non_match_spans
            if mid_low <= s[0] <= mid_high or mid_low <= s[1] <= mid_high
        ]
        halftime_span = None
        if halftime_candidates:
            halftime_span = max(halftime_candidates, key=lambda s: s[1] - s[0])

        if halftime_span is None:
            # 无中场 → 整个视频就是一段比赛
            segments.append(self._mk_seg("match", 0, total_frames))
        else:
            hs, he = halftime_span
            if hs > 0:
                segments.append(self._mk_seg("first_half", 0, hs))
            segments.append(self._mk_seg("halftime", hs, he))
            if he < total_frames:
                segments.append(self._mk_seg("second_half", he, total_frames))

        return segments

    def _mk_seg(self, seg_type: str, start: int, end: int) -> dict:
        return {
            "type":        seg_type,
            "start_frame": int(start),
            "end_frame":   int(end),
            "start_sec":   round(start / self.fps, 2),
            "end_sec":     round(end   / self.fps, 2),
            "duration_sec": round((end - start) / self.fps, 2),
        }


def read_frames_at_indices(video_path: str, indices) -> dict:
    """Read specific frames from video by seeking. Returns {frame_idx: frame} dict."""
    indices = sorted(set(int(i) for i in indices if i >= 0))
    result = {}
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            result[idx] = frame
    cap.release()
    return result


def save_video(frames: list, output_path: str, fps: float = 24):
    """Save frames to H.264 mp4 via ffmpeg pipe — avoids mp4v temp-file FPS drift."""
    if not frames:
        return
    import subprocess
    h, w = frames[0].shape[:2]
    black = np.zeros((h, w, 3), dtype=np.uint8)
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "bgr24",
        "-r", str(fps), "-i", "pipe:",
        "-vcodec", "libx264", "-pix_fmt", "yuv420p",
        output_path
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for frame in frames:
        proc.stdin.write((frame if frame is not None else black).tobytes())
    proc.stdin.close()
    proc.wait()

def put_text_pil(img, text: str, position: tuple, color: tuple, font_size: int = 28):
    """用 PIL 绘制文字（支持中文）"""
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    draw    = ImageDraw.Draw(img_pil)
    try:
        font = ImageFont.truetype("SimHei.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    fill = (int(color[2]), int(color[1]), int(color[0]))  # BGR → RGB
    draw.text(position, text, font=font, fill=fill)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


def interpolate_ball_positions_spline(ball_positions: list) -> list:
    """
    Interpolate missing ball detections with outlier filtering and ballistic flight dynamics.
    - Rejects teleportation outliers (false ball detections on shoes/signs)
    - Interpolates parabolic ballistic flight curves across dropouts
    """
    from .ball_trajectory_physics_interpolator import BallTrajectoryPhysicsInterpolator
    return BallTrajectoryPhysicsInterpolator(max_dropout_gap=9).interpolate_ball_trajectory(
        ball_positions, len(ball_positions))


# ═══════════════════════════════════════════════════════════════════════
# Tracker
# ═══════════════════════════════════════════════════════════════════════

class Tracker:
    def __init__(self, model_path: str = None):
        try:
            from .bytetrack_adaptive_compensator import AdaptiveByteTracker
            self.tracker = AdaptiveByteTracker(
                base_fps=25.0,
                base_stride=YOLO_DETECTION_STRIDE,
                track_activation_threshold=min(PLAYER_CONF, 0.28),
                minimum_matching_threshold=0.90,
                base_lost_buffer_frames=36,
                minimum_consecutive_frames=2,
            )
        except Exception:
            self.tracker = sv.ByteTrack(minimum_consecutive_frames=2) if sv is not None else None
        self.player_id = self.ball_id = self.referee_id = None
        self._last_ball_state = None     # (frame_idx, cx, cy) for temporal ball disambiguation
        self._pending_ball_state = None  # (frame_idx, cx, cy) tentative re-acquisition confirmation buffer
        
        if model_path:
            self.model        = YOLO(model_path)
            self.class_names  = self.model.names
            for i, name in self.class_names.items():
                n = name.lower()
                if   "player" in n or "person" in n: self.player_id   = i
                elif "ball"   in n:                   self.ball_id     = i
                elif "referee" in n:                  self.referee_id  = i
        if self.player_id is None: self.player_id = 0

    def _process_detections(self, ds: "sv.Detections", fidx: int, tracks: dict):
        """
        将一帧的 sv.Detections 写入 tracks：
        - 球：直接从原始 YOLO 输出取最高置信度（不经 ByteTrack）
        - 球员：只把球员送入 sv.ByteTrack，裁判和球不混入
        """
        tracks["players"][fidx] = {}
        tracks["referees"][fidx] = {}
        tracks["ball"][fidx]    = {}
        tracks.setdefault('ball_candidate_evidence', {})[fidx] = dict(
            candidates=[], ground_candidate_indices=[], selected_match_ball_index=None,
            reason='no_emitted_ball_candidates')
        # Detector observations and tracker identities are different evidence.
        # Keep unassociated people visible to downstream competition audits.
        tracks.setdefault('player_detection_evidence', {})[fidx] = dict(
            observations=[], unassociated_count=0)

        if ds is None or len(ds) == 0:
            # Missing detections still advance the tracker clock and expire lost tracks.
            self.tracker.update_with_detections(sv.Detections.empty())
            return

        # Goalkeeper → player
        for k, cid in enumerate(ds.class_id):
            if "goalkeeper" in self.class_names[cid].lower():
                ds.class_id[k] = self.player_id

        # 球：收集全部候选，双阈值时空门控 + 瞬移二次确认，消除孤立误检并提升弱模糊球检出率
        ball_candidates = []
        valid_ball_candidates = []
        high_ball_records = []
        low_ball_records = []
        try:
            from .ball_observation_provenance import detector_ball_record
        except ImportError:
            def detector_ball_record(bbox, confidence, frame):
                return {
                    "bbox": [float(v) for v in bbox],
                    "confidence": float(confidence),
                    "source_frame": int(frame),
                    "observation_source": "detector",
                    "interpolated": False,
                    "is_estimated": False,
                    "match_ball_identity": "unverified",
                }
        for k in range(len(ds)):
            if ds.class_id[k] == self.ball_id:
                conf = float(ds.confidence[k])
                box = ds.xyxy[k]
                rec = detector_ball_record(box, conf, fidx)
                rec["detector_bbox"] = list(rec["bbox"])
                ball_candidates.append(rec)
                bw = float(box[2] - box[0])
                bh = float(box[3] - box[1])
                if bw <= 0.0 or bh <= 0.0:
                    continue
                aspect = bw / bh
                # Reject elongated or oversized non-ball artifacts (banners, shoes, torso fragments)
                if not (0.40 <= aspect <= 2.50) or max(bw, bh) > 120.0:
                    continue
                valid_ball_candidates.append(rec)
                if conf >= BALL_CONF:
                    high_ball_records.append((conf, box, rec))
                elif conf >= BALL_CONFIRM_CONF:
                    low_ball_records.append((conf, box, rec))

        tracks.setdefault("raw_ball_candidates", {})[fidx] = valid_ball_candidates

        last_ball_state = getattr(self, "_last_ball_state", None)
        pending_ball_state = getattr(self, "_pending_ball_state", None)
        chosen_box, chosen_rec = None, None
        if high_ball_records:
            if len(high_ball_records) == 1 or last_ball_state is None:
                _, chosen_box, chosen_rec = max(high_ball_records, key=lambda x: x[0])
            else:
                last_f, last_cx, last_cy = last_ball_state
                gap = max(1, fidx - last_f)
                if gap <= 30:
                    max_reach_px = max(120.0, 45.0 * gap)
                    def _ball_score(item):
                        c, box, _ = item
                        cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
                        dist = math.hypot(cx - last_cx, cy - last_cy)
                        prox_bonus = max(0.0, 1.0 - dist / max_reach_px)
                        return prox_bonus * 0.75 + c * 0.25
                    _, chosen_box, chosen_rec = max(high_ball_records, key=_ball_score)
                else:
                    _, chosen_box, chosen_rec = max(high_ball_records, key=lambda x: x[0])
        elif low_ball_records and last_ball_state is not None:
            # Dual-threshold hysteresis: accept 0.10..0.20 ball only within tight short-gap kinematic gate
            last_f, last_cx, last_cy = last_ball_state
            gap = fidx - last_f
            if 1 <= gap <= 12:
                max_gate_px = min(260.0, max(95.0, 28.0 * gap))
                near_low = [
                    item for item in low_ball_records
                    if math.hypot((item[1][0] + item[1][2]) * 0.5 - last_cx,
                                  (item[1][1] + item[1][3]) * 0.5 - last_cy) <= max_gate_px
                ]
                if near_low:
                    _, chosen_box, chosen_rec = max(
                        near_low,
                        key=lambda item: (
                            max(0.0, 1.0 - math.hypot((item[1][0] + item[1][2]) * 0.5 - last_cx,
                                                      (item[1][1] + item[1][3]) * 0.5 - last_cy) / max_gate_px) * 0.65
                            + item[0] * 0.35
                        ),
                    )

        if chosen_box is not None and chosen_rec is not None:
            cand_cx = float((chosen_box[0] + chosen_box[2]) * 0.5)
            cand_cy = float((chosen_box[1] + chosen_box[3]) * 0.5)
            cand_conf = float(chosen_rec.get("confidence", 0.0))
            accept_ball = True
            if last_ball_state is not None:
                last_f, last_cx, last_cy = last_ball_state
                gap = fidx - last_f
                if 1 <= gap <= 60:
                    jump_dist = math.hypot(cand_cx - last_cx, cand_cy - last_cy)
                    max_direct_jump = max(220.0, 46.0 * min(gap, 12))
                    # After long gaps (>18 frames), allow immediate re-acquisition if high confidence (>=0.52)
                    if jump_dist > max_direct_jump and not (gap > 18 and cand_conf >= 0.52):
                        # Potential single-frame false-positive teleport: require 2-frame confirmation
                        confirmed_reacq = False
                        if pending_ball_state is not None:
                            pf, pcx, pcy = pending_ball_state
                            pgap = fidx - pf
                            if 1 <= pgap <= 15 and math.hypot(cand_cx - pcx, cand_cy - pcy) <= max(160.0, 46.0 * pgap):
                                confirmed_reacq = True
                        if confirmed_reacq:
                            self._pending_ball_state = None
                        else:
                            self._pending_ball_state = (fidx, cand_cx, cand_cy)
                            accept_ball = False
            if accept_ball:
                tracks["ball"][fidx][1] = chosen_rec
                self._last_ball_state = (fidx, cand_cx, cand_cy)
                self._pending_ball_state = None

        # Record referees separately while keeping them strictly excluded from player tracking.
        # In 11v11 football there is at most 1 center referee on the pitch; broadcast-trained
        # YOLO frequently misclassifies yellow/white grassroots players as Referee at 0.40-0.77.
        # Only keep the single highest-confidence Referee (>= 0.78) as an excluded official, and
        # promote lower-confidence / extra Referee boxes into player candidates so real players
        # are not silently dropped from tracking and team assignment.
        ref_boxes_strong = []
        promoted_ref_indices = set()
        referee_id = getattr(self, "referee_id", None)
        if referee_id is not None:
            ref_candidates = [
                (float(ds.confidence[k]), k, ds.xyxy[k])
                for k in range(len(ds))
                if ds.class_id[k] == referee_id and float(ds.confidence[k]) >= 0.35
            ]
            ref_candidates.sort(key=lambda item: -item[0])
            ref_idx = 1
            for rank, (rconf, k, rbox) in enumerate(ref_candidates):
                if rank == 0 and rconf >= 0.775:
                    tracks["referees"][fidx][ref_idx] = {
                        "bbox": rbox.tolist(),
                        "confidence": rconf,
                        "observation_source": "detector",
                    }
                    ref_boxes_strong.append((rbox, rconf))
                    ref_idx += 1
                else:
                    promoted_ref_indices.add(k)

        # Retain all emitted candidates before winner selection. A verified boundary
        # supplies a separate ground-control pool; raw/airborne tracking is preserved.
        try:
            from .ball_pitch_region import screen_ground_ball_candidates
            boundaries = getattr(self, 'ball_pitch_boundaries', None) or {}
            candidate_evidence = screen_ground_ball_candidates(
                ball_candidates, boundaries.get(fidx),
                source_sha256=getattr(self, 'source_sha256', ''), frame=fidx)
            tracks.setdefault('ball_candidate_evidence', {})[fidx] = candidate_evidence
        except ImportError:
            tracks.setdefault('ball_candidate_evidence', {})[fidx] = dict(
                candidates=list(ball_candidates),
                ground_candidate_indices=[],
                selected_match_ball_index=None,
                reason='unscreened_candidates',
            )

        # ByteTrack's second association pass needs low-confidence observations.
        # New identities still require PLAYER_CONF inside ByteTrack itself.
        # Also suppress duplicate Player detections that strongly overlap a confident Referee box,
        # and include promoted false-referee boxes that don't duplicate an existing player box.
        p_mask = (ds.class_id == self.player_id) & (ds.confidence > 0.10)
        if promoted_ref_indices:
            existing_player_idx = list(np.flatnonzero(p_mask))
            for k in promoted_ref_indices:
                rb = ds.xyxy[k]
                r_area = max(0.0, float(rb[2] - rb[0])) * max(0.0, float(rb[3] - rb[1]))
                if r_area <= 0.0:
                    continue
                dup = False
                for pk in existing_player_idx:
                    pb = ds.xyxy[pk]
                    ix1 = max(float(pb[0]), float(rb[0]))
                    iy1 = max(float(pb[1]), float(rb[1]))
                    ix2 = min(float(pb[2]), float(rb[2]))
                    iy2 = min(float(pb[3]), float(rb[3]))
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    if inter <= 0.0:
                        continue
                    p_area = max(0.0, float(pb[2] - pb[0])) * max(0.0, float(pb[3] - pb[1]))
                    if inter / max(p_area + r_area - inter, 1e-6) >= 0.45:
                        dup = True
                        break
                if not dup:
                    p_mask[k] = True
        if ref_boxes_strong and np.any(p_mask):
            for k in np.flatnonzero(p_mask):
                pb = ds.xyxy[k]
                p_area = max(0.0, float(pb[2] - pb[0])) * max(0.0, float(pb[3] - pb[1]))
                if p_area <= 0.0:
                    continue
                for rb, ref_conf in ref_boxes_strong:
                    if ref_conf < float(ds.confidence[k]):
                        continue
                    ix1 = max(float(pb[0]), float(rb[0]))
                    iy1 = max(float(pb[1]), float(rb[1]))
                    ix2 = min(float(pb[2]), float(rb[2]))
                    iy2 = min(float(pb[3]), float(rb[3]))
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    if inter <= 0.0:
                        continue
                    r_area = max(0.0, float(rb[2] - rb[0])) * max(0.0, float(rb[3] - rb[1]))
                    iou = inter / max(p_area + r_area - inter, 1e-6)
                    if iou >= 0.55:
                        p_mask[k] = False
                        break
        player_ds = ds[p_mask]
        d_tracks  = self.tracker.update_with_detections(player_ds)
        for d in d_tracks:
            bbox, tid = d[0].tolist(), d[4]
            tracks["players"][fidx][tid] = {
                "bbox": bbox, "confidence": float(d[2]),
                "observation_source": "detector", "track_id": int(tid),
            }

        observations = []
        for k in range(len(player_ds)):
            box = player_ds.xyxy[k]
            # An emitted track uses the actual input detector box. Do not
            # guess identities for unmatched or ambiguous observations.
            matches = [int(tid) for tid, info in tracks["players"][fidx].items()
                       if np.array_equal(box, np.asarray(info["bbox"], dtype=box.dtype))]
            observations.append(dict(
                bbox=box.tolist(), confidence=float(player_ds.confidence[k]),
                observation_source='detector', source_frame=int(fidx),
                track_id=matches[0] if len(matches) == 1 else None,
                identity_verified=False))
        tracks['player_detection_evidence'][fidx] = dict(
            observations=observations,
            unassociated_count=sum(o['track_id'] is None for o in observations))

    def get_object_tracks(self, frames: list) -> dict:
        total = len(frames)
        tracks = {"players":  [{} for _ in range(total)],
                  "referees": [{} for _ in range(total)],
                  "ball":     [{} for _ in range(total)]}

        det_indices = list(range(0, total, YOLO_DETECTION_STRIDE))
        det_dict    = {}

        for i in range(0, len(det_indices), YOLO_BATCH_SIZE):
            batch_idx    = det_indices[i:i+YOLO_BATCH_SIZE]
            batch_frames = [frames[idx] for idx in batch_idx]
            results      = self.model.predict(batch_frames, conf=BASE_INFERENCE_CONF, iou=0.45,
                                              verbose=False, half=True, imgsz=1280)
            for res, fidx in zip(results, batch_idx):
                det_dict[fidx] = res

        # ByteTrack 必须按帧序处理以维持追踪状态
        for fidx in sorted(det_dict.keys()):
            ds = sv.Detections.from_ultralytics(det_dict[fidx])
            self._process_detections(ds, fidx, tracks)

        self._interpolate_tracks(tracks, total)
        return tracks

    def _interpolate_tracks(self, tracks: dict, total_frames: int):
        """Vectorized interpolation using np.interp (1000x faster than interp1d in loop)."""
        from .bytetrack_adaptive_compensator import interpolate_sparse_tracks
        for obj in ("players", "referees"):
            tracks[obj] = interpolate_sparse_tracks(
                tracks[obj], total_frames,
                max_gap_frames=max(1, 2 * YOLO_DETECTION_STRIDE))

        # 3. Global Multi-Hypothesis Ball Resolution + Ballistic Interpolation & Outlier Filtering
        try:
            from .ball_trajectory_physics_interpolator import (
                BallTrajectoryPhysicsInterpolator,
                resolve_global_ball_trajectory,
            )
            raw_cands = tracks.get("raw_ball_candidates")
            if raw_cands:
                resolved = resolve_global_ball_trajectory(
                    raw_cands, total_frames, players_tracks=tracks.get("players"),
                    use_foot_support=getattr(self, "use_foot_support", False),
                )
                # An empty result deliberately rejects all provisional picks.
                tracks["ball"] = resolved
            ball_interp = BallTrajectoryPhysicsInterpolator(max_dropout_gap=9)
            tracks["ball"] = ball_interp.interpolate_ball_trajectory(tracks["ball"], total_frames)
            tracks.pop("raw_ball_candidates", None)
        except Exception:
            logging.getLogger(__name__).exception("Ball trajectory resolution failed")
            raise

    def get_object_tracks_streamed(self, video_path: str, total_frames: int,
                                    chunk_size: int = 500,
                                    progress_callback=None,
                                    sample_frame_indices=None,
                                    sampled_frames_out: dict = None,
                                    tracklet_color_collector=None) -> dict:
        """流式版本：分块处理视频，ByteTrack 跨块保持连续状态。

        Args:
            progress_callback: 每个 chunk 完成后调用，签名：
                               callback(ratio: float, frames_done: int,
                                        frames_total: int, eta_sec: float)
            sample_frame_indices: optional frame indices to copy while the video
                                  is already being decoded for YOLO.
            sampled_frames_out: dict populated as {frame_idx: frame}.
        """
        import time as _time
        tracks = {"players":  [{} for _ in range(total_frames)],
                  "referees": [{} for _ in range(total_frames)],
                  "ball":     [{} for _ in range(total_frames)]}

        t_start = _time.perf_counter()
        sample_set = set(int(i) for i in (sample_frame_indices or [])
                         if 0 <= int(i) < total_frames)

        try:
            import torch as _torch_st
            _use_cuda_st = _torch_st.cuda.is_available()
        except Exception:
            _use_cuda_st = False
        _st_imgsz = int(os.environ.get("YOLO_IMGSZ", "1920" if _use_cuda_st else "1280"))
        _st_batch = min(YOLO_BATCH_SIZE, 64) if _st_imgsz >= 1920 else YOLO_BATCH_SIZE

        pitch_y_bounds = None
        for start_idx, chunk in stream_video_chunks(video_path, chunk_size):
            if sampled_frames_out is not None and sample_set:
                end_idx = start_idx + len(chunk)
                for fidx in sample_set:
                    if start_idx <= fidx < end_idx and fidx not in sampled_frames_out:
                        sampled_frames_out[fidx] = chunk[fidx - start_idx].copy()

            # Dynamic Pitch ROI Cropping for 4K / Ultra-wide panoramic footage (Tier 2 feature)
            if pitch_y_bounds is None and len(chunk) > 0:
                ch_h, ch_w = chunk[0].shape[:2]
                enable_roi = os.environ.get("ENABLE_PITCH_ROI_CROP", "auto")
                if enable_roi == "1" or (enable_roi == "auto" and ch_w >= 2560 and (ch_w / max(1, ch_h)) >= 1.9):
                    try:
                        from server.pipeline.pitch_roi_crop_detector import PitchROICropDetector
                        roi_detector = PitchROICropDetector(pad_px=48)
                        y_min, y_max = roi_detector.estimate_pitch_vertical_bounds(chunk[0])
                        if (y_max - y_min) < ch_h * 0.88:
                            pitch_y_bounds = (y_min, y_max)
                            print(f"[INFO] Activated 4K/Panoramic Pitch-ROI Cropping: Y=[{y_min}, {y_max}], area reduced by {(1 - (y_max - y_min) / ch_h)*100:.1f}%", flush=True)
                    except Exception as roi_exc:
                        print(f"[WARN] Pitch-ROI cropping estimation skipped: {roi_exc}", flush=True)

            det_local = list(range(0, len(chunk), YOLO_DETECTION_STRIDE))
            det_dict  = {}
            for i in range(0, len(det_local), _st_batch):
                batch_l = det_local[i:i+_st_batch]
                if pitch_y_bounds is not None:
                    y_min, y_max = pitch_y_bounds
                    cropped_batch = [chunk[j][y_min:y_max, :] for j in batch_l]
                    results = self.model.predict(cropped_batch, conf=BASE_INFERENCE_CONF, iou=0.45,
                                                 verbose=False, half=_use_cuda_st, imgsz=_st_imgsz)
                    for res in results:
                        if hasattr(res, "boxes") and res.boxes is not None and len(res.boxes) > 0:
                            res.boxes.xyxy[:, [1, 3]] += y_min
                else:
                    results = self.model.predict([chunk[j] for j in batch_l],
                                                 conf=BASE_INFERENCE_CONF, iou=0.45,
                                                 verbose=False, half=_use_cuda_st, imgsz=_st_imgsz)
                for res, local_idx in zip(results, batch_l):
                    det_dict[local_idx] = res

            # ByteTrack 必须按帧序处理
            for local_idx in sorted(det_dict.keys()):
                global_idx = start_idx + local_idx
                if global_idx >= total_frames:
                    break
                ds = sv.Detections.from_ultralytics(det_dict[local_idx])
                self._process_detections(ds, global_idx, tracks)
                if tracklet_color_collector is not None:
                    tracklet_color_collector.collect_frame(global_idx, tracks["players"][global_idx], chunk[local_idx])

            # ── 进度汇报 + ETA ─────────────────────────────────────────
            frames_done = min(start_idx + len(chunk), total_frames)
            ratio = frames_done / total_frames if total_frames > 0 else 1.0
            elapsed = _time.perf_counter() - t_start
            eta = (elapsed / ratio) * (1.0 - ratio) if ratio > 0 else 0.0
            print(f"[YOLO] {frames_done}/{total_frames} frames "
                  f"({ratio*100:.0f}%)  elapsed {elapsed:.0f}s  ETA {eta:.0f}s", flush=True)
            if progress_callback:
                progress_callback(ratio, frames_done, total_frames, eta)

            # ── 内存监控 + 必要时 GC ───────────────────────────────────
            _check_memory_and_gc()

        if tracklet_color_collector is not None:
            tracklet_color_collector.split_kit_changes(tracks, YOLO_DETECTION_STRIDE)
        self._interpolate_tracks(tracks, total_frames)
        return tracks

    def add_position_to_tracks(self, tracks: dict):
        for obj, otracks in tracks.items():
            if obj not in ("players", "ball", "referees") or not isinstance(otracks, list): continue
            for fnum, track in enumerate(otracks):
                if not track: continue
                for tid, info in track.items():
                    if "bbox" in info:
                        info["position"] = (get_center_of_bbox(info["bbox"])
                                            if obj == "ball"
                                            else get_foot_position(info["bbox"]))

    def interpolate_ball_positions(self, ball_positions: list) -> list:
        """Interpolate missing ball detections using cubic spline (short gaps) or linear (long gaps)."""
        return interpolate_ball_positions_spline(ball_positions)


    def draw_ellipse(self, frame, bbox, color, track_id, is_tracked=False):
        y2 = int(bbox[3])
        x_center = int((bbox[0] + bbox[2]) / 2)
        width = int(bbox[2] - bbox[0])
        cv2.ellipse(frame, center=(x_center, y2), axes=(int(width), int(0.35 * width)),
                    angle=0.0, startAngle=-45, endAngle=235, color=color, thickness=2)
        return frame

    def draw_triangle(self, frame, bbox, color):
        y = int(bbox[1])
        x_c = int((bbox[0] + bbox[2]) / 2)
        triangle_points = np.array([[x_c, y], [x_c - 10, y - 20], [x_c + 10, y - 20]])
        cv2.drawContours(frame, [triangle_points], 0, color, cv2.FILLED)
        cv2.drawContours(frame, [triangle_points], 0, (0,0,0), 2)
        return frame

    def draw_team_ball_control(self, frame, frame_num, team_ball_control, team_colors):
        # 比例坐标，适应任意分辨率（之前硬编码 1080p 的 1350/1900，4K 或 720p 会偏）
        h, w = frame.shape[:2]
        x1, y1 = int(w * 0.70), int(h * 0.79)
        x2, y2 = int(w * 0.99), int(h * 0.90)
        
        # Optimize: only copy and blend the Region of Interest (ROI) instead of full frame
        roi = frame[y1:y2, x1:x2]
        overlay = roi.copy()
        cv2.rectangle(overlay, (0, 0), (x2 - x1, y2 - y1), (255, 255, 255), -1)
        alpha = 0.4
        cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
        team_ball_control_till_frame = team_ball_control[:frame_num+1]
        team_1_num_frames = team_ball_control_till_frame[team_ball_control_till_frame==1].shape[0]
        team_2_num_frames = team_ball_control_till_frame[team_ball_control_till_frame==2].shape[0]
        t1_color = team_colors.get(1, (0, 255, 0))
        t2_color = team_colors.get(2, (0, 0, 255))
        if hasattr(t1_color, "tolist"): t1_color = tuple(map(int, t1_color.tolist()))
        if hasattr(t2_color, "tolist"): t2_color = tuple(map(int, t2_color.tolist()))
        if team_1_num_frames + team_2_num_frames > 0:
            team_1 = team_1_num_frames / (team_1_num_frames + team_2_num_frames)
            team_2 = team_2_num_frames / (team_1_num_frames + team_2_num_frames)
            # 字体 / 线宽按分辨率缩放，避免 4K 时文字显得迷你
            scale = min(w, h) / 1080.0
            font_scale = 1.0 * scale
            thickness  = max(1, int(3 * scale))
            # 两行文字在 box 内均匀分布
            tx = x1 + int(50 * scale)
            ty1 = y1 + int((y2 - y1) * 0.42)
            ty2 = y1 + int((y2 - y1) * 0.82)
            cv2.putText(frame, f"Team 1: {team_1*100:.0f}%", (tx, ty1),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, t1_color, thickness)
            cv2.putText(frame, f"Team 2: {team_2*100:.0f}%", (tx, ty2),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, t2_color, thickness)
        return frame

# ═══════════════════════════════════════════════════════════════════════
# CameraMovementEstimator
# ═══════════════════════════════════════════════════════════════════════

class CameraMovementEstimator:
    def __init__(self, frame):
        self.minimum_distance = 5
        self.lk_params = dict(winSize=(15,15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w  = gray.shape
        mask  = np.zeros_like(gray)
        # Left edge: first 20 px (original behaviour).
        mask[:, 0:min(20, w)] = 1
        # Centre band: ~8% of width around the middle. Previous code hard-coded
        # columns 900:1050 which assumed 1920-wide frames and was wrong for
        # 720p or 4K. Ratio-based keeps the KLT features on the centre circle
        # regardless of resolution.
        c_lo = int(w * 0.47)
        c_hi = int(w * 0.55)
        mask[:, c_lo:c_hi] = 1
        self.features = dict(maxCorners=100, qualityLevel=0.3,
                             minDistance=3, blockSize=7, mask=mask)

    def get_camera_movement(self, frames: list) -> list:
        """Estimate camera movement with stride=3 for speed, then interpolate."""
        STRIDE = 3
        total = len(frames)
        sampled_movement = {0: [0.0, 0.0]}

        old_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
        old_pts  = cv2.goodFeaturesToTrack(old_gray, **self.features)

        for i in range(1, total, STRIDE):
            gray     = cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY)
            new_pts, _, _ = cv2.calcOpticalFlowPyrLK(old_gray, gray, old_pts, None, **self.lk_params)
            max_d, cx, cy = 0, 0.0, 0.0
            if new_pts is not None and old_pts is not None:
                for n, o in zip(new_pts, old_pts):
                    d = measure_distance(n.ravel(), o.ravel())
                    if d > max_d:
                        max_d = d
                        cx, cy = measure_xy_distance(o.ravel(), n.ravel())
            sampled_movement[i] = [cx, cy] if max_d > self.minimum_distance else [0.0, 0.0]
            if max_d > self.minimum_distance:
                old_pts = cv2.goodFeaturesToTrack(gray, **self.features)
            old_gray = gray.copy()

        # Interpolate back to full frame count
        df = pd.DataFrame(index=range(total), columns=["x", "y"], dtype=float)
        for idx, mv in sampled_movement.items():
            df.loc[idx] = mv
        df = df.interpolate(method="linear").bfill().ffill()
        df["x"] = df["x"].rolling(5, min_periods=1, center=True).mean()
        df["y"] = df["y"].rolling(5, min_periods=1, center=True).mean()
        return df.values.tolist()

    @classmethod
    def from_video_path(cls, video_path: str):
        """从视频第一帧创建实例（流式处理用）。"""
        cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            raise RuntimeError(f"Cannot read first frame: {video_path}")
        return cls(frame)

    def get_camera_movement_streamed(self, video_path: str, total_frames: int,
                                      chunk_size: int = 500) -> list:
        """流式光流估计：跨块保持 old_gray/old_pts 状态，不需要全帧列表。"""
        STRIDE = 3
        sampled_movement = {0: [0.0, 0.0]}
        old_gray = None
        old_pts  = None

        for start_idx, chunk in stream_video_chunks(video_path, chunk_size):
            for local_idx, frame in enumerate(chunk):
                fi = start_idx + local_idx
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                if old_gray is None:          # 第一帧初始化
                    old_gray = gray
                    old_pts  = cv2.goodFeaturesToTrack(old_gray, **self.features)
                    continue

                if fi % STRIDE != 0:          # 跳帧：只更新 old_gray，不计算
                    old_gray = gray
                    continue

                new_pts, _, _ = cv2.calcOpticalFlowPyrLK(
                    old_gray, gray, old_pts, None, **self.lk_params)
                max_d, cx, cy = 0, 0.0, 0.0
                if new_pts is not None and old_pts is not None:
                    for n, o in zip(new_pts, old_pts):
                        d = measure_distance(n.ravel(), o.ravel())
                        if d > max_d:
                            max_d = d
                            cx, cy = measure_xy_distance(o.ravel(), n.ravel())
                sampled_movement[fi] = ([cx, cy] if max_d > self.minimum_distance
                                         else [0.0, 0.0])
                if max_d > self.minimum_distance:
                    old_pts = cv2.goodFeaturesToTrack(gray, **self.features)
                old_gray = gray.copy()

        # 插值回全帧数
        df = pd.DataFrame(index=range(total_frames), columns=["x", "y"], dtype=float)
        for idx, mv in sampled_movement.items():
            if idx < total_frames:
                df.loc[idx] = mv
        df = df.interpolate(method="linear").bfill().ffill()
        df["x"] = df["x"].rolling(5, min_periods=1, center=True).mean()
        df["y"] = df["y"].rolling(5, min_periods=1, center=True).mean()
        return df.values.tolist()

    def add_adjust_positions_to_tracks(self, tracks: dict, cam_movement: list):
        for obj, otracks in tracks.items():
            if obj not in ("players", "ball", "referees") or not isinstance(otracks, list): continue
            for fnum, track in enumerate(otracks):
                mv = cam_movement[fnum]
                for info in track.values():
                    pos = info.get("position")
                    if pos:
                        info["position_adjusted"] = (pos[0]-mv[0], pos[1]-mv[1])


# ═══════════════════════════════════════════════════════════════════════
# KeypointDetector
# ═══════════════════════════════════════════════════════════════════════

class KeypointDetector:
    def __init__(self, model_path: str):
        self.model = YOLO(model_path)

    # 光流位移超过此像素值时强制触发关键点检测，防止快速平移期间单应性偏差
    _PAN_TRIGGER_PX = 15.0

    def predict(self, frames: list, cam_movement: list = None, enable_gating: bool = True) -> list:
        """
        cam_movement: 可选，每帧 [dx, dy] 列表（来自 CameraMovementEstimator）。
        若某帧的镜头位移幅度超过 _PAN_TRIGGER_PX，强制插入该帧做关键点检测，
        打断 KEYPOINT_STRIDE 的冷却期，避免快速平移时单应性矩阵严重偏差。
        若启用 enable_gating，在镜头静止时自适应略过多余检测以节约算力。
        """
        sampled  = {}
        if cam_movement is not None and enable_gating:
            from server.pipeline.keypoint_gating import KeypointCacheGater
            gater = KeypointCacheGater(
                pan_trigger_px=self._PAN_TRIGGER_PX,
                drift_threshold_px=2.5,
                max_static_interval=60,
                keypoint_stride=KEYPOINT_STRIDE,
            )
            indices, _ = gater.plan_chunk_sampling(0, len(frames), cam_movement)
        else:
            base_set = set(range(0, len(frames), KEYPOINT_STRIDE))
            if cam_movement is not None:
                for fi, mv in enumerate(cam_movement):
                    if mv and len(mv) >= 2:
                        if (mv[0]**2 + mv[1]**2) ** 0.5 > self._PAN_TRIGGER_PX:
                            base_set.add(fi)
            indices = sorted(base_set)

        for i in range(0, len(indices), YOLO_BATCH_SIZE):
            batch_idx = indices[i:i+YOLO_BATCH_SIZE]
            results   = self.model.predict([frames[j] for j in batch_idx],
                                           conf=0.1, verbose=False, half=True, imgsz=640)
            for res, fidx in zip(results, batch_idx):
                kps = {}
                if res.keypoints is not None and res.keypoints.xy.shape[1] > 0:
                    xy    = res.keypoints.xy[0].cpu().numpy()
                    confs = (res.keypoints.conf[0].cpu().numpy()
                             if res.keypoints.conf is not None
                             else np.ones(len(xy)))
                    for kid, (x, y) in enumerate(xy):
                        if confs[kid] > 0.40 and (x!=0 or y!=0):
                            kps[kid] = [float(x), float(y)]
                sampled[fidx] = kps

        # 展开到全帧列表（线性插值填充，比最近邻更平滑）
        return _linear_fill_keypoints(sampled, len(frames))


# ═══════════════════════════════════════════════════════════════════════
# ViewTransformer
# ═══════════════════════════════════════════════════════════════════════

    def predict_streamed(self, video_path: str, total_frames: int,
                          chunk_size: int = 500,
                          cam_movement: list = None,
                          enable_gating: bool = True) -> list:
        """
        流式关键点检测：KEYPOINT_STRIDE 采样，不加载全部帧。
        cam_movement: 可选，每帧 [dx, dy]，高速平移帧强制触发检测（同 predict）。
        """
        sampled = {}
        gater = None
        forced = set()

        if cam_movement is not None and enable_gating:
            from server.pipeline.keypoint_gating import KeypointCacheGater
            gater = KeypointCacheGater(
                pan_trigger_px=self._PAN_TRIGGER_PX,
                drift_threshold_px=2.5,
                max_static_interval=60,
                keypoint_stride=KEYPOINT_STRIDE,
            )
        elif cam_movement is not None:
            for fi, mv in enumerate(cam_movement):
                if mv and len(mv) >= 2:
                    if (mv[0]**2 + mv[1]**2) ** 0.5 > self._PAN_TRIGGER_PX:
                        forced.add(fi)

        for start_idx, chunk in stream_video_chunks(video_path, chunk_size):
            if gater is not None and cam_movement is not None:
                sub_mv = [cam_movement[start_idx + j] if (start_idx + j) < len(cam_movement) else None
                          for j in range(len(chunk))]
                kp_local, _ = gater.plan_chunk_sampling(start_idx, len(chunk), sub_mv)
            else:
                kp_local = [j for j in range(len(chunk))
                             if (start_idx + j) % KEYPOINT_STRIDE == 0
                             or (start_idx + j) in forced]
            if not kp_local:
                continue
            for i in range(0, len(kp_local), YOLO_BATCH_SIZE):
                batch_l  = kp_local[i:i+YOLO_BATCH_SIZE]
                results  = self.model.predict([chunk[j] for j in batch_l],
                                               conf=0.1, verbose=False, half=True, imgsz=640)
                for res, local_idx in zip(results, batch_l):
                    global_idx = start_idx + local_idx
                    kps = {}
                    if res.keypoints is not None and res.keypoints.xy.shape[1] > 0:
                        xy    = res.keypoints.xy[0].cpu().numpy()
                        confs = (res.keypoints.conf[0].cpu().numpy()
                                 if res.keypoints.conf is not None
                                 else np.ones(len(xy)))
                        for kid, (x, y) in enumerate(xy):
                            if confs[kid] > 0.40 and (x != 0 or y != 0):
                                kps[kid] = [float(x), float(y)]
                    sampled[global_idx] = kps

        # 展开到全帧列表（线性插值填充，比最近邻更平滑）
        return _linear_fill_keypoints(sampled, total_frames)


# ═══════════════════════════════════════════════════════════════════════
# Merged streaming pipeline
#
# Replaces the three independent passes (YOLO / camera-motion / keypoint)
# with a single video decode loop. Each chunk:
#   1) YOLO  on CUDA stream A  ─┐
#   2) KPT   on CUDA stream B  ─┼─ submitted to a 2-thread pool so the
#   3) Optical flow on CPU     ─┘   GPU runs both kernels concurrently
#                                    while CPU does flow at the same time.
#
# Gains:
#   - 3 fewer full video reads / decodes (~30-40% wall time on long clips)
#   - YOLO and KPT overlap on GPU via separate streams (~1.3-1.5×)
#   - Pan-trigger keypoint augmentation preserved (parity with legacy):
#     after each chunk's optical flow finishes, any sampled frame with
#     motion > _PAN_TRIGGER_PX gets an extra keypoint detection.
#
# Knobs:
#   - MERGED_STREAMING=0 falls back to the legacy 3-pass path if a
#     regression is observed.
# ═══════════════════════════════════════════════════════════════════════

def run_merged_streaming_pipeline(video_path: str, total_frames: int,
                                   tracker: 'Tracker',
                                   kpt_detector: 'KeypointDetector',
                                   cam_estimator: 'CameraMovementEstimator' = None,
                                   chunk_size: int = 150,
                                   progress_callback=None,
                                   sample_frame_indices=None,
                                   sampled_frames_out: dict = None,
                                   tracklet_color_collector=None) -> tuple:
    """
    Returns (tracks, cam_movement, keypoints_full).

    sample_frame_indices / sampled_frames_out: same contract as
    Tracker.get_object_tracks_streamed — used by team-color init to grab
    reference frames while the video is already being decoded.
    """
    import time as _time
    from concurrent.futures import ThreadPoolExecutor

    # Bounded chunk size to prevent multi-GB RAM spikes on 1080p sports footage
    max_chunk = int(os.environ.get("STREAMING_CHUNK_SIZE", "150"))
    if chunk_size > max_chunk:
        chunk_size = max_chunk

    try:
        import torch
        _HAS_TORCH = True
    except ImportError:
        torch = None
        _HAS_TORCH = False

    tracks = {"players":  [{} for _ in range(total_frames)],
              "referees": [{} for _ in range(total_frames)],
              "ball":     [{} for _ in range(total_frames)]}

    sampled_kpts: dict = {}
    sampled_cam: dict = {0: [0.0, 0.0]}

    sample_set = set(int(i) for i in (sample_frame_indices or [])
                     if 0 <= int(i) < total_frames)

    # Optical flow is disabled by default (ENABLE_OPTICAL_FLOW=0) to save CPU and avoid noisy shifts.
    enable_optical_flow = (os.environ.get("ENABLE_OPTICAL_FLOW", "0") == "1") and (cam_estimator is not None)
    flow_state = {"old_gray": None, "old_pts": None} if enable_optical_flow else None
    OPT_FLOW_STRIDE = 3

    enable_kpt_gating = (os.environ.get("ENABLE_KEYPOINT_GATING", "1") == "1")
    from server.pipeline.keypoint_gating import KeypointCacheGater
    kpt_gater = KeypointCacheGater(
        pan_trigger_px=getattr(kpt_detector, "_PAN_TRIGGER_PX", 15.0) if kpt_detector else 15.0,
        drift_threshold_px=2.5,
        max_static_interval=60,
        keypoint_stride=KEYPOINT_STRIDE,
    ) if enable_kpt_gating else None

    # CUDA streams for YOLO/KPT parallelism. If CUDA isn't available we still
    # run them through the thread pool, which gives some overlap because
    # ultralytics releases the GIL during inference.
    # Set DISABLE_CUDA_STREAMS=1 to disable — useful if a future ultralytics
    # release ever breaks custom-stream support and we need a quick fallback
    # without rebuilding the image.
    streams_disabled = os.environ.get("DISABLE_CUDA_STREAMS", "0") == "1"
    use_cuda_streams = (bool(_HAS_TORCH and torch.cuda.is_available())
                        and not streams_disabled)
    yolo_stream = torch.cuda.Stream() if use_cuda_streams else None
    kpt_stream  = torch.cuda.Stream() if use_cuda_streams else None
    print(f"[MERGED] CUDA streams: "
          f"{'ON' if use_cuda_streams else ('OFF (disabled by env)' if streams_disabled else 'OFF (CPU/no-cuda)')}")

    # ── Warm up both models on the main thread BEFORE the thread pool ───
    # Ultralytics does lazy init on first predict(): it fuses Conv+BN by
    # calling delattr(module, "bn"). If two threads hit this lazy path
    # concurrently, the second one crashes with `AttributeError: bn` (the
    # first thread already deleted the attribute). Forcing one predict()
    # on each model up front makes the model "warm" (fused, allocated),
    # so the pool can safely call .predict from multiple threads after.
    # Hardware-aware precision and resolution adaptation
    # On GPU (RTX A5000 24GB), default to imgsz=1920 with batch<=64 for 3x grassroots ball/player recall.
    yolo_half = bool(use_cuda_streams)
    yolo_imgsz = int(os.environ.get("YOLO_IMGSZ", "1920" if use_cuda_streams else "1280"))
    yolo_batch_size = min(YOLO_BATCH_SIZE, 64) if yolo_imgsz >= 1920 else YOLO_BATCH_SIZE
    kpt_imgsz = int(os.environ.get("KPT_IMGSZ", "640"))

    print(f"[MERGED] Warming up YOLO + keypoint models (half={yolo_half}, imgsz={yolo_imgsz}, batch={yolo_batch_size})...")
    _warmup = np.zeros((480, 640, 3), dtype=np.uint8)
    try:
        tracker.model.predict([_warmup], conf=BASE_INFERENCE_CONF, iou=0.45,
                              verbose=False, half=yolo_half, imgsz=yolo_imgsz)
        kpt_detector.model.predict([_warmup], conf=0.1,
                                    verbose=False, half=yolo_half, imgsz=kpt_imgsz)
    except Exception as _exc:
        # If warmup itself fails, fall through — the chunk loop will surface
        # the real error with a proper traceback via tasks.py's wrapper.
        print(f"[MERGED] warmup raised {_exc!r} — continuing anyway")

    def _run_yolo_batch(frames):
        if use_cuda_streams:
            with torch.cuda.stream(yolo_stream):
                return tracker.model.predict(
                    frames, conf=BASE_INFERENCE_CONF, iou=0.45,
                    verbose=False, half=yolo_half, imgsz=yolo_imgsz,
                )
        return tracker.model.predict(
            frames, conf=BASE_INFERENCE_CONF, iou=0.45,
            verbose=False, half=yolo_half, imgsz=yolo_imgsz,
        )

    def _run_kpt_batch(frames):
        if use_cuda_streams:
            with torch.cuda.stream(kpt_stream):
                return kpt_detector.model.predict(
                    frames, conf=0.1, verbose=False, half=yolo_half, imgsz=kpt_imgsz,
                )
        return kpt_detector.model.predict(
            frames, conf=0.1, verbose=False, half=yolo_half, imgsz=kpt_imgsz,
        )

    def _run_optical_flow_chunk(chunk, start_idx):
        old_gray = flow_state["old_gray"]
        old_pts  = flow_state["old_pts"]
        from .camera_motion_ransac import estimate_motion_ransac
        min_dist = cam_estimator.minimum_distance if cam_estimator else 1.2

        for local_idx, frame in enumerate(chunk):
            fi = start_idx + local_idx
            # Skip non-stride frames to avoid redundant grayscale conversion
            if fi % OPT_FLOW_STRIDE != 0 and old_gray is not None:
                continue

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if old_gray is None:
                old_gray = gray
                old_pts  = cv2.goodFeaturesToTrack(old_gray, **cam_estimator.features)
                continue

            new_pts, _, _ = cv2.calcOpticalFlowPyrLK(
                old_gray, gray, old_pts, None, **cam_estimator.lk_params)
            cx, cy = 0.0, 0.0
            if new_pts is not None and old_pts is not None:
                cx, cy, _, _ = estimate_motion_ransac(
                    old_pts, new_pts, reproj_threshold=3.0, min_distance=min_dist
                )
            sampled_cam[fi] = [cx, cy]
            if math.hypot(cx, cy) > min_dist or (old_pts is not None and len(old_pts) < 15):
                old_pts = cv2.goodFeaturesToTrack(gray, **cam_estimator.features)
            old_gray = gray
        flow_state["old_gray"] = old_gray
        flow_state["old_pts"]  = old_pts

    t_start = _time.perf_counter()

    # Detection accelerator setup (Prefetch enabled; Adaptive Temporal Stride default disabled for 100% frame fidelity)
    enable_adaptive_stride = (os.environ.get("ENABLE_ADAPTIVE_STRIDE", "0").strip().lower() in ("1", "true", "yes"))
    accelerator = None
    last_thumb = None
    if enable_adaptive_stride:
        try:
            from .detection_accelerator import LongVideoDetectionAccelerator
            accelerator = LongVideoDetectionAccelerator(
                min_grass_ratio=0.20,
                base_stride=YOLO_DETECTION_STRIDE,
                min_stride=max(1, YOLO_DETECTION_STRIDE - 1),
                max_stride=YOLO_DETECTION_STRIDE + 2,
            )
            print(f"[MERGED] LongVideoDetectionAccelerator initialized (base={YOLO_DETECTION_STRIDE}, "
                  f"min={max(1, YOLO_DETECTION_STRIDE - 1)}, max={YOLO_DETECTION_STRIDE + 2}, min_grass=0.20)")
        except Exception as _acc_err:
            print(f"[MERGED] Could not initialize LongVideoDetectionAccelerator ({_acc_err}), using static stride")
            accelerator = None

    # Pitch ROI Slicing (default disabled to eliminate any risk of cropping high airborne balls)
    enable_pitch_roi = (os.environ.get("ENABLE_PITCH_ROI", "0").strip().lower() in ("1", "true", "yes"))
    roi_detector = None
    if enable_pitch_roi:
        try:
            from .pitch_roi_crop_detector import PitchROICropDetector
            roi_detector = PitchROICropDetector(min_crop_height=480, pad_px=48)
            print("[MERGED] PitchROICropDetector initialized (active pitch ROI cropping enabled)")
        except Exception as _roi_err:
            print(f"[MERGED] Could not initialize PitchROICropDetector ({_roi_err})")
            roi_detector = None

    try:
        from .detection_accelerator import stream_video_chunks_safe
        video_stream_func = stream_video_chunks_safe
    except Exception as _stream_imp_err:
        print(f"[MERGED] Using standard stream_video_chunks ({_stream_imp_err})")
        video_stream_func = stream_video_chunks

    # 3-worker pool: one runs YOLO (CUDA stream A), one runs KPT (stream B),
    # one runs optical flow asynchronously on CPU.
    with ThreadPoolExecutor(max_workers=3) as pool:
        for start_idx, chunk in video_stream_func(video_path, chunk_size):
            if start_idx >= total_frames:
                break
            if start_idx + len(chunk) > total_frames:
                chunk = chunk[: total_frames - start_idx]
            # Snapshot any sample frames the team-color stage asked for
            if sampled_frames_out is not None and sample_set:
                end_idx = start_idx + len(chunk)
                for fidx in sample_set:
                    if start_idx <= fidx < end_idx and fidx not in sampled_frames_out:
                        sampled_frames_out[fidx] = chunk[fidx - start_idx].copy()

            # Dynamic / Adaptive YOLO frame selection
            det_local = None
            acc_stats = None
            if accelerator is not None:
                try:
                    det_local, last_thumb, acc_stats = accelerator.plan_chunk(
                        chunk,
                        start_idx=start_idx,
                        prev_thumb=last_thumb,
                        max_consecutive_skip=25,
                    )
                except Exception as _plan_err:
                    print(f"[MERGED] accelerator.plan_chunk error ({_plan_err}), fallback to static stride")
                    det_local = None

            if det_local is None or len(det_local) == 0:
                det_local = list(range(0, len(chunk), YOLO_DETECTION_STRIDE))
            elif acc_stats:
                print(f"[ACCEL] frames {start_idx}..{start_idx + len(chunk)}: planned {len(det_local)}/{len(chunk)} detections ({acc_stats['reduction_pct']}% skipped)")

            det_frames = [chunk[j] for j in det_local]

            # Pitch ROI Slicing (cuts non-pitch stands / roof to save inference compute)
            y_offset = 0
            if enable_pitch_roi and roi_detector is not None and len(det_frames) > 0:
                try:
                    y_min, y_max = roi_detector.estimate_pitch_vertical_bounds(det_frames[0])
                    if y_min > 0 or y_max < det_frames[0].shape[0]:
                        det_frames = [roi_detector.crop_frame(f, y_min, y_max) for f in det_frames]
                        y_offset = y_min
                except Exception:
                    y_offset = 0

            yolo_batches = [det_frames[i:i+yolo_batch_size]
                            for i in range(0, len(det_frames), yolo_batch_size)]
            yolo_futures = [pool.submit(_run_yolo_batch, b) for b in yolo_batches]

            # Submit Optical Flow asynchronously on CPU thread while YOLO runs on GPU
            flow_future = None
            if enable_optical_flow:
                flow_future = pool.submit(_run_optical_flow_chunk, chunk, start_idx)

            # Await optical flow if needed for camera movement telemetry and pan triggers
            if flow_future is not None:
                flow_future.result()

            if kpt_gater is not None and enable_optical_flow:
                chunk_movements = [sampled_cam.get(start_idx + j) for j in range(len(chunk))]
                kpt_local, gater_diag = kpt_gater.plan_chunk_sampling(start_idx, len(chunk), chunk_movements)
                if gater_diag.get("skipped_count", 0) > 0 and len(kpt_local) > 0:
                    print(f"[KPT_GATER] frames {start_idx}..{start_idx + len(chunk)}: sampled {len(kpt_local)}/{len(chunk)} keypoint frames "
                          f"({gater_diag['skip_percentage']}% skips)")
            else:
                kpt_local_set = {j for j in range(len(chunk))
                                  if (start_idx + j) % KEYPOINT_STRIDE == 0}
                if enable_optical_flow and kpt_detector is not None:
                    pan_thresh_sq = kpt_detector._PAN_TRIGGER_PX ** 2
                    for j in range(len(chunk)):
                        fi = start_idx + j
                        mv = sampled_cam.get(fi)
                        if mv and (mv[0] * mv[0] + mv[1] * mv[1]) > pan_thresh_sq:
                            kpt_local_set.add(j)
                kpt_local = sorted(kpt_local_set)
            kpt_frames = [chunk[j] for j in kpt_local]
            kpt_batches = [kpt_frames[i:i+YOLO_BATCH_SIZE]
                           for i in range(0, len(kpt_frames), YOLO_BATCH_SIZE)]
            kpt_futures = [pool.submit(_run_kpt_batch, b) for b in kpt_batches]

            # Collect GPU results
            yolo_results = []
            for f in yolo_futures:
                yolo_results.extend(f.result())
            kpt_results = []
            for f in kpt_futures:
                kpt_results.extend(f.result())

            if use_cuda_streams:
                torch.cuda.synchronize()

            # ── Process YOLO in frame order (ByteTrack is stateful) ──
            ordered = sorted(zip(det_local, yolo_results), key=lambda t: t[0])
            for local_idx, res in ordered:
                global_idx = start_idx + local_idx
                if global_idx >= total_frames:
                    break
                ds = sv.Detections.from_ultralytics(res)
                if y_offset > 0 and len(ds) > 0:
                    ds.xyxy[:, 1] += float(y_offset)
                    ds.xyxy[:, 3] += float(y_offset)
                tracker._process_detections(ds, global_idx, tracks)
                # Dropout-frame local high-res crop ball recovery (SAHI-style ROI):
                # Only triggers when full-frame YOLO missed the ball while a recent ball track exists.
                if (
                    1 not in tracks["ball"][global_idx]
                    and getattr(tracker, "_last_ball_state", None) is not None
                    and getattr(tracker, "ball_id", None) is not None
                ):
                    _lf, _lcx, _lcy = tracker._last_ball_state
                    _gap = global_idx - _lf
                    if 0 < _gap <= 18:
                        _img = chunk[local_idx]
                        _ih, _iw = _img.shape[:2]
                        _half_crop = 224
                        _x0 = max(0, min(_iw - 2 * _half_crop, int(round(_lcx)) - _half_crop))
                        _y0 = max(0, min(_ih - 2 * _half_crop, int(round(_lcy)) - _half_crop))
                        _x1 = min(_iw, _x0 + 2 * _half_crop)
                        _y1 = min(_ih, _y0 + 2 * _half_crop)
                        if (_x1 - _x0) >= 64 and (_y1 - _y0) >= 64:
                            try:
                                _crop_res = tracker.model.predict(
                                    [_img[_y0:_y1, _x0:_x1]],
                                    conf=0.10,
                                    iou=0.45,
                                    imgsz=640,
                                    half=yolo_half,
                                    verbose=False,
                                )[0]
                                if _crop_res.boxes is not None and len(_crop_res.boxes) > 0:
                                    _c_xyxy = _crop_res.boxes.xyxy.cpu().numpy()
                                    _c_cls = _crop_res.boxes.cls.cpu().numpy().astype(int)
                                    _c_conf = _crop_res.boxes.conf.cpu().numpy()
                                    _best_rec = None
                                    _best_dist = float("inf")
                                    _max_r = max(120.0, 42.0 * _gap)
                                    for _ci in range(len(_c_cls)):
                                        if int(_c_cls[_ci]) != tracker.ball_id or float(_c_conf[_ci]) < 0.14:
                                            continue
                                        _bx1 = float(_c_xyxy[_ci][0]) + _x0
                                        _by1 = float(_c_xyxy[_ci][1]) + _y0
                                        _bx2 = float(_c_xyxy[_ci][2]) + _x0
                                        _by2 = float(_c_xyxy[_ci][3]) + _y0
                                        _bw, _bh = _bx2 - _bx1, _by2 - _by1
                                        if _bw <= 1.0 or _bh <= 1.0 or max(_bw, _bh) > 100.0:
                                            continue
                                        _bcx, _bcy = 0.5 * (_bx1 + _bx2), 0.5 * (_by1 + _by2)
                                        _d = math.hypot(_bcx - _lcx, _bcy - _lcy)
                                        if _d <= _max_r and _d < _best_dist:
                                            _best_dist = _d
                                            _best_rec = {
                                                "bbox": [_bx1, _by1, _bx2, _by2],
                                                "detector_bbox": [_bx1, _by1, _bx2, _by2],
                                                "confidence": float(_c_conf[_ci]),
                                                "interpolated": False,
                                                "observation_source": "detector",
                                                "source_frame": global_idx,
                                                "crop_recovered": True,
                                            }
                                    if _best_rec is not None:
                                        tracks["ball"][global_idx][1] = _best_rec
                                        tracks.setdefault("raw_ball_candidates", {}).setdefault(global_idx, []).append(_best_rec)
                                        _bb = _best_rec["bbox"]
                                        tracker._last_ball_state = (global_idx, 0.5 * (_bb[0] + _bb[2]), 0.5 * (_bb[1] + _bb[3]))
                            except Exception:
                                pass
                if tracklet_color_collector is not None:
                    tracklet_color_collector.collect_frame(
                        global_idx, tracks["players"][global_idx], chunk[local_idx])

            # ── Process keypoint results ──
            for local_idx, res in zip(kpt_local, kpt_results):
                global_idx = start_idx + local_idx
                if global_idx >= total_frames:
                    continue
                kps = {}
                if res.keypoints is not None and res.keypoints.xy.shape[1] > 0:
                    xy = res.keypoints.xy[0].cpu().numpy()
                    confs = (res.keypoints.conf[0].cpu().numpy()
                             if res.keypoints.conf is not None
                             else np.ones(len(xy)))
                    for kid, (x, y) in enumerate(xy):
                        if confs[kid] > 0.40 and (x != 0 or y != 0):
                            kps[kid] = [float(x), float(y)]
                sampled_kpts[global_idx] = kps

            # Progress
            frames_done = min(start_idx + len(chunk), total_frames)
            ratio = frames_done / total_frames if total_frames > 0 else 1.0
            elapsed = _time.perf_counter() - t_start
            eta = (elapsed / ratio) * (1.0 - ratio) if ratio > 0 else 0.0
            print(f"[MERGED] {frames_done}/{total_frames} ({ratio*100:.0f}%) "
                  f"elapsed {elapsed:.0f}s ETA {eta:.0f}s")
            if progress_callback:
                progress_callback(ratio, frames_done, total_frames, eta)
            _check_memory_and_gc()

    # Post-processing
    if tracklet_color_collector is not None:
        tracklet_color_collector.split_kit_changes(tracks, YOLO_DETECTION_STRIDE)
    tracker._interpolate_tracks(tracks, total_frames)
    kpts_full = _linear_fill_keypoints(sampled_kpts, total_frames)

    # Smooth optical-flow timeline (if enabled; else zero vector)
    if enable_optical_flow:
        df = pd.DataFrame(index=range(total_frames), columns=["x", "y"], dtype=float)
        for idx, mv in sampled_cam.items():
            if idx < total_frames:
                df.loc[idx] = mv
        df = df.interpolate(method="linear").bfill().ffill()
        df["x"] = df["x"].rolling(5, min_periods=1, center=True).mean()
        df["y"] = df["y"].rolling(5, min_periods=1, center=True).mean()
        cam_movement = df.values.tolist()
    else:
        cam_movement = [[0.0, 0.0]] * total_frames

    total_elapsed = _time.perf_counter() - t_start
    print(f"[MERGED] Pipeline complete in {total_elapsed:.1f}s "
          f"({total_frames / max(total_elapsed, 1):.1f} fps avg)")

    return tracks, cam_movement, kpts_full


class RobustPitchTransformer:
    """
    Robust 2D pitch transformer between camera image pixels and pitch coordinates (cm).
    Uses cv2.perspectiveTransform directly with pure OpenCV and NumPy.
    """
    def __init__(self, H: np.ndarray):
        self.m = np.asarray(H, dtype=np.float64)

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        if points is None or len(points) == 0:
            return np.empty((0, 2), dtype=np.float32)
        pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
        try:
            res = cv2.perspectiveTransform(pts, self.m)
            return res.reshape(-1, 2)
        except Exception:
            return np.empty((0, 2), dtype=np.float32)


class ViewTransformer:
    # Soccana_Keypoint (29 pts) → physical pitch coordinates
    # Units match SoccerPitchConfiguration scale (12000 × 7000).
    # KP 10 / 26: penalty spots used as D-arc proxies (closest available point).
    # KP 15: field center (6000, 3500) — not in sports library, added manually.
    SOCCANA_PITCH_COORDS = {
        0:  (0,     0),      # sideline_top_left
        1:  (0,     1450),   # big_rect_left_top_pt1
        2:  (2015,  1450),   # big_rect_left_top_pt2
        3:  (0,     5550),   # big_rect_left_bottom_pt1
        4:  (2015,  5550),   # big_rect_left_bottom_pt2
        5:  (0,     2584),   # small_rect_left_top_pt1
        6:  (550,   2584),   # small_rect_left_top_pt2
        7:  (0,     4416),   # small_rect_left_bottom_pt1
        8:  (550,   4416),   # small_rect_left_bottom_pt2
        9:  (0,     7000),   # sideline_bottom_left
        # 10: left_semicircle_right — 跳过，影响homography精度
        11: (6000,  0),      # center_line_top
        12: (6000,  7000),   # center_line_bottom
        13: (6000,  2585),   # center_circle_top
        14: (6000,  4415),   # center_circle_bottom
        # 15: field_center — 跳过，影响homography精度
        16: (12000, 0),      # sideline_top_right
        17: (12000, 1450),   # big_rect_right_top_pt1
        18: (9985,  1450),   # big_rect_right_top_pt2
        19: (12000, 5550),   # big_rect_right_bottom_pt1
        20: (9985,  5550),   # big_rect_right_bottom_pt2
        21: (12000, 2584),   # small_rect_right_top_pt1
        22: (11450, 2584),   # small_rect_right_top_pt2
        23: (12000, 4416),   # small_rect_right_bottom_pt1
        24: (11450, 4416),   # small_rect_right_bottom_pt2
        25: (12000, 7000),   # sideline_bottom_right
        # 26: right_semicircle_left — 跳过，影响homography精度
        27: (5085,  3500),   # center_circle_left
        28: (6915,  3500),   # center_circle_right
    }

    def __init__(self, max_stale_frames: int = 15):
        self.scale_factor = 0.01
        self.minimap_scale = 1.0
        self.max_stale_frames = int(max_stale_frames)
        self._last_H = None
        self._last_transformer = None
        self._last_valid_fnum = None
        self.frame_homographies = []
        try:
            from server.pipeline.keypoint_gating import HomographyCache
            self.homography_cache = HomographyCache(tolerance_px=0.25)
        except Exception:
            self.homography_cache = None

    @staticmethod
    def compute_homography_ransac(src_pts, dst_pts):
        """
        Estimate a robust homography using RANSAC with strict outlier rejection
        and geometric span validation.
        """
        if len(src_pts) < 4 or len(dst_pts) < 4:
            return None
        src_arr = np.asarray(src_pts, dtype=np.float32)
        dst_arr = np.asarray(dst_pts, dtype=np.float32)

        H, mask = cv2.findHomography(
            src_arr, dst_arr,
            method=cv2.RANSAC,
            ransacReprojThreshold=150.0,
            maxIters=3000,
            confidence=0.999
        )
        if H is None or mask is None or int((mask.ravel() == 1).sum()) < 4:
            H, mask = cv2.findHomography(
                src_arr, dst_arr,
                method=cv2.RANSAC,
                ransacReprojThreshold=250.0,
                maxIters=3000,
                confidence=0.999
            )
        if H is None or mask is None:
            return None

        inliers = mask.ravel() == 1
        n_inliers = int(inliers.sum())
        inlier_ratio = n_inliers / float(len(src_arr))
        min_req_inliers = 5 if len(src_arr) >= 5 else 4

        if n_inliers < min_req_inliers or inlier_ratio < 0.50:
            return None

        src_in = src_arr[inliers]
        dst_in = dst_arr[inliers]

        x_span = dst_in[:, 0].max() - dst_in[:, 0].min()
        y_span = dst_in[:, 1].max() - dst_in[:, 1].min()
        if x_span < 1200.0 or y_span < 1000.0:
            return None

        if n_inliers >= 6:
            H_clean, _ = cv2.findHomography(src_in, dst_in, 0)
            if H_clean is not None:
                H = H_clean

        if abs(H[2, 2]) < 1e-8:
            return None
        H = H / H[2, 2]
        if (H[2, 0] * 640.0 + H[2, 1] * 500.0 + H[2, 2]) < 0:
            H = -H

        try:
            proj = cv2.perspectiveTransform(src_arr.reshape(-1, 1, 2), H).reshape(-1, 2)
            reproj_errs = np.linalg.norm(proj - dst_arr, axis=1)
        except Exception:
            return None
        if not np.isfinite(reproj_errs).all():
            return None
        if int(np.sum(reproj_errs <= 250.0)) < min_req_inliers or float(np.median(reproj_errs)) > 150.0:
            return None
        return H

    @staticmethod
    def is_homography_valid(H: np.ndarray, ref_w: float = 1280.0, ref_h: float = 720.0) -> bool:
        """
        Validate that H defines a physically plausible projection of a soccer pitch:
        1. Non-singular determinant.
        2. Horizon does not intersect lower image (w > 0.05).
        3. Projected field coordinates fall within sensible pitch limits.
        4. Field quadrilateral is strictly convex and non-degenerate.
        5. Vertical pitch span (Y span) is not collapsed to a line (>= 15m).
        6. Field area is within plausible broadcast limits (100m² .. 50000m²).
        """
        if H is None:
            return False
        det = np.linalg.det(H)
        if abs(det) < 1e-4 or np.isnan(det) or np.isinf(det):
            return False

        if (H[2, 0] * (ref_w * 0.5) + H[2, 1] * (ref_h * 0.6) + H[2, 2]) < 0:
            H = -H

        test_pts = np.array([
            [0, ref_h], [ref_w, ref_h], [ref_w / 2, ref_h],
            [0, ref_h * 0.45], [ref_w, ref_h * 0.45], [ref_w / 2, ref_h * 0.45]
        ], dtype=np.float32)
        w = H[2, 0] * test_pts[:, 0] + H[2, 1] * test_pts[:, 1] + H[2, 2]
        if (w <= 0.05).any():
            return False

        playfield = np.array([
            [[0.0, ref_h * 0.40]],
            [[ref_w, ref_h * 0.40]],
            [[ref_w, ref_h]],
            [[0.0, ref_h]]
        ], dtype=np.float32)

        try:
            mapped = cv2.perspectiveTransform(playfield, H).reshape(-1, 2)
        except Exception:
            return False

        if np.isnan(mapped).any() or np.isinf(mapped).any():
            return False

        x_min, x_max = mapped[:, 0].min(), mapped[:, 0].max()
        y_min, y_max = mapped[:, 1].min(), mapped[:, 1].max()

        if x_min < -15000.0 or x_max > 27000.0 or y_min < -10000.0 or y_max > 18000.0:
            return False

        x_span = x_max - x_min
        y_span = y_max - y_min
        if y_span < 1500.0 or (x_span / max(y_span, 1.0)) > 6.5:
            return False

        quad = mapped.astype(np.float32)
        if not cv2.isContourConvex(quad):
            return False

        area = cv2.contourArea(quad)
        if area < 1e6 or area > 5e8:
            return False

        return True

    def smooth_homography(self, H_new: np.ndarray, ref_w: float = 1280.0, ref_h: float = 720.0) -> np.ndarray:
        """
        Smooth homographies via Euclidean blending of 4 playfield reference correspondences
        instead of non-Euclidean matrix element averaging, and damp keypoint-set boundary jumps.
        """
        if self._last_H is None:
            self._last_H = H_new
            return H_new

        img_anchors = np.array([
            [ref_w * 0.20, ref_h * 0.45],
            [ref_w * 0.80, ref_h * 0.45],
            [ref_w * 0.85, ref_h * 0.90],
            [ref_w * 0.15, ref_h * 0.90],
        ], dtype=np.float32)

        try:
            m_new = cv2.perspectiveTransform(img_anchors.reshape(-1, 1, 2), H_new).reshape(-1, 2)
            m_old = cv2.perspectiveTransform(img_anchors.reshape(-1, 1, 2), self._last_H).reshape(-1, 2)
            if not (np.isfinite(m_new).all() and np.isfinite(m_old).all()):
                self._last_H = H_new
                return H_new
            drift = float(np.linalg.norm(m_new - m_old, axis=1).max())
        except Exception:
            self._last_H = H_new
            return H_new

        # Large scene cut (>25m shift across playfield): snap immediately
        if drift > 2500.0:
            self._last_H = H_new
            return H_new

        # Adaptive alpha: smooth micro-jitter gently (0.25), track genuine per-frame camera pans
        # responsively (0.55), and damp sudden single-frame keypoint-dropout shocks (>2.5m jump
        # that isn't a >25m scene cut) strongly (0.20) so keypoint dropouts don't cause 300+ km/h spikes.
        if drift < 60.0:
            alpha = 0.25
        elif drift <= 250.0:
            alpha = 0.55
        else:
            alpha = 0.20
        m_smooth = (alpha * m_new + (1.0 - alpha) * m_old).astype(np.float32)
        try:
            H_smoothed = cv2.getPerspectiveTransform(img_anchors, m_smooth)
            if H_smoothed is not None and np.isfinite(H_smoothed).all() and abs(H_smoothed[2, 2]) > 1e-8:
                H_smoothed = H_smoothed / H_smoothed[2, 2]
                if self.is_homography_valid(H_smoothed, ref_w, ref_h):
                    self._last_H = H_smoothed
                    return H_smoothed
        except Exception:
            pass

        # Safe fallback to direct damped blend
        H_blend = alpha * H_new + (1.0 - alpha) * self._last_H
        if abs(H_blend[2, 2]) > 1e-8:
            H_blend = H_blend / H_blend[2, 2]
        self._last_H = H_blend
        return H_blend

    def add_transformed_position_to_tracks(self, tracks: dict, kps_list: list, frame_w: float = None, frame_h: float = None, image_size=None):
        self.frame_homographies = [None] * len(kps_list or [])
        if not kps_list:
            return

        # Couple frame resolution to standard broadcast aspect ratio from keypoints & detections
        if image_size is not None:
            ref_w, ref_h = map(float, image_size)
        elif frame_w is not None and frame_h is not None:
            ref_w, ref_h = float(frame_w), float(frame_h)
        else:
            max_x = max((pt[0] for kps in kps_list[:200] for pt in kps.values()), default=0.0)
            max_y = max((pt[1] for kps in kps_list[:200] for pt in kps.values()), default=0.0)
            for f in tracks.get("players", [])[:100]:
                for pdata in f.values():
                    bbox = pdata.get("bbox")
                    if bbox:
                        if bbox[2] > max_x: max_x = bbox[2]
                        if bbox[3] > max_y: max_y = bbox[3]
            if max_x > 2500.0 or max_y > 1400.0:
                ref_w, ref_h = 3840.0, 2160.0
            elif max_x > 1280.0 or max_y > 720.0:
                ref_w, ref_h = 1920.0, 1080.0
            else:
                ref_w, ref_h = 1280.0, 720.0

        # If caller pre-seeded _last_transformer externally without _last_valid_fnum,
        # treat it as valid from frame 0 while still enforcing max_stale_frames.
        if self._last_transformer is not None and getattr(self, "_last_valid_fnum", None) is None:
            self._last_valid_fnum = 0

        # Do NOT warmup from a distant future frame (which previously projected the entire
        # beginning of an uncalibrated grassroots clip using a single late-video homography).
        for fnum, kps in enumerate(kps_list):
            src, dst = [], []
            for kid, pos in kps.items():
                target = self.SOCCANA_PITCH_COORDS.get(kid)
                if target is not None:
                    src.append(pos)
                    dst.append(target)

            transformer = None
            calibrated_this_frame = False
            if len(src) >= 4:
                src_arr = np.array(src, dtype=np.float32)
                dst_arr = np.array(dst, dtype=np.float32)
                cached = self.homography_cache.get(src_arr) if (self.homography_cache is not None and self._last_transformer is not None) else None
                if cached is not None:
                    transformer = self._last_transformer
                    self._last_valid_fnum = fnum
                    calibrated_this_frame = True
                else:
                    H_cand = self.compute_homography_ransac(src_arr, dst_arr)
                    if H_cand is not None and self.is_homography_valid(H_cand, ref_w, ref_h):
                        H_smooth = self.smooth_homography(H_cand, ref_w, ref_h)
                        transformer = RobustPitchTransformer(H_smooth)
                        self._last_transformer = transformer
                        self._last_valid_fnum = fnum
                        calibrated_this_frame = True
                        if self.homography_cache is not None:
                            self.homography_cache.put(src_arr, dst_arr, H_smooth, {"status": "VALID"})

            is_stale_hold = False
            if transformer is None and self._last_transformer is not None:
                # Only hold over a recent homography briefly; never reuse a stale H
                # indefinitely across camera pans (which causes 38 km/h ghost speeds).
                last_valid = getattr(self, "_last_valid_fnum", None)
                max_stale = getattr(self, "max_stale_frames", 15)
                if last_valid is not None and (fnum - last_valid) <= max_stale:
                    transformer = self._last_transformer
                    is_stale_hold = (fnum - last_valid) > 5

            if transformer is None:
                continue

            # Target motion must not reuse an unvalidated transform after a pan/cut.
            if calibrated_this_frame:
                self.frame_homographies[fnum] = transformer.m.copy()

            # Batch points transformation across all tracked players/objects in this frame
            pos_targets = []
            pos_points = []
            for obj, otracks in tracks.items():
                if obj not in ("players", "ball", "referees") or not isinstance(otracks, list): continue
                if fnum >= len(otracks): continue
                for info in otracks[fnum].values():
                    pos = info.get("position_adjusted") or info.get("position")
                    if pos:
                        pos_targets.append(info)
                        pos_points.append(pos)

            if pos_points:
                try:
                    t_pts = transformer.transform_points(np.array(pos_points, dtype=np.float32))
                    if t_pts is not None and len(t_pts) == len(pos_targets):
                        for info, pt in zip(pos_targets, t_pts):
                            tx = float(pt[0]) * self.scale_factor
                            ty = float(pt[1]) * self.scale_factor
                            tx_c, ty_c = clamp_pitch_position(tx, ty)
                            info["raw_pitch_position"]   = [tx, ty]
                            info["on_pitch"]             = bool(-3.0 <= tx <= 123.0 and -3.0 <= ty <= 73.0)
                            info["homography_stale"]     = is_stale_hold
                            info["position_transformed"] = [tx_c, ty_c]
                            info["position_minimap"]     = [tx_c * (self.minimap_scale / self.scale_factor),
                                                            ty_c * (self.minimap_scale / self.scale_factor)]
                    else:
                        raise ValueError("Shape mismatch")
                except Exception:
                    for info, pos in zip(pos_targets, pos_points):
                        t = transformer.transform_points(np.array([pos]))
                        if t is not None and len(t) > 0:
                            tx = t[0][0] * self.scale_factor
                            ty = t[0][1] * self.scale_factor
                            tx_c, ty_c = clamp_pitch_position(tx, ty)
                            info["raw_pitch_position"]   = [tx, ty]
                            info["on_pitch"]             = bool(-3.0 <= tx <= 123.0 and -3.0 <= ty <= 73.0)
                            info["homography_stale"]     = is_stale_hold
                            info["position_transformed"] = [tx_c, ty_c]
                            info["position_minimap"]     = [tx_c * (self.minimap_scale / self.scale_factor),
                                                            ty_c * (self.minimap_scale / self.scale_factor)]


    def interpolate_2d_positions(self, tracks: dict):
        """平滑 minimap 坐标（自适应窗口：静止大窗口，移动小窗口）"""
        SPEED_THRESHOLD = 0.3   # m/frame — below this → stationary smoothing
        WINDOW_SLOW     = 15    # large window for stationary players
        WINDOW_FAST     = 5     # small window for fast-moving players

        for obj, otracks in tracks.items():
            if obj != "players": continue
            all_ids = set()
            for fd in otracks: all_ids.update(fd.keys())

            for tid in all_ids:
                rows = []
                for fd in otracks:
                    info = fd.get(tid)
                    pt = info.get("position_transformed", [np.nan, np.nan]) if info else [np.nan, np.nan]
                    mp = info.get("position_minimap",     [np.nan, np.nan]) if info else [np.nan, np.nan]
                    rows.append({"x": pt[0], "y": pt[1], "mx": mp[0], "my": mp[1]})

                # Only interpolate short interior gaps; never bfill/ffill across uncalibrated stretches.
                df = pd.DataFrame(rows).interpolate("linear", limit=15, limit_area="inside")

                # Compute per-frame speed (m/frame) from position_transformed deltas
                dx = df["x"].diff().fillna(0)
                dy = df["y"].diff().fillna(0)
                speed = (dx**2 + dy**2).pow(0.5)  # Euclidean distance per frame

                # Choose window per frame: slow → 15, fast → 5
                windows = np.where(speed < SPEED_THRESHOLD, WINDOW_SLOW, WINDOW_FAST)

                # Apply rolling smooth with adaptive window
                # Strategy: split into segments by window size and smooth each
                mx_smooth = df["mx"].copy()
                my_smooth = df["my"].copy()
                x_smooth  = df["x"].copy()
                y_smooth  = df["y"].copy()

                for win in [WINDOW_SLOW, WINDOW_FAST]:
                    mask = (windows == win)
                    if not mask.any(): continue
                    # Apply uniform rolling window to the whole series, then keep only masked frames.
                    # Use a median filter first to reject wild homography outliers (spikes), then mean to smooth.
                    r_mx = df["mx"].rolling(win, min_periods=1, center=True).median().rolling(win, min_periods=1, center=True).mean()
                    r_my = df["my"].rolling(win, min_periods=1, center=True).median().rolling(win, min_periods=1, center=True).mean()
                    r_x  = df["x"].rolling(min(win, SPEED_SMOOTH_WINDOW), min_periods=1, center=True).median().rolling(min(win, SPEED_SMOOTH_WINDOW), min_periods=1, center=True).mean()
                    r_y  = df["y"].rolling(min(win, SPEED_SMOOTH_WINDOW), min_periods=1, center=True).median().rolling(min(win, SPEED_SMOOTH_WINDOW), min_periods=1, center=True).mean()
                    mx_smooth = mx_smooth.where(~mask, r_mx)
                    my_smooth = my_smooth.where(~mask, r_my)
                    x_smooth  = x_smooth.where(~mask, r_x)
                    y_smooth  = y_smooth.where(~mask, r_y)

                df["mx"] = mx_smooth
                df["my"] = my_smooth
                df["x"]  = x_smooth
                df["y"]  = y_smooth

                arr_x = df["x"].to_numpy()
                arr_y = df["y"].to_numpy()
                arr_mx = df["mx"].to_numpy()
                arr_my = df["my"].to_numpy()
                for i in range(len(df)):
                    if tid in otracks[i] and not np.isnan(arr_x[i]):
                        otracks[i][tid]["position_transformed"] = [float(arr_x[i]),  float(arr_y[i])]
                        otracks[i][tid]["position_minimap"]     = [float(arr_mx[i]), float(arr_my[i])]

        # Also stabilize 2D pitch/minimap ball coordinates against homography spikes & airborne lobs
        try:
            from .ball_trajectory_physics_interpolator import stabilize_pitch_ball_trajectory
            stabilize_pitch_ball_trajectory(tracks)
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════
# AccurateSpeedEstimator
# ═══════════════════════════════════════════════════════════════════════

class AccurateSpeedEstimator:
    def __init__(self, fps: float = 24.0, frame_window: int = 5, max_speed: float = 34.0):
        # Caller should pass the real video fps. Falling back to 24 only if the
        # metadata probe failed, but that yields systemic speed error on 25/30/60 fps
        # footage, so the call site should always specify.
        self.fps          = float(fps) if fps and fps > 0 else 24.0
        self.frame_window = frame_window
        self.max_speed    = max_speed
        self._history     = {}

    def add_speed_and_distance_to_tracks(self, tracks: dict):
        total_dist = {}
        for obj, otracks in tracks.items():
            if obj != "players": continue
            for fi in range(len(otracks)):
                prev = max(0, fi - self.frame_window)
                for tid, info in otracks[fi].items():
                    if tid not in otracks[prev]: continue
                    cp = info.get("position_transformed")
                    pp = otracks[prev][tid].get("position_transformed")
                    if not cp or not pp: continue
                    dist    = measure_distance(cp, pp)
                    elapsed = (fi - prev) / self.fps
                    if elapsed == 0: continue
                    raw = (dist / elapsed) * 3.6
                    if raw > self.max_speed:
                        info["speed_rejected"] = round(float(raw), 1)
                        continue
                    self._history.setdefault(tid, []).append(raw)
                    if len(self._history[tid]) > 7: self._history[tid].pop(0)
                    smoothed = float(np.median(self._history[tid]))
                    total_dist.setdefault(obj, {}).setdefault(tid, 0)
                    total_dist[obj][tid] += dist
                    info["speed"]    = smoothed
                    info["distance"] = total_dist[obj][tid]


# ═══════════════════════════════════════════════════════════════════════
# TeamAssigner
# ═══════════════════════════════════════════════════════════════════════

class TeamAssigner:
    # 对全场球员颜色聚类时使用 k=5，以分离门将/裁判的颜色簇
    _TEAM_CLUSTERS = 5
    _MAX_COLOR_PLAYERS_PER_FRAME = 40

    def __init__(self):
        self.team_colors      = {}
        self.player_team_dict = {}
        self.kmeans           = None
        self._cluster_to_team = {}  # cluster_id → team_id (1 or 2)

    def _get_player_color(self, frame, bbox) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = max(0, min(w - 1, int(bbox[0])))
        y1 = max(0, min(h - 1, int(bbox[1])))
        x2 = max(0, min(w, int(bbox[2])))
        y2 = max(0, min(h, int(bbox[3])))
        if x2 <= x1 or y2 <= y1:
            return np.array([0, 0, 0])

        img = frame[y1:y2, x1:x2]
        if img.shape[0] == 0 or img.shape[1] == 0:
            return np.array([0, 0, 0])

        top = img[:max(1, img.shape[0] // 2), :]

        # Downsample before clustering. sklearn KMeans on full 1080p crops was
        # taking hundreds of ms per player; OpenCV kmeans on a tiny sample keeps
        # the same background-vs-kit idea while making team voting cheap.
        max_pixels = 576  # 24x24 equivalent
        pix_count = top.shape[0] * top.shape[1]
        if pix_count > max_pixels:
            scale = (max_pixels / pix_count) ** 0.5
            new_w = max(4, int(top.shape[1] * scale))
            new_h = max(4, int(top.shape[0] * scale))
            top = cv2.resize(top, (new_w, new_h), interpolation=cv2.INTER_AREA)

        top_hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
        pixels = top_hsv.reshape(-1, 3).astype(np.float32)
        if len(pixels) < 2 or len(np.unique(pixels, axis=0)) < 2:
            return np.median(top.reshape(-1, 3), axis=0).astype(float)

        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 8, 1.0)
        _, labels, centers = cv2.kmeans(
            pixels, 2, None, criteria, 1, cv2.KMEANS_PP_CENTERS)
        lbl = labels.reshape(top.shape[0], top.shape[1])

        corners = [int(lbl[0, 0]), int(lbl[0, -1]), int(lbl[-1, 0]), int(lbl[-1, -1])]
        bg_cluster = max(set(corners), key=corners.count)
        kit_cluster = 1 - bg_cluster

        kit_hsv = centers[kit_cluster].astype(np.uint8).reshape(1, 1, 3)
        return cv2.cvtColor(kit_hsv, cv2.COLOR_HSV2BGR).reshape(3).astype(float)

    def _fit_team_kmeans(self, all_colors: list):
        """
        KMeans(k=5) 对全场球员颜色聚类，选出人数最多的两个簇作为两支球队，
        其余小簇（门将/裁判）不污染球队颜色中心。
        """
        if len(all_colors) < 2:
            return
        colors_arr = np.array(all_colors)
        n_clusters = min(self._TEAM_CLUSTERS, len(colors_arr))
        km = KMeans(n_clusters=n_clusters, init="k-means++", n_init=10,
                    random_state=42).fit(colors_arr)

        # 按簇大小降序排列，取前两个最大簇作为球队
        cluster_sizes = np.bincount(km.labels_, minlength=n_clusters)
        sorted_ids    = np.argsort(cluster_sizes)[::-1]
        team_ids      = sorted_ids[:2]

        self._cluster_to_team = {int(cid): (i + 1) for i, cid in enumerate(team_ids)}
        self.kmeans           = km
        self.team_colors[1]   = km.cluster_centers_[team_ids[0]]
        self.team_colors[2]   = km.cluster_centers_[team_ids[1]]

    def _iter_color_sample_players(self, player_frame: dict):
        """Yield a bounded set of plausible on-pitch players for jersey sampling."""
        candidates = []
        for pid, info in player_frame.items():
            if not info or "bbox" not in info:
                continue
            bbox = info["bbox"]
            if len(bbox) != 4 or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            area = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
            candidates.append((area, pid, info))

        candidates.sort(reverse=True, key=lambda item: item[0])
        for _, pid, info in candidates[:self._MAX_COLOR_PLAYERS_PER_FRAME]:
            yield pid, info

    def assign_team_color(self, frame, player_detections: dict):
        colors = [self._get_player_color(frame, d["bbox"])
                  for d in player_detections.values() if d]
        if not colors: return
        self._fit_team_kmeans(colors)

    def assign_team_color_multi(self, frames: list, tracks_players: list, n_samples: int = 8):
        """
        从视频中均匀采样 n_samples 帧，聚合所有球员颜色后拟合 KMeans。
        比单帧初始化鲁棒得多，解决白/黄等相近颜色无法区分的问题。
        """
        total = len(frames)
        if total == 0:
            return
        # 均匀采样（跳过开头/结尾5%，避免黑帧）
        start = max(0, int(total * 0.05))
        end   = min(total - 1, int(total * 0.95))
        sample_idx = np.linspace(start, end, n_samples, dtype=int)

        all_colors = []
        for idx in sample_idx:
            if idx >= len(tracks_players):
                continue
            for pid, info in self._iter_color_sample_players(tracks_players[idx]):
                try:
                    c = self._get_player_color(frames[idx], info['bbox'])
                    if c is not None and not np.all(c == 0):
                        all_colors.append(c)
                except Exception:
                    pass

        self._fit_team_kmeans(all_colors)

    def assign_team_color_from_video(self, video_path: str, tracks_players: list,
                                      n_samples: int = 8):
        """流式版 assign_team_color_multi：按需 seek 到采样帧，不需要完整 frames 列表。"""
        total = len(tracks_players)
        if total == 0:
            return
        start = max(0, int(total * 0.05))
        end   = min(total - 1, int(total * 0.95))
        sample_idx = np.linspace(start, end, n_samples, dtype=int).tolist()
        frame_dict = read_frames_at_indices(video_path, sample_idx)

        all_colors = []
        for idx in sample_idx:
            frame = frame_dict.get(idx)
            if frame is None or idx >= len(tracks_players):
                continue
            for pid, info in self._iter_color_sample_players(tracks_players[idx]):
                try:
                    c = self._get_player_color(frame, info['bbox'])
                    if c is not None and not np.all(c == 0):
                        all_colors.append(c)
                except Exception:
                    pass

        self._fit_team_kmeans(all_colors)

    def assign_team_color_from_frame_dict(self, frame_dict: dict,
                                          tracks_players: list,
                                          sample_indices) -> int:
        """Fit team colors from already-captured sampled frames."""
        all_colors = []
        for idx in sorted(set(int(i) for i in sample_indices)):
            frame = frame_dict.get(idx)
            if frame is None or idx >= len(tracks_players):
                continue
            for pid, info in self._iter_color_sample_players(tracks_players[idx]):
                try:
                    c = self._get_player_color(frame, info["bbox"])
                    if c is not None and not np.all(c == 0):
                        all_colors.append(c)
                except Exception:
                    pass

        self._fit_team_kmeans(all_colors)
        return len(all_colors)

    def get_player_team(self, frame, bbox, player_id: int) -> int:
        if player_id in self.player_team_dict:
            return self.player_team_dict[player_id]
        if self.kmeans is None:
            return 1  # fallback：kmeans 未初始化时默认队伍1
        color      = self._get_player_color(frame, bbox)
        cluster_id = int(self.kmeans.predict(color.reshape(1, -1))[0])
        tid        = self._cluster_to_team.get(cluster_id)
        if tid is None:
            # 小簇（门将/裁判）：分配到颜色最近的球队
            d1  = np.linalg.norm(color - self.team_colors.get(1, np.zeros(3)))
            d2  = np.linalg.norm(color - self.team_colors.get(2, np.zeros(3)))
            tid = 1 if d1 <= d2 else 2
        self.player_team_dict[player_id] = tid
        return tid


# ═══════════════════════════════════════════════════════════════════════
# SmartBallPossessionDetector
# ═══════════════════════════════════════════════════════════════════════

class SmartBallPossessionDetector:
    def __init__(self, fps: int = 24, video_w: int = 1920, video_h: int = 1080):
        self.fps                  = fps
        # 按视频宽度归一化距离阈值（基准：1920px）
        self._res_scale           = max(video_w, video_h) / 1920.0
        self.max_control_distance = int(70  * self._res_scale)
        self._possession_history  = []
        self._speed_history       = []
        self._current             = None
        self._frames_stable       = 0
        self.ball_state           = "controlled"
        self._last_confidence     = None

        try:
            from server.pipeline.dual_mode_possession_decoupler import DualModePossessionDecoupler
            self.decoupler = DualModePossessionDecoupler(
                fps=float(fps),
                metric_control_dist_m=2.0,
                image_control_ratio=0.55,
                homography_ttl_frames=15,
                turnover_debounce_frames=3,
            )
        except Exception:
            self.decoupler = None

    def detect_possession(self, frame_num: int, players: dict,
                          ball_bbox: list, ball_history: list,
                          ball_transformed_pos: list = None) -> int:
        if not players: return -1
        ball_pos  = ((ball_bbox[0]+ball_bbox[2])/2, (ball_bbox[1]+ball_bbox[3])/2) if len(ball_bbox) == 4 else None
        has_valid_h = (ball_transformed_pos is not None and len(ball_transformed_pos) == 2)

        # 优先使用双模解耦与尺度归一化引擎 (DualModePossessionDecoupler)
        if getattr(self, "decoupler", None) is not None:
            res = self.decoupler.update(
                frame_idx=frame_num,
                ball_pos=ball_pos,
                players=players,
                ball_transformed_pos=tuple(ball_transformed_pos) if has_valid_h else None,
                has_valid_homography=has_valid_h,
            )
            self.ball_state = res["ball_state"]
            self._last_confidence = res["confidence"]
            pid = res["possessor_id"] if (res["ball_state"] == "controlled" and res["possessor_id"] is not None) else -1
            return pid

        if ball_pos is None: return -1

        ball_spd  = self._calc_ball_speed(ball_history)
        thr_fly   = 30 * self._res_scale
        thr_cont  = 15 * self._res_scale
        if ball_spd > thr_fly:
            self.ball_state = "flying"
            pid = self._detect_flying(ball_pos, ball_history, players)
        elif ball_spd > thr_cont:
            self.ball_state = "contested"
            pid = self._detect_contested(ball_pos, players)
        else:
            # Slow ball — check if any player is actually close enough
            pid = self._detect_controlled(ball_pos, ball_history, players,
                                          ball_transformed_pos)
            if pid == -1:
                self.ball_state = "loose_ball"  # ball on ground, no one in range
            else:
                self.ball_state = "controlled"

        return self._smooth(pid)

    def get_confidence(self) -> float:
        if getattr(self, "_last_confidence", None) is not None:
            return self._last_confidence
        if self._frames_stable < 3:    return 0.3
        if self.ball_state=="flying":  return 0.5
        if self.ball_state=="controlled": return 0.9
        return 0.6

    def _calc_ball_speed(self, history):
        if len(history)<2 or not history[-1] or not history[-2]: return 0.0
        s = measure_distance(history[-1], history[-2])
        self._speed_history.append(s)
        if len(self._speed_history)>5: self._speed_history.pop(0)
        return float(np.mean(self._speed_history))

    # 真实距离阈值：球距脚底 < 2.5m 才算控球（宽松，避免漏判）
    _CONTROL_DIST_M = 2.5

    def _detect_controlled(self, ball_pos, history, players,
                           ball_transformed_pos=None):
        """
        优先使用单应性变换后的真实米数距离（< 2.5m）判断控球，
        不可用时退回到基于球员身高的尺度归一化比例 (r = d_px / H_p <= 0.55)。
        """
        use_real = (ball_transformed_pos is not None
                    and len(ball_transformed_pos) == 2)

        # 优先度 1：单应性真实物理距离评估
        if use_real:
            best_m, min_dist_m = -1, self._CONTROL_DIST_M
            for pid, info in players.items():
                if not info or "bbox" not in info: continue
                pt = info.get("position_transformed")
                if pt and len(pt) == 2:
                    dx = ball_transformed_pos[0] - pt[0]
                    dy = ball_transformed_pos[1] - pt[1]
                    d_m = (dx * dx + dy * dy) ** 0.5
                    if d_m <= min_dist_m:
                        min_dist_m = d_m
                        best_m = pid
            if best_m != -1:
                return best_m

        # 优先度 2：图像像素距离回退（按球员身高尺度归一化比例闭环，杜绝 4K 宽幅和远近误判）
        best, best_s = -1, 0.0
        for pid, info in players.items():
            if not info or "bbox" not in info: continue
            b = info["bbox"]
            foot = ((b[0] + b[2]) / 2, b[3])
            bbox_h = max(b[3] - b[1], 1)
            d = measure_distance(ball_pos, foot)
            ratio = d / bbox_h
            if ratio > 0.55: continue
            s = 100.0 / (d + 1.0)
            if s > best_s: best_s, best = s, pid
        return best

    def _detect_flying(self, ball_pos, history, players):
        if len(history)<3 or not history[-1] or not history[-3]: return -1
        vel = np.array([history[-1][0]-history[-3][0], history[-1][1]-history[-3][1]])
        max_d = 300 * self._res_scale
        min_v = 5   * self._res_scale
        best, best_s = -1, 0
        for pid, info in players.items():
            if not info or "bbox" not in info: continue
            b    = info["bbox"]
            foot = np.array([(b[0]+b[2])/2, b[3]])
            tp   = foot - np.array(ball_pos)
            d    = float(np.linalg.norm(tp))
            if d > max_d or np.linalg.norm(vel) < min_v: continue
            cos  = float(np.dot(vel,tp)/(np.linalg.norm(vel)*d+1e-6))
            if cos>0.5:
                s = cos*1000/(d+1)
                if s>best_s: best_s=s; best=pid
        return best

    def _detect_contested(self, ball_pos, players):
        best, best_d = -1, int(80 * self._res_scale)
        for pid, info in players.items():
            if not info or "bbox" not in info: continue
            b = info["bbox"]
            d = measure_distance(ball_pos, ((b[0]+b[2])/2, b[3]))
            if d < best_d: best_d=d; best=pid
        return best

    def _smooth(self, new_pid: int) -> int:
        self._possession_history.append(new_pid)
        if len(self._possession_history)>10: self._possession_history.pop(0)
        if new_pid == self._current:
            self._frames_stable += 1
            return self._current
        if (len(self._possession_history)>=3
                and all(p==new_pid for p in self._possession_history[-3:])
                and new_pid != -1):
            self._current        = new_pid
            self._frames_stable  = 0
        return self._current if self._current is not None else new_pid


# ═══════════════════════════════════════════════════════════════════════
# render_minimap_frame  ← 小地图回放专用渲染函数
# ═══════════════════════════════════════════════════════════════════════

# ── 纯 OpenCV 小地图渲染（替代 sports lib，速度快 10-20x）────────────────

_MM_W      = 840   # 输出宽度（像素）
_MM_H      = 560   # 输出高度（像素）
_MM_MARGIN = 40    # 球场边距（像素）
# SOCCANA_PITCH_COORDS 坐标系：x 0-12000, y 0-7000 (÷100 → 120×70)
# 必须与 clamp_pitch_position 和 make_pitch_background 保持一致。
_PITCH_LEN = 120.0
_PITCH_WID = 70.0


def _mm_p2px(pos, fps_w=_MM_W, fps_h=_MM_H, margin=_MM_MARGIN):
    """将球场坐标（米, 0-105 × 0-68, FIFA 标准）转换为像素坐标。"""
    pw = fps_w - 2 * margin
    ph = fps_h - 2 * margin
    px = margin + int(float(pos[0]) / _PITCH_LEN * pw)
    py = margin + int(float(pos[1]) / _PITCH_WID * ph)
    return (px, py)


def _hex_to_bgr(hex_str: str) -> tuple:
    """'#RRGGBB' → (B, G, R) for OpenCV."""
    h = hex_str.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return (b, g, r)


def make_pitch_background(width=_MM_W, height=_MM_H, margin=_MM_MARGIN) -> np.ndarray:
    """
    纯 OpenCV 绘制标准足球场底图（只需生成一次，后续每帧 copy）。
    坐标系与 SOCCANA_PITCH_COORDS ÷100 对齐：(0,0)=左上，(120,70)=右下。
    线条坐标从 SOCCANA_PITCH_COORDS/100 导出，确保与 position_transformed 一致。
    """
    bg = np.full((height, width, 3), (34, 120, 34), dtype=np.uint8)  # 绿草地

    def p(x, y):  # SOCCANA 坐标(÷100) → 像素
        return _mm_p2px((x, y), width, height, margin)

    W = (255, 255, 255)
    LT = 2

    # ── 外框 (SOCCANA: 0,0 → 12000,7000 → ÷100 = 120×70) ──
    cv2.rectangle(bg, p(0, 0), p(120, 70), W, LT)

    # ── 中线 ──
    cv2.line(bg, p(60, 0), p(60, 70), W, LT)

    # ── 中圆 (r=9.15m) ──
    cx, cy = p(60, 35)
    r_px = int(9.15 / _PITCH_LEN * (width - 2 * margin))
    cv2.circle(bg, (cx, cy), r_px, W, LT)
    cv2.circle(bg, (cx, cy), 4, W, -1)

    # ── 禁区 (big_rect: x=2015→20.15, y=1450/5550→14.5/55.5) ──
    cv2.rectangle(bg, p(0,     14.5), p(20.15, 55.5), W, LT)
    cv2.rectangle(bg, p(99.85, 14.5), p(120,   55.5), W, LT)

    # ── 小禁区 (small_rect: x=550→5.5, y=2584/4416→25.84/44.16) ──
    cv2.rectangle(bg, p(0,     25.84), p(5.5,  44.16), W, LT)
    cv2.rectangle(bg, p(114.5, 25.84), p(120,  44.16), W, LT)

    # ── 点球点 (FIFA 11m，按 SOCCANA 120m 坐标系缩放：11/105*120=12.57m) ──
    cv2.circle(bg, p(12.57, 35), 4, W, -1)
    cv2.circle(bg, p(107.43, 35), 4, W, -1)

    # ── 点球弧（只画禁区外的部分）──
    # 禁区线在 x=20.15，点球点在 x=12.57，距离=7.58m，弧半径=9.15m
    # 弧露出禁区外的半角 = arccos(7.58/9.15) ≈ 34°
    cv2.ellipse(bg, p(12.57,  35), (r_px, r_px), 0,  -34,  34, W, LT)
    cv2.ellipse(bg, p(107.43, 35), (r_px, r_px), 0,  146, 214, W, LT)

    # ── 角球弧 (radius 1m) ──
    cr = int(1.0 / _PITCH_LEN * (width - 2 * margin))
    cv2.ellipse(bg, p(0,   0),  (cr, cr), 0,   0,  90, W, LT)
    cv2.ellipse(bg, p(120, 0),  (cr, cr), 0,  90, 180, W, LT)
    cv2.ellipse(bg, p(0,  70),  (cr, cr), 0, 270, 360, W, LT)
    cv2.ellipse(bg, p(120, 70), (cr, cr), 0, 180, 270, W, LT)

    return bg


def render_minimap_frame(frame_idx: int, tracks: dict,
                         tracked_bboxes: dict, team_control: np.ndarray,
                         config, hex_t1: str, hex_t2: str,
                         ball_trail: list = None,
                         pitch_bg: np.ndarray = None,
                         fps: float = 24.0, language: str = "en", control_counts=None) -> np.ndarray:
    """
    纯 OpenCV 单帧小地图渲染（不再调用 draw_pitch/draw_points_on_pitch）。

    pitch_bg: 预渲染的球场底图（make_pitch_background() 结果）。
              若为 None 则临时生成（兼容旧调用，但较慢）。
    fps:      用于时间戳显示（默认 24）。
    """
    # 底图：优先使用传入的预渲染版本
    frame = (pitch_bg.copy() if pitch_bg is not None
             else make_pitch_background())
    h, w = frame.shape[:2]

    bgr_t1 = _hex_to_bgr(hex_t1)
    bgr_t2 = _hex_to_bgr(hex_t2)

    # ── 找被追踪目标 ──────────────────────────────────────────────────
    tracked_pos  = None
    tracked_team = None
    if frame_idx in tracked_bboxes and frame_idx < len(tracks["players"]):
        sx, sy, sw, sh = tracked_bboxes[frame_idx]
        center = (sx + sw / 2, sy + sh / 2)
        min_d  = 150
        for pid, info in tracks["players"][frame_idx].items():
            if not info or "bbox" not in info:
                continue
            b = info["bbox"]
            cx, cy = (b[0]+b[2])/2, (b[1]+b[3])/2
            d = measure_distance(center, (cx, cy))
            if d < min_d:
                min_d = d
                # position_transformed 已在 0-105m × 0-68m 区间，直接给 _mm_p2px。
                # position_minimap 是遗留 config-scale（~0-10500），仅供 heatmap/sprint 的
                # draw_points_on_pitch 使用；新 OpenCV 渲染器必须用 position_transformed。
                tp = info.get("position_transformed")
                if tp and len(tp) == 2 and not any(np.isnan(p) for p in tp):
                    tracked_pos  = tp
                    tracked_team = info.get("team")

    # ── 球轨迹拖尾（最近 30 帧）──────────────────────────────────────
    if ball_trail and len(ball_trail) > 1:
        n = len(ball_trail)
        for bi, pos in enumerate(ball_trail):
            try:
                alpha = (bi + 1) / n                    # 0=旧 → 1=新
                intensity = int(alpha * 200) + 55       # 55→255
                r_trail   = max(2, int(alpha * 6))
                cv2.circle(frame, _mm_p2px(pos, w, h),
                           r_trail, (0, intensity, 0), -1)
            except Exception:
                pass

    # ── 绘制普通球员点 ────────────────────────────────────────────────
    if frame_idx < len(tracks["players"]):
        for pid, info in tracks["players"][frame_idx].items():
            if not info:
                continue
            pos = info.get("position_transformed")  # meters, matches _mm_p2px
            if not pos or len(pos) != 2 or any(np.isnan(p) for p in pos):
                continue
            px = _mm_p2px(pos, w, h)
            color = {1: bgr_t1, 2: bgr_t2}.get(info.get("team"), (184, 163, 148))
            cv2.circle(frame, px, 10, (0, 0, 0),  -1)   # 黑边
            cv2.circle(frame, px,  8, color,       -1)   # 队伍色

    # ── 高亮追踪球员（金环 + 队伍色内芯）─────────────────────────────
    if tracked_pos is not None:
        tpx = _mm_p2px(tracked_pos, w, h)
        inner = {1: bgr_t1, 2: bgr_t2}.get(tracked_team, (184, 163, 148))
        cv2.circle(frame, tpx, 18, (0, 215, 255), -1)   # 金色外环
        cv2.circle(frame, tpx, 12, (0,   0,   0), -1)   # 黑边
        cv2.circle(frame, tpx, 10, inner,          -1)   # 队伍色内芯

    # ── 足球 ─────────────────────────────────────────────────────────
    ball_pos = tracks["ball"][frame_idx].get(1, {}).get("position_transformed") \
               if frame_idx < len(tracks["ball"]) else None
    if ball_pos and len(ball_pos) == 2 and not any(np.isnan(p) for p in ball_pos):
        bpx = _mm_p2px(ball_pos, w, h)
        cv2.circle(frame, bpx, 7, (0, 0, 0),       -1)  # 黑边
        cv2.circle(frame, bpx, 5, (255, 255, 255),  -1)  # 白球

    # ── 控球率角标（右上角半透明黑底）────────────────────────────────
    from .localized_media import control_badge
    if control_counts is None:
        ctrl = np.asarray(team_control[:frame_idx + 1])
        t1c, t2c = int(np.sum(ctrl == 1)), int(np.sum(ctrl == 2))
    else:
        t1c, t2c = control_counts
    total = frame_idx + 1
    known = t1c + t2c
    badge = control_badge(language, round(100 * known / total, 1),
                          round(100 * t1c / known) if known * 10 > total * 9 else None)
    scale = min(1., (w - 10) / badge.shape[1], (h - 10) / badge.shape[0])
    if 0 < scale < 1:
        badge = cv2.resize(badge, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if scale > 0:
        frame[5:5 + badge.shape[0], w - 5 - badge.shape[1]:w - 5] = badge

    # ── 时间戳（左上角）──────────────────────────────────────────────
    secs = frame_idx / max(fps, 1.0)
    cv2.putText(frame, f"{int(secs // 60):02d}:{secs % 60:04.1f}",
                (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return frame


# ═══════════════════════════════════════════════════════════════════════
# Segment detection — used by parallel YOLO subprocess workers
# ═══════════════════════════════════════════════════════════════════════

def run_segment_detection(video_path: str, start_frame: int, end_frame: int,
                           yolo_model_path: str, kpt_model_path: str,
                           batch_size: int = 15,
                           chunk_size: int = 150) -> tuple:
    """
    Run YOLO detection + keypoint detection + optical flow on one video segment
    [start_frame, end_frame). Called from _yolo_parallel_worker subprocesses.

    Each subprocess has its own Tracker (and thus its own sv.ByteTrack instance),
    so player IDs are local to the segment — cross-segment ID discontinuity is
    acceptable because _compute_player_summary uses bbox proximity, not IDs.

    Returns:
        raw_tracks  – dict with "players"/"referees"/"ball" lists, length = seg_len.
                      Each entry has raw bbox/track data (no position fields yet).
        cam_mov     – list[list[float, float]], length = seg_len (smoothed).
        kps         – list of per-frame keypoint dicts, length = seg_len
                      (interpolated via _linear_fill_keypoints).
        seg_start   – start_frame (echoed back for merge alignment)
        seg_end     – end_frame
    """
    seg_len = end_frame - start_frame

    # Each subprocess gets its own Tracker (and fresh sv.ByteTrack)
    tracker = Tracker(yolo_model_path)
    kpt_det = KeypointDetector(kpt_model_path)
    cam_est = CameraMovementEstimator.from_video_path(video_path)

    raw_tracks = {
        "players":  [{} for _ in range(seg_len)],
        "referees": [{} for _ in range(seg_len)],
        "ball":     [{} for _ in range(seg_len)],
    }

    # sampled_cam: {local_frame_idx: [cx, cy]}
    sampled_cam: dict = {0: [0.0, 0.0]}
    # sampled_kpts: {local_frame_idx: {kid: [x, y]}}
    sampled_kpts: dict = {}

    flow_state = {"old_gray": None, "old_pts": None}
    OPT_FLOW_STRIDE = 3

    for chunk_start, chunk in stream_video_chunks_range(
            video_path, start_frame, end_frame, chunk_size):
        local_start = chunk_start - start_frame  # offset within segment

        # ── YOLO detection (ByteTrack in frame order) ──────────────────
        det_local = list(range(0, len(chunk), YOLO_DETECTION_STRIDE))
        det_dict: dict = {}
        for i in range(0, len(det_local), batch_size):
            batch_l = det_local[i:i + batch_size]
            results = tracker.model.predict(
                [chunk[j] for j in batch_l],
                conf=BASE_INFERENCE_CONF, iou=0.45,
                verbose=False, half=True, imgsz=1280,
            )
            for res, local_idx in zip(results, batch_l):
                det_dict[local_idx] = res

        # ByteTrack must process frames in order (stateful)
        for local_idx in sorted(det_dict.keys()):
            fi_local = local_start + local_idx
            if fi_local >= seg_len:
                break
            ds = sv.Detections.from_ultralytics(det_dict[local_idx])
            # _process_detections writes to the track dict using the local frame idx
            # We need a temporary tracks view aligned to fi_local
            tracker._process_detections(ds, fi_local, raw_tracks)
            from .assistant_official import collect_flag_signals
            collect_flag_signals(raw_tracks["players"][fi_local], chunk[local_idx],
                                 segment_start=start_frame)

        # ── Optical flow (CPU, inline) ──────────────────────────────────
        old_gray = flow_state["old_gray"]
        old_pts  = flow_state["old_pts"]
        for local_idx, frame in enumerate(chunk):
            fi_local = local_start + local_idx
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if old_gray is None:
                old_gray = gray
                old_pts = cv2.goodFeaturesToTrack(old_gray, **cam_est.features)
                continue
            if fi_local % OPT_FLOW_STRIDE != 0:
                old_gray = gray
                continue
            new_pts, _, _ = cv2.calcOpticalFlowPyrLK(
                old_gray, gray, old_pts, None, **cam_est.lk_params)
            max_d, cx, cy = 0, 0.0, 0.0
            if new_pts is not None and old_pts is not None:
                for n, o in zip(new_pts, old_pts):
                    d = measure_distance(n.ravel(), o.ravel())
                    if d > max_d:
                        max_d = d
                        cx, cy = measure_xy_distance(o.ravel(), n.ravel())
            if fi_local < seg_len:
                sampled_cam[fi_local] = (
                    [cx, cy] if max_d > cam_est.minimum_distance else [0.0, 0.0]
                )
                if max_d > cam_est.minimum_distance:
                    old_pts = cv2.goodFeaturesToTrack(gray, **cam_est.features)
            old_gray = gray.copy()
        flow_state["old_gray"] = old_gray
        flow_state["old_pts"]  = old_pts

        # ── Keypoint detection ──────────────────────────────────────────
        pan_thresh_sq = kpt_det._PAN_TRIGGER_PX ** 2
        kpt_local_set = {j for j in range(len(chunk))
                         if (local_start + j) % KEYPOINT_STRIDE == 0}
        # Pan-trigger augmentation (parity with merged pipeline)
        for j in range(len(chunk)):
            fi_local = local_start + j
            mv = sampled_cam.get(fi_local)
            if mv and (mv[0] * mv[0] + mv[1] * mv[1]) > pan_thresh_sq:
                kpt_local_set.add(j)

        kpt_local = sorted(kpt_local_set)
        if kpt_local:
            kpt_frames = [chunk[j] for j in kpt_local]
            for i in range(0, len(kpt_frames), batch_size):
                batch_l = kpt_local[i:i + batch_size]
                kpt_results = kpt_det.model.predict(
                    [chunk[j] for j in batch_l],
                    conf=0.1, verbose=False, half=True, imgsz=640,
                )
                for j, kres in zip(batch_l, kpt_results):
                    fi_local = local_start + j
                    if fi_local >= seg_len:
                        continue
                    kps = {}
                    if kres.keypoints is not None and kres.keypoints.xy.shape[1] > 0:
                        xy = kres.keypoints.xy[0].cpu().numpy()
                        confs = (kres.keypoints.conf[0].cpu().numpy()
                                 if kres.keypoints.conf is not None
                                 else np.ones(len(xy)))
                        for kid, (x, y) in enumerate(xy):
                            if confs[kid] > 0.65 and (x != 0 or y != 0):
                                kps[kid] = [float(x), float(y)]
                    sampled_kpts[fi_local] = kps

    # Post-process tracks within segment (interpolate player tracks)
    tracker._interpolate_tracks(raw_tracks, seg_len)

    # Smooth camera movement timeline (same as legacy path)
    df = pd.DataFrame(index=range(seg_len), columns=["x", "y"], dtype=float)
    for idx, mv in sampled_cam.items():
        if idx < seg_len:
            df.loc[idx] = mv
    df = df.interpolate(method="linear").bfill().ffill()
    df["x"] = df["x"].rolling(5, min_periods=1, center=True).mean()
    df["y"] = df["y"].rolling(5, min_periods=1, center=True).mean()
    cam_mov = df.values.tolist()

    # Fill keypoints to full segment length
    kps_full = _linear_fill_keypoints(sampled_kpts, seg_len)

    return raw_tracks, cam_mov, kps_full, start_frame, end_frame
