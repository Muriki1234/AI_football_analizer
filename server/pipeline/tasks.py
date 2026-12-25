"""
tasks.py - 所有后台任务实现（Flask 线程版）

任务分三层：
  1. run_samurai_tracking  → SAMURAI 追踪
  2. run_global_analysis   → YOLO + 摄像机补偿 + 速度 + 队伍
  3. 按需任务（用户点什么生什么）：
       run_heatmap          → 热力图 PNG
       run_speed_chart      → 速度/距离图表 PNG
       run_possession_stats → 控球率饼图 PNG + JSON
       run_minimap_replay   → 小地图轨迹回放 MP4
       run_sprint_analysis  → 冲刺爆发统计 PNG + JSON
       run_defensive_line   → 防线渗透统计 PNG + JSON
"""

# Standard imports
from __future__ import annotations
import os
import sys
import subprocess
import pickle
import threading
import traceback
import json
import shutil
import logging
from collections import OrderedDict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

def _safe_json_default(obj: Any) -> Any:
    """Safe fallback serializer for numpy and non-standard JSON types."""
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    return str(obj)

# Try-wrapped heavy imports
try:
    import numpy as np
except ImportError:
    np = None

try:
    import cv2
except ImportError:
    cv2 = None

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    plt = sns = None

from .session_manager import SessionManager
from .observed_control import estimate_team_control
from .assistant_official import excluded_controllers, screen_assistant_officials
from .analysis_core import (
    Tracker,
    CameraMovementEstimator,
    SceneChangeDetector,
    stream_video_chunks,
    read_frames_at_indices,
    read_video,
    _check_memory_and_gc,
    make_pitch_background,
    KeypointDetector,
    ViewTransformer,
    AccurateSpeedEstimator,
    TeamAssigner,
    YOLO_DETECTION_STRIDE,
    save_video,
    bgr_to_hex,
    render_minimap_frame,
    measure_distance,
    run_segment_detection,
)
from .camera_motion_ransac import RobustCameraMovementEstimator

try:
    from sports.annotators.soccer import draw_pitch, draw_points_on_pitch
    from sports.configs.soccer import SoccerPitchConfiguration
    import supervision as sv
    HAS_SPORTS = True
except ImportError:
    HAS_SPORTS = False

# server/pipeline/tasks.py → parents[2] is the repo root.
# Env vars YOLO_MODEL_PATH / KEYPOINT_MODEL_PATH are set by
# server.models.weights.ensure_weights() at startup, so REPO_ROOT is only hit
# when running the pipeline outside the FastAPI server (ad-hoc scripts, tests).
REPO_ROOT = Path(__file__).resolve().parents[2]


def _resolve_model_path(env_var: str, preferred_name: str) -> str:
    """Resolve a weight file path lazily — re-read env var EVERY call so we
    pick up paths set by ensure_weights() during lifespan startup. Module-level
    capture would freeze the value before weights are downloaded and break
    every YOLO load downstream."""
    configured = os.environ.get(env_var)
    if configured:
        return configured

    # Prefer the workspace weights dir used by the server; fall back to repo root
    # for legacy local-dev layouts.
    workspace_weights = Path("/workspace/weights") / preferred_name
    if workspace_weights.exists():
        return str(workspace_weights)
    return str(REPO_ROOT / preferred_name)


def _require_file(path: str, label: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{label} not found: {path}")


# ── 模型路径：必须 lazy 解析 ─────────────────────────────────────────────────
# 不要在 module import 时缓存：FastAPI lifespan 启动顺序是
#   1) import server.main → import routes → import pipeline.tasks
#   2) lifespan 运行 ensure_weights() 才设 YOLO_MODEL_PATH 等 env var
# 如果在 import 时就把 MODEL_PATH 算出来，env var 还是空的 → 拿到 /app/soccana_best.pt
# (不存在) → 单帧检测、全局分析全部 FileNotFoundError。这是 RunPod 部署后所有
# YOLO 推理失败的根本原因。
def get_yolo_model_path() -> str:
    return _resolve_model_path("YOLO_MODEL_PATH", "soccana_best.pt")


def get_keypoint_model_path() -> str:
    return _resolve_model_path("KEYPOINT_MODEL_PATH", "soccana_kpts_best.pt")


def get_samurai_script() -> str:
    return os.environ.get("SAMURAI_SCRIPT", "/app/samurai/scripts/demo.py")


# SAMURAI 插值：缺口 ≤ 30 帧线性插，超过则保留 NaN 由下游跳过
MAX_INTERP_GAP_FRAMES = 30


@contextmanager
def _video_capture(path: str):
    """cv2.VideoCapture 上下文管理器，保证异常也释放句柄"""
    cap = cv2.VideoCapture(path)
    try:
        yield cap
    finally:
        cap.release()


def _atomic_pickle_dump(obj, target_path: Path) -> None:
    """原子写 pickle：先写 .tmp → fsync → os.replace。
    顺手把同路径的 in-memory cache 清掉 —— 否则 re-analyze 重写了 pickle，
    但 _TRACKS_CACHE 里还是旧对象，下游 feature 任务读到 stale tracks。
    """
    target_path = Path(target_path)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    print(f"[INFO] Writing pickle to {target_path} (tmp: {tmp_path})")
    with open(tmp_path, "wb") as f:
        pickle.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target_path)
    # Invalidate in-memory cache for this path (no-op if not cached yet)
    try:
        with _TRACKS_CACHE_LOCK:
            _TRACKS_CACHE.pop(str(target_path), None)
    except NameError:
        # _TRACKS_CACHE defined later in module; first call during import-time
        # benchmark setup may hit this — safe to skip, nothing is cached yet.
        pass
    try:
        size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"[INFO] Pickle write complete: {target_path.name} ({size_mb:.1f} MB)")
    except Exception:
        print(f"[INFO] Pickle write complete: {target_path.name}")


def _probe_fps(path: str):
    """用 ffprobe 获取 fps（VideoCapture 返回 0 时的 fallback）"""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "0", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate",
             "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=10
        ).stdout.strip()
        if "/" in out:
            num, den = out.split("/")
            den_f = float(den)
            return float(num) / den_f if den_f else None
    except Exception:
        return None
    return None

import math

def _probe_total_frames(path: str, fps: float) -> int:
    """Use ffprobe to get total frames (much more reliable than cv2 for VFR/broken mp4s)."""
    try:
        # Try to get nb_frames from video stream
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=5
        ).stdout.strip()
        if out and out.isdigit():
            return int(out)
    except Exception:
        pass

    try:
        # Fallback to duration * fps
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", path],
            capture_output=True, text=True, timeout=5
        ).stdout.strip()
        if out and out != 'N/A':
            return math.ceil(float(out) * fps)
    except Exception:
        pass
    return 0

# ═══════════════════════════════════════════════════════════════════════
# 阶段 0：首帧球员检测（轻量同步任务，给前端选择球员用）
# ═══════════════════════════════════════════════════════════════════════

_cached_yolo_model = None

def _get_yolo_model():
    """Return a cached YOLO instance — loads once, reused across all calls.

    Resolves the weight path *now* (not at module import) so ensure_weights()
    has time to set YOLO_MODEL_PATH during lifespan startup. Without this the
    cache key would be the wrong /app fallback even after weights download."""
    global _cached_yolo_model
    if _cached_yolo_model is None:
        from ultralytics import YOLO as _YOLO
        path = get_yolo_model_path()
        _require_file(path, "YOLO model")
        _cached_yolo_model = _YOLO(path)
    return _cached_yolo_model


def detect_frame_players(session_id: str, session: dict, frame_idx: int,
                         sm: SessionManager) -> dict:
    """
    在指定帧上运行 YOLO，返回球员 bbox 列表 + 标注后的帧图。

    Returns:
        {
          "players": [{"id": 1, "bbox": [x1,y1,x2,y2]}, ...],
          "annotated_frame_path": "annotated_frame_<frame>_<request>.jpg",
          "image_dimensions": {"width": W, "height": H},
        }
    """
    from ultralytics import YOLO

    video_path = session.get("video_path")
    if not video_path or not os.path.exists(video_path):
        raise FileNotFoundError(f"Session {session_id} has no video")

    cap = cv2.VideoCapture(video_path)
    try:
        if frame_idx > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Failed to read frame {frame_idx} from {video_path}")
    finally:
        cap.release()

    h, w = frame.shape[:2]
    model = _get_yolo_model()
    try:
        import torch as _torch
        _use_cuda_df = _torch.cuda.is_available()
    except Exception:
        _use_cuda_df = False
    _df_imgsz = int(os.environ.get("DETECT_FRAME_IMGSZ", "1920" if _use_cuda_df else "1280"))
    results = model.predict([frame], conf=0.25, iou=0.45, imgsz=_df_imgsz, verbose=False)[0]

    # YOLO returns class names dict; pick the player & referee class ids
    class_names = model.names
    player_class_id = None
    referee_class_id = None
    for cid, name in class_names.items():
        n = name.lower()
        if "player" in n or "person" in n:
            player_class_id = cid
        elif "referee" in n or "ref" == n:
            referee_class_id = cid
    if player_class_id is None:
        player_class_id = 0

    players = []
    annotated = frame.copy()
    if results.boxes is not None and len(results.boxes) > 0:
        boxes_xyxy = results.boxes.xyxy.cpu().numpy()
        cls_ids = results.boxes.cls.cpu().numpy().astype(int)
        confs = results.boxes.conf.cpu().numpy()
        # Map YOLO classes: goalkeeper → player
        for k, cid in enumerate(cls_ids):
            if "goalkeeper" in class_names[int(cid)].lower():
                cls_ids[k] = player_class_id

        # Collect confident referee boxes to suppress duplicate player boxes on referees
        ref_boxes = []
        if referee_class_id is not None:
            for k, cid in enumerate(cls_ids):
                if int(cid) == referee_class_id and float(confs[k]) >= 0.35:
                    ref_boxes.append((boxes_xyxy[k], float(confs[k])))

        def _overlaps_referee(box, confidence):
            if not ref_boxes:
                return False
            x1, y1, x2, y2 = box
            area_a = max(1e-6, (x2 - x1) * (y2 - y1))
            for (rx1, ry1, rx2, ry2), ref_conf in ref_boxes:
                if ref_conf < confidence:
                    continue
                ix1, iy1 = max(x1, rx1), max(y1, ry1)
                ix2, iy2 = min(x2, rx2), min(y2, ry2)
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                if inter <= 0.0:
                    continue
                area_b = max(1e-6, (rx2 - rx1) * (ry2 - ry1))
                if inter / (area_a + area_b - inter) >= 0.55:
                    return True
            return False

        # Sort by confidence descending so the best players come first
        order = np.argsort(-confs)
        player_no = 0
        for k in order:
            if int(cls_ids[k]) != player_class_id:
                continue
            if _overlaps_referee(boxes_xyxy[k], float(confs[k])):
                continue
            player_no += 1
            x1, y1, x2, y2 = boxes_xyxy[k].tolist()
            players.append({
                "id": player_no,
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "confidence": float(confs[k]),
                "name": f"Player {player_no}",
                "number": "?",
                "avatar": "👤",
            })
            # Draw box on annotated frame
            cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)),
                          (0, 215, 255), 2)
            cv2.putText(annotated, f"#{player_no}", (int(x1), max(int(y1) - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 215, 255), 2)

    out_dir = sm.session_output_dir(session_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Parallel segment scans and retries must never overwrite each other.
    from uuid import uuid4
    rel_path = f"annotated_frame_{frame_idx}_{uuid4().hex}.jpg"
    cv2.imwrite(str(out_dir / rel_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 88])

    return {
        "players": players,
        "annotated_frame_path": rel_path,
        "image_dimensions": {"width": int(w), "height": int(h)},
    }


# ═══════════════════════════════════════════════════════════════════════
# 阶段 1：SAMURAI 追踪
# ═══════════════════════════════════════════════════════════════════════

def _run_samurai_segment(seg_idx: int, session_id: str, output_dir: Path,
                          video_path: str, segment: dict,
                          orig_w: int, orig_h: int, total_orig_frames: int,
                          resize_factor: float, skip_step: int,
                          samurai_script: str, sam2_model_path: str,
                          samurai_root: str, kill_event=None) -> dict:
    """
    Run SAMURAI on ONE segment as a subprocess. Designed to be called from a
    thread pool so multiple segments can run concurrently — each subprocess
    has its own CUDA context but they share the GPU happily up to 4× on a
    16 GB+ card (SAM2 base_plus ≈ 500 MB GPU each).

    Returns {"start": int, "end": int, "sparse_bboxes": {orig_fid: [x,y,w,h]}}.
    Raises RuntimeError on failure so the orchestrator can decide whether to
    fail the whole job or just skip that segment.
    """
    start_frame = int(segment["start_frame"])
    end_frame   = int(segment["end_frame"])
    bbox        = segment["bbox"]

    new_w = int(orig_w * resize_factor)
    new_h = int(orig_h * resize_factor)

    # Per-segment frame extraction dir + bbox seed file
    # Use /dev/shm (Linux RAM disk) if available to avoid container overlayfs / network disk I/O
    shm_base = Path("/dev/shm")
    if shm_base.exists() and os.access(shm_base, os.W_OK):
        frames_dir = shm_base / f"samurai_{session_id}_{seg_idx}"
    else:
        frames_dir = output_dir / f"samurai_frames_{seg_idx}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    init_txt = output_dir / f"input_bbox_{seg_idx}.txt"
    output_video = output_dir / f"samurai_temp_{seg_idx}.mp4"
    output_txt = output_dir / f"samurai_temp_{seg_idx}_bboxes.txt"

    # Extract this segment's frames at stride. Use ffmpeg between(n,a,b)
    # so we don't decode frames outside the segment range.
    vf = (
        f"select='gte(n\\,{start_frame})*lte(n\\,{end_frame - 1})"
        f"*not(mod(n-{start_frame}\\,{skip_step}))',"
        f"scale={new_w}:{new_h}"
    )
    cmd_ext = [
        "ffmpeg", "-i", video_path, "-y",
        "-vf", vf, "-vsync", "0", "-q:v", "2",
        str(frames_dir / "%05d.jpg"),
    ]
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        f"{samurai_root}:{samurai_root}/sam2:" + env.get("PYTHONPATH", "")
    )
    env["HYDRA_FULL_ERROR"] = "1"
    
    def _run_proc(cmd_args, timeout_sec, timeout_msg, cwd=None):
        import time
        proc = subprocess.Popen(
            cmd_args, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env=env, cwd=cwd
        )
        start_time = time.time()
        out_data, err_data = "", ""
        while True:
            if kill_event and kill_event.is_set():
                proc.kill()
                proc.wait()
                raise RuntimeError(f"[seg {seg_idx}] Aborted by kill event")
            if time.time() - start_time > timeout_sec:
                proc.kill()
                proc.wait()
                raise RuntimeError(timeout_msg)
            try:
                out_chunk, err_chunk = proc.communicate(timeout=1.0)
                if out_chunk: out_data += out_chunk
                if err_chunk: err_data += err_chunk
                break # Process finished
            except subprocess.TimeoutExpired:
                continue # Process still running, loop again

        return proc.returncode, out_data, err_data

    try:
        retcode, out, err = _run_proc(
            cmd_ext, 180.0,
            f"[seg {seg_idx}] ffmpeg extract timed out after 180s"
        )
        if retcode != 0:
            raise RuntimeError(
                f"[seg {seg_idx}] ffmpeg extract failed: {err[-1000:]}"
            )

        if not list(frames_dir.glob("*.jpg")):
            raise RuntimeError(f"[seg {seg_idx}] no frames extracted")

        # Write seed bbox (scaled to resize_factor; clamped to new dims)
        bx = max(0.0, min(bbox["x"] * resize_factor, new_w - 2.0))
        by = max(0.0, min(bbox["y"] * resize_factor, new_h - 2.0))
        bw = max(1.0, min(bbox["w"] * resize_factor, new_w - bx))
        bh = max(1.0, min(bbox["h"] * resize_factor, new_h - by))
        if bw < 8 or bh < 8:
            raise ValueError(
                f"[seg {seg_idx}] bbox too small after scaling: {bw:.1f}x{bh:.1f}"
            )
        with open(init_txt, "w") as f:
            f.write(f"{bx},{by},{bw},{bh}\n")

        # Spawn SAMURAI subprocess
        cmd = [
            "python", samurai_script,
            "--video_path", str(frames_dir),
            "--txt_path", str(init_txt),
            "--video_output_path", str(output_video),
            "--model_path", sam2_model_path,
        ]

        # subprocess 超时：基于 segment 长度估算，最少 10 分钟。SAMURAI ≈ 0.5×
        # 视频时长，给 5× 余量。timeout=None 之前能让一个挂死的子进程吃掉整个
        # Serverless worker 时窗 + GPU 显存。
        _seg_sec = max(1.0, (end_frame - start_frame) / 25.0)
        _samurai_timeout = max(600.0, _seg_sec * 5.0)
        
        retcode, out, err = _run_proc(
            cmd, _samurai_timeout,
            f"[seg {seg_idx}] SAMURAI timed out after {_samurai_timeout/60:.1f} min "
            f"(segment {start_frame}..{end_frame})",
            cwd=samurai_root
        )
        if retcode != 0:
            tail = err[-2000:] if err else ""
            raise RuntimeError(
                f"[seg {seg_idx}] SAMURAI exited {retcode}: {tail}"
            )

        if not output_txt.exists():
            raise FileNotFoundError(
                f"[seg {seg_idx}] SAMURAI produced no bbox output at {output_txt}"
            )

        # Parse + scale back to original coords. Output file format:
        # frame_id, [class], x, y, w, h
        scale_back = 1.0 / resize_factor
        sparse_bboxes: dict[int, list[float]] = {}
        with open(output_txt) as f:
            for line in f:
                parts = line.strip().split(",")
                if len(parts) < 6:
                    continue
                fid = int(parts[0])
                original_fid = start_frame + (fid * skip_step)
                x = float(parts[2]); y = float(parts[3])
                w = float(parts[4]); h = float(parts[5])
                if w > 0 and h > 0 and original_fid < total_orig_frames:
                    sparse_bboxes[original_fid] = [
                        x * scale_back, y * scale_back,
                        w * scale_back, h * scale_back,
                    ]

        return {
            "seg_idx": seg_idx,
            "start": start_frame,
            "end": end_frame,
            "sparse_bboxes": sparse_bboxes,
            "frames_emitted": len(sparse_bboxes),
        }
    finally:
        # Clean up extracted frames immediately to bound disk/RAM usage
        import shutil
        shutil.rmtree(frames_dir, ignore_errors=True)
        # Clean up per-segment temporary artifacts
        for _tmp in (init_txt, output_video, output_txt):
            try:
                if _tmp.exists():
                    _tmp.unlink()
            except Exception:
                pass


# ── Parallel YOLO detection workers ─────────────────────────────────────────
# Module-level so they are picklable for ProcessPoolExecutor(mp_context='spawn').

def _yolo_parallel_worker(args: dict) -> str:
    """
    Subprocess worker: run detection on one video segment, write partial
    tracks to a pkl file, return its path.
    Called via ProcessPoolExecutor(mp_context='spawn').
    """
    import pickle
    from pathlib import Path
    from .analysis_core import (
        run_segment_detection, Tracker, CameraMovementEstimator, ViewTransformer,
    )

    seg_idx    = args["seg_idx"]
    video_path = args["video_path"]
    start      = args["start_frame"]
    end        = args["end_frame"]
    yolo_path  = args["yolo_path"]
    kpt_path   = args["kpt_path"]
    output_dir = Path(args["output_dir"])
    batch_size = args.get("batch_size", 15)

    raw_tracks, cam_mov, kps, seg_start, seg_end = run_segment_detection(
        video_path, start, end, yolo_path, kpt_path, batch_size=batch_size,
    )

    # Post-process (everything except add_speed_and_distance):
    tracker_obj = Tracker(yolo_path)
    tracker_obj.add_position_to_tracks(raw_tracks)
    cam_obj = RobustCameraMovementEstimator.from_video_path(video_path)
    cam_obj.add_adjust_positions_to_tracks(raw_tracks, cam_mov)
    vt = ViewTransformer()
    vt.add_transformed_position_to_tracks(raw_tracks, kps, image_size=args.get("image_size"))

    out_path = output_dir / f"yolo_partial_{seg_idx}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump({
            "seg_idx": seg_idx,
            "start_frame": seg_start,
            "end_frame": seg_end,
            "tracks": raw_tracks,
            "cam_mov": cam_mov,
            "homographies": vt.frame_homographies,
        }, f, protocol=4)

    print(f"[YOLO-PAR] seg {seg_idx} done: frames {seg_start}–{seg_end}, "
          f"pkl={out_path.name}", flush=True)
    return str(out_path)


def _run_yolo_parallel(video_path: str, total_frames: int, n_segs: int,
                        yolo_path: str, kpt_path: str, output_dir: Path,
                        fps: float,
                        progress_callback=None, image_size=None) -> tuple:
    """
    Split video into n_segs equal segments, run YOLO+KPT+flow on each in
    parallel subprocesses (spawn context to avoid CUDA fork issues).
    Returns (merged_tracks, merged_cam_mov, homographies) ready for target projection.
    """
    import multiprocessing as mp
    import pickle
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from .analysis_core import YOLO_BATCH_SIZE

    seg_size = total_frames // n_segs
    # batch_size per subprocess — increase to fully utilize VRAM since we run sequentially
    # and have 24GB available. 11 processes * 16 batch_size = 176 frames per batch across GPU.
    batch_size = max(16, YOLO_BATCH_SIZE // n_segs)
    seg_args = []
    for i in range(n_segs):
        start = i * seg_size
        end   = total_frames if i == n_segs - 1 else (i + 1) * seg_size
        seg_args.append({
            "seg_idx":     i,
            "video_path":  video_path,
            "start_frame": start,
            "end_frame":   end,
            "yolo_path":   yolo_path,
            "kpt_path":    kpt_path,
            "output_dir":  str(output_dir),
            "batch_size":  batch_size,
            "image_size":  image_size,
        })

    print(f"[YOLO-PAR] {n_segs} segments, "
          f"batch_size={batch_size}, "
          f"~{seg_size / max(fps, 1):.0f}s each")

    ctx = mp.get_context("spawn")
    pkl_paths: dict = {}

    with ProcessPoolExecutor(max_workers=n_segs, mp_context=ctx) as pool:
        futures = {pool.submit(_yolo_parallel_worker, a): a["seg_idx"]
                   for a in seg_args}
        done = 0
        for fut in as_completed(futures):
            seg_idx = futures[fut]
            try:
                pkl_paths[seg_idx] = fut.result()
            except Exception as exc:
                raise RuntimeError(
                    f"[YOLO-PAR] segment {seg_idx} failed: {exc}") from exc
            done += 1
            if progress_callback:
                progress_callback(done / n_segs, done * seg_size, total_frames, 0)
            print(f"[YOLO-PAR] {done}/{n_segs} segments done")

    # Merge: concatenate by original frame index
    merged_tracks = {
        "players":  [{} for _ in range(total_frames)],
        "referees": [{} for _ in range(total_frames)],
        "ball":     [{} for _ in range(total_frames)],
    }
    merged_cam_mov = [[0.0, 0.0]] * total_frames
    merged_homographies = [None] * total_frames

    for seg_idx in sorted(pkl_paths):
        pkl_path = pkl_paths[seg_idx]
        with open(pkl_path, "rb") as f:
            data = pickle.load(f)
        start = data["start_frame"]
        seg_tracks = data["tracks"]
        seg_cam    = data["cam_mov"]
        for local_idx, matrix in enumerate(data.get("homographies", [])):
            if start + local_idx < total_frames:
                merged_homographies[start + local_idx] = matrix
        for key in ("players", "referees", "ball"):
            for i, fd in enumerate(seg_tracks[key]):
                if start + i < total_frames:
                    if key == "ball":
                        for ball in fd.values():
                            if ball.get("source_frame") == i:
                                ball["source_frame"] = start + i
                    merged_tracks[key][start + i] = fd
        for i, cm in enumerate(seg_cam):
            if start + i < total_frames:
                merged_cam_mov[start + i] = cm
        try:
            os.remove(pkl_path)
        except OSError:
            pass

    return merged_tracks, merged_cam_mov, merged_homographies


def run_samurai_tracking(session_id: str, session: dict,
                         player_bbox: dict, sm: SessionManager):
    """Thin wrapper kept for the legacy single-bbox call site in
    routes/analysis.py. The real implementation now lives in
    run_samurai_tracking_multi() — this just packs the one bbox
    into a single-element segments list and forwards.

    player_bbox shape: {"x", "y", "w", "h", "frame": int (optional)}
    """
    start_frame = int(player_bbox.get("frame", 0))
    # The multi path uses [start, end) ranges. We default the end to a
    # big sentinel — it gets clamped to total_orig_frames inside multi.
    segments = [{
        "start_frame": start_frame,
        "end_frame":   10 ** 9,  # clamped to video length inside
        "bbox": {
            "x": float(player_bbox["x"]),
            "y": float(player_bbox["y"]),
            "w": float(player_bbox["w"]),
            "h": float(player_bbox["h"]),
        },
    }]
    return run_samurai_tracking_multi(session_id, session, segments, sm)


def run_samurai_tracking_multi(session_id: str, session: dict,
                                segments: list, sm: SessionManager):
    """
    Multi-segment SAMURAI: each segment runs in its own subprocess in parallel.
    The user picks a bbox at the start of each segment, so we can recover from
    ID switches / substitutions / camera cuts cleanly at segment boundaries.

    Args:
        segments: list of {"start_frame": int, "end_frame": int,
                           "bbox": {"x", "y", "w", "h"}}.
                  end_frame is exclusive. Frames not covered by any segment
                  get linearly interpolated from neighboring segments (or
                  dropped if the gap exceeds MAX_INTERP_GAP_FRAMES).
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed
    import pandas as pd   # ← the legacy single-segment fn imports this locally;
                          #   matching that here so the gap-interpolation works.
    try:
        video_path  = session["video_path"]
        output_dir  = sm.session_output_dir(session_id)
        cache_path  = output_dir / "samurai_tracking.pkl"

        if not segments:
            raise ValueError("At least one segment is required")

        sm.update_status(session_id, "tracking", progress=5, stage="samurai_multi_start")

        # Probe video once (cheap)
        if cv2 is None:
            raise ImportError("cv2 is required for frame extraction")
        with _video_capture(video_path) as cap:
            orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            raw_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            cv2_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
        ffprobe_frames = _probe_total_frames(video_path, raw_fps)
        total_orig_frames = max(cv2_frames, ffprobe_frames)
        
        if total_orig_frames <= 0:
            total_orig_frames = 1500

        # Validate + sort segments by start_frame
        segs_sorted = sorted(
            [dict(s) for s in segments], key=lambda s: int(s["start_frame"])
        )
        for s_ in segs_sorted:
            s_["start_frame"] = max(0, int(s_["start_frame"]))
            s_["end_frame"]   = min(total_orig_frames, int(s_["end_frame"]))
        # Drop empty / inverted ranges before dispatch — an empty ffmpeg
        # select=... command silently produces zero frames, which then makes
        # SAMURAI exit with a confusing "no frames" error.
        segs_sorted = [s_ for s_ in segs_sorted
                       if s_["end_frame"] > s_["start_frame"] + 1]
        if not segs_sorted:
            raise ValueError(
                "All segments collapsed after validation. Check start/end "
                "frames against video length."
            )

        # Resolve sam paths + samurai_root once
        samurai_script = get_samurai_script()
        _require_file(samurai_script, "SAMURAI demo script")
        sam2_model_path = os.environ.get(
            "SAM2_MODEL_PATH",
            "/workspace/weights/sam2.1_hiera_base_plus.pt",
        )
        _require_file(sam2_model_path, "SAM2 checkpoint")
        samurai_root = str(Path(samurai_script).resolve().parents[1])

        # SAMURAI internal resize. For 1080p, 0.5x gives 540p which is fine.
        # But if the video is already 720p, 0.5x gives 360p which is too blurry
        # for SAM2 to track small players. So we only resize if > 720p.
        RESIZE_FACTOR = 1.0 if orig_h <= 720 else 0.5
        
        # User explicitly requested to NEVER increase SKIP_STEP because it ruins
        # SAM2's temporal memory accuracy (players move too fast between frames).
        SKIP_STEP = 10

        n_segments = len(segs_sorted)

        # Adaptive parallelism: memory-aware scale with resolution and host RAM.
        # Uses compute_samurai_concurrency_cap to avoid floating point truncation
        # and dynamically scale workers based on host RAM safely.
        from .pipeline_concurrency_scheduler import compute_samurai_concurrency_cap
        MAX_PARALLEL = compute_samurai_concurrency_cap(orig_w, orig_h)
        max_workers  = min(n_segments, MAX_PARALLEL)
        all_segs = list(enumerate(segs_sorted))
        _res_factor = max(1.0, (orig_w * orig_h) / (1920 * 1080))
        if _res_factor > 1.05:
            _queued = max(0, n_segments - max_workers)
            print(f"[SAMURAI-MULTI] ⚠️  HIGH-RES SAFETY NET ACTIVE: "
                  f"res={orig_w}x{orig_h} ({_res_factor:.1f}x baseline), "
                  f"cap={MAX_PARALLEL}. "
                  f"{n_segments} segments: {max_workers} parallel + {_queued} queued",
                  flush=True)
        else:
            print(f"[SAMURAI-MULTI] {n_segments} segments — "
                  f"{max_workers} running in parallel (cap={MAX_PARALLEL}, "
                  f"res={orig_w}x{orig_h})", flush=True)

        def _submit_segment(pool, i, seg):
            return pool.submit(
                _run_samurai_segment,
                i, session_id, output_dir, video_path, seg,
                orig_w, orig_h, total_orig_frames,
                RESIZE_FACTOR, SKIP_STEP,
                samurai_script, sam2_model_path, samurai_root,
                kill_event=session.get("_samurai_kill_event")
            )

        results = []
        done = 0
        seg_attempts: dict[int, int] = {}

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                _submit_segment(pool, i, seg): i
                for i, seg in all_segs
            }
            for i in futures.values():
                seg_attempts[i] = 1
            pending = set(futures.keys())
            import concurrent.futures
            while pending:
                if session.get("_samurai_kill_event") and session["_samurai_kill_event"].is_set():
                    print("[SAMURAI-MULTI] Kill event received, shutting down pool", flush=True)
                    for f in pending:
                        f.cancel()
                    raise RuntimeError("SAMURAI multi-segment aborted by timeout")
                try:
                    for fut in as_completed(pending, timeout=2.0):
                        pending.discard(fut)
                        seg_idx = futures[fut]
                        try:
                            r = fut.result()
                            results.append(r)
                            done += 1
                            pct = 5 + int(80 * done / n_segments)
                            sm.update_status(
                                session_id, "tracking", progress=pct,
                                stage=f"samurai_multi ({done}/{n_segments} segments)"
                            )
                            print(f"[SAMURAI-MULTI] seg {r['seg_idx']} done "
                                  f"({r['frames_emitted']} sparse frames, "
                                  f"range {r['start']}..{r['end']})")
                        except Exception as seg_exc:
                            attempt = seg_attempts[seg_idx]
                            if attempt < 2:
                                seg_attempts[seg_idx] += 1
                                print(f"[SAMURAI-MULTI] seg {seg_idx} attempt "
                                      f"{attempt} failed: {seg_exc} — retrying")
                                retry_seg = next(s for (i, s) in all_segs if i == seg_idx)
                                retry_fut = _submit_segment(pool, seg_idx, retry_seg)
                                futures[retry_fut] = seg_idx
                                pending.add(retry_fut)
                            else:
                                print(f"[SAMURAI-MULTI] seg {seg_idx} failed "
                                      f"after {attempt} attempts: {seg_exc} — "
                                      "interpolation will cover the gap")
                except concurrent.futures.TimeoutError:
                    pass

        if not results:
            raise RuntimeError(
                "All SAMURAI segments failed. Check stderr for details."
            )

        # Merge: union of all segments' sparse bboxes
        sparse_bboxes: dict[int, list[float]] = {}
        for r in results:
            for fid, box in r["sparse_bboxes"].items():
                sparse_bboxes[fid] = box

        if not sparse_bboxes:
            raise RuntimeError("No SAMURAI bboxes produced across all segments")

        # Linear-interpolate gaps (same logic as single-segment path).
        start_index = segs_sorted[0]["start_frame"]
        end_index = max(sparse_bboxes.keys())
        df = pd.DataFrame(
            index=range(start_index, end_index + 1),
            columns=["x", "y", "w", "h"],
        )
        for fid, box in sparse_bboxes.items():
            if fid <= end_index:
                df.loc[fid] = box
        df = df.astype(float).interpolate(
            method="linear",
            limit=MAX_INTERP_GAP_FRAMES,
            limit_direction="both",
        )

        bboxes_dict: dict[int, tuple] = {}
        for fid, row in df.iterrows():
            if pd.isna(row["x"]) or pd.isna(row["y"]):
                continue
            bboxes_dict[fid] = (row["x"], row["y"], row["w"], row["h"])

        _atomic_pickle_dump({"bboxes": bboxes_dict}, cache_path)

        sm.update_status(
            session_id, "tracking_done",
            stage="samurai_done",
            samurai_cache_path=str(cache_path),
            samurai_tracked_frames=len(bboxes_dict),
        )
        print(f"[SAMURAI-MULTI] ✓ merged {len(sparse_bboxes)} sparse → "
              f"{len(bboxes_dict)} interpolated frames")

    except Exception as exc:
        sm.update_status(session_id, "tracking_failed",
                         error=str(exc), stage="samurai_error")
        _log_error("SAMURAI tracking (multi)", session_id, exc)
        raise


# ═══════════════════════════════════════════════════════════════════════
# 阶段 2：全局 YOLO 分析（所有按需功能的数据基础）
# ═══════════════════════════════════════════════════════════════════════

def _stitch_players(tracks, classifier):
    from .tracklet_stitcher import stitch_fragmented_tracklets
    colors = {}
    if classifier is not None:
        colors = {pid: profile.get_aggregate_lab() for pid, profile in classifier.tracklets.items()}
    result = stitch_fragmented_tracklets(tracks, max_gap_frames=45, max_interp_gap=12,
                                         tracklet_lab_colors=colors,
                                         kit_teams=getattr(classifier, "stitch_teams", None))
    if not result["merges_performed"]:
        return
    log.info("Stitched player IDs %s -> %s", result["ids_before"], result["ids_after"])
    if classifier is not None:
        merged = {}
        for pid, profile in classifier.tracklets.items():
            canonical = result["id_mapping"].get(pid, pid)
            if canonical not in merged:
                profile.track_id = canonical
                merged[canonical] = profile
            else:
                for sample in profile.samples:
                    merged[canonical].add_sample(sample)
        classifier.tracklets = merged


def run_global_analysis(session_id: str, session: dict, sm: SessionManager):
    """
    流水线：读取视频 → YOLO检测 → 摄像机补偿 → 关键点/透视变换
            → 速度计算 → 队伍颜色 → 球权检测 → 摘要
    结果缓存为 tracks.pkl，按需任务直接读取，不重复跑 YOLO。
    """
    try:
        import time as _time
        _t_total = _time.perf_counter()
        _bench_log = []
        def _bench(label, t0):
            elapsed = _time.perf_counter() - t0
            _bench_log.append(f"{label:<25}: {elapsed:.1f}s")
            # Also write to file so it's readable from Colab cell
            try:
                log_path = os.path.join(os.path.dirname(__file__), "..", "..", "benchmark.log")
                with open(os.path.abspath(log_path), "a") as _f:
                    _f.write(f"[BENCH] {label:<25}: {elapsed:.1f}s\n")
            except Exception:
                pass
            return elapsed

        video_path   = session["video_path"]
        # samurai_cache_path may not be set yet on the concurrent path
        # (handler pre-writes it but a refresh race could miss it). The
        # deferred-load block below polls for the file with a 10-min cap,
        # so we just need to not crash here.
        samurai_pkl  = session.get("samurai_cache_path")
        output_dir   = sm.session_output_dir(session_id)
        tracks_cache = output_dir / "tracks.pkl"

        # ── 1. 读取视频元数据（不加载帧到内存）────────────────────────
        sm.update_status(session_id, "analyzing", progress=5, stage="loading_video")
        with _video_capture(video_path) as cap_meta:
            raw_fps = cap_meta.get(cv2.CAP_PROP_FPS)
            cv2_total = int(cap_meta.get(cv2.CAP_PROP_FRAME_COUNT))
            _vid_w  = int(cap_meta.get(cv2.CAP_PROP_FRAME_WIDTH))  or 1920
            _vid_h  = int(cap_meta.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
        # FPS fallback：容器/编解码器有时不报 fps（返回 0 或异常值），用 ffprobe 兜底
        if not raw_fps or raw_fps <= 1 or raw_fps > 240:
            raw_fps = _probe_fps(video_path) or 25.0
        fps = float(raw_fps)
        
        ffprobe_total = _probe_total_frames(video_path, fps)
        total = max(cv2_total, ffprobe_total)
        
        if total <= 0:
            total = 1500
        # 把真实 fps / 尺寸写入 session，下游按需任务不再 cap.get(FPS) 重开视频
        sm.update_status(
            session_id, "analyzing", progress=5, stage="loading_video",
            video_fps=fps, video_width=_vid_w, video_height=_vid_h,
        )
        print(f"[INFO] Video: {total} frames @ {fps:.1f}fps, {_vid_w}x{_vid_h}")

        # SAMURAI bboxes only become a hard dependency at _compute_player_summary
        # (end of pipeline). To allow run_samurai_tracking_multi to run in
        # parallel with this analysis, we defer the load until step 8 below.
        # If samurai_pkl isn't ready by then, we poll briefly and continue.
        tracked_bboxes: dict = {}
        if samurai_pkl and Path(samurai_pkl).exists():
            with open(samurai_pkl, "rb") as f:
                samurai_data = pickle.load(f)
            tracked_bboxes = samurai_data["bboxes"]
            tb_keys = sorted(tracked_bboxes.keys())
            print(f"[INFO] SAMURAI bboxes (preloaded): {len(tracked_bboxes)} frames, "
                  f"range [{tb_keys[0] if tb_keys else 'N/A'} – "
                  f"{tb_keys[-1] if tb_keys else 'N/A'}]")
        else:
            print(f"[INFO] SAMURAI cache not ready yet — will load before summary")

        # ── 2-4. 检测 + 光流 + 关键点（一律流式，避免 18 GB 全帧 read_video()）────
        # 之前 ≤3000 帧走 read_video() 一次性加载所有帧，3000×1080p×3 ≈ 18 GB RAM，
        # 在 RunPod 上必爆 OOM。流式路径单 chunk = 500 帧 × 6MB ≈ 3GB，长短视频
        # 都用同一条路径，行为一致、不会 OOM。
        sm.update_status(session_id, "analyzing", progress=10, stage="yolo_detection")
        yolo_path = get_yolo_model_path()
        kpt_path  = get_keypoint_model_path()
        _require_file(yolo_path, "YOLO model")
        _require_file(kpt_path, "Keypoint model")
        if not HAS_SPORTS:
            raise ImportError("sports library is required for keypoint and minimap analysis")
        tracker = Tracker(yolo_path)

        team_init_start = max(0, int(total * 0.05))
        team_init_end = min(total - 1, int(total * 0.95))
        team_init_indices = (
            np.linspace(team_init_start, team_init_end, 8, dtype=int).tolist()
            if total > 0 else []
        )
        team_vote_step = max(1, total // 20)
        team_vote_indices = list(range(0, total, team_vote_step))
        team_sample_indices = sorted(set(team_init_indices + team_vote_indices))
        team_sample_frames = {}

        print(f"[INFO] Streaming pipeline ({total} frames) — RAM-bounded mode")
        _t = _time.perf_counter()

        # 进度回调：合并 pass 占 10%→55%（45 个百分点，因为现在涵盖 YOLO+光流+关键点）
        _merge_p0, _merge_range = 10, 45

        def _merge_progress(ratio, frames_done, frames_total, eta_sec):
            pct = int(_merge_p0 + ratio * _merge_range)
            eta_str = (f"{int(eta_sec // 60)}m{int(eta_sec % 60):02d}s"
                       if eta_sec > 0 else "?")
            sm.update_status(
                session_id, "analyzing", progress=pct,
                stage=f"streaming_analysis ({frames_done}/{frames_total} frames, ETA {eta_str})"
            )

        # ── Parallel YOLO across N segments ─────────────────────────────
        # Adaptive: scale segment count with video resolution.
        # Baseline: 1080p → 4 parallel YOLO subprocesses.
        # Each subprocess loads YOLO model + frames at full res into RAM.
        # At 2880×1800 (~2.5× 1080p), 4 procs + 8 SAMURAI procs OOM
        # the 46GB RunPod worker. Scale YOLO segs down proportionally.
        _BASELINE_PX = 1920 * 1080
        _yolo_res_factor = max(1.0, (_vid_w * _vid_h) / _BASELINE_PX)
        # Disable multi-process YOLO-PAR by default. 11 PyTorch processes on a single GPU
        # without MPS causes severe CUDA context contention, 100% CPU bottleneck from
        # 11 concurrent cv2 video decoders, and terrible performance (5fps total).
        # We rely on the `run_merged_streaming_pipeline` (single process, CUDA streams)
        # which is vastly faster and uses the GPU efficiently.
        _base_segs = 0
        _default_segs = max(1, int(_base_segs / (_yolo_res_factor ** 0.5)))
        n_yolo_segs = int(os.environ.get("PARALLEL_YOLO_SEGS", str(_default_segs)))
        if _yolo_res_factor > 1.05:
            print(f"[YOLO-PAR] ⚠️  HIGH-RES SAFETY NET: res={_vid_w}x{_vid_h} "
                  f"({_yolo_res_factor:.1f}x baseline), segs reduced {_base_segs}→{n_yolo_segs}",
                  flush=True)
        else:
            print(f"[YOLO-PAR] res={_vid_w}x{_vid_h}, segs={n_yolo_segs}", flush=True)
        target_homographies = [None] * total
        parallel_ok = False
        if n_yolo_segs > 1:
            print(f"[INFO] Parallel YOLO: {n_yolo_segs} segments")
            sm.update_status(session_id, "analyzing", progress=12,
                             stage=f"parallel_yolo ({n_yolo_segs} segments)")
            try:
                tracks, cam_mov, target_homographies = _run_yolo_parallel(
                    video_path, total, n_yolo_segs,
                    yolo_path, kpt_path, output_dir, fps,
                    progress_callback=_merge_progress, image_size=(_vid_w, _vid_h),
                )
                # Segments already resolved their own ball tracks before projection.
                # Do not smooth again or connect independent segment endpoints.
                # 2D position interpolation across segment boundaries
                vt_main = ViewTransformer()
                vt_main.interpolate_2d_positions(tracks)
                # Capture team-sample frames from merged tracks for team-color init
                if team_sample_indices:
                    missing = [i for i in team_sample_indices
                               if i not in team_sample_frames]
                    if missing:
                        team_sample_frames.update(
                            read_frames_at_indices(video_path, missing))
                _bench("parallel_yolo", _t)
                print(f"[INFO] Parallel YOLO done. "
                      f"Captured {len(team_sample_frames)}/{len(team_sample_indices)} "
                      "team sample frames")
                parallel_ok = True
            except Exception as par_exc:
                # 注意：不要在这里 `import sys` —— Python 会把 sys 标成
                # run_global_analysis 的局部变量，连带嵌套的 _capture_exc
                # 闭包都拿不到 sys，触发 NameError 并吞掉真正的异常。
                # 模块顶部已经 import sys 了，直接用即可。
                print(f"[YOLO-PAR] parallel pipeline crashed: {par_exc!r}", flush=True)
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                print("[YOLO-PAR] falling back to merged/legacy path", flush=True)
                team_sample_frames.clear()
                _t = _time.perf_counter()

        # Merged streaming pipeline: 1 video read instead of 3, CUDA streams
        # parallelize YOLO/keypoint, optical flow runs concurrently on CPU.
        # Set MERGED_STREAMING=0 to fall back to the legacy 3-pass path if a
        # regression turns up.
        use_merged = os.environ.get("MERGED_STREAMING", "1") != "0"

        # Optical flow is disabled by default (ENABLE_OPTICAL_FLOW=0) to save CPU and avoid noisy shifts.
        # Keypoint homography already completely handles perspective and camera movement.
        enable_opt_flow = os.environ.get("ENABLE_OPTICAL_FLOW", "0") == "1"

        # Online per-tracklet Lab torso color collector (zero extra video decode,
        # gives near-100% tracklet team coverage and guides tracklet Re-ID stitching).
        _live_color_clf = None
        try:
            from .tracklet_perceptual_team_classifier import TrackletPerceptualTeamClassifier
            _live_color_clf = TrackletPerceptualTeamClassifier()
        except Exception:
            _live_color_clf = None

        # Merged path may fail (e.g. ultralytics+CUDA-streams compat). On any
        # exception, log the traceback so we can debug, then fall back to the
        # legacy 3-pass path so the user's analysis still completes.
        merged_ok = False
        if not parallel_ok and use_merged:
            from .analysis_core import run_merged_streaming_pipeline
            try:
                kp = KeypointDetector(kpt_path)
                cam = RobustCameraMovementEstimator.from_video_path(video_path) if enable_opt_flow else None

                tracks, cam_mov, kps = run_merged_streaming_pipeline(
                    video_path, total,
                    tracker=tracker, kpt_detector=kp, cam_estimator=cam,
                    progress_callback=_merge_progress,
                    sample_frame_indices=team_sample_indices,
                    sampled_frames_out=team_sample_frames,
                    tracklet_color_collector=_live_color_clf,
                )
                _stitch_players(tracks, _live_color_clf)
                tracker.add_position_to_tracks(tracks)
                if cam and enable_opt_flow:
                    cam.add_adjust_positions_to_tracks(tracks, cam_mov)
                vt = ViewTransformer()
                vt.add_transformed_position_to_tracks(tracks, kps, image_size=(_vid_w, _vid_h))
                target_homographies = vt.frame_homographies
                vt.interpolate_2d_positions(tracks)
                _bench("merged_streaming", _t)
                print(f"[INFO] Captured {len(team_sample_frames)}/{len(team_sample_indices)} "
                      "team sample frames during merged pipeline")
                merged_ok = True
            except Exception as merged_exc:
                # 同上：不要 `import sys`，用模块顶部的 import。
                print(f"[MERGED] pipeline crashed: {merged_exc!r}", flush=True)
                traceback.print_exc(file=sys.stderr)
                sys.stderr.flush()
                print("[MERGED] falling back to legacy 3-pass path", flush=True)
                # Reset team-color sample dict — the merged path may have
                # partially filled it before crashing
                team_sample_frames.clear()
                if _live_color_clf is not None:
                    _live_color_clf.tracklets.clear()
                tracker = Tracker(yolo_path)
                _t = _time.perf_counter()

        if not parallel_ok and (not use_merged or not merged_ok):
            reason = "MERGED_STREAMING=0" if not use_merged else "merged path failed"
            print(f"[INFO] Using legacy 3-pass pipeline ({reason})")
            tracks = tracker.get_object_tracks_streamed(
                video_path, total, progress_callback=_merge_progress,
                sample_frame_indices=team_sample_indices,
                sampled_frames_out=team_sample_frames,
                tracklet_color_collector=_live_color_clf)
            _stitch_players(tracks, _live_color_clf)
            tracker.add_position_to_tracks(tracks)
            _bench("yolo_detection", _t)
            print(f"[INFO] Captured {len(team_sample_frames)}/{len(team_sample_indices)} "
                  "team sample frames during YOLO")
            _check_memory_and_gc()

            sm.update_status(session_id, "analyzing", progress=35, stage="camera_motion")
            _t = _time.perf_counter()
            if enable_opt_flow:
                cam     = RobustCameraMovementEstimator.from_video_path(video_path)
                cam_mov = cam.get_camera_movement_streamed(video_path, total)
                cam.add_adjust_positions_to_tracks(tracks, cam_mov)
            else:
                cam_mov = [[0.0, 0.0]] * total
            _bench("camera_motion", _t)
            _check_memory_and_gc()

            sm.update_status(session_id, "analyzing", progress=50, stage="keypoint_detection")
            _t = _time.perf_counter()
            kp  = KeypointDetector(kpt_path)
            vt  = ViewTransformer()
            kps = kp.predict_streamed(video_path, total, cam_movement=cam_mov)
            vt.add_transformed_position_to_tracks(tracks, kps, image_size=(_vid_w, _vid_h))
            target_homographies = vt.frame_homographies
            vt.interpolate_2d_positions(tracks)
            _bench("keypoint_detection", _t)
        _check_memory_and_gc()

        # ── 4.5 手动全景球场标定（8-10 FIFA 点）优先写入全局 2D 坐标与单应矩阵 ──
        # 当用户完成了手动全景标定时，直接把标定的 FIFA 105×68m 坐标投影到全员、足球和
        # target_homographies，驱动跑动距离、冲刺速度、传球网络、热图和小地图。
        _prepared_pan = session.get("_prepared_panorama")
        if _prepared_pan and isinstance(_prepared_pan, dict) and _prepared_pan.get("fit"):
            try:
                from .field_panorama import apply_prepared_panorama_calibration
                _t_pan = _time.perf_counter()
                _pan_cal = apply_prepared_panorama_calibration(
                    video_path, tracks, _prepared_pan, stride=3, max_stale_frames=3,
                )
                if _pan_cal.get("applied"):
                    # Preserve automatic coverage only when both coordinate systems agree.
                    from .field_panorama import merge_pitch_homographies
                    target_homographies = merge_pitch_homographies(
                        _pan_cal["frame_homographies"], target_homographies, tracks["players"])
                    # Keep raw detections in the audit, not spectators in team voting or statistics.
                    for frame_players in tracks["players"]:
                        for pid in list(frame_players):
                            if frame_players[pid].get("panorama_outside"):
                                del frame_players[pid]
                    ViewTransformer().interpolate_2d_positions(tracks)
                    print(
                        f"[PANORAMA_CAL] Applied manual FIFA calibration to all tracks & target_homographies: "
                        f"{_pan_cal['registered_samples']} keyframes registered, "
                        f"{_pan_cal['covered_frames']}/{total} frames covered "
                        f"({_pan_cal['coverage'] * 100:.1f}%) in {_time.perf_counter() - _t_pan:.2f}s"
                    )
                else:
                    print(
                        f"[PANORAMA_CAL] Registration coverage too low "
                        f"({_pan_cal.get('coverage', 0.0) * 100:.1f}%), keeping auto keypoints/metrology"
                    )
            except Exception as _pan_err:
                print(f"[PANORAMA_CAL] Failed to apply manual panorama calibration (non-fatal): {_pan_err}")

        # ── 5-7. 三路并行：速度计算 / 队伍颜色+投票 / 场景分割 ──────────
        # YOLO 结束后 GPU 已释放（SAMURAI 仍在后台跑），三个任务互不依赖：
        #   Thread A — 速度/距离（CPU，读 position_transformed，写 speed/distance）
        #   Thread B — 队伍颜色初始化 + 多帧投票（CPU，读 bbox+sample_frames）
        #   Thread C — 场景分割（CPU，读 tracks player 数 或 user_periods）
        # 三路 join 后再做球权检测（需要 B 的 player_final_team），避免写冲突。

        _speed_exc:  list = [None]
        _team_exc:   list = [None]
        _scene_exc:  list = [None]
        _team_result: dict = {}   # team_assigner, team_color_initialized, player_final_team
        _scene_result: dict = {}  # segments

        # 进度条单调推进：主线程在 fan-out 前后各设一次 progress，
        # 子线程只更新 stage（文本标签），避免多线程争抢导致进度倒退。
        sm.update_status(session_id, "analyzing", progress=70,
                         stage="parallel_post_yolo (speed + team + scene)")

        def _capture_exc(slot: list):
            """Print traceback in the crashing thread, then store exc for main."""
            slot[0] = sys.exc_info()[1]
            traceback.print_exc()

        # ── Thread A: 速度 & 距离 (Robust Kinematics & Savitzky-Golay Filter) ──
        def _thread_speed():
            try:
                sm.update_status(session_id, "analyzing",
                                 stage="speed_calculation")
                _t = _time.perf_counter()
                from .speed_kinematics_filter import RobustKinematicSpeedEstimator
                speed_est = RobustKinematicSpeedEstimator(fps=fps)
                speed_est.add_speed_and_distance_to_tracks(tracks)
                _bench("speed_calculation", _t)
            except Exception:
                _capture_exc(_speed_exc)

        # ── Thread B: 队伍颜色初始化 + 多帧投票 ──────────────────────
        def _thread_team():
            try:
                from collections import Counter as _Counter
                sm.update_status(session_id, "analyzing",
                                 stage="team_assignment")
                _ta = TeamAssigner()

                sm.update_status(session_id, "analyzing",
                                 stage="team_color_init")
                _t = _time.perf_counter()
                _init_colors = _ta.assign_team_color_from_frame_dict(
                    team_sample_frames, tracks["players"], team_init_indices)
                if _ta.kmeans is None:
                    print("[WARN] Missing streamed team samples; falling back to video seek")
                    _ta.assign_team_color_from_video(video_path, tracks["players"], n_samples=8)
                _tci = bool(_ta.kmeans is not None)
                _bench("team_color_init", _t)
                if _tci:
                    print(f"[INFO] Team colors initialized from {_init_colors} color samples")
                else:
                    print("[WARN] Team color initialization failed — team assignments unavailable")

                _pfd: dict = {}  # player_final_team
                _perceptual_classifier = None
                try:
                    from .tracklet_perceptual_team_classifier import (
                        TrackletPerceptualTeamClassifier,
                        lab_to_bgr,
                    )
                    _clf = (
                        _live_color_clf
                        if (_live_color_clf is not None and len(_live_color_clf.tracklets) >= 2)
                        else TrackletPerceptualTeamClassifier()
                    )
                    # Live collection already used the detector frames and balanced
                    # the samples over time. Only bootstrap missing profiles here.
                    _clf.bootstrap_missing_profiles(team_sample_frames, tracks["players"])
                    if _prepared_pan:
                        kept_ids = {pid for group in tracks["players"] for pid in group}
                        _clf.tracklets = {pid: prof for pid, prof in _clf.tracklets.items() if pid in kept_ids}
                    if len(_clf.tracklets) >= 2:
                        _fit_info = _clf.fit()
                        if _fit_info.get("success"):
                            _perceptual_classifier = _clf
                            # Assign all player tracklets present in tracks
                            for _p_dict in tracks["players"]:
                                for _pid in _p_dict.keys():
                                    if _pid not in _pfd:
                                        _pfd[_pid] = _clf.predict(_pid)["team_id"]
                            _tci = True
                            if _clf.team_centroids_lab is not None:
                                _ta.team_colors = {
                                    1: lab_to_bgr(_clf.team_centroids_lab[0]),
                                    2: lab_to_bgr(_clf.team_centroids_lab[1]),
                                }
                            print(
                                f"[INFO] Perceptual Team Classifier fitted: {len(_pfd)} players assigned across "
                                f"{len(_clf.tracklets)} tracklets (inter-team ΔE={_fit_info.get('inter_team_delta_e')})"
                            )
                except Exception as _clf_err:
                    print(f"[WARN] Perceptual team classifier fallback to legacy voting: {_clf_err}")

                if not _pfd and _tci:
                    sm.update_status(session_id, "analyzing",
                                     stage="team_voting")
                    _t = _time.perf_counter()
                    _t_read_total = 0.0
                    _t_color_total = 0.0
                    _vote_samples = 0
                    _vote_color_ops = 0
                    _player_vote_dict: dict = {}

                    _missing = [idx for idx in team_vote_indices
                                if idx not in team_sample_frames]
                    if _missing:
                        print(f"[WARN] Missing {len(_missing)} vote sample frames; "
                              "falling back to video seek for those")
                        _tr = _time.perf_counter()
                        team_sample_frames.update(
                            read_frames_at_indices(video_path, _missing))
                        _t_read_total += _time.perf_counter() - _tr

                    for _idx in team_vote_indices:
                        _frame = team_sample_frames.get(_idx)
                        if _frame is None or _idx >= len(tracks["players"]):
                            continue
                        _vote_samples += 1
                        for _pid, _info in _ta._iter_color_sample_players(
                                tracks["players"][_idx]):
                            try:
                                _tc2 = _time.perf_counter()
                                _color = _ta._get_player_color(_frame, _info['bbox'])
                                _t_color_total += _time.perf_counter() - _tc2
                                if _color is not None and not np.all(_color == 0):
                                    _cid = int(_ta.kmeans.predict(_color.reshape(1, -1))[0])
                                    _pred = _ta._cluster_to_team.get(_cid)
                                    if _pred is None:
                                        _d1 = np.linalg.norm(
                                            _color - _ta.team_colors.get(1, np.zeros(3)))
                                        _d2 = np.linalg.norm(
                                            _color - _ta.team_colors.get(2, np.zeros(3)))
                                        _pred = 1 if _d1 <= _d2 else 2
                                    _player_vote_dict.setdefault(_pid, []).append(_pred)
                                    _vote_color_ops += 1
                            except Exception:
                                pass

                    _pfd = {
                        _pid: _Counter(_votes).most_common(1)[0][0]
                        for _pid, _votes in _player_vote_dict.items() if _votes
                    }
                    _bench("team_voting", _t)
                    print(
                        f"[INFO] Multi-frame voting done: {len(_pfd)} players assigned "
                        f"from {_vote_samples} sampled frames / {_vote_color_ops} color ops "
                        f"(read={_t_read_total:.1f}s, color={_t_color_total:.1f}s)"
                    )

                _team_result.update({
                    "team_assigner":         _ta,
                    "team_color_initialized": _tci,
                    "player_final_team":      _pfd,
                    "team_classifier":        _perceptual_classifier,
                })
            except Exception:
                _capture_exc(_team_exc)

        # ── Thread C: 场景分割 ────────────────────────────────────────
        def _thread_scene():
            try:
                sm.update_status(session_id, "analyzing",
                                 stage="scene_segmentation")
                _t = _time.perf_counter()
                _user_p = session.get("match_periods_frames")

                def _period_segment(seg_type: str, start: int, end: int) -> dict:
                    return {
                        "type": seg_type,
                        "start_frame": start,
                        "end_frame": end,
                        "start_sec": round(start / max(fps, 1.0), 2),
                        "end_sec": round(end / max(fps, 1.0), 2),
                        "duration_sec": round((end - start) / max(fps, 1.0), 2),
                    }

                if _user_p and len(_user_p) > 0:
                    _segs = []
                    _cursor = 0
                    for _i, (_ps, _pe) in enumerate(_user_p):
                        if _ps > _cursor:
                            _segs.append(_period_segment(
                                "halftime" if _i > 0 else "pre_match", _cursor, _ps))
                        _stype = ("first_half" if _i == 0 and len(_user_p) > 1
                                  else "second_half" if _i == 1 and len(_user_p) > 1
                                  else "match")
                        _segs.append(_period_segment(_stype, _ps, _pe))
                        _cursor = _pe
                    if _cursor < total:
                        _segs.append(_period_segment("post_match", _cursor, total))
                    print(f"[INFO] Scene segments (from user periods): "
                          f"{[s['type'] for s in _segs]}")
                else:
                    _scene_det = SceneChangeDetector(fps=fps)
                    _segs = _scene_det.detect_segments(tracks, total)
                    print(f"[INFO] Scene segments (auto-detected): "
                          f"{[s['type'] for s in _segs]} "
                          f"(durations: {[round(s['duration_sec']) for s in _segs]}s)")

                _scene_result["segments"] = _segs
                _bench("scene_segmentation", _t)
            except Exception:
                _capture_exc(_scene_exc)

        # ── 启动三路并行，等待全部完成 ────────────────────────────────
        _t_parallel = _time.perf_counter()
        _th_speed = threading.Thread(target=_thread_speed, daemon=True, name="speed")
        _th_team  = threading.Thread(target=_thread_team,  daemon=True, name="team")
        _th_scene = threading.Thread(target=_thread_scene, daemon=True, name="scene")
        _th_speed.start(); _th_team.start(); _th_scene.start()
        _th_speed.join();  _th_team.join();  _th_scene.join()
        _bench("parallel_post_yolo", _t_parallel)

        # 单调推进：所有并行阶段都完成后再推到 87
        sm.update_status(session_id, "analyzing", progress=87,
                         stage="parallel_post_yolo_done")

        # 传播线程异常（traceback 已在子线程内 print，这里只需要重新 raise）
        for _exc in (_speed_exc[0], _team_exc[0], _scene_exc[0]):
            if _exc is not None:
                raise _exc

        # Sanity check: 即使没有 captured exc，结果 dict 也必须填满。
        # 这种情况之前出过 —— _capture_exc 自己崩了把异常吞了 ——
        # 给个明确报错而不是后面解包 KeyError。
        _missing = []
        if "team_assigner" not in _team_result:    _missing.append("_thread_team")
        if "segments"     not in _scene_result:    _missing.append("_thread_scene")
        if _missing:
            raise RuntimeError(
                f"post-YOLO parallel threads finished but didn't populate results: "
                f"{_missing}. This usually means a silent crash inside _capture_exc "
                f"or the thread body itself; check earlier traceback prints."
            )

        # 解包结果
        team_assigner          = _team_result["team_assigner"]
        team_color_initialized = _team_result["team_color_initialized"]
        player_final_team      = _team_result["player_final_team"]
        segments               = _scene_result["segments"]
        team_classifier        = _team_result.get("team_classifier")

        # ── 7b. Off-pitch spectator & artifact filtering (preserves on-pitch players & GKs; referees excluded) ──
        _shared_cam_steps = None
        try:
            _players_list = tracks.get("players") or []
            _f_with_p = sum(1 for _r in _players_list if _r)
            _f_cal = sum(1 for _r in _players_list if _r and any("position_transformed" in _i for _i in _r.values()))
            if _f_with_p > 0 and (1.0 - _f_cal / float(_f_with_p)) >= 0.50:
                from .single_view_metrology import estimate_background_camera_affine_steps
                _shared_cam_steps = estimate_background_camera_affine_steps(
                    video_path, _players_list, total, stride=3
                )
        except Exception as _cam_exc:
            print(f"[WARN] Background camera motion pre-estimation skipped: {_cam_exc}")

        _filter_diag = None
        try:
            from .pitch_player_filter import filter_off_pitch_players
            _filter_diag = filter_off_pitch_players(
                tracks,
                frame_dict=team_sample_frames,
                frame_w=_vid_w,
                frame_h=_vid_h,
                team_assignments=player_final_team,
                fps=fps,
                camera_steps=_shared_cam_steps,
            )
            if _filter_diag.get("removed_boxes", 0) > 0:
                print(
                    f"[INFO] Off-pitch/spectator filter removed {_filter_diag['removed_boxes']} boxes "
                    f"({_filter_diag['removed_tracklets']} tracklets): {_filter_diag['reasons']}"
                )
        except Exception as _flt_exc:
            print(f"[WARN] Off-pitch player filter skipped: {_flt_exc}")

        # ── 7c. Single-View Perspective Metrology fallback for uncalibrated grassroots footage ──
        _metrology_info = {"applied": False}
        try:
            from .single_view_metrology import apply_single_view_metrology_fallback
            _metrology_info = apply_single_view_metrology_fallback(
                tracks,
                fps=fps,
                frame_w=_vid_w,
                frame_h=_vid_h,
                video_path=video_path,
                camera_steps=_shared_cam_steps,
            )
            if _metrology_info.get("applied"):
                print(
                    f"[INFO] Single-View Perspective Metrology active (REDUCED_ACCURACY): "
                    f"cam_h={_metrology_info['camera_height_m']}m, R2={_metrology_info['r2']}, "
                    f"updated={_metrology_info['updated_points']} pts"
                )
        except Exception as _met_exc:
            print(f"[WARN] Single-View Perspective Metrology fallback skipped: {_met_exc}")

        # ── 8. 球权检测（串行，写入 tracks；需要 B 的 player_final_team）──
        team_control = [0] * len(tracks["players"])
        if team_color_initialized:
            sm.update_status(session_id, "analyzing", progress=88,
                             stage="possession_detection")
            _t = _time.perf_counter()
            try:
                from .coach_intelligence import refine_referee_and_goalkeeper_teams
                _role_diag = refine_referee_and_goalkeeper_teams(
                    tracks, player_final_team, team_classifier=team_classifier, frame_w=_vid_w
                )
                if _role_diag.get("referees_excluded") or _role_diag.get("goalkeepers_assigned"):
                    print(
                        f"[INFO] Role-aware team refinement: excluded {_role_diag['referees_excluded']} referee(s), "
                        f"assigned {_role_diag['goalkeepers_assigned']} goalkeeper(s) "
                        f"(left=T{_role_diag['left_defending_team']}, right=T{_role_diag['right_defending_team']})"
                    )
            except Exception as _role_exc:
                print(f"[WARN] Referee/GK team refinement skipped: {_role_exc}")
            _player_roles = tracks.get("player_roles") or {}
            for i, p_tracks in enumerate(tracks["players"]):
                for pid, info in p_tracks.items():
                    if not info:
                        continue
                    tid = player_final_team.get(pid)
                    if tid is None and team_classifier is not None:
                        pred_res = team_classifier.predict(pid)
                        tid = 0 if pred_res.get("is_referee") else pred_res.get("team_id")
                    if tid is None:
                        tid = 0
                    player_final_team[pid] = tid
                    info["team"]       = tid
                    if pid in _player_roles:
                        info["role"] = _player_roles[pid]
                    info["team_color"] = team_assigner.team_colors.get(tid, np.array([128, 128, 128]))

            ranges = [(seg["start_frame"], seg["end_frame"]) for seg in (segments or [])
                      if seg["type"] in _MATCH_SEGMENT_TYPES] or [(0, total)]
            tracks["assistant_official_review"] = screen_assistant_officials(
                tracks["players"], fps, YOLO_DETECTION_STRIDE
            )
            team_control = estimate_team_control(
                tracks, fps, YOLO_DETECTION_STRIDE, ranges, carry_last_touch=True,
            )
            _bench("possession_detection", _t)

        # ── 8b. 传球事件与传球网络挖掘 (Pass Event Spotting & Passing Networks) ──
        pass_events_list = []
        pass_networks_data = {}
        try:
            from server.pipeline.pass_event_detector import PassEventDetector
            from server.pipeline.canonical_pitch_coordinate_normalizer import CanonicalPitchCoordinateNormalizer
            pass_detector = PassEventDetector(fps=fps, control_radius_m=2.8, min_pass_distance_m=3.5)
            pitch_normalizer = CanonicalPitchCoordinateNormalizer()

            # 提取全场足球与球员二维轨迹（严格使用规范化球场米制坐标，杜绝屏幕像素倒灌）
            ball_traj = {}
            for i, b_dict in enumerate(tracks["ball"]):
                b_info = b_dict.get(1, {})
                norm_pt = pitch_normalizer.extract_from_player_info(b_info)
                if norm_pt is not None:
                    ball_traj[i] = norm_pt

            player_traj = {}
            for i, p_dict in enumerate(tracks["players"]):
                f_players = {}
                for pid, p_info in p_dict.items():
                    if not p_info:
                        continue
                    norm_pt = pitch_normalizer.extract_from_player_info(p_info)
                    if norm_pt is not None:
                        f_players[pid] = norm_pt
                player_traj[i] = f_players

            detected_passes = pass_detector.detect_passes(
                ball_traj, player_traj, player_final_team,
                excluded_controllers=excluded_controllers(tracks),
            )
            pass_events_list = [p.to_dict() for p in detected_passes]
            pass_networks_data = {
                "team1": pass_detector.build_pass_network(detected_passes, team_id=1),
                "team2": pass_detector.build_pass_network(detected_passes, team_id=2),
            }

            passes_json_path = output_dir / "passes.json"
            with open(passes_json_path, "w", encoding="utf-8") as pf:
                json.dump({
                    "total_passes": len(detected_passes),
                    "passes": pass_events_list,
                    "networks": pass_networks_data,
                }, pf, indent=2, ensure_ascii=False, default=_safe_json_default)
            print(f"[INFO] Pass event detection completed: {len(detected_passes)} passes spotted, saved to {passes_json_path.name}")
        except Exception as p_exc:
            print(f"[WARN] Pass event detection failed (non-blocking): {p_exc}", flush=True)
            log.warning("Pass event detection failed (non-blocking): %s", p_exc)

        # ── 8c. 球衣号码时域投票识别 (Jersey Number Temporal Voting & Track Annotation) ──
        resolved_jerseys = {}
        try:
            from .jersey_vision_integrator import JerseyVisionIntegrator
            jersey_integrator = JerseyVisionIntegrator(max_keyframes_per_player=6)
            jersey_candidates = jersey_integrator.select_keyframe_candidates(tracks)
            resolved_jerseys = jersey_integrator.annotate_tracks(tracks)
            if resolved_jerseys:
                print(f"[INFO] Jersey voting resolved numbers for {len(resolved_jerseys)} player tracklets")
        except Exception as j_exc:
            print(f"[WARN] Jersey voting integration failed (non-blocking): {j_exc}", flush=True)
            log.warning("Jersey voting integration failed (non-blocking): %s", j_exc)

        # ── 9. 摘要 & 缓存 ────────────────────────────────────────────
        _bench("TOTAL", _t_total)
        try:
            log_path = os.path.join(os.path.dirname(__file__), "..", "..", "benchmark.log")
            with open(os.path.abspath(log_path), "a") as _f:
                _f.write("-" * 40 + "\n")
        except Exception:
            pass

        # ── Wait for SAMURAI here if it was running concurrently. ─────────
        # Timeout scales with video length: SAMURAI walltime is roughly
        # 0.5× video duration for the multi-segment-parallel path (4 chunks
        # share the GPU). We use 2× video duration as the cap, floored at
        # 10 min so a 30s clip still gets a sane cushion. This prevents
        # the 10-min hardcoded timeout from firing on 1h+ videos.
        video_duration_sec = total / max(fps, 1.0)
        samurai_timeout_sec = max(600.0, 2.0 * video_duration_sec)

        # 这次 analysis 是不是 tracking 模式（用户选了球员等 SAMURAI 出 bbox）
        # —— 看 session 里有没有 SAMURAI 的指示物。如果是 tracking 模式但最终
        # tracked_bboxes 还是空 → 不能继续假装成功，直接 raise，让 DB 状态写
        # analysis_failed 而不是 analysis_done。
        _is_tracking_mode = (
            "_samurai_done_event" in session
            or bool(session.get("samurai_cache_path"))
        )

        if not tracked_bboxes:
            samurai_event = session.get("_samurai_done_event")
            samurai_pkl = (sm.get_session(session_id) or {}).get("samurai_cache_path")
            sm.update_status(session_id, "analyzing", progress=91,
                             stage="waiting_for_samurai")
            print(f"[ANALYSIS] waiting for SAMURAI (timeout = "
                  f"{samurai_timeout_sec/60:.1f} min for a "
                  f"{video_duration_sec/60:.1f} min clip)")

            if samurai_event is not None:
                # Path 1: Event-based — block here until SAMURAI thread sets it.
                got = samurai_event.wait(timeout=samurai_timeout_sec)
                if not got:
                    print(f"[WARN] SAMURAI event not set after "
                          f"{samurai_timeout_sec/60:.1f} min — "
                          f"continuing without tracked_bboxes")
            elif samurai_pkl:
                # Path 2: cross-worker fallback — file-existence poll.
                wait_deadline = _time.perf_counter() + samurai_timeout_sec
                while not Path(samurai_pkl).exists():
                    if _time.perf_counter() > wait_deadline:
                        print(f"[WARN] SAMURAI pkl not present after "
                              f"{samurai_timeout_sec/60:.1f} min — "
                              f"continuing without tracked_bboxes")
                        break
                    _time.sleep(5.0)

            # Either path: try to load the bboxes if the file is now there
            if samurai_pkl and Path(samurai_pkl).exists():
                with open(samurai_pkl, "rb") as f:
                    samurai_data = pickle.load(f)
                tracked_bboxes = samurai_data.get("bboxes", {})
                print(f"[INFO] SAMURAI bboxes loaded (post-analysis): "
                      f"{len(tracked_bboxes)} frames")

        # tracking 模式 + 没拿到 bboxes = 任务实际失败。之前会硬走完 summary
        # + 写 analysis_done，用户拿到没有追踪框的视频还以为是正常输出。
        if _is_tracking_mode and not tracked_bboxes:
            raise RuntimeError(
                "SAMURAI tracking failed: no bboxes produced. Refusing to "
                "write analysis_done; marking analysis_failed instead."
            )

        sm.update_status(session_id, "analyzing", progress=92, stage="computing_summary")
        print(f"[INFO] Computing summary for session {session_id}…")
        _t = _time.perf_counter()
        from .samurai_kinematics import project_target_positions, target_motion_summary
        target_positions = project_target_positions(tracked_bboxes, target_homographies)
        _metrology_target_summary = None
        _use_metrology_target = False
        if _metrology_info.get("applied") and tracked_bboxes:
            _tgt_cov = len(target_positions) / float(max(1, len(tracked_bboxes)))
            _match_rngs = (
                [(s["start_frame"], s["end_frame"]) for s in segments if s["type"] in _MATCH_SEGMENT_TYPES]
                if (segments and any(s["type"] in _MATCH_SEGMENT_TYPES for s in segments))
                else [(0, total)]
            )
            _homog_valid = False
            if _tgt_cov >= 0.50:
                _probe_sum = target_motion_summary(tracked_bboxes, target_positions, _match_rngs, fps)
                _homog_valid = _probe_sum.get("total_distance_m") is not None
            if not _homog_valid:
                from .single_view_metrology import project_target_kinematics_metrology
                _met_pos, _met_sum = project_target_kinematics_metrology(
                    tracked_bboxes, _metrology_info, match_ranges=_match_rngs, fps=fps
                )
                if _met_sum is not None:
                    print(
                        f"[INFO] Target homography coverage {_tgt_cov*100:.1f}% insufficient/unstable — "
                        f"using SAMURAI single-view metrology kinematics "
                        f"(dist={_met_sum['total_distance_m']}m, max={_met_sum['max_speed_kmh']}km/h)"
                    )
                    target_positions = _met_pos
                    _metrology_target_summary = _met_sum
                    _use_metrology_target = True
                elif _tgt_cov < 0.50:
                    target_positions = None

        player_summary = _compute_player_summary(
            tracks, tracked_bboxes, team_control, fps=fps, segments=segments,
            team_colors=team_assigner.team_colors,
            target_positions=None if _use_metrology_target else target_positions,
        )
        try:
            from .coach_intelligence import compute_coach_review_package
            if isinstance(player_summary, dict):
                player_summary["coach_review"] = compute_coach_review_package(
                    tracks,
                    tracked_bboxes,
                    team_control,
                    fps=fps,
                    segments=segments,
                    target_positions=target_positions,
                )
        except Exception as _coach_exc:
            print(f"[WARN] Coach review package skipped: {_coach_exc}")
        if _use_metrology_target and _metrology_target_summary and isinstance(player_summary, dict):
            player_summary.update(_metrology_target_summary)
            player_summary.pop("analytics_contract", None)
            if player_summary.get("by_segment"):
                from .single_view_metrology import project_target_kinematics_metrology
                _seg_idx = 0
                for _seg in (segments or []):
                    if _seg["type"] not in _MATCH_SEGMENT_TYPES:
                        continue
                    if _seg_idx < len(player_summary["by_segment"]):
                        _, _seg_met = project_target_kinematics_metrology(
                            tracked_bboxes,
                            _metrology_info,
                            match_ranges=[(_seg["start_frame"], _seg["end_frame"])],
                            fps=fps,
                        )
                        if _seg_met is not None:
                            player_summary["by_segment"][_seg_idx].update(_seg_met)
                            player_summary["by_segment"][_seg_idx].pop("analytics_contract", None)
                    _seg_idx += 1
        elif _metrology_info.get("applied") and isinstance(player_summary, dict):
            player_summary["speed_calibration_engine"] = "single_view_perspective_metrology"
            player_summary["calibration_tier"] = "REDUCED_ACCURACY"
        _bench("compute_summary", _t)

        cache_payload = {
            "tracks":              tracks,
            "tracked_bboxes":      tracked_bboxes,
            "target_positions":     target_positions,
            "team_control":        team_control,
            "control_method":      "team_continuity",
            "possession_switches": player_summary.get("possession_switches", 0),
            "total_passes":        len(pass_events_list),
            "pass_events":         pass_events_list,
            "pass_networks":       pass_networks_data,
            "resolved_jerseys":    resolved_jerseys,
            "segments":            segments,
            # 颜色序列化（numpy array → list）
            "team_colors": {
                k: v.tolist() for k, v in team_assigner.team_colors.items()
            },
            "team_colors_hex": {
                k: bgr_to_hex(v) for k, v in team_assigner.team_colors.items()
            },
        }
        print(f"[INFO] Persisting analysis cache for session {session_id}…")
        _t = _time.perf_counter()
        _atomic_pickle_dump(cache_payload, tracks_cache)
        _bench("persist_tracks_cache", _t)

        # Upload tracks.pkl to R2 so feature tasks on other workers can access it
        try:
            from ..storage.r2 import upload_to_r2
            r2_url = upload_to_r2(tracks_cache, f"{session_id}/tracks.pkl")
            if r2_url:
                print(f"[INFO] tracks.pkl uploaded to R2 for session {session_id}")
        except Exception as r2_exc:
            print(f"[WARN] tracks.pkl R2 upload failed (non-fatal): {r2_exc}")

        # ── Export compact JSON for frontend canvas minimap + heatmap ────
        # Lets the frontend draw the minimap as an overlay on the main video
        # (perfectly synced via currentTime) instead of rendering a separate
        # MP4 server-side. ~300-700KB per session, well worth the small CPU.
        minimap_url, heatmap_url = None, None
        try:
            # Pass match_periods so the JSON embeds them — the frontend uses
            # them to map rendered-video currentTime back to original-frame
            # indices (the mp4 has halftime stripped so timecodes diverge).
            _user_periods = session.get("match_periods_frames")
            _periods_for_export = (
                [tuple(p) for p in _user_periods] if _user_periods else None
            )
            map_tracks, map_target = tracks, target_positions
            if (_metrology_info.get("applied") and _shared_cam_steps
                    and (not target_positions or _use_metrology_target)
                    and os.getenv("FOOTNOVA_PANORAMA_MINIMAP") != "1"
                    and os.getenv("FOOTNOVA_STABILIZE_MINIMAP", "1") == "1"):
                try:
                    from .single_view_metrology import stabilized_map_export
                    map_tracks, map_target = stabilized_map_export(
                        tracks, tracked_bboxes, target_positions, fps, _vid_w, _vid_h, _shared_cam_steps
                    )
                except Exception as exc:
                    print(f"[WARN] Using original map projection: {exc}")
            minimap_url, heatmap_url = _export_position_jsons(
                session_id, map_tracks, tracked_bboxes, team_control,
                team_assigner.team_colors, fps, total, output_dir,
                match_periods=_periods_for_export, target_positions=map_target,
                approximate_from_tracks=os.getenv("FOOTNOVA_APPROX_MINIMAP", "1") == "1",
                panorama_video_path=video_path if os.getenv("FOOTNOVA_PANORAMA_MINIMAP") == "1" else None,
                prepared_panorama=session.get("_prepared_panorama"),
            )
            overlay_url = _export_overlay_json(
                session_id, tracks, tracked_bboxes, fps, total, output_dir, _vid_w, _vid_h, team_assigner.team_colors
            )
        except Exception as exc:
            print(f"[WARN] JSON export failed (non-fatal): {exc}")

        sm.update_status(
            session_id, "analysis_done",
            progress=100, stage="done",
            tracks_cache_path=str(tracks_cache),
            player_summary=player_summary,
            total_frames=total,
            segments=segments,
            minimap_data_url=minimap_url,
            heatmap_data_url=heatmap_url,
            overlay_data_url=overlay_url if 'overlay_url' in locals() else None,
        )

    except Exception as exc:
        # 失败时删除可能半成品的 tracks.pkl，避免下游按需任务读到损坏数据
        try:
            if tracks_cache.exists():
                tracks_cache.unlink()
        except Exception:
            pass
        sm.update_status(session_id, "analysis_failed",
                         error=str(exc), stage="analysis_error",
                         tracks_cache_path=None)
        _log_error("Global analysis", session_id, exc)
        # 重新抛 —— 之前 catch 不 raise，调用方 (handler._action_track) 看不到
        # 异常仍 return {"ok": true}，DB status 是 failed 但 HTTP 响应是 200。
        # caller 的 try/finally 会先看到 sm.update_status 已经写了 failed，再被
        # 这里的 raise 命中 → 显式失败响应。
        raise


_SUMMARY_MIN_SPEED_KMH = 0.5
_SUMMARY_MAX_SPEED_KMH = 34.0
_MATCH_SEGMENT_TYPES = {"first_half", "second_half", "match", "full_match"}


def _clean_speed(value) -> float | None:
    try:
        speed = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(speed):
        return None
    if speed < _SUMMARY_MIN_SPEED_KMH or speed > _SUMMARY_MAX_SPEED_KMH:
        return None
    return speed


def _speed_fields(speeds: list[float], rejected_count: int) -> dict:
    fields = {
        "max_speed_kmh": None,
        "avg_speed_kmh": None,
        "speed_samples": len(speeds),
        "speed_rejected_count": int(rejected_count),
        "speed_reliability": "ok",
    }
    if speeds:
        fields["max_speed_kmh"] = round(float(max(speeds)), 1)
        fields["avg_speed_kmh"] = round(float(np.mean(speeds)), 1)
    if rejected_count > 0 or not speeds:
        fields["speed_reliability"] = "suspect"
    return fields


def repair_samurai_motion(session_id: str, session: dict, sm: SessionManager,
                         diagnostics_only: bool = False) -> dict:
    """Repair a completed record using cached target boxes and fresh calibration.

    Invoked through the authenticated worker control plane. No SAMURAI rerun,
    no invented pixel-to-meter conversion, and no regeneration of AI reports.
    """
    from .samurai_kinematics import project_target_positions
    if session.get("status") != "analysis_done":
        raise ValueError("Motion repair requires a completed analysis")
    data = _load_cache(session)
    bboxes = data.get("tracked_bboxes") or {}
    if not bboxes:
        raise ValueError("No cached SAMURAI target trajectory")
    video_path = session["video_path"]
    with _video_capture(video_path) as cap:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    if (width, height) != (int(session.get("video_width", width)), int(session.get("video_height", height))):
        raise ValueError("Cached target boxes and downloaded video resolutions differ")
    if not 1 < fps <= 240:
        raise ValueError("Video frame rate unavailable")
    total = len(data["tracks"]["players"])
    kp = KeypointDetector(get_keypoint_model_path())
    keypoints = kp.predict_streamed(video_path, total)
    transformer = ViewTransformer()
    if diagnostics_only:
        # Diagnose missing measurements without replacing any session artifacts.
        checked = enough = candidates = accepted = bounded = 0
        max_keypoints = 0
        examples = []
        for frame in sorted(bboxes)[::max(1, len(bboxes) // 50)][:50]:
            if not 0 <= frame < len(keypoints):
                continue
            kps = keypoints[frame]
            pairs = [(pos, transformer.SOCCANA_PITCH_COORDS[kid])
                     for kid, pos in kps.items() if kid in transformer.SOCCANA_PITCH_COORDS]
            checked += 1
            max_keypoints = max(max_keypoints, len(pairs))
            if len(pairs) < 4:
                continue
            enough += 1
            matrix = transformer.compute_homography_ransac(
                [p[0] for p in pairs], [p[1] for p in pairs])
            if matrix is None:
                continue
            candidates += 1
            valid = transformer.is_homography_valid(matrix, width, height)
            accepted += int(valid)
            point = project_target_positions({frame: bboxes[frame]},
                [matrix] * (frame + 1)).get(frame)
            bounded += int(point is not None)
            if len(examples) < 3:
                examples.append({"frame": frame, "keypoints": len(pairs),
                                 "image_geometry_valid": bool(valid),
                                 "candidate_target_m": point})
        return {"session_id": session_id, "diagnostics_only": True,
                "sampled_target_frames": checked, "max_keypoints": max_keypoints,
                "frames_with_four_keypoints": enough,
                "ransac_candidates": candidates, "geometry_accepted": accepted,
                "candidate_target_in_pitch_bounds": bounded, "examples": examples}
    transformer.add_transformed_position_to_tracks(
        {"players": [{} for _ in range(total)]}, keypoints, image_size=(width, height))
    points = project_target_positions(bboxes, transformer.frame_homographies)
    summary = _compute_player_summary(
        data["tracks"], bboxes, data.get("team_control", []), fps,
        segments=data.get("segments"), team_colors=data.get("team_colors"),
        target_positions=points)
    output_dir = sm.session_output_dir(session_id)
    periods = session.get("match_periods_frames")
    minimap_url, heatmap_url = _export_position_jsons(
        session_id, data["tracks"], bboxes, data.get("team_control", []),
        data.get("team_colors", {}), fps, total, output_dir,
        match_periods=periods, target_positions=points)
    data = dict(data, target_positions=points)
    cache_path = output_dir / "tracks.pkl"
    _atomic_pickle_dump(data, cache_path)
    from ..storage.r2 import upload_to_r2
    if not upload_to_r2(cache_path, f"{session_id}/tracks.pkl"):
        raise RuntimeError("Could not persist repaired motion cache")
    with _TRACKS_CACHE_LOCK:
        _TRACKS_CACHE.pop(str(cache_path), None)
    fields = {"player_summary": summary, "tracks_cache_path": str(cache_path),
              "motion_repair_version": "samurai-pitch-v1", "ai_summary_stale": True}
    if minimap_url: fields["minimap_data_url"] = minimap_url
    if heatmap_url: fields["heatmap_data_url"] = heatmap_url
    sm.update_status(session_id, "analysis_done", **fields)
    return {"session_id": session_id, "player_summary": summary,
            "calibrated_frames": len(points), "tracked_frames": len(bboxes),
            "ai_summary_stale": True}


def _summary_for_range(tracks: dict, tracked_bboxes: dict, team_control: list,
                        start: int, end: int, fps: int, target_positions=None) -> dict:
    """对 [start, end) 帧区间计算一份 summary（不含全局字段）"""
    from server.pipeline.target_player_continuous_kinematic_accumulator import TargetPlayerContinuousKinematicAccumulator
    from server.pipeline.canonical_pitch_coordinate_normalizer import CanonicalPitchCoordinateNormalizer

    accum = TargetPlayerContinuousKinematicAccumulator(fps=float(fps))
    normalizer = CanonicalPitchCoordinateNormalizer()

    speeds, distances, has_ball_count, rejected_count = [], [], 0, 0

    end = min(end, len(tracks["players"]))
    for i in range(start, end):
        if i not in tracked_bboxes:
            continue
        sx, sy, sw, sh = tracked_bboxes[i]
        matched = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
        if matched:
            speed = _clean_speed(matched.get("speed"))
            if speed is not None:
                speeds.append(speed)
            if matched.get("speed_rejected") is not None:
                rejected_count += 1
            distance = matched.get("distance")
            if isinstance(distance, (int, float, np.number)) and np.isfinite(distance):
                distances.append(float(distance))
            if matched.get("has_ball"):
                has_ball_count += 1

            pos = normalizer.extract_from_player_info(matched)
            if pos is not None:
                accum.add_point(
                    frame_idx=i,
                    timestamp_s=i / max(1.0, float(fps)),
                    x_m=pos[0],
                    y_m=pos[1],
                    track_id=matched.get("track_id"),
                )

    sub_ctrl = team_control[start:min(end, len(team_control))]
    arr = np.array(sub_ctrl) if sub_ctrl else np.array([])
    t1 = int(np.sum(arr == 1)) if arr.size else 0
    t2 = int(np.sum(arr == 2)) if arr.size else 0
    neu = int(np.sum(arr == 0)) if arr.size else 0
    total_ctrl = t1 + t2 + neu or 1

    from .observed_control import switches
    possession_switches = switches(sub_ctrl)

    k_summary = accum.get_summary()
    has_valid_kinematics = any(not point.is_gap for point in accum.history[1:])

    if has_valid_kinematics:
        dist_val = k_summary["total_distance_m"]
        avg_speed_val = k_summary["fifa_avg_speed_kmh"]
        max_speed_val = k_summary["max_speed_kmh"]
    else:
        dist_val = max(distances) - min(distances) if len(distances) >= 2 else None
        spd_res = _speed_fields(speeds, rejected_count)
        avg_speed_val = spd_res.get("avg_speed_kmh")
        max_speed_val = spd_res.get("max_speed_kmh")

    known_ctrl = t1 + t2
    t1_pct = round(100.0 * t1 / known_ctrl, 1) if known_ctrl > 0 else 0.0
    t2_pct = round(100.0 - t1_pct, 1) if known_ctrl > 0 else 0.0
    res = {
        **_speed_fields(speeds, rejected_count),
        "total_distance_m":     round(dist_val, 0) if dist_val is not None else None,
        "possession_seconds":   round(has_ball_count / fps,      1),
        "team1_possession_pct": t1_pct,
        "team2_possession_pct": t2_pct,
        "neutral_possession_pct": 0.0,
        "control_coverage_pct": round((t1 + t2) / total_ctrl * 100, 1),
        "control_method": "team_continuity" if "team_control_source" in tracks else "visible_control",
        "possession_switches":  possession_switches,
    }
    if has_valid_kinematics:
        res["avg_speed_kmh"] = avg_speed_val
        res["max_speed_kmh"] = max_speed_val
        res["speed_telemetry"] = {
            "fifa_avg_speed_kmh": k_summary["fifa_avg_speed_kmh"],
            "active_moving_avg_speed_kmh": k_summary["active_moving_avg_speed_kmh"],
            "speed_zones_m": k_summary["speed_zones_m"],
            "speed_zones_pct": k_summary["speed_zones_pct"],
            "sprint_count": k_summary["sprint_count"],
            "reliability_score": k_summary["reliability_score"],
        }
    if target_positions is not None:
        from .samurai_kinematics import target_motion_summary
        res.update(target_motion_summary(tracked_bboxes, target_positions, [(start, end)], fps))
    return res


def _compute_player_summary(tracks: dict, tracked_bboxes: dict,
                            team_control: list, fps: int = 24,
                            segments: list = None,
                            team_colors: dict = None, target_positions=None) -> dict:
    """从 tracks 中提取被追踪球员的关键数字（存入 session，立即可用）

    若提供 segments，overall 只统计实际比赛帧（排除 halftime），
    并额外返回 by_segment 字段（上下半场分别统计）。
    """
    from server.pipeline.target_player_continuous_kinematic_accumulator import TargetPlayerContinuousKinematicAccumulator
    from server.pipeline.canonical_pitch_coordinate_normalizer import CanonicalPitchCoordinateNormalizer

    accum = TargetPlayerContinuousKinematicAccumulator(fps=float(fps))
    normalizer = CanonicalPitchCoordinateNormalizer()

    total_frames = len(tracks["players"])

    # ── Overall：有分段时只统计真正比赛帧，避免中场/赛前/赛后稀释均值 ──
    has_match_segments = segments and any(s["type"] in _MATCH_SEGMENT_TYPES for s in segments)
    if has_match_segments:
        match_ranges = [(s["start_frame"], s["end_frame"])
                        for s in segments if s["type"] in _MATCH_SEGMENT_TYPES]
    else:
        match_ranges = [(0, total_frames)]

    speeds, distances, has_ball_count, rejected_count = [], [], 0, 0
    from .observed_control import switches
    all_sub_ctrl = []
    possession_switches = 0
    for rng_start, rng_end in match_ranges:
        rng_end = min(rng_end, total_frames)
        for i in range(rng_start, rng_end):
            if i not in tracked_bboxes:
                continue
            sx, sy, sw, sh = tracked_bboxes[i]
            matched = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
            if matched:
                speed = _clean_speed(matched.get("speed"))
                if speed is not None:
                    speeds.append(speed)
                if matched.get("speed_rejected") is not None:
                    rejected_count += 1
                distance = matched.get("distance")
                if isinstance(distance, (int, float, np.number)) and np.isfinite(distance):
                    distances.append(float(distance))
                if matched.get("has_ball"):
                    has_ball_count += 1

                pos = normalizer.extract_from_player_info(matched)
                if pos is not None:
                    accum.add_point(
                        frame_idx=i,
                        timestamp_s=i / max(1.0, float(fps)),
                        x_m=pos[0],
                        y_m=pos[1],
                        track_id=matched.get("track_id"),
                    )
        sub = team_control[rng_start:min(rng_end, len(team_control))]
        possession_switches += switches(sub)
        all_sub_ctrl.extend(sub)

    arr = np.array(all_sub_ctrl) if all_sub_ctrl else np.array([])
    t1  = int(np.sum(arr == 1)) if arr.size else 0
    t2  = int(np.sum(arr == 2)) if arr.size else 0
    neu = int(np.sum(arr == 0)) if arr.size else 0
    total_ctrl = t1 + t2 + neu or 1

    k_summary = accum.get_summary()
    has_valid_kinematics = any(not point.is_gap for point in accum.history[1:])

    if has_valid_kinematics:
        dist_val = k_summary["total_distance_m"]
        avg_speed_val = k_summary["fifa_avg_speed_kmh"]
        max_speed_val = k_summary["max_speed_kmh"]
    else:
        dist_val = max(distances) - min(distances) if len(distances) >= 2 else None
        spd_res = _speed_fields(speeds, rejected_count)
        avg_speed_val = spd_res.get("avg_speed_kmh")
        max_speed_val = spd_res.get("max_speed_kmh")

    known_ctrl = t1 + t2
    t1_pct = round(100.0 * t1 / known_ctrl, 1) if known_ctrl > 0 else 0.0
    t2_pct = round(100.0 - t1_pct, 1) if known_ctrl > 0 else 0.0
    overall = {
        **_speed_fields(speeds, rejected_count),
        "total_distance_m":     round(dist_val, 0) if dist_val is not None else None,
        "possession_seconds":   round(has_ball_count / fps,      1),
        "team1_possession_pct": t1_pct,
        "team2_possession_pct": t2_pct,
        "neutral_possession_pct": 0.0,
        "control_coverage_pct": round((t1 + t2) / total_ctrl * 100, 1),
        "control_method": "team_continuity" if "team_control_source" in tracks else "visible_control",
        "possession_switches":  possession_switches,
    }
    if has_valid_kinematics:
        overall["avg_speed_kmh"] = avg_speed_val
        overall["max_speed_kmh"] = max_speed_val
        overall["speed_telemetry"] = {
            "fifa_avg_speed_kmh": k_summary["fifa_avg_speed_kmh"],
            "active_moving_avg_speed_kmh": k_summary["active_moving_avg_speed_kmh"],
            "speed_zones_m": k_summary["speed_zones_m"],
            "speed_zones_pct": k_summary["speed_zones_pct"],
            "sprint_count": k_summary["sprint_count"],
            "reliability_score": k_summary["reliability_score"],
        }
    if target_positions is not None:
        from .samurai_kinematics import target_motion_summary
        overall.update(target_motion_summary(tracked_bboxes, target_positions, match_ranges, fps))
    if team_colors:
        try:
            overall["team_colors_hex"] = {str(k): bgr_to_hex(v) for k, v in team_colors.items()}
        except Exception:
            pass

    # ── 分段统计（跳过 halftime）──────────────────────────────────
    if segments:
        by_segment = []
        for seg in segments:
            if seg["type"] not in _MATCH_SEGMENT_TYPES:
                continue
            seg_stats = _summary_for_range(
                tracks, tracked_bboxes, team_control,
                seg["start_frame"], seg["end_frame"], fps, target_positions=target_positions)
            seg_stats["segment_type"] = seg["type"]
            seg_stats["start_sec"]    = seg["start_sec"]
            seg_stats["end_sec"]      = seg["end_sec"]
            by_segment.append(seg_stats)
        overall["by_segment"] = by_segment

    return overall


# ═══════════════════════════════════════════════════════════════════════
# 阶段 3：按需生成任务
# ═══════════════════════════════════════════════════════════════════════

# ── 3a. 热力图 ───────────────────────────────────────────────────────────────

def _export_position_jsons(session_id: str, tracks: dict, tracked_bboxes: dict,
                            team_control: list, team_colors: dict, fps: float,
                            total: int, output_dir: Path,
                            match_periods: list | None = None, target_positions=None,
                            approximate_from_tracks=False,
                            panorama_video_path=None, prepared_panorama=None) -> tuple[str | None, str | None]:
    """
    Export two compact JSON files for the frontend canvas overlays:

      1. minimap_positions.json — pitch coords of all players + ball,
         sampled at MINIMAP_SAMPLE_FPS (≈ every Nth video frame). The
         frontend interpolates / nearest-frame-picks between samples.
         For a 90-min match this caps the JSON at ~2 MB instead of 15+
         MB if we kept every frame.

      2. heatmap_positions.json — sampled flat list of (x, y) for the
         tracked player. Same downsampling — 1 Hz is plenty for a KDE.

    Both upload to R2 and return their public URLs (or None on failure).
    """
    import json
    from server.pipeline.canonical_pitch_coordinate_normalizer import CanonicalPitchCoordinateNormalizer
    pitch_normalizer = CanonicalPitchCoordinateNormalizer()

    pitch_length = 12000  # cm — matches SoccerPitchConfiguration default
    pitch_width  = 7000

    # Sample at ~5 Hz for the minimap (smooth enough for canvas overlay),
    # ~1 Hz for the heatmap (KDE doesn't need sub-second precision).
    # These caps keep JSON size linear in video duration, not in frame
    # count, so a 4K-60fps 1-hour clip is no worse than a 720p-25fps one.
    MINIMAP_SAMPLE_HZ = 5.0
    HEATMAP_SAMPLE_HZ = 1.0
    minimap_stride = max(1, int(round(fps / MINIMAP_SAMPLE_HZ)))
    heatmap_stride = max(1, int(round(fps / HEATMAP_SAMPLE_HZ)))

    minimap_frames: list[list[dict]] = []
    ball_path: list = []
    minimap_sampled_indices: list[int] = []   # original frame index for each sample
    tracked_positions: list[list[float]] = []

    for i in range(total):
        # Skip frames that don't land on our sample boundaries — the
        # frontend interpolates between the kept ones.
        emit_minimap = (i % minimap_stride == 0) or (i == total - 1)
        emit_heatmap = (i % heatmap_stride == 0)
        if not (emit_minimap or emit_heatmap):
            continue

        # Players for this frame
        players_this_frame = []
        frame_players = tracks["players"][i] if i < len(tracks["players"]) else {}
        for pid, info in (frame_players or {}).items():
            mm_pos = info.get("position_minimap")
            tr_pos = info.get("position_transformed")
            raw_pos = mm_pos if mm_pos is not None else tr_pos
            if raw_pos is None:
                continue
            norm_res = pitch_normalizer.normalize(raw_pos, allow_run_off=True, source_unit_hint="centimeters" if mm_pos is not None else None)
            if norm_res is None or not norm_res.is_valid:
                continue

            # Map canonical FIFA meters [0, 105] x [0, 68] to Soccana [0, 12000] x [0, 7000] cm
            x = (norm_res.x_m + 7.5) * 100.0
            y = (norm_res.y_m + 1.0) * 100.0
            team = int(info.get("team", 0)) if info.get("team") is not None else 0
            entry = {
                "id": int(pid),
                "x": round(x, 1),
                "y": round(y, 1),
                "t": team,
            }
            if info.get("has_ball"):
                entry["b"] = 1
            players_this_frame.append(entry)

        # Tracked player position (for heatmap) — only on heatmap-stride frames
        if target_positions is None and emit_heatmap and i in tracked_bboxes:
            sx, sy, sw, sh = tracked_bboxes[i]
            matched = _find_matched_player(frame_players or {}, (sx, sy, sw, sh))
            if matched:
                mm = matched.get("position_minimap")
                tr = matched.get("position_transformed")
                raw_pos = mm if mm is not None else tr
                if raw_pos is not None:
                    norm_res = pitch_normalizer.normalize(raw_pos, allow_run_off=True, source_unit_hint="centimeters" if mm is not None else None)
                    if norm_res is not None and norm_res.is_valid:
                        tx = (norm_res.x_m + 7.5) * 100.0
                        ty = (norm_res.y_m + 1.0) * 100.0
                        tracked_positions.append([round(tx, 1), round(ty, 1)])

        if target_positions is not None:
            point = target_positions.get(i)
            if point is not None:
                tx, ty = (point[0] + 7.5) * 100.0, (point[1] + 1.0) * 100.0
                if emit_heatmap:
                    tracked_positions.append([round(tx, 1), round(ty, 1)])
                if emit_minimap:
                    players_this_frame.append({'id': -1, 'x': round(tx, 1),
                                               'y': round(ty, 1), 't': 0, 'tr': 1})

        # Per-minimap-sample bookkeeping
        if emit_minimap:
            # Mark ONLY the tracked player so the frontend can highlight it.
            # BUG (fixed): the old check `p["id"] in (frame_players or {})`
            # was true for EVERY player (all ids are keys of frame_players),
            # so all dots got tr=1 and the frontend's "if p.tr → continue"
            # loop skipped all of them, leaving only the last one visible.
            if target_positions is None and i in tracked_bboxes:
                sx, sy, sw, sh = tracked_bboxes[i]
                matched = _find_matched_player(
                    frame_players or {}, (sx, sy, sw, sh)
                )
                if matched:
                    # Identify the pid whose info object is the matched one
                    matched_pid = None
                    for pid, info in (frame_players or {}).items():
                        if info is matched:
                            matched_pid = int(pid)
                            break
                    if matched_pid is not None:
                        for p in players_this_frame:
                            if p["id"] == matched_pid:
                                p["tr"] = 1
                                break

            minimap_frames.append(players_this_frame)
            minimap_sampled_indices.append(i)

            # Ball — same key-lookup order as players, same unit normalisation
            bx_data = None
            for _, b in (tracks["ball"][i] if i < len(tracks["ball"]) else {}).items():
                if not b or b.get("panorama_outside"):
                    continue
                b_mm = b.get("position_minimap")
                b_tr = b.get("position_transformed")
                raw_b = b_mm if b_mm is not None else b_tr
                if raw_b is not None:
                    b_norm = pitch_normalizer.normalize(raw_b, allow_run_off=True, source_unit_hint="centimeters" if b_mm is not None else None)
                    if b_norm is not None and b_norm.is_valid:
                        bx = (b_norm.x_m + 7.5) * 100.0
                        by = (b_norm.y_m + 1.0) * 100.0
                        bx_data = [round(bx, 1), round(by, 1)]
                        break
            ball_path.append(bx_data)

    team_colors_hex = {
        str(k): bgr_to_hex(v) for k, v in team_colors.items()
    } if team_colors else {}

    # Downsample team_control to match the minimap sample rate. The full
    # array is one int per frame — for a 3h match that's 270K ints, ~800KB
    # of JSON the frontend never actually indexes per-frame anyway.
    team_control_sampled = [
        int((team_control or [0] * (i + 1))[i]) if i < len(team_control or [])
        else 0
        for i in minimap_sampled_indices
    ] if team_control else []

    minimap_payload = {
        "pitch":         {"length": pitch_length, "width": pitch_width, "unit": "cm"},
        "fps":           round(float(fps), 3),
        "total_frames":  int(total),
        # Frames are sampled — frontend should pick nearest-by-time, not
        # treat array index as frame index.
        "sample_stride": minimap_stride,
        "sample_indices": minimap_sampled_indices,
        # match_periods enables rendered-mp4-currentTime → original-frame
        # mapping on the frontend. Without it, after halftime is stripped
        # from the mp4 the minimap would lag the video by the halftime
        # length. Format: [[start_frame, end_frame], ...] in ORIGINAL frames.
        "match_periods": [list(p) for p in (match_periods or [])],
        "team_colors":   team_colors_hex,
        "frames":        minimap_frames,
        "ball":          ball_path,
        # team_control is now aligned 1:1 with `frames` / `sample_indices`,
        # not with the original frame range.
        "team_control":  team_control_sampled,
    }

    if tracks.get("map_projection"):
        minimap_payload["projection"] = tracks["map_projection"]
        minimap_payload["calibration_tier"] = "REDUCED_ACCURACY"

    heatmap_payload = {
        "pitch":     {"length": pitch_length, "width": pitch_width, "unit": "cm"},
        "positions": tracked_positions,
    }

    if approximate_from_tracks and fps > 0 and not all(minimap_frames):
        try:
            from .grassroots_minimap_export import add_tracking_minimap

            add_tracking_minimap(minimap_payload, tracks["players"], tracked_bboxes)
        except Exception as exc:
            print(f"[WARN] Approximate minimap unavailable (non-fatal): {exc}")

    if panorama_video_path:
        try:
            from .field_panorama import add_panorama_samples

            add_panorama_samples(
                minimap_payload,
                panorama_video_path,
                tracks["players"],
                tracked_bboxes,
                prepared=prepared_panorama,
                ball=tracks.get("ball"),
            )
        except Exception as exc:
            print(f"[WARN] Panorama minimap unavailable (non-fatal): {exc}")

    # Write locally first
    mm_local = output_dir / "minimap_positions.json"
    hm_local = output_dir / "heatmap_positions.json"
    mm_local.write_text(json.dumps(minimap_payload, separators=(",", ":")))
    hm_local.write_text(json.dumps(heatmap_payload, separators=(",", ":")))

    mm_size = mm_local.stat().st_size / 1024
    hm_size = hm_local.stat().st_size / 1024
    print(f"[INFO] Exported minimap_positions.json ({mm_size:.0f} KB), "
          f"heatmap_positions.json ({hm_size:.0f} KB)")

    # Upload to R2
    mm_url = hm_url = None
    try:
        from ..storage.r2 import upload_to_r2
        mm_url = upload_to_r2(mm_local, f"{session_id}/minimap_positions.json")
        hm_url = upload_to_r2(hm_local, f"{session_id}/heatmap_positions.json")
    except Exception as exc:
        print(f"[WARN] position JSON R2 upload failed: {exc}")

    return mm_url, hm_url


def _export_overlay_json(session_id: str, tracks: dict, tracked_bboxes: dict, fps: float, total: int, output_dir: Path, orig_w: int, orig_h: int, team_colors: dict = None) -> str | None:
    import json
    frames_data = []
    
    for i in range(total):
        frame_players = tracks["players"][i] if i < len(tracks["players"]) else {}
        
        # Target
        target_bbox = None
        if i in tracked_bboxes:
            sx, sy, sw, sh = tracked_bboxes[i]
            target_bbox = [round(sx, 1), round(sy, 1), round(sw, 1), round(sh, 1)]
            
        # Players: [id, x1, y1, x2, y2, team, has_ball]
        p_list = []
        for pid, info in (frame_players or {}).items():
            bbox = info.get("bbox")
            if not bbox or len(bbox) < 4:
                continue
            team = int(info.get("team", 0)) if info.get("team") is not None else 0
            has_ball = 1 if info.get("has_ball") else 0
            # Convert bbox (x1, y1, x2, y2) to round
            p_list.append([
                int(pid),
                round(bbox[0], 1), round(bbox[1], 1),
                round(bbox[2], 1), round(bbox[3], 1),
                team, has_ball
            ])
            
        # Ball: [x1, y1, x2, y2]
        ball_bbox = None
        if tracks.get("ball") and i < len(tracks["ball"]):
            for _, info in (tracks["ball"][i] or {}).items():
                if info and "bbox" in info:
                    bbox = info["bbox"]
                    if len(bbox) >= 4:
                        ball_bbox = [round(bbox[0], 1), round(bbox[1], 1), round(bbox[2], 1), round(bbox[3], 1)]
                        break

        frames_data.append([target_bbox, p_list, ball_bbox])
        
    team_colors_hex = {
        str(k): bgr_to_hex(v) for k, v in team_colors.items()
    } if team_colors else {}

    payload = {
        "fps": round(fps, 2),
        "resolution": [orig_w, orig_h],
        "team_colors": team_colors_hex,
        "frames": frames_data
    }
    
    local_path = output_dir / "overlay_bboxes.json"
    local_path.write_text(json.dumps(payload, separators=(",", ":")))
    
    try:
        from ..storage.r2 import upload_to_r2
        return upload_to_r2(local_path, f"{session_id}/overlay_bboxes.json")
    except Exception as exc:
        print(f"[WARN] overlay JSON R2 upload failed: {exc}")
        return None


def run_heatmap(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """生成被追踪球员的热力图 PNG（基于 minimap 坐标）"""
    try:
        sm.update_task(session_id, task_id, status="running", progress=10)
        data = _load_cache(session)
        tracks, tracked_bboxes = data["tracks"], data["tracked_bboxes"]

        # 收集 minimap 位置点 (带帧索引以便做时空插值)
        heatmap_frame_dict = {}
        for i in range(len(tracks["players"])):
            if i not in tracked_bboxes:
                continue
            sx, sy, sw, sh = tracked_bboxes[i]
            info = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
            if info:
                pos = info.get("position_minimap") or info.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(p) for p in pos):
                    heatmap_frame_dict[i] = pos

        sm.update_task(session_id, task_id, progress=50)

        output_path = sm.session_output_dir(session_id) / "heatmap.png"

        try:
            from .heatmap_stabilizer import HeatmapSpatialStabilizer
            stabilizer = HeatmapSpatialStabilizer()
            stabilizer.render(heatmap_frame_dict, output_path, prefer_sports=HAS_SPORTS)
        except Exception as err:
            # 安全回退
            pts_list = list(heatmap_frame_dict.values())
            if HAS_SPORTS and len(pts_list) > 10:
                config = SoccerPitchConfiguration()
                _draw_heatmap_sports(pts_list, config, output_path)
            else:
                _draw_heatmap_matplotlib(pts_list, output_path)

        _finish_task(sm, session_id, task_id, output_path)

    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("heatmap", session_id, exc)


def _draw_heatmap_sports(points: list, config, output_path: Path):
    """利用 roboflow/sports 库在球场图上绘制 KDE 热力图"""
    pitch = draw_pitch(config=config)
    h, w  = pitch.shape[:2]
    pts   = np.array(points)

    # 用白点构建灰度密度图
    blank  = np.zeros_like(pitch)
    white  = sv.Color.from_hex("#FFFFFF")
    sample = pts[::2] if len(pts) > 300 else pts
    dot_layer = draw_points_on_pitch(config=config, xy=sample,
                                     face_color=white, edge_color=white,
                                     radius=2, pitch=blank)
    gray    = cv2.cvtColor(dot_layer, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (101, 101), 0)
    normed  = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hmap    = cv2.applyColorMap(normed, cv2.COLORMAP_JET)

    mask   = normed > 20
    result = pitch.copy()
    result[mask] = cv2.addWeighted(pitch[mask], 0.35, hmap[mask], 0.65, 0)
    cv2.imwrite(str(output_path), result)


def _draw_heatmap_matplotlib(points: list, output_path: Path):
    """无 sports 库时的备用方案（matplotlib KDE）"""
    fig, ax = plt.subplots(figsize=(12, 8), facecolor="#2d6a1e")
    ax.set_facecolor("#2d6a1e")
    # 球场线条（简化版）
    for rect in [plt.Rectangle((0,0), 105, 68, fill=False, ec="white", lw=2),
                 plt.Rectangle((0,23.2), 16.5, 21.6, fill=False, ec="white"),
                 plt.Rectangle((88.5,23.2), 16.5, 21.6, fill=False, ec="white")]:
        ax.add_patch(rect)

    if len(points) > 10:
        pts = np.array(points)
        sns.kdeplot(x=pts[:,0], y=pts[:,1], fill=True, cmap="Reds",
                    alpha=0.75, ax=ax, bw_adjust=0.5)
        ax.scatter(pts[::8,0], pts[::8,1], c="white", s=4, alpha=0.25)

    ax.set_xlim(0, 105); ax.set_ylim(0, 68)
    ax.set_title("Player Heatmap", color="white", fontsize=16, fontweight="bold")
    ax.set_xlabel("Length (m)", color="white"); ax.set_ylabel("Width (m)", color="white")
    ax.tick_params(colors="white")
    plt.tight_layout()
    from server.pipeline.localized_media import save_chart
    save_chart(fig, str(output_path), dpi=150, bbox_inches="tight")
    plt.close()


# ── 3b. 速度 & 距离图表 ────────────────────────────────────────────────────

def run_speed_chart(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """生成速度曲线 + 累计跑动距离双图 PNG"""
    try:
        sm.update_task(session_id, task_id, status="running", progress=10)
        data = _load_cache(session)
        tracks, tracked_bboxes = data["tracks"], data["tracked_bboxes"]
        fps = float(session.get("video_fps") or 25.0)

        speeds, distances, times = [], [], []
        for i in range(len(tracks["players"])):
            t = i / fps
            info = None
            if i in tracked_bboxes:
                sx, sy, sw, sh = tracked_bboxes[i]
                info = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
            speeds.append(   info.get("speed",    0) if info else 0)
            prev_d = distances[-1] if distances else 0
            distances.append(info.get("distance", prev_d) if info else prev_d)
            times.append(t)

        sm.update_task(session_id, task_id, progress=55)

        from server.pipeline.speed_telemetry_engine import SpeedTelemetryEngine
        engine = SpeedTelemetryEngine(fps=fps, target_downsample_points=150)
        telemetry = engine.process_telemetry(speeds, distances)

        output_path = sm.session_output_dir(session_id) / "speed_chart.png"
        engine.render_chart(telemetry, output_path)

        result_payload = {
            "max_speed_kmh": telemetry["max_speed_kmh"],
            "avg_speed_kmh": telemetry["avg_speed_kmh"],
            "total_distance_m": telemetry["total_distance_m"],
            "zone_breakdown": telemetry["zone_breakdown"],
            "downsampled_timeline": telemetry["downsampled_timeline"],
        }

        _finish_task(sm, session_id, task_id, output_path, result=result_payload)

    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("speed_chart", session_id, exc)


def _draw_speed_chart(times: list, speeds: list, distances: list, output_path: Path):
    BG      = "#1a1a2e"
    PANEL   = "#16213e"
    RED     = "#e74c3c"
    BLUE    = "#3498db"
    YELLOW  = "#f1c40f"
    CYAN    = "#1abc9c"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 9), facecolor=BG, sharex=True)
    fig.subplots_adjust(hspace=0.08)

    # 速度图
    ax1.set_facecolor(PANEL)
    ax1.plot(times, speeds, color=RED, linewidth=1.4, label="Speed (km/h)")
    ax1.fill_between(times, speeds, alpha=0.12, color=RED)
    ax1.axhline(y=24, color=YELLOW, ls="--", lw=1.2, alpha=0.8, label="Sprint (24 km/h)")
    ax1.axhline(y=7,  color=CYAN,   ls=":",  lw=1.0, alpha=0.6, label="Walking (7 km/h)")
    # 高亮冲刺区域
    speeds_arr = np.array(speeds)
    ax1.fill_between(times, speeds_arr, 24,
                     where=speeds_arr >= 24, alpha=0.25, color=YELLOW, label="Sprint zone")
    ax1.set_ylabel("Speed (km/h)", color="white", fontsize=11)
    ax1.set_title("Tracked Player — Speed & Distance", color="white",
                  fontsize=14, fontweight="bold", pad=10)
    ax1.legend(facecolor=PANEL, labelcolor="white", fontsize=9, loc="upper right")
    _style_ax(ax1)

    # 距离图（渐变色）
    ax2.set_facecolor(PANEL)
    ax2.plot(times, distances, color=BLUE, linewidth=2, label="Cumulative distance (m)")
    ax2.fill_between(times, distances, alpha=0.15, color=BLUE)
    ax2.set_ylabel("Distance (m)", color="white", fontsize=11)
    ax2.set_xlabel("Time (s)",     color="white", fontsize=11)
    ax2.legend(facecolor=PANEL, labelcolor="white", fontsize=9)
    _style_ax(ax2)

    from server.pipeline.localized_media import save_chart
    save_chart(fig, str(output_path), dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()


def _style_ax(ax):
    ax.tick_params(colors="white", labelsize=9)
    ax.grid(alpha=0.15, color="white")
    for spine in ax.spines.values():
        spine.set_color("#444")


# ── 3c. 控球率统计 ────────────────────────────────────────────────────────

def run_possession_stats(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """生成控球率饼图 PNG，并把数字结果存入 task.result"""
    try:
        sm.update_task(session_id, task_id, status="running", progress=20)
        data = _load_cache(session)
        team_control = np.array(data["team_control"])
        periods = [(s["start_frame"], s["end_frame"]) for s in data.get("segments") or []
                   if s["type"] in _MATCH_SEGMENT_TYPES]
        if periods:
            team_control = np.concatenate([team_control[a:b] for a,b in periods])
        if not team_control.size:
            raise ValueError("No match frames available for possession statistics")
        hex_colors   = data["team_colors_hex"]

        t1  = int(np.sum(team_control == 1))
        fps = float(session.get("video_fps") or 25.0)
        t2  = int(np.sum(team_control == 2))
        neu = int(np.sum(team_control == 0))
        total = t1 + t2 + neu or 1

        t1_pct, t2_pct = _normalize_team_possession(t1, t2)
        result_data = {
            "control_method": data.get("control_method", "legacy"),
            "control_coverage_pct": round((t1+t2) / total * 100, 1),
            "team1_pct":     t1_pct,
            "team2_pct":     t2_pct,
            "neutral_pct":   0.0,
            "team1_color":   hex_colors.get(1, "#3498db"),
            "team2_color":   hex_colors.get(2, "#e74c3c"),
            "team1_seconds": round(t1  / fps, 1),
            "team2_seconds": round(t2  / fps, 1),
        }

        output_path = sm.session_output_dir(session_id) / "possession_chart.png"
        _draw_possession_chart(result_data, t1, t2, neu, output_path)

        _finish_task(sm, session_id, task_id, output_path, result=result_data)

    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("possession_stats", session_id, exc)


def _normalize_team_possession(t1: int, t2: int) -> tuple[float, float]:
    """Normalize Team 1 + Team 2 possession to 100.0% (no unknown/neutral slice)."""
    known = int(t1) + int(t2)
    if known <= 0:
        return 0.0, 0.0
    t1_pct = round(100.0 * int(t1) / known, 1)
    return t1_pct, round(100.0 - t1_pct, 1)


def _draw_possession_chart(data: dict, t1: int, t2: int, neu: int, output_path: Path):
    BG = "#1a1a2e"
    fig, (ax_pie, ax_bar) = plt.subplots(1, 2, figsize=(13, 6), facecolor=BG)

    known = t1 + t2
    ax_pie.set_facecolor(BG)
    ax_pie.set_axis_off()
    ax_pie.set_title("Ball Possession", color="white", fontsize=14, fontweight="bold", pad=15)
    if known > 0:
        t1_pct, t2_pct = _normalize_team_possession(t1, t2)
        wedges, _ = ax_pie.pie([t1, t2], colors=[data["team1_color"], data["team2_color"]],
                               startangle=90, wedgeprops=dict(width=.25, edgecolor=BG))
        ax_pie.legend(wedges, [f"Team 1 {t1_pct:.1f}%", f"Team 2 {t2_pct:.1f}%"],
                      loc="lower center", bbox_to_anchor=(.5, -.1), ncol=2,
                      frameon=False, labelcolor="white", fontsize=11)
        ax_pie.text(.5, .53, f"{t1_pct:.0f}% : {t2_pct:.0f}%", transform=ax_pie.transAxes,
                    ha="center", va="center", fontsize=30, color="#7dd3fc", fontweight="bold")
        ax_pie.text(.5, .39, "Team 1 vs Team 2", transform=ax_pie.transAxes,
                    ha="center", fontsize=12, color="white")
    else:
        ax_pie.text(.5, .50, "No possession data", transform=ax_pie.transAxes,
                    ha="center", va="center", fontsize=14, color="#94a3b8")

    # 横条形图（时间）
    ax_bar.set_facecolor(BG)
    teams   = ["Team 1", "Team 2"]
    seconds = [data["team1_seconds"], data["team2_seconds"]]
    bars = ax_bar.barh(teams, seconds, color=[data["team1_color"], data["team2_color"]],
                       edgecolor="white", linewidth=0.8, height=0.45)
    ax_bar.set_xlim(0, max(1, max(seconds) * 1.35))
    for bar, sec in zip(bars, seconds):
        ax_bar.text(bar.get_width() + ax_bar.get_xlim()[1] * .025, bar.get_y() + bar.get_height()/2,
                    f"{sec}s", va="center", color="white", fontsize=11)
    ax_bar.set_xlabel("Possession time (s)", color="white", fontsize=11)
    ax_bar.set_title("Possession by Time", color="white", fontsize=14, fontweight="bold", pad=15)
    ax_bar.tick_params(colors="white"); ax_bar.grid(axis="x", alpha=0.2, color="white")
    for sp in ax_bar.spines.values(): sp.set_color("#444")

    plt.tight_layout(pad=2.5)
    from server.pipeline.localized_media import save_chart
    save_chart(fig, str(output_path), dpi=150, bbox_inches="tight", facecolor=BG)
    plt.close()


# ── 3d. 小地图轨迹回放 ────────────────────────────────────────────────────

def run_minimap_replay(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    生成 2D 战术小地图动态回放视频 MP4（纯 OpenCV 高速渲染 + O(1) 内存流式管道）。
    包含红蓝球员跑动标记、被追踪目标金色光环、足球动态轨迹拖尾、实时控球率 HUD 与时间戳。
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=10)
        data = _load_cache(session)
        tracks = data.get("tracks", {})
        tracked_bboxes = data.get("tracked_bboxes", {})
        team_control = np.array(data.get("team_control", []))
        team_colors = data.get("team_colors_hex", {})
        fps = float(session.get("video_fps") or 25.0)

        output_path = sm.session_output_dir(session_id) / "minimap_replay.mp4"

        from server.pipeline.minimap_replay_generator import MinimapReplayGenerator
        generator = MinimapReplayGenerator(
            tracks=tracks,
            tracked_bboxes=tracked_bboxes,
            team_control=team_control,
            team_colors_hex=team_colors,
            fps=fps,
        )

        from .localized_media import chinese_font
        zh_path = output_path.with_suffix(".zh.mp4")
        zh_path.unlink(missing_ok=True)
        variants = [("en", output_path)]
        if chinese_font():
            variants.append(("zh", zh_path))
        for index, (language, destination) in enumerate(variants):
            generator.language = language

            def _progress(done, total, offset=index):
                pct = 10 + int(80 * (offset + done / max(total, 1)) / len(variants))
                sm.update_task(session_id, task_id, progress=pct)

            if not generator.render_video_streaming(destination, progress_cb=_progress) or not destination.is_file():
                raise RuntimeError(f"Failed to generate {language} minimap replay")

        result_data = {
            "total_frames": generator.total_frames,
            "duration_sec": round(generator.total_frames / max(fps, 1.0), 1),
            "video_fps": fps,
            "resolution": [generator.width, generator.height],
        }

        _finish_task(sm, session_id, task_id, output_path, result=result_data)

    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("minimap_replay", session_id, exc)
# 工具函数
# ═══════════════════════════════════════════════════════════════════════





# ── 3e. 冲刺爆发统计 ──────────────────────────────────────────────────────────

def run_sprint_analysis(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    统计被追踪球员的高强度冲刺爆发（>=24 km/h，持续 >=0.8s，包含微迟滞去抖）：
    输出冲刺次数、平均与最大持续时间、冲刺跑动距离及每次冲刺的球场小地图路径。
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=10)
        data = _load_cache(session)
        tracks, tracked_bboxes = data["tracks"], data["tracked_bboxes"]
        fps = float(session.get("video_fps") or 25.0)

        # 收集每帧的速度和位置（基于 minimap 坐标）
        speeds, positions = [], []
        for i in range(len(tracks["players"])):
            info = None
            if i in tracked_bboxes:
                sx, sy, sw, sh = tracked_bboxes[i]
                info = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
            speeds.append(info.get("speed", 0) if info else 0)
            pos = None
            if info:
                pos = info.get("position_minimap") or info.get("position_transformed")
            positions.append(pos if (pos and len(pos) == 2
                                     and not any(np.isnan(p) for p in pos)) else None)

        sm.update_task(session_id, task_id, progress=40)

        from server.pipeline.sprint_burst_debouncer import SprintBurstDebouncer
        debouncer = SprintBurstDebouncer(
            sprint_speed_kmh=24.0,
            min_duration_s=0.8,
            max_dropout_frames=3,
            dropout_speed_floor_kmh=20.0,
            fps=fps,
        )
        result_data = debouncer.detect_sprints(speeds, positions)

        sm.update_task(session_id, task_id, progress=75)

        output_path = sm.session_output_dir(session_id) / "sprint_analysis.png"
        debouncer.render_visualization(result_data["segments"], result_data, output_path)

        _finish_task(sm, session_id, task_id, output_path, result=result_data)

    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("sprint_analysis", session_id, exc)


def _draw_sprint_chart(segments: list, stats: dict, output_path: Path):
    BG    = "#1a1a2e"
    GREEN = "#2d6a1e"
    RED   = "#e74c3c"
    GOLD  = "#f1c40f"

    if HAS_SPORTS and segments:
        config = SoccerPitchConfiguration()
        pitch  = draw_pitch(config=config)
        colors = [
            sv.Color.from_hex(c) for c in
            ["#e74c3c", "#e67e22", "#f1c40f", "#2ecc71", "#3498db",
             "#9b59b6", "#1abc9c", "#e91e63", "#ff5722", "#607d8b"]
        ]
        for idx, (_, _, pts) in enumerate(segments):
            col = colors[idx % len(colors)]
            xy  = np.array(pts)
            pitch = draw_points_on_pitch(config=config, xy=xy,
                                          face_color=col, edge_color=col,
                                          radius=3, pitch=pitch)
            # 连线路径
            for j in range(len(pts) - 1):
                p1 = config.scale(pts[j])
                p2 = config.scale(pts[j+1])
                cv2.line(pitch, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])),
                         (col.r, col.g, col.b), 2)

        # 文字叠加统计
        h = pitch.shape[0]
        font = cv2.FONT_HERSHEY_SIMPLEX
        lines = [
            f"Sprint Bursts:  {stats['sprint_count']}",
            f"Avg Duration:   {stats['avg_duration_s']}s",
            f"Max Duration:   {stats['max_duration_s']}s",
            f"Max Speed:      {stats['max_speed_kmh']} km/h",
        ]
        for li, txt in enumerate(lines):
            cv2.putText(pitch, txt, (10, h - 20 - li * 24),
                        font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(output_path), pitch)
        return

    # 备用：matplotlib
    fig, ax = plt.subplots(figsize=(12, 8), facecolor=BG)
    ax.set_facecolor(GREEN)
    for rect in [plt.Rectangle((0, 0), 105, 68, fill=False, ec="white", lw=2),
                 plt.Rectangle((0, 23.2), 16.5, 21.6, fill=False, ec="white"),
                 plt.Rectangle((88.5, 23.2), 16.5, 21.6, fill=False, ec="white")]:
        ax.add_patch(rect)
    palette = [RED, "#e67e22", GOLD, "#2ecc71", "#3498db"]
    for idx, (_, _, pts) in enumerate(segments):
        col  = palette[idx % len(palette)]
        pts_arr = np.array(pts)
        ax.plot(pts_arr[:, 0], pts_arr[:, 1], color=col, lw=2, alpha=0.85)
        ax.scatter(pts_arr[0, 0], pts_arr[0, 1], c=col, s=60, zorder=5)
    ax.set_xlim(0, 105); ax.set_ylim(0, 68)
    info = (f"Sprint Bursts: {stats['sprint_count']}   "
            f"Avg: {stats['avg_duration_s']}s   "
            f"Max Speed: {stats['max_speed_kmh']} km/h")
    ax.set_title(f"Sprint Analysis\n{info}", color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    plt.tight_layout()
    from server.pipeline.localized_media import save_chart
    save_chart(fig, str(output_path), dpi=150, bbox_inches="tight")
    plt.close()


# ── 3f. 防线渗透统计 ──────────────────────────────────────────────────────────

def run_defensive_line(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    防线渗透统计：自动解析攻防朝向，动态提取对方最后一道防线（前四名后卫），
    精准识别持球/跑位球员越过防线的渗透事件，并生成带攻守朝向指引的战术图与事件时间轴。
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=10)
        data = _load_cache(session)
        tracks, tracked_bboxes = data["tracks"], data["tracked_bboxes"]
        fps = float(session.get("video_fps") or 25.0)

        sm.update_task(session_id, task_id, progress=25)

        # 确定追踪球员的队伍（取最频繁的队伍标签）
        tracked_teams = []
        for i in range(len(tracks["players"])):
            if i not in tracked_bboxes: continue
            sx, sy, sw, sh = tracked_bboxes[i]
            info = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
            if info and info.get("team"):
                tracked_teams.append(info["team"])
        if tracked_teams.count(1) == tracked_teams.count(2):
            raise ValueError("Cannot determine the tracked player's team")
        tracked_team = 1 if tracked_teams.count(1) > tracked_teams.count(2) else 2
        opponent_team = 2 if tracked_team == 1 else 1

        from server.pipeline.defensive_line_analyzer import DefensiveLineAnalyzer
        analyzer = DefensiveLineAnalyzer(defender_count=4, min_consecutive_frames=3, fps=fps)

        # 自动判定攻守朝向（'right' / 'left'）
        attacking_direction = analyzer.resolve_attack_direction(tracks, tracked_team, opponent_team)

        sm.update_task(session_id, task_id, progress=50)

        # 计算双向防线序列与渗透事件
        frame_data = analyzer.compute_defensive_line_series(
            tracks, tracked_bboxes, tracked_team, opponent_team, attacking_direction
        )
        result_data = analyzer.detect_penetration_events(
            frame_data, attacking_direction, tracked_team, opponent_team
        )

        sm.update_task(session_id, task_id, progress=80)

        output_path = sm.session_output_dir(session_id) / "defensive_line.png"
        analyzer.render_visualization(frame_data, result_data, output_path)

        _finish_task(sm, session_id, task_id, output_path, result=result_data)

    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("defensive_line", session_id, exc)


def _draw_defensive_line_chart(frame_data: list, penetrations: list,
                                stats: dict, output_path: Path):
    BG    = "#1a1a2e"
    GREEN = "#2d6a1e"
    RED   = "#e74c3c"
    CYAN  = "#00e5ff"
    GOLD  = "#f1c40f"

    # 提取追踪球员轨迹
    track_pts = [fd[2] for fd in frame_data if fd is not None]

    if HAS_SPORTS and track_pts:
        config = SoccerPitchConfiguration()
        pitch  = draw_pitch(config=config)

        # 画追踪球员路径（白色）
        white = sv.Color.from_hex("#FFFFFF")
        track_arr = np.array(track_pts[::3])  # 每3帧取一个点
        if len(track_arr) > 0:
            pitch = draw_points_on_pitch(config=config, xy=track_arr,
                                          face_color=white, edge_color=white,
                                          radius=2, pitch=pitch)

        # 画渗透点（红色爆炸点）
        if penetrations:
            red = sv.Color.from_hex(RED)
            pens_arr = np.array(penetrations)
            pitch = draw_points_on_pitch(config=config, xy=pens_arr,
                                          face_color=red, edge_color=red,
                                          radius=6, pitch=pitch)

        # 防线平均位置（取所有有效帧的中位数）
        dxs = [fd[1] for fd in frame_data if fd is not None]
        if dxs:
            median_dx = float(np.median(dxs))
            p_left  = config.scale([median_dx, 0])
            p_right = config.scale([median_dx, 68])
            cv2.line(pitch,
                     (int(p_left[0]),  int(p_left[1])),
                     (int(p_right[0]), int(p_right[1])),
                     (0, 229, 255), 2, cv2.LINE_AA)

        h = pitch.shape[0]
        font = cv2.FONT_HERSHEY_SIMPLEX
        lines = [
            f"Penetrations:  {stats['penetration_count']}",
            f"Tracked Team:  {stats['tracked_team']}",
            f"Opponent Team: {stats['opponent_team']}",
        ]
        for li, txt in enumerate(lines):
            cv2.putText(pitch, txt, (10, h - 20 - li * 24),
                        font, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(output_path), pitch)
        return

    # 备用 matplotlib
    fig, ax = plt.subplots(figsize=(12, 8), facecolor=BG)
    ax.set_facecolor(GREEN)
    for rect in [plt.Rectangle((0, 0), 105, 68, fill=False, ec="white", lw=2),
                 plt.Rectangle((0, 23.2), 16.5, 21.6, fill=False, ec="white"),
                 plt.Rectangle((88.5, 23.2), 16.5, 21.6, fill=False, ec="white")]:
        ax.add_patch(rect)

    if track_pts:
        tp = np.array(track_pts[::3])
        ax.plot(tp[:, 0], tp[:, 1], color="white", lw=1.2, alpha=0.6)

    dxs = [fd[1] for fd in frame_data if fd is not None]
    if dxs:
        median_dx = float(np.median(dxs))
        ax.axvline(x=median_dx, color=CYAN, lw=2, ls="--", label="Avg defense line")

    if penetrations:
        px = [p[0] for p in penetrations]; py = [p[1] for p in penetrations]
        ax.scatter(px, py, c=RED, s=120, zorder=6, marker="*", label="Penetration")

    ax.set_xlim(0, 105); ax.set_ylim(0, 68)
    ax.set_title(f"Defensive Line Penetration — {stats['penetration_count']} penetration(s)",
                 color="white", fontsize=13, fontweight="bold")
    ax.legend(facecolor=BG, labelcolor="white", fontsize=9)
    ax.tick_params(colors="white")
    plt.tight_layout()
    from server.pipeline.localized_media import save_chart
    save_chart(fig, str(output_path), dpi=150, bbox_inches="tight")
    plt.close()


def run_spatial_zone_radar(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Generates 20-zone Juego de Posición (JDP) spatial radar analytics.
    Evaluates player spatial presence across attacking, middle, and defensive channels,
    including Zone 14 and half-spaces.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracks, tracked_bboxes = data.get("tracks", {}), data.get("tracked_bboxes", {})

        from .tactical_brain.telemetry_translator import resolve_jdp_zone

        zone_counts = {}
        total_pts = 0
        players_list = tracks.get("players", [])
        for i in range(len(players_list)):
            if i not in tracked_bboxes:
                continue
            sx, sy, sw, sh = tracked_bboxes[i]
            info = _find_matched_player(players_list[i], (sx, sy, sw, sh))
            if info:
                pos = info.get("position_minimap") or info.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(p) for p in pos):
                    zone = resolve_jdp_zone(float(pos[0]), float(pos[1]))
                    zone_counts[zone] = zone_counts.get(zone, 0) + 1
                    total_pts += 1

        sm.update_task(session_id, task_id, progress=50)

        zone14_count = zone_counts.get("zone_14", 0)
        halfspace_count = sum(c for z, c in zone_counts.items() if "half_space" in z)
        def_count = sum(c for z, c in zone_counts.items() if z.startswith("defensive_third"))
        mid_count = sum(c for z, c in zone_counts.items() if z.startswith("middle_third"))
        att_count = sum(c for z, c in zone_counts.items() if z.startswith("attacking_third") or z == "zone_14")

        result_data = {
            "total_samples": total_pts,
            "zone_14_samples": zone14_count,
            "zone_14_pct": round(zone14_count / max(1, total_pts) * 100, 1),
            "halfspace_pct": round(halfspace_count / max(1, total_pts) * 100, 1),
            "defensive_third_pct": round(def_count / max(1, total_pts) * 100, 1),
            "middle_third_pct": round(mid_count / max(1, total_pts) * 100, 1),
            "attacking_third_pct": round(att_count / max(1, total_pts) * 100, 1),
            "zone_distribution": zone_counts,
        }

        output_path = sm.session_output_dir(session_id) / "spatial_radar.png"
        
        fig, ax = plt.subplots(figsize=(10, 6), facecolor="#1a1a2e")
        ax.set_facecolor("#16213e")
        categories = ["Def 3rd", "Mid 3rd", "Att 3rd", "Zone 14", "Half-spaces"]
        values = [
            result_data["defensive_third_pct"],
            result_data["middle_third_pct"],
            result_data["attacking_third_pct"],
            result_data["zone_14_pct"],
            result_data["halfspace_pct"],
        ]
        bars = ax.bar(categories, values, color=["#3b82f6", "#10b981", "#f59e0b", "#ef4444", "#8b5cf6"], width=0.55)
        ax.set_ylim(0, max(max(values or [10]) * 1.25, 20))
        ax.set_ylabel("Presence Percentage (%)", color="white", fontsize=11)
        ax.set_title("20-Zone Juego de Posición (JDP) Spatial Profile", color="white", fontsize=13, fontweight="bold", pad=15)
        ax.tick_params(colors="white")
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom",
                        color="white", fontweight="bold")
        plt.tight_layout()
        from server.pipeline.localized_media import save_chart
        save_chart(fig, str(output_path), dpi=150, bbox_inches="tight")
        plt.close()

        _finish_task(sm, session_id, task_id, output_path, result=result_data)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("spatial_radar", session_id, exc)


def run_pitch_control_voronoi(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Evaluates continuous Spearman pitch control and team territory partitioning.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracks = data.get("tracks", {})

        from .pitch_control import PlayerState, evaluate_pitch_control_grid

        from .canonical_pitch_coordinate_normalizer import CanonicalPitchCoordinateNormalizer
        normalizer = CanonicalPitchCoordinateNormalizer()
        players_list = tracks.get("players", [])
        total_frames = len(players_list)
        rep_frame = total_frames // 2 if total_frames > 0 else 0

        players_data = players_list[rep_frame] if total_frames > 0 else {}
        player_states = []
        for pid, pinfo in players_data.items():
            if not pinfo:
                continue
            pos = normalizer.extract_from_player_info(pinfo)
            if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                team = pinfo.get("team", 0)
                if team not in (1, 2):
                    continue
                team_id = 0 if team == 1 else 1
                player_states.append(PlayerState(
                    id=int(pid) if str(pid).isdigit() else 0,
                    team_id=team_id,
                    x=float(pos[0]),
                    y=float(pos[1]),
                ))

        sm.update_task(session_id, task_id, progress=50)

        if {p.team_id for p in player_states} != {0, 1}:
            raise ValueError("Pitch control requires both teams")
        grid_res = evaluate_pitch_control_grid(player_states, grid_x=21, grid_y=14)
        output_path = sm.session_output_dir(session_id) / "voronoi_pitch_control.png"

        fig, ax = plt.subplots(figsize=(11, 7), facecolor="#1a1a2e")
        ax.set_facecolor("#2d6a1e")
        for rect in [plt.Rectangle((0, 0), 105, 68, fill=False, ec="white", lw=2),
                     plt.Rectangle((0, 23.2), 16.5, 21.6, fill=False, ec="white"),
                     plt.Rectangle((88.5, 23.2), 16.5, 21.6, fill=False, ec="white")]:
            ax.add_patch(rect)

        grid_matrix = np.array(grid_res["grid"])
        im = ax.imshow(grid_matrix, extent=[0, 105, 0, 68], origin="lower", cmap="coolwarm", alpha=0.65, aspect="auto")
        cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.04)
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
        cbar.set_label("P(Home Control)", color="white")

        for p in player_states:
            color = "#3b82f6" if p.team_id == 0 else "#ef4444"
            ax.scatter(p.x, p.y, c=color, s=90, edgecolors="white", lw=1.5, zorder=5)

        ax.set_xlim(0, 105)
        ax.set_ylim(0, 68)
        title = f"Pitch Control & Territory — Home {grid_res['home_territory_pct']}% | Away {grid_res['away_territory_pct']}% | Contested {grid_res['contested_territory_pct']}%"
        ax.set_title(title, color="white", fontsize=12, fontweight="bold")
        ax.tick_params(colors="white")
        plt.tight_layout()
        from server.pipeline.localized_media import save_chart
        save_chart(fig, str(output_path), dpi=150, bbox_inches="tight")
        plt.close()

        result_data = {
            "home_territory_pct": grid_res["home_territory_pct"],
            "away_territory_pct": grid_res["away_territory_pct"],
            "contested_territory_pct": grid_res["contested_territory_pct"],
            "grid_evaluated": True,
        }
        _finish_task(sm, session_id, task_id, output_path, result=result_data)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("voronoi", session_id, exc)


def run_pass_network(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Spot pass events and compute passing network graph.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracks = data.get("tracks", {})

        from .pass_event_detector import PassEventDetector

        from .canonical_pitch_coordinate_normalizer import CanonicalPitchCoordinateNormalizer
        normalizer = CanonicalPitchCoordinateNormalizer()
        players_list = tracks.get("players", [])
        ball_list = tracks.get("ball", [])
        teams = {}
        player_traj = {}
        ball_traj = {}

        for fi, p_frame in enumerate(players_list):
            if not p_frame:
                continue
            frame_players = {}
            for pid, pinfo in p_frame.items():
                if not pinfo:
                    continue
                pos = normalizer.extract_from_player_info(pinfo)
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    frame_players[pid_int] = (float(pos[0]), float(pos[1]))
                    if pinfo.get("team") in (1, 2):
                        teams[pid_int] = int(pinfo["team"])
            if frame_players:
                player_traj[fi] = frame_players

        for fi, b_frame in enumerate(ball_list):
            if not b_frame:
                continue
            for bid, binfo in b_frame.items():
                pos = normalizer.extract_from_player_info(binfo)
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    ball_traj[fi] = (float(pos[0]), float(pos[1]))
                    break

        detector = PassEventDetector()
        passes = detector.detect_passes(ball_traj, player_traj, teams, excluded_controllers=excluded_controllers(tracks))
        known = [team for team in teams.values() if team in (1, 2)]
        if not known:
            raise ValueError("No team assignments for passing network")
        tracked_team = max((1, 2), key=known.count)
        net = detector.build_pass_network(passes, team_id=tracked_team)

        sm.update_task(session_id, task_id, progress=60)

        output_path = sm.session_output_dir(session_id) / "pass_network.png"

        fig, ax = plt.subplots(figsize=(11, 7), facecolor="#1a1a2e")
        ax.set_facecolor("#16213e")
        for rect in [plt.Rectangle((0, 0), 105, 68, fill=False, ec="white", lw=1.5),
                     plt.Rectangle((0, 23.2), 16.5, 21.6, fill=False, ec="white"),
                     plt.Rectangle((88.5, 23.2), 16.5, 21.6, fill=False, ec="white")]:
            ax.add_patch(rect)

        nodes = net.get("nodes", [])
        node_lookup = {}
        for ninfo in nodes:
            pid = ninfo["player_id"]
            cx, cy = ninfo["centroid_xy"]
            node_lookup[pid] = (cx, cy)
            passes_made = ninfo.get("passes_made", 0)
            node_size = max(100, min(800, 100 + passes_made * 40))
            ax.scatter(cx, cy, s=node_size, c="#3b82f6", edgecolors="white", lw=2, zorder=5)
            ax.annotate(f"#{pid}", xy=(cx, cy), xytext=(0, 0), textcoords="offset points",
                        ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=6)

        edges = net.get("edges", [])
        for e in edges:
            src, dst = e["source"], e["target"]
            if src in node_lookup and dst in node_lookup:
                ux, uy = node_lookup[src]
                vx, vy = node_lookup[dst]
                count = e.get("count", 1)
                lw = max(1.0, min(5.0, count * 1.5))
                ax.annotate("", xy=(vx, vy), xytext=(ux, uy),
                            arrowprops=dict(arrowstyle="->", color="#f59e0b", lw=lw, shrinkA=8, shrinkB=8, alpha=0.8),
                            zorder=4)

        ax.set_xlim(0, 105)
        ax.set_ylim(0, 68)
        title = f"Passing Network — Total Passes: {net.get('total_passes', 0)} | Completed: {net.get('completed_passes', 0)} (Acc: {net.get('completion_rate_pct', 0)}%)"
        ax.set_title(title, color="white", fontsize=12, fontweight="bold")
        ax.tick_params(colors="white")
        plt.tight_layout()
        from server.pipeline.localized_media import save_chart
        save_chart(fig, str(output_path), dpi=150, bbox_inches="tight")
        plt.close()

        result_data = {
            "total_passes": net.get("total_passes", 0),
            "completed_passes": net.get("completed_passes", 0),
            "completion_rate_pct": net.get("completion_rate_pct", 0),
            "progressive_passes": net.get("progressive_passes", 0),
            "zone14_entries": net.get("zone14_entries", 0),
            "box_entries": net.get("box_entries", 0),
        }
        _finish_task(sm, session_id, task_id, output_path, result=result_data)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("pass_network", session_id, exc)


def run_shot_xg(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Spot tactical shot events and compute freeze-frame Expected Goals (xG) physics analysis.
    Generates shot_map.png and returns full shooting intelligence metrics.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracks = data.get("tracks", {})

        from .shot_event_detector import ShotEventDetector

        players_list = tracks.get("players", [])
        ball_list = tracks.get("ball", [])
        teams = {}
        player_traj = {}
        ball_traj = {}

        for fi, p_frame in enumerate(players_list):
            if not p_frame:
                continue
            frame_players = {}
            for pid, pinfo in p_frame.items():
                if not pinfo:
                    continue
                pos = pinfo.get("position_minimap") or pinfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    frame_players[pid_int] = (float(pos[0]), float(pos[1]))
                    if pinfo.get("team") in (1, 2):
                        teams[pid_int] = int(pinfo["team"])
            if frame_players:
                player_traj[fi] = frame_players

        for fi, b_frame in enumerate(ball_list):
            if not b_frame:
                continue
            for bid, binfo in b_frame.items():
                pos = binfo.get("position_minimap") or binfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    ball_traj[fi] = (float(pos[0]), float(pos[1]))
                    break
                elif "bbox" in binfo:
                    bx1, by1, bx2, by2 = binfo["bbox"]
                    ball_traj[fi] = (float((bx1 + bx2) / 2.0 / 10.0), float((by1 + by2) / 2.0 / 10.0))
                    break

        fps = float(session.get("video_fps") or 25.0)
        detector = ShotEventDetector(fps=fps)
        shots = detector.detect_shots(ball_traj, player_traj, teams)
        shooting_summary = detector.summarize_shooting_intelligence(shots)

        sm.update_task(session_id, task_id, progress=65)

        output_path = sm.session_output_dir(session_id) / "shot_map.png"
        detector.render_shot_map(shots, output_path)

        # Also persist shot_xg_summary.json
        summary_path = sm.session_output_dir(session_id) / "shot_xg_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(shooting_summary, f, ensure_ascii=False, indent=2, default=_safe_json_default)

        _finish_task(sm, session_id, task_id, output_path, result=shooting_summary)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("shot_xg", session_id, exc)


def run_pressing_intensity(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Spot defensive pressing duel actions and compute Passes Per Defensive Action (PPDA)
    and spatial pressing intensity metrics. Generates pressing_intensity.png and summary JSON.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracks = data.get("tracks", {})

        from .pressing_intensity_engine import PressingIntensityEngine
        from .pass_event_detector import PassEventDetector

        players_list = tracks.get("players", [])
        ball_list = tracks.get("ball", [])
        teams = {}
        player_traj = {}
        ball_traj = {}

        for fi, p_frame in enumerate(players_list):
            if not p_frame:
                continue
            frame_players = {}
            for pid, pinfo in p_frame.items():
                if not pinfo:
                    continue
                pos = pinfo.get("position_minimap") or pinfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    frame_players[pid_int] = (float(pos[0]), float(pos[1]))
                    if pinfo.get("team") in (1, 2):
                        teams[pid_int] = int(pinfo["team"])
            if frame_players:
                player_traj[fi] = frame_players

        for fi, b_frame in enumerate(ball_list):
            if not b_frame:
                continue
            for bid, binfo in b_frame.items():
                pos = binfo.get("position_minimap") or binfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    ball_traj[fi] = (float(pos[0]), float(pos[1]))
                    break
                elif "bbox" in binfo:
                    bx1, by1, bx2, by2 = binfo["bbox"]
                    ball_traj[fi] = (float((bx1 + bx2) / 2.0 / 10.0), float((by1 + by2) / 2.0 / 10.0))
                    break

        fps = float(session.get("video_fps") or 25.0)

        pass_detector = PassEventDetector(fps=fps)
        passes = pass_detector.detect_passes(ball_traj, player_traj, teams, excluded_controllers=excluded_controllers(tracks))
        pass_events_raw = [p.to_dict() for p in passes]

        engine = PressingIntensityEngine(fps=fps)
        pressing_analysis = engine.analyze_match_pressing(
            ball_trajectory=ball_traj,
            player_trajectories=player_traj,
            teams=teams,
            pass_events=pass_events_raw,
        )

        sm.update_task(session_id, task_id, progress=65)

        output_path = sm.session_output_dir(session_id) / "pressing_intensity.png"
        engine.render_pressing_report(pressing_analysis, output_path)

        summary_path = sm.session_output_dir(session_id) / "pressing_ppda_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(pressing_analysis, f, ensure_ascii=False, indent=2, default=_safe_json_default)

        _finish_task(sm, session_id, task_id, output_path, result=pressing_analysis)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("pressing_intensity", session_id, exc)


def run_match_bundle(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Unified Single-Call Match Dossier Zip Packager & Checksum Manifest Generator.
    Aggregates all visual charts, telemetry JSONs, AI markdown report, and video replays
    into a single match_analysis_bundle.zip with root manifest.json.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=20)
        out_dir = sm.session_output_dir(session_id)
        cache_data = None
        try:
            cache_data = _load_cache(session)
        except Exception:
            pass

        from .match_report_bundle_packager import MatchReportBundlePackager

        packager = MatchReportBundlePackager()
        sm.update_task(session_id, task_id, progress=60)
        zip_path, manifest = packager.package_bundle(
            session_id=session_id,
            output_dir=out_dir,
            session=session,
            cache_data=cache_data,
        )

        manifest_dict = manifest.to_dict()
        _finish_task(sm, session_id, task_id, zip_path, result=manifest_dict)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("match_bundle", session_id, exc)


def run_turnover_transition(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Spot defensive turnovers, 5-second post-turnover transition reaction latency (tau_counterpress),
    and fast-break counter-attacks. Generates turnover_transitions.png and summary JSON.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracks = data.get("tracks", {})

        from .turnover_transition_spotter import TurnoverTransitionSpotter

        players_list = tracks.get("players", [])
        ball_list = tracks.get("ball", [])
        teams = {}
        player_traj = {}
        ball_traj = {}

        for fi, p_frame in enumerate(players_list):
            if not p_frame:
                continue
            frame_players = {}
            for pid, pinfo in p_frame.items():
                if not pinfo:
                    continue
                pos = pinfo.get("position_minimap") or pinfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    frame_players[pid_int] = (float(pos[0]), float(pos[1]))
                    if pinfo.get("team") in (1, 2):
                        teams[pid_int] = int(pinfo["team"])
            if frame_players:
                player_traj[fi] = frame_players

        for fi, b_frame in enumerate(ball_list):
            if not b_frame:
                continue
            for bid, binfo in b_frame.items():
                pos = binfo.get("position_minimap") or binfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    ball_traj[fi] = (float(pos[0]), float(pos[1]))
                    break
                elif "bbox" in binfo and len(binfo["bbox"]) == 4:
                    bx1, by1, bx2, by2 = binfo["bbox"]
                    ball_traj[fi] = (float((bx1 + bx2) / 2.0 / 10.0), float((by1 + by2) / 2.0 / 10.0))
                    break

        fps = float(session.get("video_fps") or 25.0)

        spotter = TurnoverTransitionSpotter(fps=fps)
        turnovers = spotter.spot_turnovers(
            ball_trajectory=ball_traj,
            player_trajectories=player_traj,
            teams=teams,
        )
        transition_summary = spotter.generate_transition_summary(turnovers)

        sm.update_task(session_id, task_id, progress=65)

        output_path = sm.session_output_dir(session_id) / "turnover_transitions.png"
        spotter.render_turnover_map(turnovers, output_path)

        summary_path = sm.session_output_dir(session_id) / "turnover_transitions.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(transition_summary, f, ensure_ascii=False, indent=2, default=_safe_json_default)

        _finish_task(sm, session_id, task_id, output_path, result=transition_summary)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("turnover_transition", session_id, exc)


def run_offside_var(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Automated VAR offside line evaluation, second-last defender tracking, and margin analysis.
    Evaluates forward passes targeted into the opponent's half at pass release frame t_release.
    Generates var_offside_map.png and var_offside_summary.json.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracks = data.get("tracks", {})

        from .offside_var_evaluator import VAROffsideEvaluator
        from .pass_event_detector import PassEventDetector

        players_list = tracks.get("players", [])
        ball_list = tracks.get("ball", [])
        teams = {}
        player_traj = {}
        ball_traj = {}

        for fi, p_frame in enumerate(players_list):
            if not p_frame:
                continue
            frame_players = {}
            for pid, pinfo in p_frame.items():
                if not pinfo:
                    continue
                pos = pinfo.get("position_minimap") or pinfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    frame_players[pid_int] = (float(pos[0]), float(pos[1]))
                    if pinfo.get("team") in (1, 2):
                        teams[pid_int] = int(pinfo["team"])
            if frame_players:
                player_traj[fi] = frame_players

        for fi, b_frame in enumerate(ball_list):
            if not b_frame:
                continue
            for bid, binfo in b_frame.items():
                pos = binfo.get("position_minimap") or binfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    ball_traj[fi] = (float(pos[0]), float(pos[1]))
                    break
                elif "bbox" in binfo and len(binfo["bbox"]) == 4:
                    bx1, by1, bx2, by2 = binfo["bbox"]
                    ball_traj[fi] = (float((bx1 + bx2) / 2.0 / 10.0), float((by1 + by2) / 2.0 / 10.0))
                    break

        fps = float(session.get("video_fps") or 25.0)

        detector = PassEventDetector(fps=fps)
        passes = detector.detect_passes(ball_traj, player_traj, teams, excluded_controllers=excluded_controllers(tracks))

        evaluator = VAROffsideEvaluator()
        var_evaluations = []
        most_contentious_result = None
        max_contentious_score = -1.0

        for p in passes:
            f_release = p.start_frame
            if f_release not in player_traj or f_release not in ball_traj:
                continue
            res = evaluator.evaluate_pass_release(
                frame_idx=f_release,
                passer_id=p.passer_id,
                passer_team=p.passer_team,
                ball_xy=ball_traj[f_release],
                player_positions=player_traj[f_release],
                player_teams=teams,
                receiver_id=p.receiver_id,
            )
            var_evaluations.append(res.to_dict())
            score = 10.0 if res.is_offside else (1.0 / (abs(res.margin_meters) + 0.1))
            if score > max_contentious_score:
                max_contentious_score = score
                most_contentious_result = res

        # A mid-match frame with arbitrary player IDs is not a pass release.
        total_checks = len(var_evaluations)
        offside_incidents = sum(1 for v in var_evaluations if v.get("is_offside"))
        onside_incidents = total_checks - offside_incidents

        summary_payload = {
            "total_passes_evaluated": total_checks,
            "offside_count": offside_incidents,
            "onside_count": onside_incidents,
            "evaluations": var_evaluations,
            "primary_check": most_contentious_result.to_dict() if most_contentious_result else None,
        }

        sm.update_task(session_id, task_id, progress=65)

        output_path = sm.session_output_dir(session_id) / "var_offside_map.png"
        if most_contentious_result:
            evaluator.render_var_freeze_frame(most_contentious_result, output_path=str(output_path))
        else:
            if plt:
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.text(0.5, 0.5, "No pass release frames available for VAR evaluation", ha="center", va="center")
                from server.pipeline.localized_media import save_chart
                save_chart(fig, str(output_path))
                plt.close(fig)

        summary_path = sm.session_output_dir(session_id) / "var_offside_summary.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(summary_payload, f, ensure_ascii=False, indent=2, default=_safe_json_default)

        _finish_task(sm, session_id, task_id, output_path, result=summary_payload)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("offside_var", session_id, exc)


def run_team_compactness(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Dynamic 2D outfield player Convex Hull area (m^2), tactical stretch index, and team centroid distance.
    Generates team_compactness.png and team_compactness.json.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracks = data.get("tracks", {})

        from .team_compactness_engine import TeamCompactnessEngine

        players_list = tracks.get("players", [])
        teams = {}
        player_traj = {}

        for fi, p_frame in enumerate(players_list):
            if not p_frame:
                continue
            frame_players = {}
            for pid, pinfo in p_frame.items():
                if not pinfo:
                    continue
                pos = pinfo.get("position_minimap") or pinfo.get("position_transformed")
                if pos and len(pos) == 2 and not any(np.isnan(v) for v in pos):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    frame_players[pid_int] = (float(pos[0]), float(pos[1]))
                    if pinfo.get("team") in (1, 2):
                        teams[pid_int] = int(pinfo["team"])
            if frame_players:
                player_traj[fi] = frame_players

        fps = float(session.get("video_fps") or 25.0)

        # Build approximate possession timeline
        possession_timeline = {}
        ball_list = tracks.get("ball", [])
        for fi, b_frame in enumerate(ball_list):
            if fi in player_traj and b_frame:
                for bid, binfo in b_frame.items():
                    bpos = binfo.get("position_minimap") or binfo.get("position_transformed")
                    if bpos and len(bpos) == 2:
                        bx, by = float(bpos[0]), float(bpos[1])
                        closest_dist = float("inf")
                        closest_team = None
                        for pid, (px, py) in player_traj[fi].items():
                            d = math.hypot(px - bx, py - by)
                            if d < closest_dist:
                                closest_dist = d
                                closest_team = teams.get(pid)
                        if closest_dist <= 2.5 and closest_team:
                            possession_timeline[fi] = closest_team
                        break

        engine = TeamCompactnessEngine(fps=fps, exclude_goalkeeper=True)
        stride = 5 if len(player_traj) > 500 else 1
        snapshots = engine.analyze_match_timeline(
            player_trajectories=player_traj,
            player_teams=teams,
            ball_possession_timeline=possession_timeline,
            stride=stride,
        )

        compactness_summary = engine.generate_compactness_summary(snapshots)

        sm.update_task(session_id, task_id, progress=65)

        output_path = sm.session_output_dir(session_id) / "team_compactness.png"
        engine.render_compactness_dashboard(snapshots, output_path=str(output_path))

        summary_path = sm.session_output_dir(session_id) / "team_compactness.json"
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(compactness_summary, f, ensure_ascii=False, indent=2, default=_safe_json_default)

        _finish_task(sm, session_id, task_id, output_path, result=compactness_summary)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("team_compactness", session_id, exc)


def run_vertical_crop(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Generates 9:16 mobile-first vertical highlight clip with smooth cinematic tracking.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=15)
        data = _load_cache(session)
        tracked_bboxes = data.get("tracked_bboxes", {})

        from .vertical_crop import compute_smooth_crop_centers

        video_path = session.get("video_path")
        w, h = 1920, 1080
        if video_path and Path(video_path).exists():
            with _video_capture(video_path) as cap:
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080

        max_f = max(tracked_bboxes.keys()) if tracked_bboxes else 0
        centers = []
        for fi in range(max_f + 1):
            if fi in tracked_bboxes:
                bx, by, bw, bh = tracked_bboxes[fi]
                centers.append((bx + bw / 2.0, by + bh / 2.0))
            else:
                centers.append(None)

        crop_offsets = compute_smooth_crop_centers(centers, w, h)
        sm.update_task(session_id, task_id, progress=60)

        output_path = sm.session_output_dir(session_id) / "vertical_crop_916.mp4"
        
        manifest_path = sm.session_output_dir(session_id) / "vertical_crop_manifest.json"
        manifest_path.write_text(json.dumps({
            "original_resolution": [w, h],
            "crop_aspect_ratio": "9:16",
            "frame_offsets": crop_offsets,
        }))

        if video_path and Path(video_path).exists() and shutil.which("ffmpeg"):
            crop_w = int(h * 9.0 / 16.0)
            if crop_w % 2 != 0:
                crop_w -= 1
            avg_x = int(np.mean([co[0] for co in crop_offsets])) if crop_offsets else (w - crop_w) // 2
            avg_x = max(0, min(w - crop_w, avg_x))
            
            cmd = [
                "ffmpeg", "-y", "-i", video_path,
                "-vf", f"crop={crop_w}:{h}:{avg_x}:0",
                "-t", "10",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                "-pix_fmt", "yuv420p", str(output_path)
            ]
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)

        if not output_path.exists():
            output_path = manifest_path

        result_data = {
            "crop_width": int(h * 9.0 / 16.0),
            "crop_height": h,
            "total_frames_cropped": len(crop_offsets),
        }
        _finish_task(sm, session_id, task_id, output_path, result=result_data)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("vertical_crop", session_id, exc)


def run_full_replay(session_id: str, session: dict, task_id: str, sm: SessionManager):
    """
    Renders full-match or highlight showcase replay video with tracking overlays.
    """
    try:
        sm.update_task(session_id, task_id, status="running", progress=10)
        output_path = sm.session_output_dir(session_id) / "full_replay.mp4"

        gemini_video = sm.session_output_dir(session_id) / "gemini_video.mp4"
        samurai_temp = sm.session_output_dir(session_id) / "samurai_temp.mp4"

        if gemini_video.exists() and gemini_video.stat().st_size > 0:
            shutil.copy2(gemini_video, output_path)
        elif samurai_temp.exists() and samurai_temp.stat().st_size > 0:
            shutil.copy2(samurai_temp, output_path)
        else:
            video_path = session.get("video_path")
            if video_path and Path(video_path).exists():
                data = _load_cache(session)
                tracked_bboxes = data.get("tracked_bboxes", {})
                _render_gemini_video(video_path, tracked_bboxes, output_path, stride=2)
            else:
                # Mark done with placeholder or raising if missing
                raise FileNotFoundError(f"Cannot generate full_replay: no local video or cache found for session {session_id}")

        _finish_task(sm, session_id, task_id, output_path)
    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("full_replay", session_id, exc)


# ── 3h. AI 总结（Gemini / Qwen 多模态）──────────────────────────────────────

def _probe_video_duration_sec(video_path: str) -> float:
    """ffprobe 拿视频时长（秒），失败返回 0。"""
    import subprocess as _sp
    try:
        r = _sp.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            capture_output=True, text=True, timeout=20,
        )
        return float(r.stdout.strip()) if r.returncode == 0 else 0.0
    except Exception:
        return 0.0


# ── AI summary 用的统计 helper（不依赖按需任务，直接 inline 算出来塞 prompt）─

def _fmt_mmss(sec: float) -> str:
    """秒数 → mm:ss 字符串，给 prompt 里事件时间用。"""
    s = max(0, int(sec))
    return f"{s // 60:02d}:{s % 60:02d}"


def _compute_sprint_stats_for_ai(tracks: dict, tracked_bboxes: dict, fps: float) -> dict:
    """使用 SprintBurstDebouncer 提取冲刺爆发数据（>=24 km/h 持续 >= 0.8s，容忍 <= 3 帧遮挡抖动），
    返回轻量结构化 JSON 给 LLM。"""
    from server.pipeline.sprint_burst_debouncer import SprintBurstDebouncer

    speeds: list[float] = []
    positions: list[tuple[float, float] | None] = []
    for i in range(len(tracks.get("players", []))):
        info = None
        if i in tracked_bboxes:
            sx, sy, sw, sh = tracked_bboxes[i]
            info = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
        speeds.append(float(info.get("speed", 0)) if info else 0.0)
        pos = None
        if info:
            pos = info.get("position_minimap") or info.get("position_transformed")
        positions.append(pos if (pos and len(pos) == 2 and not any(np.isnan(p) for p in pos)) else None)

    debouncer = SprintBurstDebouncer(
        sprint_speed_kmh=24.0,
        min_duration_s=0.8,
        max_dropout_frames=3,
        dropout_speed_floor_kmh=20.0,
        fps=fps,
    )
    res = debouncer.detect_sprints(speeds, positions)

    events = [
        {
            "start_sec": e.get("time_sec", 0.0),
            "end_sec": round(e.get("end_frame", 0) / max(fps, 1.0), 1),
            "time_mm_ss": e.get("time_mm_ss", "00:00"),
            "duration_s": e.get("duration_s", 0.0),
            "peak_kmh": e.get("peak_speed_kmh", 0.0),
            "distance_m": e.get("distance_m", 0.0),
        }
        for e in res.get("events", [])
    ]
    return {
        "count": res.get("sprint_count", 0),
        "avg_duration_s": res.get("avg_duration_s", 0.0),
        "max_duration_s": res.get("max_duration_s", 0.0),
        "total_distance_m": res.get("total_sprint_distance_m", 0.0),
        "peak_kmh": res.get("max_speed_kmh", 0.0),
        "events": events[:30],   # 防 token 爆炸；30 次冲刺差不多够看
    }


def _compute_pitch_zones_for_ai(tracks: dict, tracked_bboxes: dict) -> dict:
    """统计被追踪球员在球场前/中/后三档的帧占比。
    pitch length = 12000 cm (SoccerPitchConfiguration)；按 x 三等分。
    用对方平均位置判断追踪球员朝哪边进攻，决定 attacking/defensive 方向。
    """
    PITCH_LEN = 12000.0
    THIRDS = PITCH_LEN / 3.0

    my_xs: list[float] = []
    opp_xs_all: list[float] = []
    tracked_teams: list[int] = []
    for i in range(len(tracks["players"])):
        if i not in tracked_bboxes:
            continue
        sx, sy, sw, sh = tracked_bboxes[i]
        me = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
        if not me:
            continue
        pos = me.get("position_minimap") or me.get("position_transformed")
        if not (pos and len(pos) == 2 and not any(np.isnan(p) for p in pos)):
            continue
        my_xs.append(float(pos[0]))
        if me.get("team"):
            tracked_teams.append(int(me["team"]))
        my_team = me.get("team")
        for pid, info in tracks["players"][i].items():
            if my_team not in (1, 2) or not info or info.get("team") != 3 - my_team:
                continue
            pp = info.get("position_minimap") or info.get("position_transformed")
            if pp and len(pp) == 2 and not any(np.isnan(v) for v in pp):
                opp_xs_all.append(float(pp[0]))

    if not my_xs:
        return {
            "defensive_third_pct": 0, "middle_third_pct": 0, "attacking_third_pct": 0,
            "samples": 0,
        }

    # 判断朝哪边进攻：对方平均 x > 我平均 x → 我朝大 x 方向进攻；反之亦然
    attacking_toward_high_x = (
        (np.mean(opp_xs_all) if opp_xs_all else PITCH_LEN / 2) > np.mean(my_xs)
    )

    def_cnt = mid_cnt = att_cnt = 0
    for x in my_xs:
        if attacking_toward_high_x:
            if   x < THIRDS:       def_cnt += 1
            elif x < 2 * THIRDS:   mid_cnt += 1
            else:                  att_cnt += 1
        else:
            if   x > 2 * THIRDS:   def_cnt += 1
            elif x > THIRDS:       mid_cnt += 1
            else:                  att_cnt += 1

    total = max(1, def_cnt + mid_cnt + att_cnt)
    return {
        "defensive_third_pct":  round(def_cnt / total * 100, 1),
        "middle_third_pct":     round(mid_cnt / total * 100, 1),
        "attacking_third_pct":  round(att_cnt / total * 100, 1),
        "samples":              total,
        "attacking_direction":  "high_x" if attacking_toward_high_x else "low_x",
    }


def _compute_defensive_breakthroughs_for_ai(tracks: dict, tracked_bboxes: dict,
                                              fps: float) -> dict:
    """使用 DefensiveLineAnalyzer 分析越过对方最后 4 人防线的渗透事件，
    返回包含渗透深度与发生时间点（mm:ss）的结构化 JSON 给 LLM。"""
    from server.pipeline.defensive_line_analyzer import DefensiveLineAnalyzer

    analyzer = DefensiveLineAnalyzer(min_consecutive_frames=3)
    res = analyzer.analyze_defensive_line(tracks, tracked_bboxes)

    events = [
        {
            "time_sec": round(ev["frame_idx"] / max(fps, 1.0), 1),
            "time_mm_ss": _fmt_mmss(ev["frame_idx"] / max(fps, 1.0)),
            "depth_m": ev.get("penetration_depth_m", 0.0),
        }
        for ev in res.get("events", [])
    ]
    return {
        "count": res.get("penetration_count", 0),
        "tracked_team": res.get("tracked_team"),
        "attacking_direction": res.get("attacking_direction", "unknown"),
        "max_depth_m": res.get("max_penetration_depth_m", 0.0),
        "events": events[:30],
    }


def _compute_speed_telemetry_for_ai(tracks: dict, tracked_bboxes: dict, fps: float) -> dict:
    """使用 SpeedTelemetryEngine 提取 FIFA 标准 5 区间跑动负荷与体能消耗指标，
    返回轻量 JSON 给 LLM。"""
    from server.pipeline.speed_telemetry_engine import SpeedTelemetryEngine

    speeds: list[float] = []
    distances: list[float] = []
    for i in range(len(tracks.get("players", []))):
        info = None
        if i in tracked_bboxes:
            sx, sy, sw, sh = tracked_bboxes[i]
            info = _find_matched_player(tracks["players"][i], (sx, sy, sw, sh))
        speeds.append(float(info.get("speed", 0)) if info else 0.0)
        prev_d = distances[-1] if distances else 0.0
        distances.append(float(info.get("distance", prev_d)) if info else prev_d)

    engine = SpeedTelemetryEngine(fps=fps, target_downsample_points=60)
    res = engine.process_telemetry(speeds, distances)

    zb_summary = {}
    for z_id, z_data in res.get("zone_breakdown", {}).items():
        zb_summary[z_id] = {
            "name": z_data["name"],
            "distance_m": z_data["distance_m"],
            "duration_s": z_data["duration_s"],
            "percentage": z_data["percentage"],
        }

    return {
        "max_speed_kmh": res.get("max_speed_kmh", 0.0),
        "avg_speed_kmh": res.get("avg_speed_kmh", 0.0),
        "total_distance_m": res.get("total_distance_m", 0.0),
        "zone_breakdown": zb_summary,
    }


def _compute_passing_stats_for_ai(data: dict, tracks: dict,
                                  tracked_bboxes: dict, fps: float) -> dict:
    """
    提取并组织传球网络与渗透智能数据（Passing Intelligence & Network）供 LLM 战术教练分析。
    优先从缓存读取 pass_events 和 pass_networks；若无则快速在内存中运行 PassEventDetector。
    """
    from .pass_event_detector import PassEventDetector

    pass_events = data.get("pass_events") or []
    pass_networks = data.get("pass_networks") or {}

    # 若缓存中无传球数据，现场运行 PassEventDetector
    if not pass_events and tracks and "ball" in tracks and "players" in tracks:
        try:
            detector = PassEventDetector(fps=fps, control_radius_m=2.8, min_pass_distance_m=3.5)
            ball_traj = {}
            for i, b_dict in enumerate(tracks.get("ball", [])):
                b_info = b_dict.get(1, {})
                pt = b_info.get("position_transformed")
                if pt and len(pt) == 2:
                    ball_traj[i] = (float(pt[0]), float(pt[1]))
                elif "bbox" in b_info and len(b_info["bbox"]) == 4:
                    bb = b_info["bbox"]
                    ball_traj[i] = ((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0)

            player_traj = {}
            player_team_map = {}
            for i, p_dict in enumerate(tracks.get("players", [])):
                f_players = {}
                for pid, p_info in p_dict.items():
                    if not p_info:
                        continue
                    pt = p_info.get("position_transformed")
                    if pt and len(pt) == 2:
                        f_players[pid] = (float(pt[0]), float(pt[1]))
                    elif "bbox" in p_info and len(p_info["bbox"]) == 4:
                        bb = p_info["bbox"]
                        f_players[pid] = ((bb[0] + bb[2]) / 2.0, (bb[1] + bb[3]) / 2.0)
                    if "team" in p_info and pid not in player_team_map:
                        player_team_map[pid] = int(p_info["team"])
                player_traj[i] = f_players

            detected = detector.detect_passes(ball_traj, player_traj, player_team_map, excluded_controllers=excluded_controllers(tracks))
            pass_events = [p.to_dict() for p in detected]
            pass_networks = {
                "team1": detector.build_pass_network(detected, team_id=1),
                "team2": detector.build_pass_network(detected, team_id=2),
            }
        except Exception as _pe:
            print(f"[AI_SUMMARY] on-the-fly pass detection failed: {_pe}")

    def _format_team_net(net: dict) -> dict:
        if not net:
            return {
                "total_passes": 0, "completed_passes": 0, "completion_rate_pct": 0.0,
                "progressive_passes": 0, "zone14_entries": 0, "box_entries": 0,
                "key_hubs": [], "top_passers": []
            }
        edges = net.get("edges", [])
        top_edges = [
            {"from_player": e["source"], "to_player": e["target"], "count": e["count"]}
            for e in edges[:4]
        ]
        nodes = net.get("nodes", [])
        top_nodes = [
            {"player_id": n["player_id"], "passes_made": n["passes_made"], "passes_received": n["passes_received"]}
            for n in nodes[:4]
        ]
        return {
            "total_passes": net.get("total_passes", 0),
            "completed_passes": net.get("completed_passes", 0),
            "completion_rate_pct": net.get("completion_rate_pct", 0.0),
            "progressive_passes": net.get("progressive_passes", 0),
            "zone14_entries": net.get("zone14_entries", 0),
            "box_entries": net.get("box_entries", 0),
            "key_hubs": top_edges,
            "top_passers": top_nodes,
        }

    team1_summary = _format_team_net(pass_networks.get("team1", {}))
    team2_summary = _format_team_net(pass_networks.get("team2", {}))

    key_events = []
    for p in pass_events:
        if p.get("outcome") != "completed":
            continue
        is_prog = p.get("is_progressive", False)
        is_z14 = p.get("is_zone14_entry", False)
        is_box = p.get("is_box_entry", False)
        if is_prog or is_z14 or is_box:
            tags = []
            if is_box: tags.append("box_entry")
            if is_z14: tags.append("zone14_entry")
            if is_prog: tags.append("progressive")
            sf = p.get("start_frame", 0)
            sec = sf / max(fps, 1.0)
            key_events.append({
                "time_sec": round(sec, 1),
                "time_mm_ss": _fmt_mmss(sec),
                "passer_id": p.get("passer_id"),
                "receiver_id": p.get("receiver_id"),
                "passer_team": p.get("passer_team"),
                "distance_m": round(p.get("pass_distance", 0.0), 1),
                "tags": tags,
            })

    tracked_p_stats = None
    tracked_pid = None
    if tracked_bboxes and tracks and "players" in tracks:
        matched_pids = []
        for i, bbox in tracked_bboxes.items():
            if i < len(tracks["players"]):
                info = _find_matched_player(tracks["players"][i], bbox)
                if info and "track_id" in info:
                    matched_pids.append(info["track_id"])
                elif info:
                    for pid, pdata in tracks["players"][i].items():
                        if pdata is info:
                            matched_pids.append(pid)
                            break
        if matched_pids:
            from collections import Counter
            tracked_pid = Counter(matched_pids).most_common(1)[0][0]

    if tracked_pid is not None:
        player_made = [p for p in pass_events if p.get("passer_id") == tracked_pid]
        player_comp = [p for p in player_made if p.get("outcome") == "completed"]
        player_recv = [p for p in pass_events if p.get("receiver_id") == tracked_pid and p.get("outcome") == "completed"]

        prog_count = sum(1 for p in player_comp if p.get("is_progressive"))
        z14_count = sum(1 for p in player_comp if p.get("is_zone14_entry"))
        box_count = sum(1 for p in player_comp if p.get("is_box_entry"))

        partners_count = {}
        for p in player_comp:
            rid = p.get("receiver_id")
            if rid is not None:
                partners_count[rid] = partners_count.get(rid, 0) + 1
        for p in player_recv:
            pid = p.get("passer_id")
            if pid is not None:
                partners_count[pid] = partners_count.get(pid, 0) + 1

        top_partners = [
            {"teammate_id": pid, "exchanges": count}
            for pid, count in sorted(partners_count.items(), key=lambda x: x[1], reverse=True)[:3]
        ]

        total_att = len(player_made)
        comp_len = len(player_comp)
        acc_pct = (comp_len / total_att * 100.0) if total_att > 0 else 0.0

        tracked_p_stats = {
            "player_id": tracked_pid,
            "passes_attempted": total_att,
            "passes_completed": comp_len,
            "passes_received": len(player_recv),
            "completion_rate_pct": round(acc_pct, 1),
            "progressive_passes": prog_count,
            "zone14_entries": z14_count,
            "box_entries": box_count,
            "top_combination_partners": top_partners,
        }

    return {
        "team1": team1_summary,
        "team2": team2_summary,
        "key_penetration_events": key_events[:20],
        "tracked_player": tracked_p_stats,
    }


def _compute_shot_xg_for_ai(data: dict, tracks: dict,
                            tracked_bboxes: dict, fps: float) -> dict:
    """
    Extracts shooting events, clinical conversion, and freeze-frame Expected Goals (xG)
    for multimodal LLM tactical coach analysis.
    """
    from .shot_event_detector import ShotEventDetector

    try:
        detector = ShotEventDetector(fps=fps)
        ball_traj = {}
        for i, b_dict in enumerate(tracks.get("ball", [])):
            for bid, b_info in b_dict.items():
                pt = b_info.get("position_minimap") or b_info.get("position_transformed")
                if pt and len(pt) == 2 and not any(np.isnan(v) for v in pt):
                    ball_traj[i] = (float(pt[0]), float(pt[1]))
                    break
                elif "bbox" in b_info and len(b_info["bbox"]) == 4:
                    bb = b_info["bbox"]
                    ball_traj[i] = ((bb[0] + bb[2]) / 2.0 / 10.0, (bb[1] + bb[3]) / 2.0 / 10.0)
                    break

        player_traj = {}
        player_team_map = {}
        for i, p_dict in enumerate(tracks.get("players", [])):
            f_players = {}
            for pid, p_info in p_dict.items():
                if not p_info:
                    continue
                pt = p_info.get("position_minimap") or p_info.get("position_transformed")
                if pt and len(pt) == 2 and not any(np.isnan(v) for v in pt):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    f_players[pid_int] = (float(pt[0]), float(pt[1]))
                    if "team" in p_info:
                        player_team_map[pid_int] = int(p_info["team"])
            if f_players:
                player_traj[i] = f_players

        detected_shots = detector.detect_shots(ball_traj, player_traj, player_team_map)
        summary = detector.summarize_shooting_intelligence(detected_shots)

        tracked_pid = None
        if tracked_bboxes and tracks and "players" in tracks:
            players_frames = tracks["players"]
            for frame_idx, samurai_bbox in tracked_bboxes.items():
                if frame_idx < len(players_frames):
                    matched = _find_matched_player(players_frames[frame_idx], samurai_bbox)
                    if matched and "track_id" in matched:
                        tracked_pid = matched["track_id"]
                        break
                    elif matched:
                        for k, v in players_frames[frame_idx].items():
                            if v is matched:
                                tracked_pid = int(k) if str(k).isdigit() else hash(k) % 1000
                                break
                        if tracked_pid is not None:
                            break

        tracked_player_shots = None
        if tracked_pid is not None:
            p_shots = [s for s in detected_shots if s.shooter_id == tracked_pid]
            if p_shots:
                p_goals = sum(1 for s in p_shots if s.is_goal)
                p_on_target = sum(1 for s in p_shots if s.is_on_target)
                p_xg = sum(s.xg for s in p_shots)
                tracked_player_shots = {
                    "player_id": tracked_pid,
                    "shots": len(p_shots),
                    "shots_on_target": p_on_target,
                    "goals": p_goals,
                    "total_xg": round(p_xg, 2),
                    "goals_minus_xg": round(p_goals - p_xg, 2),
                    "xg_per_shot": round(p_xg / len(p_shots), 2),
                }

        summary["tracked_player"] = tracked_player_shots
        return summary
    except Exception as _e:
        print(f"[AI_SUMMARY] on-the-fly shot/xG computation failed: {_e}")
        return {
            "total_shots": 0, "shots_on_target": 0, "goals": 0, "conversion_rate_pct": 0.0,
            "total_xg": 0.0, "xg_per_shot": 0.0, "goals_minus_xg": 0.0,
            "team_breakdown": {"team1": {"shots": 0, "on_target": 0, "goals": 0, "total_xg": 0.0},
                               "team2": {"shots": 0, "on_target": 0, "goals": 0, "total_xg": 0.0}},
            "top_shooters": [], "tracked_player": None, "shots": [],
        }


def _compute_pressing_intensity_for_ai(data: dict, tracks: dict,
                                      tracked_bboxes: dict, fps: float) -> dict:
    """
    Computes Passes Per Defensive Action (PPDA) and spatial pressing intensity
    for multimodal LLM tactical coach analysis.
    """
    from .pressing_intensity_engine import PressingIntensityEngine
    from .pass_event_detector import PassEventDetector

    try:
        engine = PressingIntensityEngine(fps=fps)
        ball_traj = {}
        for i, b_dict in enumerate(tracks.get("ball", [])):
            for bid, b_info in b_dict.items():
                pt = b_info.get("position_minimap") or b_info.get("position_transformed")
                if pt and len(pt) == 2 and not any(np.isnan(v) for v in pt):
                    ball_traj[i] = (float(pt[0]), float(pt[1]))
                    break
                elif "bbox" in b_info and len(b_info["bbox"]) == 4:
                    bb = b_info["bbox"]
                    ball_traj[i] = ((bb[0] + bb[2]) / 2.0 / 10.0, (bb[1] + bb[3]) / 2.0 / 10.0)
                    break

        player_traj = {}
        player_team_map = {}
        for i, p_dict in enumerate(tracks.get("players", [])):
            f_players = {}
            for pid, p_info in p_dict.items():
                if not p_info:
                    continue
                pt = p_info.get("position_minimap") or p_info.get("position_transformed")
                if pt and len(pt) == 2 and not any(np.isnan(v) for v in pt):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    f_players[pid_int] = (float(pt[0]), float(pt[1]))
                    if "team" in p_info:
                        player_team_map[pid_int] = int(p_info["team"])
            if f_players:
                player_traj[i] = f_players

        pass_detector = PassEventDetector(fps=fps)
        passes = pass_detector.detect_passes(ball_traj, player_traj, player_team_map, excluded_controllers=excluded_controllers(tracks))
        pass_events = [p.to_dict() for p in passes]

        analysis = engine.analyze_match_pressing(
            ball_trajectory=ball_traj,
            player_trajectories=player_traj,
            teams=player_team_map,
            pass_events=pass_events,
        )

        tracked_pid = None
        if tracked_bboxes and tracks and "players" in tracks:
            players_frames = tracks["players"]
            for frame_idx, samurai_bbox in tracked_bboxes.items():
                if frame_idx < len(players_frames):
                    matched = _find_matched_player(players_frames[frame_idx], samurai_bbox)
                    if matched and "track_id" in matched:
                        tracked_pid = matched["track_id"]
                        break
                    elif matched:
                        for k, v in players_frames[frame_idx].items():
                            if v is matched:
                                tracked_pid = int(k) if str(k).isdigit() else hash(k) % 1000
                                break
                        if tracked_pid is not None:
                            break

        tracked_press_count = 0
        if tracked_pid is not None and "actions" in analysis:
            tracked_press_count = sum(1 for a in analysis["actions"] if a.get("defender_id") == tracked_pid)

        analysis["tracked_player"] = {
            "player_id": tracked_pid,
            "pressing_actions_count": tracked_press_count,
        } if tracked_pid is not None else None

        return analysis
    except Exception as _e:
        print(f"[AI_SUMMARY] on-the-fly pressing/PPDA computation failed: {_e}")
        return {
            "team1": {"ppda": 12.0, "pressing_style": "Moderate Containment Block", "high_press_turnovers": 0},
            "team2": {"ppda": 12.0, "pressing_style": "Moderate Containment Block", "high_press_turnovers": 0},
            "total_pressing_actions": 0, "tracked_player": None, "actions": [],
        }


def _compute_turnover_transitions_for_ai(data: dict, tracks: dict,
                                        tracked_bboxes: dict, fps: float) -> dict:
    """
    Computes defensive turnovers and 5-second post-turnover transition reaction latency (tau_counterpress)
    and counter-attacks for multimodal LLM tactical coach analysis.
    """
    from .turnover_transition_spotter import TurnoverTransitionSpotter

    try:
        spotter = TurnoverTransitionSpotter(fps=fps)
        ball_traj = {}
        for i, b_dict in enumerate(tracks.get("ball", [])):
            for bid, b_info in b_dict.items():
                pt = b_info.get("position_minimap") or b_info.get("position_transformed")
                if pt and len(pt) == 2 and not any(np.isnan(v) for v in pt):
                    ball_traj[i] = (float(pt[0]), float(pt[1]))
                    break
                elif "bbox" in b_info and len(b_info["bbox"]) == 4:
                    bb = b_info["bbox"]
                    ball_traj[i] = ((bb[0] + bb[2]) / 2.0 / 10.0, (bb[1] + bb[3]) / 2.0 / 10.0)
                    break

        player_traj = {}
        player_team_map = {}
        for i, p_dict in enumerate(tracks.get("players", [])):
            f_players = {}
            for pid, p_info in p_dict.items():
                if not p_info:
                    continue
                pt = p_info.get("position_minimap") or p_info.get("position_transformed")
                if pt and len(pt) == 2 and not any(np.isnan(v) for v in pt):
                    pid_int = int(pid) if str(pid).isdigit() else hash(pid) % 1000
                    f_players[pid_int] = (float(pt[0]), float(pt[1]))
                    if "team" in p_info:
                        player_team_map[pid_int] = int(p_info["team"])
            if f_players:
                player_traj[i] = f_players

        turnovers = spotter.spot_turnovers(
            ball_trajectory=ball_traj,
            player_trajectories=player_traj,
            teams=player_team_map,
        )
        summary = spotter.generate_transition_summary(turnovers)

        tracked_pid = None
        if tracked_bboxes and tracks and "players" in tracks:
            players_frames = tracks["players"]
            for frame_idx, samurai_bbox in tracked_bboxes.items():
                if frame_idx < len(players_frames):
                    matched = _find_matched_player(players_frames[frame_idx], samurai_bbox)
                    if matched and "track_id" in matched:
                        tracked_pid = matched["track_id"]
                        break
                    elif matched:
                        for k, v in players_frames[frame_idx].items():
                            if v is matched:
                                tracked_pid = int(k) if str(k).isdigit() else hash(k) % 1000
                                break
                        if tracked_pid is not None:
                            break

        tracked_stats = None
        if tracked_pid is not None:
            won_cnt = sum(1 for t in turnovers if t.winning_player_id == tracked_pid)
            lost_cnt = sum(1 for t in turnovers if t.losing_player_id == tracked_pid)
            counter_cnt = sum(1 for t in turnovers if t.winning_player_id == tracked_pid and t.is_counter_attack)
            tracked_stats = {
                "player_id": tracked_pid,
                "turnovers_won": won_cnt,
                "turnovers_lost": lost_cnt,
                "counter_attacks_led": counter_cnt,
            }
        summary["tracked_player"] = tracked_stats
        return summary
    except Exception as _e:
        print(f"[AI_SUMMARY] on-the-fly turnover transition computation failed: {_e}")
        return {
            "total_turnovers": 0,
            "team1": {"turnovers_won": 0, "turnovers_lost": 0, "high_turnovers_won": 0, "dangerous_turnovers_lost": 0, "counter_attacks": 0, "avg_counter_press_reaction_sec": None},
            "team2": {"turnovers_won": 0, "turnovers_lost": 0, "high_turnovers_won": 0, "dangerous_turnovers_lost": 0, "counter_attacks": 0, "avg_counter_press_reaction_sec": None},
            "tracked_player": None,
            "events": [],
        }


def _split_video_by_duration(video_path: str, chunk_sec: int,
                              out_dir: Path) -> list[tuple[Path, float, float]]:
    """
    把视频按 chunk_sec 切成 N 段（用 ffmpeg copy 模式，零重编码 → 几秒搞定）。
    返回 [(chunk_path, start_sec, end_sec), ...]。
    chunk_sec >= 视频时长时只切出一段 = 原视频 copy。
    """
    import subprocess as _sp
    total = _probe_video_duration_sec(video_path)
    if total <= 0:
        # 失败兜底：当成单段视频
        return [(Path(video_path), 0.0, 0.0)]

    chunks: list[tuple[Path, float, float]] = []
    idx = 0
    cur = 0.0
    while cur < total - 1.0:  # 留 1s 容差，避免最后段长度近 0
        end = min(cur + chunk_sec, total)
        chunk_path = out_dir / f"ai_chunk_{idx:02d}.mp4"
        # -c copy 不重编码；-avoid_negative_ts 1 处理边界帧；-y 覆盖
        cmd = [
            "ffmpeg", "-y", "-ss", f"{cur:.3f}", "-i", video_path,
            "-t", f"{end - cur:.3f}",
            "-c", "copy", "-avoid_negative_ts", "1",
            "-loglevel", "error",
            str(chunk_path),
        ]
        try:
            r = _sp.run(cmd, capture_output=True, text=True, timeout=300)
            if r.returncode != 0 or not chunk_path.exists() or chunk_path.stat().st_size < 1024:
                # 单段切失败：用全段原文件兜底，避免整个流程崩
                print(f"[AI_SUMMARY] chunk split failed for {cur}-{end}s: {r.stderr[:200]}")
                break
        except _sp.TimeoutExpired as e:
            print(f"[AI_SUMMARY] chunk split timed out for {cur}-{end}s")
            break
        chunks.append((chunk_path, cur, end))
        cur = end
        idx += 1

    if not chunks:
        return [(Path(video_path), 0.0, total)]
    return chunks


def _split_video_by_periods(video_path: str, periods_sec: list[tuple[float, float]],
                              max_chunk_sec: int,
                              out_dir: Path) -> list[tuple[Path, float, float]]:
    """
    按用户的 period 切片，而不是按固定时长。每个 period 出一个 chunk；
    若某个 period > max_chunk_sec，再按 max_chunk_sec 拆。
    输入 periods_sec 是 OUTPUT 视频空间的时间区间（gemini_video.mp4 已经
    跳掉了非 match 帧，所以 caller 传的是累加后的输出时间段）。
    返回 [(chunk_path, start_sec, end_sec), ...]
    """
    import subprocess as _sp
    chunks: list[tuple[Path, float, float]] = []
    idx = 0
    for p_idx, (ps, pe) in enumerate(periods_sec):
        cur = ps
        while cur < pe - 0.5:
            seg_end = min(cur + max_chunk_sec, pe)
            chunk_path = out_dir / f"ai_chunk_p{p_idx:02d}_{idx:02d}.mp4"
            cmd = [
                "ffmpeg", "-y", "-ss", f"{cur:.3f}", "-i", video_path,
                "-t", f"{seg_end - cur:.3f}",
                "-c", "copy", "-avoid_negative_ts", "1",
                "-loglevel", "error",
                str(chunk_path),
            ]
            try:
                r = _sp.run(cmd, capture_output=True, text=True, timeout=300)
                if (r.returncode != 0 or not chunk_path.exists()
                        or chunk_path.stat().st_size < 1024):
                    print(f"[AI_SUMMARY] period chunk split failed "
                          f"({cur}-{seg_end}s): {r.stderr[:200]}")
                    break
            except _sp.TimeoutExpired:
                print(f"[AI_SUMMARY] period chunk split timed out ({cur}-{seg_end}s)")
                break
            chunks.append((chunk_path, cur, seg_end))
            cur = seg_end
            idx += 1
    if not chunks:
        # 兜底：当成单段
        total = _probe_video_duration_sec(video_path)
        return [(Path(video_path), 0.0, total)]
    return chunks


# 启动时探测一次 CUDA hwaccel 解码可用性，CPU pool 上自动避开。
# 每次跑 _render_gemini_video 都试一次 CUDA 再 fallback 浪费 ~5 秒解码 +
# stderr 噪声，启动时探一次能干净跳过。
def _probe_cuda_decode() -> bool:
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-hwaccels"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=5,
        )
        return b"cuda" in (r.stdout or b"")
    except Exception:
        return False


_CUDA_DECODE_AVAILABLE = _probe_cuda_decode() and (
    os.environ.get("WORKER_MODE", "gpu").strip().lower() != "cpu"
)
print(f"[DECODE] CUDA hwaccel available: {_CUDA_DECODE_AVAILABLE} "
      f"(WORKER_MODE={os.environ.get('WORKER_MODE', 'gpu')})", flush=True)


def _h264_encode_args() -> list[str]:
    """Return FFmpeg H.264 output encoding flags compatible with both CPU and GPU pools."""
    return ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p"]


def _render_gemini_video(video_path: str, bboxes_dict: dict,
                          output_path: Path, stride: int = 5,
                          match_periods: list[tuple[int, int]] | None = None,
                          progress_cb=None) -> bool:
    """
    为 Gemini 生成全分辨率带框视频（不重跑检测，直接复用 bboxes_dict）。

    原理：
      FFmpeg 解码原始视频（优先 CUDA 加速） → Python 每 stride 帧叠一次 bbox
      → FFmpeg 编码 H264 输出。
      纯绘图，零 AI 推理。stride=5 ≈ 4.8fps，比 samurai_temp.mp4 的 2.4fps 好 2×，
      分辨率完全保留原始（1080p）。

    Args:
        match_periods: [(start_frame, end_frame), ...] 用户在 Trim 页选的实际
            比赛时段。提供时只渲染落在这些区间内的帧（中场休息 / 赛前赛后跳掉），
            输出视频是各 period 首尾相连。None = 渲染整段。
        progress_cb: (frames_written, total_to_write) → None，用于外层更新进度
    Returns:
        True 成功，False 失败（调用方 fallback 到 samurai_temp.mp4）
    """
    try:
        import subprocess as _sp

        with _video_capture(video_path) as cap:
            fps  = cap.get(cv2.CAP_PROP_FPS) or 24
            w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cv2_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
        ffprobe_frames = _probe_total_frames(video_path, fps)
        total_frames = max(cv2_frames, ffprobe_frames) or 1

        # 用户没传 periods 时，把整段当作一个 period
        _periods = (
            [(max(0, int(ps)), min(total_frames, int(pe))) for ps, pe in match_periods]
            if match_periods else [(0, total_frames)]
        )
        # 算总比赛帧数（用于进度估算）
        _match_total = sum(max(0, pe - ps) for ps, pe in _periods)

        out_fps = max(1.0, fps / stride)
        total_out = (_match_total + stride - 1) // stride  # 预估输出帧数

        # ── FFmpeg 解码端（优先 CUDA，失败自动降级 CPU）──
        def _make_decode_cmd(hwaccel: bool) -> list:
            base = ["ffmpeg"]
            if hwaccel:
                base += ["-hwaccel", "cuda"]
            base += [
                "-i", video_path,
                "-vf", f"select='not(mod(n\\,{stride}))',setpts=N/FRAME_RATE/TB",
                "-vsync", "vfr",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "pipe:1",
            ]
            return base

        # ── FFmpeg 编码端 ──
        encode_cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo",
            "-s", f"{w}x{h}", "-pix_fmt", "bgr24",
            "-r", str(out_fps), "-i", "pipe:0",
            *_h264_encode_args(),
            "-movflags", "+faststart",   # moov -> 文件头，Gemini 分析和浏览器预览都更快
            str(output_path),
        ]

        frame_size = w * h * 3
        frames_written = 0

        # CUDA/CPU 重试必须把 encoder 也重建——否则 CUDA 半途失败时，
        # 已写入 encoder stdin 的 N 帧会和 CPU 重试的帧 0..M 拼成错位视频。
        # 启动时已经探过 hwaccel，CPU pool 直接跳过 CUDA 尝试。
        _try_modes = (True, False) if _CUDA_DECODE_AVAILABLE else (False,)
        for use_cuda in _try_modes:
            if output_path.exists():
                try: output_path.unlink()
                except Exception: pass

            with _sp.Popen(encode_cmd, stdin=_sp.PIPE,
                           stdout=_sp.DEVNULL, stderr=_sp.DEVNULL) as encode_proc:
                try:
                    with _sp.Popen(_make_decode_cmd(use_cuda),
                                   stdout=_sp.PIPE, stderr=_sp.DEVNULL) as decode_proc:
                        try:
                            frames_written = 0
                            frames_skipped = 0
                            _bbox_frames_count = [0]   # list 是为了在闭包/循环里改
                            orig_idx       = 0   # 对应原始视频帧号
                            ok = True
                            # 闭包：判断当前帧是否落在 user 选的 match period 里
                            def _in_match(idx: int) -> bool:
                                for ps, pe in _periods:
                                    if ps <= idx < pe:
                                        return True
                                return False
                            while True:
                                raw = decode_proc.stdout.read(frame_size)
                                if len(raw) < frame_size:
                                    break

                                # 不在任何 period 内 → 跳过：只 advance orig_idx，
                                # 不读 buffer、不画框、不喂 encoder。中场休息 / 赛前
                                # 赛后帧被直接吞掉，输出视频是 first_half + second_half
                                # 首尾相接。
                                if not _in_match(orig_idx):
                                    frames_skipped += 1
                                    orig_idx       += stride
                                    continue

                                # OpenCV 4.11 起 rectangle/putText 偶尔会把 frombuffer
                                # 出来的数组当成 UMat (Expected Ptr<cv::UMat> for argument
                                # 'img')。np.ascontiguousarray + uint8 显式 cast 保证
                                # cv2 拿到的是标准 Mat。
                                frame = np.ascontiguousarray(
                                    np.frombuffer(raw, dtype=np.uint8).reshape((h, w, 3)),
                                    dtype=np.uint8,
                                )

                                # 叠加追踪框（bboxes_dict 已插值到每帧原始分辨率）
                                bbox_drawn = False
                                if orig_idx in bboxes_dict:
                                    bx, by, bw_, bh_ = bboxes_dict[orig_idx]
                                    x1, y1 = int(bx), int(by)
                                    x2, y2 = int(bx + bw_), int(by + bh_)
                                    try:
                                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 4)
                                        bbox_drawn = True
                                    except cv2.error as _cve:
                                        # 之前 try/except 在外层吞掉了，整段视频静默无框，
                                        # AI 不知道盯谁。现在直接 raise 让上层 fallback
                                        # 到 samurai_temp.mp4 而不是输出无框视频。
                                        raise RuntimeError(
                                            f"cv2.rectangle failed at frame {orig_idx}: "
                                            f"{_cve!r}. Frame shape={frame.shape}, "
                                            f"dtype={frame.dtype}, contiguous={frame.flags['C_CONTIGUOUS']}"
                                        ) from _cve

                                # 时间戳左上角（原始视频时间，不是输出时间，让 LLM
                                # 报告里写 mm:ss 跟统计数据的时间点对得上）
                                secs = orig_idx / fps
                                cv2.putText(frame,
                                            f"{int(secs // 60):02d}:{secs % 60:04.1f}",
                                            (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                                if bbox_drawn:
                                    _bbox_frames_count[0] = _bbox_frames_count[0] + 1

                                try:
                                    encode_proc.stdin.write(frame.tobytes())
                                except BrokenPipeError:
                                    ok = False
                                    break

                                frames_written += 1
                                orig_idx       += stride
                                if progress_cb and frames_written % 300 == 0:
                                    progress_cb(frames_written, total_out)
                        finally:
                            if decode_proc.stdout:
                                try: decode_proc.stdout.close()
                                except Exception: pass
                finally:
                    if encode_proc.stdin:
                        try: encode_proc.stdin.close()
                        except Exception: pass

            if ok and frames_written > 0:
                break   # 成功，不需要重试 CPU
            if use_cuda:
                print("[AI_SUMMARY] CUDA decode failed, retrying with CPU (rebuilding encoder)...")

        success = output_path.exists() and output_path.stat().st_size > 0
        if success:
            _skipped_note = (f", {frames_skipped} non-match frames skipped"
                             if match_periods else "")
            _bbox_pct = (
                100 * _bbox_frames_count[0] / frames_written
                if frames_written else 0
            )
            print(f"[AI_SUMMARY] gemini_video: {frames_written} frames written"
                  f"{_skipped_note}, "
                  f"size={output_path.stat().st_size // 1024 // 1024}MB, "
                  f"bbox drawn on {_bbox_frames_count[0]}/{frames_written} "
                  f"frames ({_bbox_pct:.0f}%)")
            if _bbox_frames_count[0] == 0:
                print("[AI_SUMMARY] WARNING: rendered video has NO tracking boxes! "
                      "AI will have to guess which player to focus on.")
        else:
            print(f"[AI_SUMMARY] gemini_video render failed")
        return success

    except Exception as exc:
        print(f"[AI_SUMMARY] _render_gemini_video error: {exc}")
        return False


def run_ai_summary(session_id: str, session: dict, task_id: str, sm: SessionManager, mode: str = "team"):
    """
    多模态 AI 战术分析：默认走 Gemini 2.0 Flash（直接喂视频，支持 60min+），
    AI_BACKEND=qwen 切回老的 Qwen3-VL Flash 路径（≤10min 视频，抽帧分析）。

    工作流：
      1. 加载 tracks.pkl（统计数据 + 分段 + 颜色）
      2. 拼装统计 JSON（控球率 / 速度 / 分段 / 球员 summary）
      3. 渲染 ai_video.mp4：原始分辨率 + stride=5 ≈ 5fps + 追踪框（CUDA 加速）
         fallback → samurai_temp.mp4（低质但已存在）
      4a. [Gemini] 上传完整视频文件 → wait until ACTIVE → 直接 generate_content
      4b. [Qwen]   ffmpeg 抽帧 (1fps, ≤60 帧) → 多 image_url
      5. 生成 markdown 报告
      6. 写入 task.result + 落盘 ai_summary.md
    """
    try:
        import json
        sm.update_task(session_id, task_id, status="running", progress=5,
                       stage="loading_data")

        # ── 0. 分析模式：team（战术复盘）或 player（个人特训）──
        analysis_mode = session.get("ai_summary_mode", "team")
        print(f"[AI_SUMMARY] analysis_mode={analysis_mode}")

        # ── 1. 依赖检查 & 配置 ──
        ai_backend = os.environ.get("AI_BACKEND", "gemini").strip().lower()
        if ai_backend not in ("gemini", "qwen"):
            raise RuntimeError(f"Unknown AI_BACKEND={ai_backend!r}; use 'gemini' or 'qwen'")
        # Qwen 路径用 DashScope，Gemini 路径用 GEMINI_API_KEY
        api_key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            if ai_backend == "gemini"
            else os.environ.get("DASHSCOPE_API_KEY", "").strip()
        )
        if not api_key:
            env_var = "GEMINI_API_KEY" if ai_backend == "gemini" else "DASHSCOPE_API_KEY"
            raise RuntimeError(f"{env_var} not set in environment")
        # gemini-2.0-flash 在 2026 中已对新账号下架（404 NOT_FOUND）。
        # 默认改成 2.5-flash —— 同 Flash 档、更新、价格相近、新账号可用。
        # 想用别的：AI_MODEL=gemini-2.5-pro / gemini-1.5-flash / 等
        model_name = os.environ.get(
            "AI_MODEL",
            "gemini-2.5-flash" if ai_backend == "gemini" else "qwen3-vl-plus",
        )
        # 每个 backend 的单视频时长上限（秒）
        # Qwen3-VL Flash 10min / Plus & Max 40min / Gemini Flash/Pro 各档不同
        _PER_CHUNK_SEC_DEFAULTS = {
            "qwen3-vl-flash":   9 * 60,
            "qwen3-vl-plus":   35 * 60,    # 留 5min 余量
            "qwen3-vl-max":    35 * 60,
            "gemini-2.5-flash": 55 * 60,   # 默认值，跟 2.0-flash 相当
            "gemini-2.5-pro":  110 * 60,   # 长上下文 Pro 档
            "gemini-1.5-flash": 55 * 60,
            "gemini-1.5-pro":  110 * 60,
            # 保留向后兼容（如果你的环境还能跑老 model）
            "gemini-2.0-flash": 55 * 60,
            "gemini-2.0-pro":  110 * 60,
        }
        per_chunk_sec = int(os.environ.get(
            "AI_CHUNK_SEC",
            str(_PER_CHUNK_SEC_DEFAULTS.get(model_name, 30 * 60)),
        ))
        print(f"[AI_SUMMARY] backend={ai_backend} model={model_name} "
              f"per_chunk={per_chunk_sec}s")

        # 客户端只在用到时延迟构建，省 cold start
        _qwen_client = None
        _gemini_client = None
        if ai_backend == "qwen":
            try:
                from openai import OpenAI as _OpenAI
            except ImportError as ie:
                raise RuntimeError(
                    "openai not installed. Run: pip install openai>=1.0.0"
                ) from ie
            _qwen_client = _OpenAI(
                api_key=api_key,
                base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
            )
        else:  # gemini
            try:
                from google import genai as _genai
            except ImportError as ie:
                raise RuntimeError(
                    "google-genai not installed. Run: pip install google-genai"
                ) from ie
            _gemini_client = _genai.Client(api_key=api_key)

        # ── 2. 加载统计数据 ──
        data           = _load_cache(session)
        team_control   = np.array(data.get("team_control", []))
        hex_colors     = data.get("team_colors_hex", {})
        segments       = data.get("segments", [])
        player_summary = session.get("player_summary", {})
        total_frames   = int(session.get("total_frames", 0))

        fps = float(session.get("video_fps") or 25.0)

        t1  = int(np.sum(team_control == 1)) if team_control.size else 0
        t2  = int(np.sum(team_control == 2)) if team_control.size else 0
        neu = int(np.sum(team_control == 0)) if team_control.size else 0
        total_ctrl = t1 + t2 + neu or 1

        # ── 3. 组织给 LLM 的 JSON ──
        tracks_for_ai         = data.get("tracks", {})
        tracked_bboxes_for_ai = data.get("tracked_bboxes", {})

        # 三个 inline 计算：之前都只在按需任务里出图，AI prompt 看不到
        # 数字。这里直接算出来塞进 prompt，AI 写报告时引用具体数据。
        try:
            sprint_stats = _compute_sprint_stats_for_ai(
                tracks_for_ai, tracked_bboxes_for_ai, fps)
        except Exception as _e:
            print(f"[AI_SUMMARY] sprint stats failed (non-fatal): {_e!r}")
            sprint_stats = {"count": 0, "events": []}
        try:
            zone_stats = _compute_pitch_zones_for_ai(
                tracks_for_ai, tracked_bboxes_for_ai)
        except Exception as _e:
            print(f"[AI_SUMMARY] zone stats failed (non-fatal): {_e!r}")
            zone_stats = {"defensive_third_pct": 0, "middle_third_pct": 0,
                          "attacking_third_pct": 0}
        try:
            def_line_stats = _compute_defensive_breakthroughs_for_ai(
                tracks_for_ai, tracked_bboxes_for_ai, fps)
        except Exception as _e:
            print(f"[AI_SUMMARY] defensive line stats failed (non-fatal): {_e!r}")
            def_line_stats = {"count": 0, "events": []}
        try:
            passing_stats = _compute_passing_stats_for_ai(
                data, tracks_for_ai, tracked_bboxes_for_ai, fps)
        except Exception as _e:
            print(f"[AI_SUMMARY] passing stats failed (non-fatal): {_e!r}")
            passing_stats = {"team1": {}, "team2": {}, "key_penetration_events": [], "tracked_player": None}
        try:
            speed_telemetry_stats = _compute_speed_telemetry_for_ai(
                tracks_for_ai, tracked_bboxes_for_ai, fps)
        except Exception as _e:
            print(f"[AI_SUMMARY] speed telemetry stats failed (non-fatal): {_e!r}")
            speed_telemetry_stats = {"max_speed_kmh": 0.0, "avg_speed_kmh": 0.0, "total_distance_m": 0.0, "zone_breakdown": {}}
        # Personal motion and AI context must use the same calibrated target source.
        if player_summary.get("kinematics_source") == "samurai_pitch_projection":
            speed_telemetry_stats = {
                key: player_summary.get(key)
                for key in ("max_speed_kmh", "avg_speed_kmh", "total_distance_m",
                            "speed_samples", "speed_reliability", "distance_unavailable_reason",
                            "pitch_coordinate_coverage_pct")
            }
            sprint_stats = {"count": player_summary.get("sprint_count"), "events": [],
                            "unavailable_reason": player_summary.get("sprints_unavailable_reason")}
        try:
            shot_xg_stats = _compute_shot_xg_for_ai(
                data, tracks_for_ai, tracked_bboxes_for_ai, fps)
        except Exception as _e:
            print(f"[AI_SUMMARY] shot xg stats failed (non-fatal): {_e!r}")
            shot_xg_stats = {"total_shots": 0, "total_xg": 0.0, "goals": 0, "shots": []}
        try:
            pressing_stats = _compute_pressing_intensity_for_ai(
                data, tracks_for_ai, tracked_bboxes_for_ai, fps)
        except Exception as _e:
            print(f"[AI_SUMMARY] pressing intensity stats failed (non-fatal): {_e!r}")
            pressing_stats = {"team1": {"ppda": 12.0}, "team2": {"ppda": 12.0}, "total_pressing_actions": 0}
        try:
            turnover_stats = _compute_turnover_transitions_for_ai(
                data, tracks_for_ai, tracked_bboxes_for_ai, fps)
        except Exception as _e:
            print(f"[AI_SUMMARY] turnover transition stats failed (non-fatal): {_e!r}")
            turnover_stats = {"total_turnovers": 0, "team1": {}, "team2": {}, "tracked_player": None, "events": []}

        t1_pct, t2_pct = _normalize_team_possession(t1, t2)
        stats_payload = {
            "video": {
                "total_frames":   total_frames,
                "duration_sec":   round(total_frames / fps, 1) if fps else 0,
                "fps":            round(fps, 1),
            },
            "possession": {
                "method": data.get("control_method", "legacy"),
                "coverage_pct": round((t1 + t2) / total_ctrl * 100, 1),
                "team1_pct":      t1_pct,
                "team2_pct":      t2_pct,
                "neutral_pct":    0.0,
                "team1_color":    hex_colors.get(1, "#3498db"),
                "team2_color":    hex_colors.get(2, "#e74c3c"),
                "switches":       int(data.get("possession_switches", 0)),
            },
            "segments":               segments,
            "tracked_player":         player_summary,
            "sprints":                sprint_stats,
            "speed_telemetry":        speed_telemetry_stats,
            "pitch_zones":            zone_stats,
            "defensive_breakthroughs": def_line_stats,
            "passing_intelligence":   passing_stats,
            "shooting_and_xg":        shot_xg_stats,
            "pressing_intensity":     pressing_stats,
            "turnover_transitions":   turnover_stats,
        }
        stats_json = json.dumps(stats_payload, ensure_ascii=False, indent=2, default=_safe_json_default)

        # ── 4. 渲染全分辨率带框视频（CUDA 加速，不重跑检测）──────────────────
        output_dir       = sm.session_output_dir(session_id)
        tracked_bboxes   = data.get("tracked_bboxes", {})
        gemini_vid_path  = output_dir / "gemini_video.mp4"

        sm.update_task(session_id, task_id, progress=10, stage="rendering_ai_video")

        def _render_progress(done, total_est):
            pct = int(10 + min(14, done / max(total_est, 1) * 14))
            sm.update_task(session_id, task_id, progress=pct,
                           stage="rendering_ai_video")

        # 把用户在 Trim 页选的比赛时段传给渲染器，让 AI 视频只包含比赛画面
        # （跳过中场休息 / 赛前 / 赛后）。频道字段已经是 frame 单位。
        _match_periods_raw = session.get("match_periods_frames")
        _match_periods = (
            [(int(p[0]), int(p[1])) for p in _match_periods_raw]
            if _match_periods_raw else None
        )
        if _match_periods:
            _skipped_sec = round(
                (total_frames - sum(pe - ps for ps, pe in _match_periods)) / max(fps, 1),
                1,
            )
            print(f"[AI_SUMMARY] match_periods provided: {len(_match_periods)} period(s), "
                  f"~{_skipped_sec}s of non-match content will be skipped from gemini_video")

        rendered = _render_gemini_video(
            session["video_path"], tracked_bboxes, gemini_vid_path,
            stride=5,
            match_periods=_match_periods,
            progress_cb=_render_progress,
        )

        if rendered:
            video_for_ai  = str(gemini_vid_path)
            video_source  = "full_res_annotated"
        else:
            # fallback：samurai_temp.mp4（低质量但已存在）
            samurai_annotated = output_dir / "samurai_temp.mp4"
            if samurai_annotated.exists() and samurai_annotated.stat().st_size > 0:
                video_for_ai = str(samurai_annotated)
                video_source = "samurai_annotated"
            else:
                video_for_ai = session["video_path"]
                video_source = "raw_video"
        print(f"[AI_SUMMARY] Video source: {video_source} → {video_for_ai}")

        # 兜底：CPU pool 上 handler 可能没拉视频。如果文件不存在，自己下一次。
        # 出错也好 fallback 也好都不该把 AI summary 整个崩在这。
        if not video_for_ai or not Path(video_for_ai).exists():
            print(f"[AI_SUMMARY] Local video missing ({video_for_ai}); attempting fallback download from session.video_url")
            _vurl = session.get("video_url") or ""
            if _vurl:
                _downloaded = False
                _dest = Path(video_for_ai or (output_dir / "video.mp4"))
                _dest.parent.mkdir(parents=True, exist_ok=True)

                # Path A: R2 public URL — simple HTTP GET, no auth needed
                _lower = _vurl.lower()
                if '.r2.dev/' in _lower or '.r2.cloudflarestorage.com/' in _lower:
                    try:
                        import urllib.request as _urlreq
                        _urlreq.urlretrieve(_vurl, str(_dest))
                        _sz = _dest.stat().st_size if _dest.exists() else 0
                        if _sz > 1024:
                            video_for_ai = str(_dest)
                            _downloaded = True
                            print(f"[AI_SUMMARY] R2 fallback download OK: "
                                  f"{_sz/(1024*1024):.1f} MB -> {_dest}")
                        else:
                            print(f"[AI_SUMMARY] R2 download too small ({_sz} B), ignoring")
                            try: _dest.unlink()
                            except Exception: pass
                    except Exception as _de:
                        print(f"[AI_SUMMARY] R2 fallback download failed: {_de!r}")

                # Path B: Supabase Storage URL — parse key + use service-role
                if not _downloaded:
                    _supa_url = os.environ.get("SUPABASE_URL", "")
                    _supa_key = os.environ.get("SUPABASE_SERVICE_KEY", "")
                    if _supa_url and _supa_key:
                        try:
                            from supabase import create_client as _create_client
                            from urllib.parse import urlparse as _urlparse
                            _path = _urlparse(_vurl).path
                            _marker = "/storage/v1/object/"
                            _idx = _path.find(_marker)
                            if _idx != -1:
                                _tail = _path[_idx + len(_marker):]
                                _parts = _tail.split("/", 2)
                                if len(_parts) >= 3:
                                    _bucket, _key = _parts[1], _parts[2]
                                    _client = _create_client(_supa_url, _supa_key)
                                    _bytes = _client.storage.from_(_bucket).download(_key)
                                    _dest.write_bytes(_bytes)
                                    video_for_ai = str(_dest)
                                    _downloaded = True
                                    print(f"[AI_SUMMARY] Supabase fallback download OK: "
                                          f"{len(_bytes)/(1024*1024):.1f} MB -> {_dest}")
                        except Exception as _de:
                            print(f"[AI_SUMMARY] Supabase fallback download failed: {_de!r}")

            if not video_for_ai or not Path(video_for_ai).exists():
                raise RuntimeError(
                    f"AI summary needs the video file on disk but "
                    f"{video_for_ai!r} doesn't exist (session.video_url={_vurl[:60]!r})"
                )

        # ── 5. Map-reduce：按模型上限切视频 → 每段独立调 LLM → 聚合 ────────────
        import time as _time, base64 as _b64, subprocess as _sp
        import tempfile as _tf, shutil as _sh
        sm.update_task(session_id, task_id, progress=28, stage="splitting_video")

        # 切片策略（按优先级）：
        #   1. user 在 Trim 页选过 match_periods → 按 period 切，每段独立 → AI
        #      看到的每个 chunk 都对齐 "上半场" / "下半场" 概念
        #   2. user 没设但 SceneChangeDetector 自动识别出 segments（first_half /
        #      halftime / second_half 等）→ 用 match 类型的 segments 当 period
        #   3. 都没有 → 退回按时长 per_chunk_sec 切
        # period 太长（> per_chunk_sec）的会在 _split_video_by_periods 内部继续拆。
        _chunk_dir = output_dir / "ai_chunks"
        _chunk_dir.mkdir(parents=True, exist_ok=True)
        try:
            total_dur_sec = _probe_video_duration_sec(video_for_ai)

            # ── 找出可用的 period 时间表 (output 视频时间轴) ──
            # gemini_video.mp4 已经把非 match 帧跳掉了 —— 输出视频里时间是
            # 累加的，第 N 个 period 的输出区间 = [前 N-1 个 period 时长之和,
            # + 第 N 个 period 时长]
            _periods_for_chunk: list[tuple[float, float]] = []
            _src_periods_raw = session.get("match_periods_frames")
            if _src_periods_raw:
                _src_kind = "user"
                _src = [(int(p[0]), int(p[1])) for p in _src_periods_raw]
            else:
                # 兜底：auto-detected segments 里的 match-like 类型
                _src_kind = "auto"
                _MATCH_TYPES = {"first_half", "second_half", "match"}
                _src = [(int(s["start_frame"]), int(s["end_frame"]))
                        for s in (segments or [])
                        if s.get("type") in _MATCH_TYPES]

            if _src and video_source == "full_res_annotated":
                # gemini_video 跳了非 match → period 在输出视频里累加
                _cur = 0.0
                for ps_fr, pe_fr in _src:
                    p_dur = max(0.0, (pe_fr - ps_fr) / max(fps, 1))
                    if p_dur < 1.0:
                        continue
                    _periods_for_chunk.append((_cur, _cur + p_dur))
                    _cur += p_dur

            if _periods_for_chunk:
                print(f"[AI_SUMMARY] Splitting by {_src_kind}-defined periods: "
                      f"{len(_periods_for_chunk)} period(s)")
                chunks = _split_video_by_periods(
                    video_for_ai, _periods_for_chunk, per_chunk_sec, _chunk_dir,
                )
            else:
                print(f"[AI_SUMMARY] No periods → falling back to duration split")
                chunks = _split_video_by_duration(
                    video_for_ai, per_chunk_sec, _chunk_dir,
                )
            n_chunks = len(chunks)
            print(f"[AI_SUMMARY] Video {total_dur_sec:.0f}s split into {n_chunks} chunk(s) "
                  f"of ≤{per_chunk_sec}s each")

            # ── prompt 公共部分 ─────────────────────────────────────────────
            if video_source == "raw_video":
                _video_desc = (
                    "视频为原始比赛画面（无标注）。请主要依据下方统计数据进行分析，"
                    "视频画面仅作辅助参考（无法识别具体追踪球员）。"
                )
                _player_section = (
                    "## 被追踪球员分析\n"
                    "本节请完全依据下方统计数据（max_speed / distance / possession_seconds 等）分析，"
                    "不要根据视频画面猜测球员身份。\n\n"
                )
            else:
                _fps_hint = ("约 1 fps 抽帧" if ai_backend == "qwen" else "全帧率原始视频")
                _video_desc = (
                    f"视频为带标注的比赛画面（{_fps_hint}）。"
                    "视频里**绿色高亮框**仅用于在画面中**给你识别**应该聚焦哪名球员；"
                    "这是分析工具的内部标记，**普通观众看不到也不需要知道**。\n"
                    "**写报告时绝对不要提到「绿色框」「TRACKED」「高亮」「标注」「框」等实现细节**——"
                    "用自然语言描述这名球员，例如「黄色球衣 2 号球员」「防守型后腰」「右路边后卫」等。\n"
                )
                _player_section = (
                    "## 被追踪球员分析\n"
                    "聚焦那名被标注的球员（但**不要在文字里提到绿框 / TRACKED / 标注 / 高亮**），"
                    "分析跑位、速度爆发、控球、影响力。开头用一句自然语言介绍这名球员"
                    "（球衣颜色 + 号码 + 场上位置）即可。\n\n"
                )

            # ── 双模态 Prompt 切换 ─────────────────────────────────────────
            _timestamp_rule = (
                "**时间戳规则（必须严格遵守）**：当你提到视频中的具体时间点时，"
                "必须使用 `[MM:SS]` 格式（例如 `[01:15]`、`[23:45]`）。"
                "这个格式会被前端自动解析为可点击的跳转链接。"
                "每个关键观察都应该附带至少一个时间戳。\n\n"
            )

            if analysis_mode == "player":
                # ── 个人特训模式 ──────────────────────────────────────────
                _final_sections = (
                    _timestamp_rule
                    + "## 球员画像\n"
                    "用一句话介绍这名球员（球衣颜色+号码+场上位置），然后给出整场表现的一句话总评。\n\n"
                    + _player_section
                    + "## 关键回合复盘\n"
                    "列出 3-5 个最值得关注的比赛瞬间，每个必须包含：\n"
                    "1. 精确时间戳 `[MM:SS]`\n"
                    "2. 发生了什么（传球/跑位/丢球/射门等）\n"
                    "3. 做对了什么 或 应该怎么改进\n\n"
                    + "## 冲刺与体能分析\n"
                    "依据 `sprints` 数据分析冲刺表现。对比上下半场的冲刺频率和峰值速度，"
                    "判断体能是否在下半场明显下降。"
                    "**绝对指令**：如果 `speed_reliability` 是 `suspect` 或 `sprints.count` 为 0，"
                    "必须明确指出速度数据不可靠。\n\n"
                    + "## 跑动负荷与 5 区间体能分布\n"
                    "依据 `speed_telemetry` 分析该球员的 5 区间奔跑负荷结构（步行 0-7.2 km/h、慢跑 7.2-14.4 km/h、中速跑 14.4-19.8 km/h、高强度跑 HSR 19.8-25.2 km/h、冲刺 >= 25.2 km/h），结合总跑动距离 `total_distance_m` 与平均速度 `avg_speed_kmh` 评价比赛活跃度与体能分配效率。\n\n"
                    + "## 场区活动热区\n"
                    "依据 `pitch_zones` 分析活动区域，判断是否符合该位置的战术要求。\n\n"
                    + "## 传球组织与配合\n"
                    "依据 `passing_intelligence.tracked_player`（传球成功率、受迫与空位出球、向前推进传球次数、禁区与14区威胁渗透传球），分析该球员出球决策能力，指出与其配合最默契的队友组合（传接枢纽），并结合关键传球时间戳 `[MM:SS]` 给出战术评价。\n\n"
                    + "## 射门质量与期望进球 (xG)\n"
                    "依据 `shooting_and_xg.tracked_player`（射门次数、射正率、期望进球 xG、进球数与超额转化 Goals - xG），评估球员在门前的终结效率、射门时机把握与受压射门质量。\n\n"
                    + "## 防守压迫与逼抢贡献\n"
                    "依据 `pressing_intensity.tracked_player`（前场压迫逼抢对抗次数），评估该球员在防守端的压迫侵略性与就地反抢贡献。\n\n"
                    + "## 攻防转换与反抢反应\n"
                    "依据 `turnover_transitions.tracked_player`（夺回球权次数、丢球失误次数、反击策动与 5 秒反抢窗口表现），评估该球员攻防转换时的反应敏捷度、控球稳健度与由守转攻推进决策。\n\n"
                    + "## 本周个人专项训练计划\n"
                    "基于以上分析，为这名球员量身定制 3-5 条具体的训练建议。\n"
                    "每条建议必须包含：\n"
                    "- 训练内容（例如：弱势脚传中练习）\n"
                    "- 建议时长/组数\n"
                    "- 针对的具体问题（引用上面的某个时间戳或数据）\n\n"
                )
            else:
                # ── 战术复盘模式（默认）────────────────────────────────────
                _final_sections = (
                    _timestamp_rule
                    + "## 比赛概览\n简述双方控球对比、关键跑动数据、比赛节奏。\n\n"
                    + _player_section
                    + "## 关键战术回合\n"
                    "列出 3-5 个决定比赛走向的关键回合，每个必须包含精确时间戳 `[MM:SS]` "
                    "和战术层面的分析（阵型变化、防线漏洞、进攻套路等）。\n\n"
                    + "## 冲刺与爆发\n"
                    "依据下方统计数据里的 `sprints`，给出冲刺次数、平均/最长持续时间、"
                    "峰值速度，并指出若干次冲刺发生的时间点 `[MM:SS]`。"
                    "**绝对指令**：如果 `tracked_player.speed_reliability` 是 `suspect`，或 `sprints.count` 为 0，"
                    "你必须在报告中明确指出速度数据不可靠。\n\n"
                    + "## 球员体能负荷与跑动区间\n"
                    "依据 `speed_telemetry` 分析被追踪球员的全场跑动负荷结构（5 跑动区间距离占比与高强度跑 HSR/冲刺跑量），评估该球员在攻防两端的覆盖面与体能支撑。\n\n"
                    + "## 场区分布\n"
                    "依据 `pitch_zones`（前/中/后场占比），说明被追踪球员主要活动区域，"
                    "并据此判断角色。\n\n"
                    + "## 防线穿透时刻\n"
                    "依据 `defensive_breakthroughs.events`，"
                    "**列出每次穿透的具体时间点 `[MM:SS]`** 并简评战术意义。\n\n"
                    + "## 传球组织与传球网络\n"
                    "依据 `passing_intelligence` 数据，对比双方传球总数、到位率、向前推进传球 (Progressive Passes)、14区 (Zone 14) 及禁区穿透渗透数据。分析两队关键传球枢纽 (Key Passing Hubs) 与进攻发起路线，并结合关键推进时刻 `[MM:SS]` 评价进攻组织的纵深穿透力与控制力。\n\n"
                    + "## 射门机会与期望进球 (xG) 分析\n"
                    "依据 `shooting_and_xg` 数据，对比双方射门总数、射正次数、总期望进球 (Total xG)、每脚射门平均期望值 (xG/shot) 及门前转化效率 (Goals - xG)。分析两队高威胁射门发生区域与门前终结把握度。\n\n"
                    + "## 压迫强度与 PPDA (Passes Per Defensive Action) 分析\n"
                    "依据 `pressing_intensity` 数据，对比双方 PPDA 逼抢强度指标（数值越低代表压迫越具侵略性，如 <8.0 属高位高压 Gegenpressing，>15.0 属低位防守 Low Block）、前场 60% 区域防守破坏动作总数及前场高危断球数 (High-Press Turnovers)。评估双方高位逼抢与就地反抢效率。\n\n"
                    + "## 攻防转换与 5 秒反抢窗口 (Turnover Transitions)\n"
                    "依据 `turnover_transitions` 数据，分析两队丢球后 5 秒内的就地反抢反应潜伏期 (tau_counterpress，<1.8s 为顶级就地压迫)、前场高危断球 (High Turnovers Won)、后场/14区危险丢球及反击快攻次数 (Forward Progression >= 18m)。评估攻防转换回合的反应效率与防守抗反击结构。\n\n"
                    + "## 战术观察\n阵型特征、进攻模式、防守组织，基于画面实际观察。\n\n"
                    + "## 本周团队战术训练计划\n"
                    "基于以上分析，为球队制定 3-5 条具体的战术训练建议。\n"
                    "每条建议必须包含：\n"
                    "- 训练内容（例如：整体造越位配合练习）\n"
                    "- 建议时长/组数\n"
                    "- 针对的具体问题（引用上面的某个时间戳或数据）\n\n"
                )

            # ── Helper：调用 LLM 看一段视频，返回 markdown 字符串 ─────────────
            #   ci_for_progress 用于在 Gemini PROCESSING 等待 / Qwen 抽帧时
            #   写中途 stage，让用户看到 "uploading" "processing 30s" 等而不
            #   是 30% 一直卡死。
            def _call_llm_on_chunk(chunk_path: Path, chunk_prompt: str,
                                    ci_for_progress: int) -> str:
                _base_pct = 30 + int(55 * ci_for_progress / max(n_chunks, 1))
                if ai_backend == "qwen":
                    # 抽帧 → image_url list（每段最多 60 帧）
                    _frame_dir = Path(_tf.mkdtemp())
                    try:
                        # fps 按 chunk 时长自适应：保证不超 60 帧
                        _chunk_dur = _probe_video_duration_sec(str(chunk_path))
                        _fps_extract = min(1.0, 60 / max(_chunk_dur, 1.0))
                        _sp.run([
                            "ffmpeg", "-y", "-i", str(chunk_path),
                            "-vf", f"fps={_fps_extract:.3f},scale=640:-2",
                            "-q:v", "4", "-frames:v", "60",
                            str(_frame_dir / "f%04d.jpg"),
                        ], check=True, capture_output=True)
                        _frame_files = sorted(_frame_dir.glob("f*.jpg"))[:60]
                        if not _frame_files:
                            raise RuntimeError("ffmpeg produced no frames")
                        _img_parts = []
                        for _fp in _frame_files:
                            _b64_frame = _b64.b64encode(_fp.read_bytes()).decode()
                            _img_parts.append({
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{_b64_frame}"},
                            })
                        _user_content = _img_parts + [{"type": "text", "text": chunk_prompt}]
                        _resp = _qwen_client.chat.completions.create(
                            model=model_name,
                            messages=[{"role": "user", "content": _user_content}],
                            temperature=0.4, top_p=0.9, max_tokens=4096,
                        )
                        return (_resp.choices[0].message.content or "").strip()
                    finally:
                        _sh.rmtree(_frame_dir, ignore_errors=True)
                else:  # gemini
                    sm.update_task(session_id, task_id, progress=_base_pct,
                                   stage=f"uploading_chunk_{ci_for_progress+1}_to_gemini")
                    _t_upload = _time.perf_counter()
                    _chunk_mb = chunk_path.stat().st_size / (1024 * 1024)
                    print(f"[AI_SUMMARY] uploading {_chunk_mb:.1f} MB to Gemini Files API…")
                    # google-genai SDK 0.x 用 path=, 1.x+ 用 file=。我们 pin 的是 0.7.0
                    # (requirements.cpu.txt + requirements.txt) 用 path=。两种都试一遍，
                    # 升 SDK 后也能继续跑。
                    try:
                        try:
                            _gemini_file = _gemini_client.files.upload(path=str(chunk_path))
                        except TypeError:
                            # 新 SDK：file= 参数
                            _gemini_file = _gemini_client.files.upload(file=str(chunk_path))
                    except Exception as _ue:
                        # 上传一挂就立刻报，别让用户卡10分钟
                        raise RuntimeError(
                            f"Gemini Files API upload failed: {_ue!r}. "
                            f"Check GEMINI_API_KEY env + network."
                        ) from _ue
                    print(f"[AI_SUMMARY] uploaded in {_time.perf_counter() - _t_upload:.0f}s; "
                          f"waiting for PROCESSING -> ACTIVE…")
                    try:
                        _t_wait = _time.perf_counter()
                        _last_log = 0.0
                        while _gemini_file.state.name == "PROCESSING":
                            _elapsed = _time.perf_counter() - _t_wait
                            if _elapsed > 600:
                                raise RuntimeError(
                                    f"Gemini video processing > 10 min "
                                    f"(stuck at PROCESSING for {_elapsed:.0f}s)"
                                )
                            # 每 3s 轮询一次状态，同时每 10s 给 DB 写一次进度，
                            # 让前端能看到 "Gemini 处理视频中 30s..." 之类的提示
                            _time.sleep(3)
                            try:
                                _gemini_file = _gemini_client.files.get(name=_gemini_file.name)
                            except Exception as _pe:
                                print(f"[AI_SUMMARY] files.get failed (retrying): {_pe!r}")
                                continue
                            if _elapsed - _last_log >= 10:
                                _last_log = _elapsed
                                sm.update_task(
                                    session_id, task_id, progress=_base_pct,
                                    stage=f"gemini_processing_{int(_elapsed)}s",
                                )
                                print(f"[AI_SUMMARY] still PROCESSING after {_elapsed:.0f}s "
                                      f"(state={_gemini_file.state.name})")
                        if _gemini_file.state.name == "FAILED":
                            raise RuntimeError(f"Gemini PROCESSING returned FAILED state")
                        print(f"[AI_SUMMARY] Gemini ACTIVE after "
                              f"{_time.perf_counter() - _t_wait:.0f}s; generating…")
                        sm.update_task(
                            session_id, task_id,
                            progress=min(_base_pct + 10, 85),
                            stage=f"gemini_reasoning_chunk_{ci_for_progress+1}",
                        )
                        from google.genai import types as _g_types
                        _t_gen = _time.perf_counter()
                        _resp = _gemini_client.models.generate_content(
                            model=model_name,
                            contents=[_gemini_file, chunk_prompt],
                            config=_g_types.GenerateContentConfig(
                                temperature=0.4, top_p=0.9, max_output_tokens=4096,
                            ),
                        )
                        print(f"[AI_SUMMARY] generate_content done in "
                              f"{_time.perf_counter() - _t_gen:.0f}s")
                        return (_resp.text or "").strip()
                    finally:
                        try: _gemini_client.files.delete(name=_gemini_file.name)
                        except Exception as _e: print(f"[AI_SUMMARY] Gemini cleanup: {_e}")

            # ── Map：每段独立分析 ────────────────────────────────────────────
            from server.pipeline.localized_media import REPORT_FORMAT, split_reports
            partial_reports: list[str] = []
            for ci, (chunk_path, c_start, c_end) in enumerate(chunks):
                _pct = 30 + int(55 * ci / max(n_chunks, 1))
                sm.update_task(session_id, task_id, progress=_pct,
                               stage=f"analyzing_chunk_{ci+1}_of_{n_chunks}")

                if n_chunks == 1:
                    # 单段：直接生成最终报告
                    _mode_intro = (
                        "你是一名球员的私人教练，专注分析这名球员的个人表现并提供针对性训练建议。"
                        if analysis_mode == "player"
                        else "你是一个专业足球战术分析师，负责分析整场比赛的战术得失。"
                    )
                    _chunk_prompt = (
                        f"{_mode_intro}{_video_desc}"
                        "结合视频和下面的统计数据，生成一份**中文 Markdown 报告**，"
                        "严格按顺序使用以下二级标题：\n\n"
                        + _final_sections
                        + "要求：语言简练、数据引用具体、不要泛泛而谈；"
                        "不要把可疑速度、缺失速度或 0 次冲刺包装成正面能力判断。\n\n"
                        f"## 统计数据\n```json\n{stats_json}\n```\n\n请生成报告："
                    )
                else:
                    # 多段：每段只生成"片段笔记"，最后聚合
                    _chunk_prompt = (
                        f"你是一个专业足球战术分析师。{_video_desc}\n\n"
                        f"这是 90+ 分钟整场比赛的第 {ci+1}/{n_chunks} 段视频，"
                        f"对应原视频 {c_start/60:.1f}–{c_end/60:.1f} 分钟。\n\n"
                        f"请为这一段生成**简洁中文笔记**，只覆盖这段时间内你能观察到的内容：\n"
                        "- 控球与节奏（这段里）\n"
                        "- 战术亮点（具体进攻 / 防守 / 转换）\n"
                        "- 追踪球员表现（如果画面里有绿框）\n"
                        "- 关键事件（射门、丢失球、定位球、犯规等）\n\n"
                        "要求：纯粹观察，不做整体总结、不写改进建议。Markdown 简短列表，"
                        f"不超过 600 字。\n\n## 统计数据（整场参考）\n```json\n{stats_json}\n```"
                    )
                if n_chunks == 1:
                    _chunk_prompt += REPORT_FORMAT
                _part = _call_llm_on_chunk(chunk_path, _chunk_prompt, ci)
                if _part:
                    partial_reports.append(
                        f"### 片段 {ci+1}/{n_chunks} "
                        f"({c_start/60:.1f}–{c_end/60:.1f} 分钟)\n\n{_part}"
                    )
                print(f"[AI_SUMMARY] chunk {ci+1}/{n_chunks} done: {len(_part)} chars")

            if not partial_reports:
                raise RuntimeError(f"{ai_backend} returned empty for all chunks")

            # ── Reduce：单段直接用，多段调一次纯文本 LLM 聚合 ────────────────
            if n_chunks == 1:
                report_md = partial_reports[0]
                # 把单段时的标题前缀去掉
                if report_md.startswith("### 片段"):
                    report_md = "\n".join(report_md.split("\n")[2:]).strip()
            else:
                sm.update_task(session_id, task_id, progress=90,
                               stage="aggregating_reports")
                _agg_mode_intro = (
                    "你是一名球员的私人教练。" if analysis_mode == "player"
                    else "你是一个专业足球战术分析师。"
                )
                _aggregator_prompt = (
                    f"{_agg_mode_intro}"
                    "你收到了多段视频笔记（一场 90 分钟比赛被切成了 N 段，每段独立观察）。"
                    "请综合所有片段笔记 + 整场统计数据，生成一份最终中文 Markdown 报告，"
                    "严格按顺序使用以下二级标题：\n\n"
                    + _final_sections
                    + "要求：跨片段把同一战术线索串起来，数据引用具体，不复述每段流水账；"
                    "不要把可疑速度、缺失速度或 0 次冲刺包装成正面能力判断。\n\n"
                    f"## 整场统计数据\n```json\n{stats_json}\n```\n\n"
                    "## 各片段笔记\n\n" + "\n\n---\n\n".join(partial_reports)
                    + "\n\n请生成最终报告：" + REPORT_FORMAT
                )
                if ai_backend == "qwen":
                    _resp = _qwen_client.chat.completions.create(
                        model=model_name,
                        messages=[{"role": "user", "content": _aggregator_prompt}],
                        temperature=0.4, top_p=0.9, max_tokens=4096,
                    )
                    report_md = (_resp.choices[0].message.content or "").strip()
                else:
                    from google.genai import types as _g_types
                    _resp = _gemini_client.models.generate_content(
                        model=model_name,
                        contents=[_aggregator_prompt],
                        config=_g_types.GenerateContentConfig(
                            temperature=0.4, top_p=0.9, max_output_tokens=4096,
                        ),
                    )
                    report_md = (_resp.text or "").strip()
        finally:
            # 清理切出来的临时 chunks
            try: _sh.rmtree(_chunk_dir, ignore_errors=True)
            except Exception: pass

        if not report_md:
            raise RuntimeError(f"{ai_backend} returned empty final response")
        print(f"[AI_SUMMARY] {ai_backend} final report: {len(report_md)} chars "
              f"({n_chunks} chunk(s) processed)")

        # ── 7. 落盘 + 完成任务 ──
        sm.update_task(session_id, task_id, progress=95, stage="saving_report")
        reports = split_reports(report_md)
        report_md = reports["zh"]
        (output_dir / f"ai_summary_{analysis_mode}.en.md").write_text(reports["en"], encoding="utf-8")
        report_path = output_dir / f"ai_summary_{analysis_mode}.md"
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(report_md)

        result_data = {
            "reports": reports,
            "report_markdown": report_md,
            "video_source":    video_source,
            "backend":         ai_backend,
            "model":           model_name,
            "n_chunks":        n_chunks,
            "char_count":      len(report_md),
            "analysis_mode":   analysis_mode,
        }
        _finish_task(sm, session_id, task_id, report_path, result=result_data)
        if session.get("ai_summary_stale"):
            sm.update_status(session_id, session.get("status", "analysis_done"), ai_summary_stale=False)

    except Exception as exc:
        sm.update_task(session_id, task_id, status="failed", error=str(exc))
        _log_error("ai_summary", session_id, exc)


# ── 模块级 tracks.pkl 缓存（避免并发任务多次读 500MB）──────────────────────
# 多个按需任务（热力图/速度/小地图...）并发时会同时命中这里，需要锁防止重复加载。
_TRACKS_CACHE: "OrderedDict[str, dict]" = OrderedDict()
_TRACKS_CACHE_LOCK = threading.Lock()
_TRACKS_CACHE_MAX = 2      # 最多缓存 2 个 session（Colab 单用户足够）


def _load_cache(session: dict) -> dict:
    cache_path = session.get("tracks_cache_path")
    if not cache_path:
        raise FileNotFoundError("tracks.pkl not found — global analysis may have failed")

    # If the local file doesn't exist, try downloading from R2
    # (happens when a feature task runs on a different RunPod worker)
    if not Path(cache_path).exists():
        try:
            from ..storage.r2 import download_from_r2
            session_id = session.get("session_id") or session.get("id", "")
            remote_key = f"{session_id}/tracks.pkl"
            local_path = Path(cache_path)
            local_path.parent.mkdir(parents=True, exist_ok=True)
            if download_from_r2(remote_key, local_path):
                print(f"[INFO] Downloaded tracks.pkl from R2 for session {session_id}")
            else:
                raise FileNotFoundError(
                    f"tracks.pkl not found locally ({cache_path}) and R2 download failed"
                )
        except ImportError:
            raise FileNotFoundError(
                f"tracks.pkl not found at {cache_path} and R2 module unavailable"
            )

    with _TRACKS_CACHE_LOCK:
        if cache_path not in _TRACKS_CACHE:
            with open(cache_path, "rb") as f:
                _TRACKS_CACHE[cache_path] = pickle.load(f)
        # LRU：命中后移到末尾，超限时逐出最旧
        _TRACKS_CACHE.move_to_end(cache_path)
        while len(_TRACKS_CACHE) > _TRACKS_CACHE_MAX:
            _TRACKS_CACHE.popitem(last=False)
        return _TRACKS_CACHE[cache_path]


def _find_matched_player(player_frame: dict, samurai_bbox: tuple):
    """在 YOLO 追踪结果中找最接近 SAMURAI 中心点的球员
    兼容:
      - 4元组 (sx, sy, sw, sh) (xywh bounding box)
      - 2元组 (cx, cy) (中心点坐标)
    """
    if not player_frame or not samurai_bbox:
        return None

    if len(samurai_bbox) == 4:
        sx, sy, sw, sh = samurai_bbox
        target_center = (sx + sw / 2.0, sy + sh / 2.0)
        if sw <= 0 or sh <= 0:
            return None
        max_dist = max(sw, sh) * 0.5
    elif len(samurai_bbox) == 2:
        target_center = (float(samurai_bbox[0]), float(samurai_bbox[1]))
        max_dist = 150.0
    else:
        return None

    best_dist, best_info = max_dist, None
    for info in player_frame.values():
        if not info or "bbox" not in info:
            continue
        bbox = info["bbox"]
        if len(samurai_bbox) == 4:
            # Never attach another nearby player's touches after a missed detection.
            overlap = max(0, min(sx+sw, bbox[2])-max(sx, bbox[0])) * max(
                0, min(sy+sh, bbox[3])-max(sy, bbox[1]))
            union = sw*sh + (bbox[2]-bbox[0])*(bbox[3]-bbox[1])-overlap
            if union <= 0 or overlap / union < .25:
                continue
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        d = ((cx - target_center[0]) ** 2 + (cy - target_center[1]) ** 2) ** 0.5
        if d < best_dist:
            best_dist = d
            best_info = info
    return best_info


def _finish_task(sm: SessionManager, session_id: str, task_id: str,
                 file_path: Path, result: dict = None):
    """任务成功完成时统一写入状态，如果配置了 R2 则上传到云端"""
    file_path = Path(file_path)
    session_dir = sm.session_output_dir(session_id)
    try:
        rel_path = str(file_path.resolve().relative_to(session_dir.resolve()))
    except ValueError:
        rel_path = file_path.name
        
    # Attempt to upload to R2
    r2_url = None
    try:
        from ..storage.r2 import upload_to_r2
        remote_key = f"{session_id}/{rel_path}"
        r2_url = upload_to_r2(file_path, remote_key)
    except Exception:
        r2_url = None
    
    # Fallback to local URL if R2 fails or is not configured
    final_url = r2_url if r2_url else rel_path
    if file_path.suffix in (".png", ".md") or file_path.name == "minimap_replay.mp4":
        default, other = ("en", "zh") if file_path.suffix != ".md" else ("zh", "en")
        alternate = file_path.with_suffix(f".{other}{file_path.suffix}")
        if alternate.is_file():
            sibling = str(Path(rel_path).with_name(alternate.name))
            other_url = sibling
            if r2_url:
                other_url = upload_to_r2(alternate, f"{session_id}/{sibling}")
                if not other_url:
                    raise RuntimeError("Localized artifact upload failed")
            result = {**(result or {}), "localized_urls": {default: final_url, other: other_url}}
    
    sm.update_task(
        session_id, task_id,
        status="done",
        progress=100,
        # Store the R2 public URL or the local relative path
        url=final_url,
        result=result,
    )


def _log_error(name: str, session_id: str, exc: Exception):
    print(f"[ERROR] {name} | session={session_id}")
    print(traceback.format_exc())
