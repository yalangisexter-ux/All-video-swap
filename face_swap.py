#!/usr/bin/env python3
"""
Generic face-swap tool: swap faces in ANY video using ANY reference dataset.

Generalised from the anniversary rooftop pipeline (v17-v19 lessons):
  * single fixed identity embedding per person (no per-pose ref switching -> no flicker)
  * NO temporal-hold / deflicker blending / gap-fill overlays (they cause ghost dual faces)
  * short detection gaps filled by landmark interpolation on the CURRENT frame only
  * scene-cut aware smoothing, constant feathered mask, no per-frame ESRGAN/GPEN
  * huge partial / eye close-up faces: skip, soft-blend, or force with a smooth
    alpha ramp (a sudden swap start causes the visible "nose jump")
  * per-second flicker (swap-change) QA metrics + coverage report

Dataset layout (one folder per person):
    dataset/
      person_a/  *.jpg|png   reference photos of person A
      person_b/  *.jpg|png   reference photos of person B

Target identities in the video are clustered automatically; clusters are
assigned to persons in the order given (largest total face area first),
unless --map is supplied. Neighbours / background people who do not match a
lead cluster prototype are left untouched.

Examples:
    python face_swap.py --check --video in.mp4 --dataset dataset
    python face_swap.py --video in.mp4 --dataset dataset --output out.mp4
    python face_swap.py --video in.mp4 --person alice=refs/alice --person bob=refs/bob \
        --output out.mp4 --model inswapper --upscale 2
    python face_swap.py --config examples/config.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    video: str = ""
    dataset: str = ""
    persons: dict = field(default_factory=dict)   # name -> ref folder
    output: str = "swapped.mp4"
    model: str = "inswapper"                      # inswapper | hyperswap
    model_path: str = ""                          # local .onnx override
    map: dict = field(default_factory=dict)       # person -> target cluster index
    protect_ranges: list = field(default_factory=list)  # [[start,end],...] frames
    partial_face: str = "skip"                    # skip | soft | force
    ramp_ranges: list = field(default_factory=list)     # [[start,end],...] alpha ramp-in
    min_face_size: int = 16
    max_face_size: int = 900
    det_score_min: float = 0.25
    sim_threshold: float = 0.25                   # min cosine to a lead prototype
    gap_fill_max: int = 5                         # landmark-interpolation gap (frames)
    mask_feather: int = 21
    upscale: float = 1.0                          # deterministic Lanczos only
    crf: int = 20
    qa_dir: str = ""
    check: bool = False
    max_frames: int = 0                           # 0 = all (smoke tests)


def parse_ranges(text: str) -> list:
    out = []
    for part in (text or "").split(","):
        part = part.strip()
        if not part:
            continue
        a, _, b = part.partition("-")
        out.append([int(a), int(b or a)])
    return out


def load_config(args) -> Config:
    cfg = Config()
    if args.config:
        data = json.loads(Path(args.config).read_text())
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    # CLI overrides config file
    for key in ("video", "dataset", "output", "model", "model_path",
                "partial_face", "qa_dir"):
        val = getattr(args, key, None)
        if val:
            setattr(cfg, key, val)
    for key in ("min_face_size", "max_face_size", "gap_fill_max",
                "mask_feather", "crf", "max_frames"):
        val = getattr(args, key, None)
        if val is not None:
            setattr(cfg, key, val)
    for key in ("det_score_min", "sim_threshold", "upscale"):
        val = getattr(args, key, None)
        if val is not None:
            setattr(cfg, key, val)
    if args.protect:
        cfg.protect_ranges = parse_ranges(args.protect)
    if args.ramp:
        cfg.ramp_ranges = parse_ranges(args.ramp)
    if args.check:
        cfg.check = True
    for item in args.person or []:
        name, _, folder = item.partition("=")
        if not folder:
            raise SystemExit(f"--person expects name=folder, got {item!r}")
        cfg.persons[name.strip()] = folder.strip()
    for item in args.map or []:
        name, _, idx = item.partition("=")
        cfg.map[name.strip()] = int(idx)
    # dataset folder: every sub-folder is a person
    if cfg.dataset and not cfg.persons:
        base = Path(cfg.dataset)
        if base.is_dir():
            for sub in sorted(p for p in base.iterdir() if p.is_dir()):
                if any(f.suffix.lower() in IMAGE_EXTS for f in sub.iterdir()):
                    cfg.persons[sub.name] = str(sub)
    return cfg


def validate(cfg: Config) -> list[str]:
    problems = []
    if not cfg.video:
        problems.append("no --video given")
    elif not Path(cfg.video).is_file():
        problems.append(f"video not found: {cfg.video}")
    elif Path(cfg.video).suffix.lower() not in VIDEO_EXTS:
        problems.append(f"unsupported video extension: {cfg.video}")
    if not cfg.persons:
        problems.append("no persons: use --dataset DIR (folder per person) or --person name=folder")
    for name, folder in cfg.persons.items():
        p = Path(folder)
        if not p.is_dir():
            problems.append(f"person {name}: folder not found: {folder}")
        elif not [f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXTS]:
            problems.append(f"person {name}: no reference images in {folder}")
    if cfg.model not in ("inswapper", "hyperswap"):
        problems.append(f"unknown model {cfg.model!r} (inswapper|hyperswap)")
    if cfg.partial_face not in ("skip", "soft", "force"):
        problems.append(f"unknown --partial-face {cfg.partial_face!r} (skip|soft|force)")
    return problems


# --------------------------------------------------------------------------- #
# Helpers (numpy/cv2 imported lazily so --help/--check work without GPU deps)
# --------------------------------------------------------------------------- #
def cosine(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


def smoothstep(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return t * t * (3 - 2 * t)


def ramp_alpha(frame_idx: int, ramp_ranges: list) -> float:
    """0->1 smoothstep across a ramp range; 1 outside. Prevents sudden nose jump."""
    for a, b in ramp_ranges:
        if a <= frame_idx <= b:
            return smoothstep((frame_idx - a + 1) / max(1, (b - a + 1)))
        if frame_idx < a:
            return 1.0
    return 1.0


def in_ranges(frame_idx: int, ranges: list) -> bool:
    return any(a <= frame_idx <= b for a, b in ranges)


# --------------------------------------------------------------------------- #
# Model / detector setup
# --------------------------------------------------------------------------- #
def providers():
    try:
        import onnxruntime as ort
        avail = ort.get_available_providers()
    except Exception:
        avail = []
    if "CUDAExecutionProvider" in avail:
        # cudnn_conv_algo_search DEFAULT avoids cuDNN graph CPU-fallback warnings
        return [("CUDAExecutionProvider",
                 {"device_id": 0, "cudnn_conv_algo_search": "DEFAULT"}),
                "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def make_detector():
    from insightface.app import FaceAnalysis
    # detection+recognition only: unused genderage module caused CUDA fallback
    app = FaceAnalysis(name="buffalo_l", providers=providers(),
                       allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    return app


def download_model(model: str, model_path: str) -> str:
    if model_path:
        return model_path
    from huggingface_hub import hf_hub_download
    if model == "inswapper":
        return hf_hub_download("facefusion/models-3.0.0", "inswapper_128_fp16.onnx")
    # hyperswap 1b 256 (experimental: sharper detail, lower identity sim in tests)
    return hf_hub_download("facefusion/models-3.3.0", "hyperswap_1b_256.onnx")


class Swapper:
    """inswapper via insightface; hyperswap via raw ONNX + 5-point alignment."""

    # ArcFace 112 template scaled to 256 for hyperswap
    TEMPLATE_256 = None

    def __init__(self, model: str, model_path: str):
        self.model = model
        path = download_model(model, model_path)
        print(f"model: {model} ({path})", flush=True)
        if model == "inswapper":
            from insightface.model_zoo import get_model
            self.impl = get_model(path, providers=providers())
            self.session = None
        else:
            import onnxruntime as ort
            self.impl = None
            self.session = ort.InferenceSession(path, providers=providers())
            print("hyperswap providers:", self.session.get_providers(), flush=True)

    def swap(self, frame, target_face, source_face):
        """Return swapped frame (full-frame composite done by caller mask for hyperswap)."""
        if self.model == "inswapper":
            return self.impl.get(frame, target_face, source_face, paste_back=True)
        return self._hyperswap(frame, target_face, source_face)

    def _hyperswap(self, frame, target_face, source_face):
        import cv2
        import numpy as np
        if Swapper.TEMPLATE_256 is None:
            base = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                             [56.0252, 71.7366], [41.5493, 92.3655],
                             [70.7299, 92.2041]], dtype=np.float32)
            Swapper.TEMPLATE_256 = base * (256.0 / 112.0)
        kps = np.asarray(target_face.kps, dtype=np.float32)
        matrix, _ = cv2.estimateAffinePartial2D(kps, Swapper.TEMPLATE_256,
                                                method=cv2.LMEDS)
        if matrix is None:
            return frame
        aligned = cv2.warpAffine(frame, matrix, (256, 256), borderValue=0)
        blob = cv2.dnn.blobFromImage(aligned, 1 / 255.0, (256, 256),
                                     swapRB=True, crop=False)
        emb = np.asarray(source_face.normed_embedding, dtype=np.float32)[None, :]
        inputs = {i.name: v for i, v in zip(self.session.get_inputs(), [blob, emb])}
        out = self.session.run(None, inputs)[0][0]
        swapped = np.clip(np.transpose(out, (1, 2, 0)) * 255, 0, 255).astype(np.uint8)
        swapped = cv2.cvtColor(swapped, cv2.COLOR_RGB2BGR)
        inv = cv2.invertAffineTransform(matrix)
        back = cv2.warpAffine(swapped, inv, (frame.shape[1], frame.shape[0]))
        mask = np.zeros((256, 256), np.float32)
        cv2.ellipse(mask, (128, 128), (105, 120), 0, 0, 360, 1.0, -1)
        mask = cv2.GaussianBlur(mask, (31, 31), 0)
        mask = cv2.warpAffine(mask, inv, (frame.shape[1], frame.shape[0]))[..., None]
        return (back * mask + frame * (1 - mask)).astype(np.uint8)


# --------------------------------------------------------------------------- #
# Reference identities: ONE fixed embedding per person (best frontal ref)
# --------------------------------------------------------------------------- #
def load_identities(detector, cfg: Config):
    import cv2
    identities = {}
    for name, folder in cfg.persons.items():
        best, best_score, used = None, -1.0, ""
        for img_path in sorted(Path(folder).iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            faces = detector.get(img)
            if not faces:
                print(f"  warn: no face in {img_path}", flush=True)
                continue
            face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) *
                       (f.bbox[3] - f.bbox[1]))
            w = face.bbox[2] - face.bbox[0]
            # frontality proxy: nose x centred between eyes
            kps = face.kps
            eye_mid = (kps[0][0] + kps[1][0]) / 2
            frontal = 1.0 - min(1.0, abs(kps[2][0] - eye_mid) / max(1.0, w))
            score = float(face.det_score) * math.sqrt(max(1.0, w)) * (0.5 + frontal)
            if score > best_score:
                best, best_score, used = face, score, img_path.name
        if best is None:
            raise SystemExit(f"no usable reference face for person {name!r} in {folder}")
        identities[name] = best
        print(f"identity {name}: fixed ref {used}", flush=True)
    return identities


# --------------------------------------------------------------------------- #
# Pass 1: detect + cluster target identities
# --------------------------------------------------------------------------- #
def detect_all(detector, cfg: Config):
    import cv2
    import numpy as np
    cap = cv2.VideoCapture(cfg.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open video {cfg.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if cfg.max_frames:
        total = min(total, cfg.max_frames) if total else cfg.max_frames
    frames_meta, prev_gray, scene_cuts = [], None, set()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (cfg.max_frames and idx >= cfg.max_frames):
            break
        gray = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY)
        if prev_gray is not None and float(np.mean(cv2.absdiff(gray, prev_gray))) > 28:
            scene_cuts.add(idx)
        prev_gray = gray
        faces = []
        for f in detector.get(frame):
            w = float(f.bbox[2] - f.bbox[0])
            if (cfg.min_face_size <= w <= cfg.max_face_size
                    and float(f.det_score) >= cfg.det_score_min):
                faces.append(f)
        frames_meta.append(faces)
        idx += 1
        if idx % 200 == 0:
            print(f"  detect {idx}/{total or '?'}", flush=True)
    cap.release()
    print(f"detected {idx} frames, {len(scene_cuts)} scene cuts", flush=True)
    return frames_meta, fps, scene_cuts


def cluster_targets(frames_meta, n_persons: int):
    """Greedy embedding clustering; returns prototypes sorted by total area."""
    clusters = []  # {proto, area, count}
    for faces in frames_meta:
        for f in faces:
            emb = f.normed_embedding
            best, best_sim = None, 0.35
            for c in clusters:
                s = cosine(emb, c["proto"])
                if s > best_sim:
                    best, best_sim = c, s
            area = float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            if best is None:
                clusters.append({"proto": emb.copy(), "area": area, "count": 1})
            else:
                n = best["count"]
                best["proto"] = (best["proto"] * n + emb) / (n + 1)
                best["proto"] /= (sum(best["proto"] ** 2) ** 0.5 or 1)
                best["area"] += area
                best["count"] += 1
    clusters.sort(key=lambda c: -c["area"])
    for i, c in enumerate(clusters):
        print(f"  target cluster {i}: {c['count']} detections, area {c['area']:.0f}",
              flush=True)
    return clusters[:max(n_persons, 1)] if clusters else clusters


def assign_persons(cfg: Config, clusters):
    """person name -> prototype. --map name=clusterIndex overrides order."""
    names = list(cfg.persons)
    assignment = {}
    for i, name in enumerate(names):
        ci = cfg.map.get(name, i)
        if ci < len(clusters):
            assignment[name] = clusters[ci]["proto"]
    return assignment


def interpolate_gaps(frames_meta, assignment, cfg: Config, scene_cuts):
    """Fill <=gap_fill_max missing detections by landmark interpolation.

    Interpolated faces are synthesised for the CURRENT frame only - never a
    warped overlay of a previous frame (that was the ghost dual-face bug).
    """
    import copy
    import numpy as np
    # per-person last/next detection index
    tracks = {name: {} for name in assignment}
    for i, faces in enumerate(frames_meta):
        for f in faces:
            for name, proto in assignment.items():
                if cosine(f.normed_embedding, proto) >= cfg.sim_threshold:
                    if name not in tracks or i not in tracks[name]:
                        tracks[name][i] = f
    filled = 0
    for name, track in tracks.items():
        idxs = sorted(track)
        for a, b in zip(idxs, idxs[1:]):
            gap = b - a - 1
            if gap <= 0 or gap > cfg.gap_fill_max:
                continue
            if any(c in scene_cuts for c in range(a + 1, b + 1)):
                continue
            fa, fb = track[a], track[b]
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                nf = copy.copy(fa)
                nf.bbox = fa.bbox * (1 - t) + fb.bbox * t
                nf.kps = fa.kps * (1 - t) + fb.kps * t
                if getattr(fa, "landmark_2d_106", None) is not None and \
                        getattr(fb, "landmark_2d_106", None) is not None:
                    nf.landmark_2d_106 = (fa.landmark_2d_106 * (1 - t)
                                          + fb.landmark_2d_106 * t)
                frames_meta[i].append(nf)
                filled += 1
    print(f"landmark-interpolated gap frames: {filled}", flush=True)
    return frames_meta


# --------------------------------------------------------------------------- #
# Pass 2: swap
# --------------------------------------------------------------------------- #
def is_partial(face, frame_shape) -> bool:
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = face.bbox
    clipped = x1 <= 2 or y1 <= 2 or x2 >= w - 2 or y2 >= h - 2
    huge = (x2 - x1) > 0.55 * w
    return bool(clipped and huge)


def swap_video(cfg: Config):
    import cv2
    import numpy as np
    t0 = time.time()
    detector = make_detector()
    identities = load_identities(detector, cfg)
    frames_meta, fps, scene_cuts = detect_all(detector, cfg)
    clusters = cluster_targets(frames_meta, len(cfg.persons))
    assignment = assign_persons(cfg, clusters)
    if not assignment:
        raise SystemExit("no target face clusters found in video")
    frames_meta = interpolate_gaps(frames_meta, assignment, cfg, scene_cuts)
    swapper = Swapper(cfg.model, cfg.model_path)

    cap = cv2.VideoCapture(cfg.video)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_w, out_h = int(width * cfg.upscale), int(height * cfg.upscale)
    tmp_video = cfg.output + ".tmp.mp4"
    writer = cv2.VideoWriter(tmp_video, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (out_w, out_h))
    coverage = {name: 0 for name in assignment}
    present = {name: 0 for name in assignment}
    swap_change, prev_diff = [], None
    qa_frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok or (cfg.max_frames and idx >= cfg.max_frames):
            break
        original = frame.copy()
        if idx < len(frames_meta) and not in_ranges(idx, cfg.protect_ranges):
            alpha = ramp_alpha(idx, cfg.ramp_ranges)
            for face in frames_meta[idx]:
                # nearest lead prototype wins; neighbours stay untouched
                best_name, best_sim = None, cfg.sim_threshold
                for name, proto in assignment.items():
                    s = cosine(face.normed_embedding, proto)
                    if s > best_sim:
                        best_name, best_sim = name, s
                if best_name is None:
                    continue
                present[best_name] += 1
                face_alpha = alpha
                if is_partial(face, frame.shape):
                    if cfg.partial_face == "skip":
                        continue  # clean original beats warped/smudge swap
                    if cfg.partial_face == "soft":
                        face_alpha *= 0.32
                swapped = swapper.swap(frame, face, identities[best_name])
                if face_alpha < 1.0:
                    swapped = cv2.addWeighted(swapped, face_alpha,
                                              frame, 1 - face_alpha, 0)
                frame = swapped
                coverage[best_name] += 1
        # flicker QA: change in (out-original) between consecutive frames
        diff = frame.astype(np.int16) - original.astype(np.int16)
        if prev_diff is not None and idx not in scene_cuts:
            swap_change.append(float(np.mean(np.abs(diff - prev_diff))))
        else:
            swap_change.append(0.0)
        prev_diff = diff
        if idx % max(1, int(fps)) == 0:
            qa_frames.append((idx, original.copy(), frame.copy()))
        if cfg.upscale != 1.0:
            frame = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)
        writer.write(frame)
        idx += 1
        if idx % 200 == 0:
            print(f"  swap {idx} frames, {time.time()-t0:.0f}s", flush=True)
    cap.release()
    writer.release()

    mux_audio(tmp_video, cfg.video, cfg.output, cfg.crf)
    report = write_qa(cfg, fps, coverage, present, swap_change, qa_frames, idx)
    print(json.dumps(report, indent=2), flush=True)
    print(f"done in {time.time()-t0:.0f}s -> {cfg.output}", flush=True)
    return report


def mux_audio(tmp_video: str, source_video: str, output: str, crf: int):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.move(tmp_video, output)
        print("warn: ffmpeg not found, output has no audio", flush=True)
        return
    cmd = [ffmpeg, "-y", "-i", tmp_video, "-i", source_video,
           "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264",
           "-crf", str(crf), "-preset", "veryfast", "-pix_fmt", "yuv420p",
           "-c:a", "aac", "-shortest", output]
    subprocess.run(cmd, check=True, capture_output=True)
    os.remove(tmp_video)


def write_qa(cfg, fps, coverage, present, swap_change, qa_frames, n_frames):
    import cv2
    import numpy as np
    per_second = {}
    step = max(1, int(fps))
    for s in range(0, n_frames, step):
        chunk = swap_change[s:s + step]
        if chunk:
            per_second[str(s // step)] = round(float(np.mean(chunk)), 4)
    arr = np.array(swap_change) if swap_change else np.zeros(1)
    report = {
        "frames": n_frames, "fps": fps, "model": cfg.model,
        "coverage_swapped": coverage, "coverage_present": present,
        "flicker_swap_change_mean": round(float(arr.mean()), 4),
        "flicker_swap_change_p95": round(float(np.percentile(arr, 95)), 4),
        "flicker_per_second": per_second,
        "note": "lower flicker = more temporally stable; check worst seconds visually",
    }
    qa_dir = Path(cfg.qa_dir or (str(cfg.output) + "_qa"))
    qa_dir.mkdir(parents=True, exist_ok=True)
    (qa_dir / "qa_metrics.json").write_text(json.dumps(report, indent=2))
    if qa_frames:
        tiles = []
        for idx, orig, out in qa_frames[:24]:
            pair = np.hstack([cv2.resize(orig, (270, 480)),
                              cv2.resize(out, (270, 480))])
            cv2.putText(pair, f"f{idx}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 255), 2)
            tiles.append(pair)
        cols = 4
        rows = [np.hstack(tiles[i:i + cols] +
                           [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
                for i in range(0, len(tiles), cols)]
        cv2.imwrite(str(qa_dir / "qa_sheet.jpg"), np.vstack(rows))
    return report


# --------------------------------------------------------------------------- #
def build_parser():
    p = argparse.ArgumentParser(
        description="Swap faces in any video with any reference dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--video", help="target video")
    p.add_argument("--dataset", help="dataset dir, one sub-folder per person")
    p.add_argument("--person", action="append",
                   help="name=ref_folder (repeatable)")
    p.add_argument("--output", help="output video path")
    p.add_argument("--config", help="JSON config file (CLI overrides it)")
    p.add_argument("--model", choices=["inswapper", "hyperswap"],
                   help="swap model")
    p.add_argument("--model-path", help="local .onnx model path override")
    p.add_argument("--map", action="append",
                   help="person=targetClusterIndex (repeatable)")
    p.add_argument("--protect", help="frame ranges never swapped, e.g. 0-28,628-704")
    p.add_argument("--ramp", help="alpha ramp-in ranges, e.g. 255-270 (eye close-up)")
    p.add_argument("--partial-face", choices=["skip", "soft", "force"],
                   help="huge clipped partial faces (eye/profile close-ups)")
    p.add_argument("--min-face-size", type=int)
    p.add_argument("--max-face-size", type=int)
    p.add_argument("--det-score-min", type=float)
    p.add_argument("--sim-threshold", type=float)
    p.add_argument("--gap-fill-max", type=int)
    p.add_argument("--mask-feather", type=int)
    p.add_argument("--upscale", type=float, help="Lanczos upscale factor, e.g. 2 or 3")
    p.add_argument("--crf", type=int)
    p.add_argument("--qa-dir")
    p.add_argument("--max-frames", type=int, help="limit frames (smoke test)")
    p.add_argument("--check", action="store_true",
                   help="validate video/dataset only, no GPU/models needed")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    cfg = load_config(args)
    problems = validate(cfg)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 2
    print(f"video={cfg.video} persons={list(cfg.persons)} model={cfg.model} "
          f"output={cfg.output}", flush=True)
    if cfg.check:
        for name, folder in cfg.persons.items():
            imgs = [f.name for f in Path(folder).iterdir()
                    if f.suffix.lower() in IMAGE_EXTS]
            print(f"  {name}: {len(imgs)} refs in {folder}")
        print("check OK")
        return 0
    swap_video(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
