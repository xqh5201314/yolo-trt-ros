#!/usr/bin/env python3
"""NVIDIA Model-Optimizer (ModelOpt) Explicit Q/DQ INT8 PTQ pipeline for YOLO26 ONNX models.

Reference workflows:
  - https://github.com/DataXujing/YOLO26-TensorRT
  - https://github.com/NVIDIA/Model-Optimizer

Features:
  1. Builds calibration .npy tensors ([N, 3, H, W] float32, exact Ultralytics letterbox 114,
     BGR->RGB, /255.0, NCHW matching src/yolo.cu warp_affine_batch_kernel) from a ROS 1 .bag,
     an image directory, or a text list of image paths.
  2. Runs `python -m modelopt.onnx.quantization` to insert explicit QuantizeLinear/DequantizeLinear
     (Q/DQ) nodes with task-aware sensitive-layer exclusions (--disable_mha_qdq + --nodes_to_exclude)
     so TensorRT 10 strictly preserves FP16 precision on Stem/C2PSA/Head/Proto output projections.
  3. Optionally serializes dynamic-batch (1..max_batch) FP16-IO TensorRT 10 engines via `trtexec`.
"""

import argparse
import glob
import os
import subprocess
import sys
from typing import List, Optional, Tuple

DEFAULT_ROS_TOPICS = [
    "front_120/src_rgb/compressed",
    "left_front/src_rgb/compressed",
    "left_rear/src_rgb/compressed",
    "rear/src_rgb/compressed",
    "right_front/src_rgb/compressed",
    "right_rear/src_rgb/compressed",
]


def extract_bag_images(bag_path: str, out_dir: str, topics: List[str], max_images: int) -> str:
    """Extract evenly-spaced multi-camera compressed JPEGs from a ROS 1 bag."""
    try:
        import rosbag  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "Extracting from .bag requires ROS 1 `rosbag` (run with system Python after "
            "`source /opt/ros/noetic/setup.bash`, or pre-extract with --extract-only and pass "
            "--image-list to the ModelOpt conda env)."
        ) from exc

    os.makedirs(out_dir, exist_ok=True)
    norm_topics = [t.lstrip("/") for t in topics]
    per_cam = {t: [] for t in norm_topics}

    with rosbag.Bag(bag_path, "r") as bag:
        for topic, msg, _ in bag.read_messages():
            key = topic.lstrip("/")
            if key in per_cam:
                per_cam[key].append(bytes(msg.data))

    non_empty = [t for t in norm_topics if per_cam[t]]
    if not non_empty:
        raise RuntimeError(f"No matching topics found in {bag_path} (expected {norm_topics})")

    min_n = min(len(per_cam[t]) for t in non_empty)
    n_cams = len(non_empty)
    want_steps = max(1, min(min_n, (max_images + n_cams - 1) // n_cams))
    indices = [
        int(round(i * (min_n - 1) / max(1, want_steps - 1))) for i in range(want_steps)
    ]

    list_path = os.path.join(out_dir, "calib_list.txt")
    count = 0
    with open(list_path, "w", encoding="utf-8") as lf:
        for step_i, frame_idx in enumerate(indices):
            for cam_i, t in enumerate(non_empty):
                fname = os.path.join(out_dir, f"f{step_i:03d}_c{cam_i}.jpg")
                with open(fname, "wb") as f:
                    f.write(per_cam[t][frame_idx])
                lf.write(fname + "\n")
                count += 1
    print(f"[BagExtract] Extracted {count} JPEGs ({want_steps}x{n_cams}) -> {list_path}")
    return list_path


def preprocess_letterbox_nchw(img_path: str, net_w: int, net_h: int):
    """Exact Ultralytics letterbox (pad=114, BGR->RGB, /255.0, NCHW float32)."""
    import cv2
    import numpy as np

    bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError(f"Failed to read image: {img_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = min(net_w / w, net_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((net_h, net_w, 3), 114, dtype=np.uint8)
    ox = (net_w - new_w) // 2
    oy = (net_h - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized

    arr = canvas.astype(np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(arr)


def collect_image_paths(image_dir: Optional[str], image_list: Optional[str]) -> List[str]:
    paths: List[str] = []
    if image_list:
        with open(image_list, encoding="utf-8") as f:
            paths = [l.strip() for l in f if l.strip()]
    elif image_dir:
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            paths.extend(glob.glob(os.path.join(image_dir, ext)))
        paths.sort()
    if not paths:
        raise RuntimeError("No calibration images found (check --image-dir / --image-list / --bag).")
    return paths


def build_calib_npy(paths: List[str], net_w: int, net_h: int, max_images: int, out_npy: str) -> str:
    import numpy as np

    if len(paths) > max_images:
        # Preserve 6-camera grouping when divisible by 6
        if len(paths) % 6 == 0 and max_images >= 6:
            n_groups = len(paths) // 6
            want_groups = max(1, max_images // 6)
            g_idx = [
                int(round(i * (n_groups - 1) / max(1, want_groups - 1)))
                for i in range(want_groups)
            ]
            chosen = [paths[g * 6 + c] for g in g_idx for c in range(6)]
        else:
            idx = [
                int(round(i * (len(paths) - 1) / max(1, max_images - 1)))
                for i in range(max_images)
            ]
            chosen = [paths[i] for i in idx]
    else:
        chosen = list(paths)

    buf = np.empty((len(chosen), 3, net_h, net_w), dtype=np.float32)
    for i, p in enumerate(chosen):
        buf[i] = preprocess_letterbox_nchw(p, net_w, net_h)
    os.makedirs(os.path.dirname(os.path.abspath(out_npy)), exist_ok=True)
    np.save(out_npy, buf)
    mb = os.path.getsize(out_npy) / (1024 * 1024)
    print(f"[CalibNPY] Saved {out_npy}: shape={buf.shape} ({mb:.1f} MB)")
    return out_npy


def infer_sensitive_exclusions(onnx_path: str, task: str, preset: str) -> List[str]:
    """Return proven regex exclusion patterns matching the ONNX graph's node naming style."""
    if preset == "none":
        return []

    import onnx

    model = onnx.load(onnx_path)
    node_names = [n.name for n in model.graph.node]
    uses_ultralytics_prefix = any(n.startswith("/model.") for n in node_names)

    if uses_ultralytics_prefix:
        if preset == "full_head" or (preset == "auto" and task in ("detect", "segment")):
            # Protect Stem (/model.0), C2PSA (/model.10 & /model.22), and Task Head (/model.23)
            return [r"^/model\.0/.*", r"^/model\.10/.*", r"^/model\.22/.*", r"^/model\.23/.*"]

        # Surgical preset (default for pose / obb / depth): protect Stem + final 1x1 output convs
        if task == "pose":
            return [
                r"^/model\.0/.*",
                r"^/model\.23/one2one_cv[23]\.[012]/one2one_cv[23]\.[012]\.2/Conv$",
                r"^/model\.23/one2one_cv4_kpts\.[012]/Conv$",
            ]
        if task == "obb":
            return [
                r"^/model\.0/.*",
                r"^/model\.23/one2one_cv[234]\.[012]/one2one_cv[234]\.[012]\.2/Conv$",
            ]
        if task == "depth":
            return [r"^/model\.0/.*", r"^/model\.23/head/head\.[23]/.*"]
        if task == "segment":
            return [
                r"^/model\.0/.*",
                r"^/model\.23/one2one_cv[234]\.[012]/one2one_cv[234]\.[012]\.2/Conv$",
                r"^/model\.23/proto/cv3/.*",
            ]
        return [r"^/model\.0/.*", r"^/model\.10/.*", r"^/model\.22/.*", r"^/model\.23/.*"]

    # Generic numeric ONNX naming (e.g. yolo26s.onnx: Conv_0, MatMul_142, Softmax_145, Conv_348..423)
    # Automatically detect Stem (first Conv), Attention blocks (around Softmax/MatMul), and tail Head Convs.
    convs = [(i, n.name) for i, n in enumerate(model.graph.node) if n.op_type == "Conv"]
    attn_indices = [
        i for i, n in enumerate(model.graph.node) if n.op_type in ("Softmax", "MatMul")
    ]
    excl_names = set()
    if convs:
        excl_names.add(convs[0][1])  # Stem Conv_0
    # Protect every Conv/MatMul/Softmax within attention blocks (window around Softmax/MatMul)
    for ai in attn_indices:
        for j in range(max(0, ai - 10), min(len(model.graph.node), ai + 25)):
            nj = model.graph.node[j]
            if nj.op_type in ("Conv", "MatMul", "Softmax"):
                excl_names.add(nj.name)
    # Protect tail detection head Convs (last 24 Convs = 3 scales x (3 box + 5 cls))
    head_tail = 24 if task == "detect" else 12
    for _, cname in convs[-head_tail:]:
        excl_names.add(cname)

    return [f"^{name}$" for name in sorted(excl_names)]


def parse_hw(imgsz: str) -> Tuple[int, int]:
    if "x" in imgsz.lower():
        h_s, w_s = imgsz.lower().split("x", 1)
        return int(h_s), int(w_s)
    v = int(imgsz)
    return v, v


def main():
    parser = argparse.ArgumentParser(
        description="NVIDIA ModelOpt Explicit Q/DQ INT8 PTQ pipeline for YOLO26 models"
    )
    parser.add_argument("--onnx", type=str, help="Input FP32 ONNX model path")
    parser.add_argument(
        "--task",
        type=str,
        default="detect",
        choices=["detect", "segment", "pose", "obb", "depth"],
        help="YOLO task type (controls default sensitive-layer exclusion preset)",
    )
    parser.add_argument(
        "--imgsz",
        type=str,
        default="640",
        help="Network input size as N (square) or HxW (e.g. 640, 768, 1024)",
    )
    parser.add_argument("--bag", type=str, help="ROS 1 .bag file for calibration extraction")
    parser.add_argument(
        "--topics",
        nargs="+",
        default=DEFAULT_ROS_TOPICS,
        help="CompressedImage topics to extract from --bag",
    )
    parser.add_argument(
        "--extract-dir",
        type=str,
        default=None,
        help="Output directory for extracted bag JPEGs (required with --bag)",
    )
    parser.add_argument(
        "--extract-only",
        action="store_true",
        help="Only extract JPEGs from --bag and exit (useful when rosbag and modelopt use different Pythons)",
    )
    parser.add_argument("--image-dir", type=str, help="Directory containing calibration images")
    parser.add_argument("--image-list", type=str, help="Text file listing calibration image paths")
    parser.add_argument(
        "--calib-npy",
        type=str,
        help="Calibration .npy path (reused if exists, otherwise created from images)",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=240,
        help="Max calibration images packed into calib.npy (default: 240)",
    )
    parser.add_argument(
        "--quantize-mode",
        type=str,
        default="int8",
        choices=["int8", "fp8"],
        help="ModelOpt quantization mode (default: int8)",
    )
    parser.add_argument(
        "--calibration-method",
        type=str,
        default="entropy",
        choices=["entropy", "max"],
        help="ModelOpt calibration algorithm (default: entropy)",
    )
    parser.add_argument(
        "--protect-preset",
        type=str,
        default="auto",
        choices=["auto", "full_head", "surgical", "none"],
        help="Sensitive-layer exclusion preset (default: auto)",
    )
    parser.add_argument(
        "--high-precision-dtype",
        type=str,
        default="fp32",
        choices=["fp32", "fp16"],
        help="High precision dtype for quantized ONNX I/O & unquantized ops (default: fp32)",
    )
    parser.add_argument(
        "--calibration-eps",
        nargs="+",
        default=["cuda:0", "cpu"],
        help="ORT execution providers for calibration (default: cuda:0 cpu)",
    )
    parser.add_argument("--output-onnx", type=str, help="Output quantized Q/DQ ONNX path")
    parser.add_argument(
        "--build-engine",
        type=str,
        default=None,
        help="If set, also build a dynamic-batch FP16-IO TensorRT engine at this path via trtexec",
    )
    parser.add_argument("--trtexec", type=str, default="trtexec", help="Path to trtexec binary")
    parser.add_argument("--min-batch", type=int, default=1, help="Min dynamic batch size")
    parser.add_argument("--opt-batch", type=int, default=6, help="Opt dynamic batch size")
    parser.add_argument("--max-batch", type=int, default=6, help="Max dynamic batch size")
    parser.add_argument("--input-name", type=str, default="images", help="ONNX input tensor name")
    parser.add_argument(
        "--timing-cache",
        type=str,
        default="/tmp/trt10_modelopt_timing.cache",
        help="Persistent trtexec timing cache file",
    )
    args = parser.parse_args()

    # Step 0: Optional ROS 1 bag extraction
    image_list = args.image_list
    if args.bag:
        out_dir = args.extract_dir or os.path.join(os.path.dirname(args.bag), "calib_imgs")
        image_list = extract_bag_images(args.bag, out_dir, args.topics, args.max_images)
        if args.extract_only:
            return

    if not args.onnx or not args.output_onnx:
        parser.error("--onnx and --output-onnx are required unless --extract-only is set")

    net_h, net_w = parse_hw(args.imgsz)

    # Step 1: Prepare or reuse calib .npy
    calib_npy = args.calib_npy
    if not calib_npy:
        calib_npy = os.path.join(
            os.path.dirname(os.path.abspath(args.output_onnx)), f"calib_{net_h}x{net_w}.npy"
        )
    if not os.path.isfile(calib_npy):
        paths = collect_image_paths(args.image_dir, image_list)
        build_calib_npy(paths, net_w, net_h, args.max_images, calib_npy)
    else:
        print(f"[CalibNPY] Reusing existing calibration tensor: {calib_npy}")

    # Step 2: Run NVIDIA ModelOpt Explicit Q/DQ PTQ
    exclusions = infer_sensitive_exclusions(args.onnx, args.task, args.protect_preset)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_onnx)), exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "modelopt.onnx.quantization",
        f"--onnx_path={args.onnx}",
        f"--quantize_mode={args.quantize_mode}",
        f"--calibration_data_path={calib_npy}",
        f"--calibration_method={args.calibration_method}",
        f"--high_precision_dtype={args.high_precision_dtype}",
        "--disable_mha_qdq",
        "--calibration_eps",
        *args.calibration_eps,
        f"--output_path={args.output_onnx}",
    ]
    if exclusions:
        cmd.append("--nodes_to_exclude")
        cmd.extend(exclusions)

    print(
        f"[ModelOpt] task={args.task} mode={args.quantize_mode} method={args.calibration_method} "
        f"preset={args.protect_preset} excluded_patterns={len(exclusions)}"
    )
    subprocess.run(cmd, check=True)
    print(f"[ModelOpt] Quantized Q/DQ ONNX saved -> {args.output_onnx}")

    # Step 3: Optional TensorRT 10 Dynamic-Batch FP16-IO Engine Serialization
    if args.build_engine:
        os.makedirs(os.path.dirname(os.path.abspath(args.build_engine)), exist_ok=True)
        trt_cmd = [
            args.trtexec,
            f"--onnx={args.output_onnx}",
            f"--saveEngine={args.build_engine}",
            "--fp16",
            f"--{args.quantize_mode}",
            "--inputIOFormats=fp16:chw",
            f"--timingCacheFile={args.timing_cache}",
            f"--minShapes={args.input_name}:{args.min_batch}x3x{net_h}x{net_w}",
            f"--optShapes={args.input_name}:{args.opt_batch}x3x{net_h}x{net_w}",
            f"--maxShapes={args.input_name}:{args.max_batch}x3x{net_h}x{net_w}",
            "--skipInference",
        ]
        print(f"[TensorRT] Building FP16-IO dynamic-batch engine -> {args.build_engine}")
        subprocess.run(trt_cmd, check=True)
        mb = os.path.getsize(args.build_engine) / (1024 * 1024)
        print(f"[TensorRT] Engine ready: {args.build_engine} ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
