"""Offline SAM masks + FoundationPose register, QC and review contact sheets."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
from PIL import Image, ImageDraw

from .features import load_vertices, obstacle_slot, pose_matrix
from .config import DEFAULT_OBSTACLE_BUMP_THRESHOLD_M, validate_bump_threshold
from .io_utils import file_sha256, read_json, write_json
from .lab_interfaces import CommandBackend


def validate_box(box, width, height):
    value = np.asarray(box, dtype=np.float64)
    if value.shape != (4,) or not np.isfinite(value).all() or np.any(value != value.astype(int)):
        raise ValueError("Fill boxes.json with integer [x0,y0,x1,y1] image coordinates")
    x0, y0, x1, y1 = value.astype(int).tolist()
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("Bounding box is empty or outside the image")
    return x0, y0, x1, y1


def inspect_mask(rgb_path, depth_path, mask_path, box, camera_info, overlay_path):
    with Image.open(rgb_path) as image:
        rgb = np.asarray(image.convert("RGB")).copy()
    with Image.open(depth_path) as image:
        depth = np.asarray(image).copy()
    with Image.open(mask_path) as image:
        mask = np.asarray(image.convert("L")) > 0
    height, width = rgb.shape[:2]
    if depth.shape != (height, width) or mask.shape != (height, width):
        raise ValueError("RGB, aligned depth and mask must have identical dimensions")
    if not np.issubdtype(depth.dtype, np.integer) or depth.min() < 0 or depth.max() > 65535:
        raise ValueError("Depth must contain uint16 PNG units")
    if (camera_info.get("width"), camera_info.get("height")) != (width, height):
        raise ValueError("camera_info width/height do not match the aligned images")
    k = np.asarray(camera_info["K"], dtype=np.float64)
    scale = float(camera_info["depth_scale_m_per_unit"])
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError("Invalid camera intrinsics")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid depth scale")
    x0, y0, x1, y1 = validate_box(box, width, height)
    mask_pixels = int(mask.sum())
    # Match register_one.py's 0.1..3.0 m depth filter.
    depth_m = depth.astype(np.float64) * scale
    valid = mask & (depth_m >= 0.1) & (depth_m <= 3.0)
    valid_pixels = int(valid.sum())
    ratio = mask_pixels / ((x1 - x0) * (y1 - y0))
    failures = []
    if mask_pixels == 0:
        failures.append("empty_mask")
    if ratio > 0.9:
        failures.append("mask_over_90_percent_of_box")
    if valid_pixels < 50:
        failures.append("fewer_than_50_valid_depth_pixels")
    overlay = rgb.copy()
    overlay[mask] = (0.55 * rgb[mask] + 0.45 * np.array([0, 255, 80])).astype(np.uint8)
    image = Image.fromarray(overlay)
    ImageDraw.Draw(image).rectangle([x0, y0, x1 - 1, y1 - 1], outline="yellow", width=2)
    image.save(overlay_path)
    return {"mask_pixels": mask_pixels, "box_fraction": ratio, "valid_depth_pixels": valid_pixels,
            "median_depth_m": float(np.median(depth_m[valid])) if valid_pixels else None,
            "valid_depth_range_m": [0.1, 3.0],
            "failures": failures}


class PerceptionProcessor:
    def __init__(self, backend):
        self.backend = backend

    def make_mask(self, name, rgb_path, depth_path, camera_info_path, box, output):
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        rgb_path, depth_path, camera_info_path = map(lambda x: Path(x).resolve(),
                                                    (rgb_path, depth_path, camera_info_path))
        mask_path, overlay_path = output / f"{name}_mask.png", output / f"{name}_overlay.png"
        record = {"name": name, "rgb_path": str(rgb_path), "depth_path": str(depth_path),
                  "camera_info_path": str(camera_info_path), "box": box,
                  "mask_path": str(mask_path), "overlay_path": str(overlay_path)}
        try:
            with Image.open(rgb_path) as image:
                x0, y0, x1, y1 = validate_box(box, *image.size)
            write_json(output / f"{name}_box.json", [x0, y0, x1, y1])
            diagnostics = self.backend.mask(rgb_path=rgb_path, mask_path=mask_path, overlay_path=overlay_path,
                              x0=x0, y0=y0, x1=x1, y1=y1, box_json=str(output / f"{name}_box.json"),
                              log_path=output / f"{name}_sam.log")
            record.update(diagnostics or {})
            record["qc"] = inspect_mask(rgb_path, depth_path, mask_path, box,
                                        read_json(camera_info_path), overlay_path)
            record["input_sha256"] = {str(path): file_sha256(path)
                                       for path in (rgb_path, depth_path, camera_info_path, mask_path)}
        except Exception as exc:
            record["qc"] = {"failures": [f"mask_stage: {type(exc).__name__}: {exc}"]}
        return record

    def register(self, record, mesh_path):
        record = dict(record)
        record["mesh_path"] = str(Path(mesh_path).resolve())
        if record["qc"]["failures"]:
            return record
        try:
            for path, digest in record["input_sha256"].items():
                if file_sha256(path) != digest:
                    raise ValueError(f"Stage A input changed: {path}")
            vertices = load_vertices(mesh_path)
            record["mesh_extents_m"] = np.ptp(vertices, axis=0).tolist()
            record["mesh_local_center_m"] = ((vertices.min(0) + vertices.max(0)) / 2).tolist()
            record["mesh_sha256"] = file_sha256(mesh_path)
            output = Path(record["mask_path"]).parent
            # Backend converts the lab script's raw object->camera text matrix.
            pose_path = output / f"{record['name']}_pose.npy"
            diagnostics = self.backend.register(rgb_path=record["rgb_path"], depth_path=record["depth_path"],
                                  mask_path=record["mask_path"], camera_info_path=record["camera_info_path"],
                                  mesh_path=record["mesh_path"], pose_path=pose_path, crop=320,
                                  log_path=output / f"{record['name']}_fp.log")
            record.update(diagnostics or {})
            record["pose"] = pose_matrix(np.load(pose_path, allow_pickle=False)).tolist()
        except Exception as exc:
            record["qc"] = {**record["qc"], "failures": [f"pose_stage: {type(exc).__name__}: {exc}"]}
        return record

    def process_frame(self, name, rgb_path, depth_path, camera_info_path, box, mesh_path, output):
        return self.register(self.make_mask(name, rgb_path, depth_path, camera_info_path, box, output), mesh_path)


def assemble_perception(records, condition, obstacle_vertices=None, require_last=True,
                        obstacle_bump_threshold_m=DEFAULT_OBSTACLE_BUMP_THRESHOLD_M):
    validate_bump_threshold(obstacle_bump_threshold_m)
    expected = ["target"] + (["obs_first", "obs_last"] if require_last else ["obs_first"])
    if condition in ("none", "clear"):
        expected = ["target"]
    failed = any(name not in records or records[name]["qc"]["failures"] or "pose" not in records[name]
                 for name in expected)
    result = {"qc": {"perception_failed": bool(failed), "obstacle_bumped": False},
              "frames": records, "coordinate_frame": "camera", "pose_units": "m",
              "obstacle_bump_threshold_m": obstacle_bump_threshold_m,
              "obstacle_motion_check": "not_applicable" if condition in ("none", "clear") else "not_available"}
    for name in expected:
        if name in records and "pose" in records[name]:
            result["T_" + name] = records[name]["pose"]
    if "mesh_local_center_m" in records.get("target", {}):
        result["target_local_center_m"] = records["target"]["mesh_local_center_m"]
    if not failed and "obs_last" in expected:
        first = obstacle_slot(result["T_obs_first"], obstacle_vertices)
        last = obstacle_slot(result["T_obs_last"], obstacle_vertices)
        displacement = float(np.linalg.norm(last[1:4] - first[1:4]))
        result["obstacle_center_displacement_m"] = displacement
        result["qc"]["obstacle_bumped"] = displacement > obstacle_bump_threshold_m
        result["obstacle_motion_check"] = "checked"
    return result


def find_camera_info(episode, root):
    current, root = Path(episode).resolve(), Path(root).resolve()
    while current == root or root in current.parents:
        if (current / "camera_info.json").is_file():
            return current / "camera_info.json"
        current = current.parent
    raise ValueError(f"No camera_info.json under {root} for {episode}")


def prepare_episode(episode, root, boxes, target_mesh, obstacle_mesh, processor, stage="all",
                    obstacle_bump_threshold_m=DEFAULT_OBSTACLE_BUMP_THRESHOLD_M):
    episode = Path(episode)
    meta = read_json(episode / "meta.json")
    condition = "none" if meta["condition"] == "clear" else meta["condition"]
    if condition not in ("none", "low", "high"):
        raise ValueError("Unknown condition")
    stage_path = episode / "perception_stage_a.json"
    if stage in ("masks", "all"):
        info = find_camera_info(episode, root)
        output = episode / "perception" / str(time.time_ns())
        frames = [("target", episode / "init_target_rgb.png", episode / "init_target_depth.png", boxes["target"])]
        if condition != "none":
            frames.extend((name, episode / "rgb" / f"{stem}.png", episode / "depth" / f"{stem}.png",
                           boxes[f"obstacle_{condition}"])
                          for name, stem in (("obs_first", "000000"), ("obs_last", "last")))
        records = {name: processor.make_mask(name, rgb, depth, info, box, output)
                   for name, rgb, depth, box in frames}
        write_json(stage_path, {"condition": condition, "records": records})
        # Invalidate old completed geometry while a new mask-only run is pending.
        write_json(episode / "perception.json", assemble_perception(
            records, condition, obstacle_bump_threshold_m=obstacle_bump_threshold_m))
    else:
        saved = read_json(stage_path)
        if saved["condition"] != condition:
            raise ValueError("Condition changed after Stage A")
        records = saved["records"]
    if stage in ("poses", "all"):
        records = {name: processor.register(record, target_mesh if name == "target" else obstacle_mesh)
                   for name, record in records.items()}
        vertices = load_vertices(obstacle_mesh) if condition != "none" else None
        result = assemble_perception(records, condition, vertices,
                                     obstacle_bump_threshold_m=obstacle_bump_threshold_m)
        write_json(episode / "perception.json", result)
    else:
        result = assemble_perception(records, condition, obstacle_bump_threshold_m=obstacle_bump_threshold_m)
    return {"episode": str(episode), "condition": condition, **result}


def review_overlays(frame):
    for key in ("overlay_path", "sam_overlay_path", "registration_overlay_path"):
        if key in frame and Path(frame[key]).is_file():
            yield key, Path(frame[key])


def write_review(rows, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", rows)
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["episode", "condition", "perception_failed", "obstacle_bumped", "error"])
        writer.writeheader()
        for row in rows:
            writer.writerow({"episode": row["episode"], "condition": row.get("condition", "unknown"),
                             **row["qc"], "error": row.get("error", "")})
    for condition in ("none", "low", "high"):
        overlays = [(Path(row["episode"]).name + " / " + name + " / " + kind, path)
                    for row in rows if row.get("condition") == condition
                    for name, frame in row.get("frames", {}).items() for kind, path in review_overlays(frame)]
        # Include every overlay; labels remain readable without a giant horizontal strip.
        canvas = Image.new("RGB", (4 * 320, max(1, (len(overlays) + 3) // 4) * 210), "#202020")
        draw = ImageDraw.Draw(canvas)
        for index, (label, path) in enumerate(overlays):
            x, y = (index % 4) * 320, (index // 4) * 210
            with Image.open(path) as image:
                image = image.convert("RGB")
                image.thumbnail((320, 180))
                canvas.paste(image, (x, y + 25))
            draw.text((x + 4, y + 4), label, fill="white")
        if not overlays:
            draw.text((8, 8), f"{condition}: no overlays", fill="white")
        canvas.save(output / f"contact_{condition}.png")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--boxes", type=Path, required=True)
    parser.add_argument("--interfaces", type=Path, required=True)
    parser.add_argument("--fp-mode", choices=("worker", "subprocess"), help="override the interface FP backend")
    parser.add_argument("--fp-worker-dir", type=Path, help="connect to an already running FP worker")
    parser.add_argument("--target-mesh", type=Path, required=True)
    parser.add_argument("--obstacle-mesh", type=Path, required=True)
    parser.add_argument("--stage", choices=("masks", "poses", "all"), default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--obstacle-bump-threshold-mm", type=float, default=10.0)
    args = parser.parse_args(argv)
    bump_threshold = validate_bump_threshold(args.obstacle_bump_threshold_mm / 1000)
    config = read_json(args.interfaces)
    if args.fp_mode:
        config["fp_mode"] = args.fp_mode
    if args.fp_worker_dir:
        config["fp_worker_dir"] = str(args.fp_worker_dir)
    boxes, rows = read_json(args.boxes), []
    with CommandBackend(config) as backend:
        processor = PerceptionProcessor(backend)
        for episode in sorted(path for path in args.data_root.rglob("ep_*") if path.is_dir()):
            if episode.name.endswith("_DISCARDED"):
                continue
            try:
                meta = read_json(episode / "meta.json")
                if meta.get("keep") is not True:
                    continue
                rows.append(prepare_episode(episode, args.data_root, boxes, args.target_mesh,
                                            args.obstacle_mesh, processor, args.stage, bump_threshold))
            except Exception as exc:
                result = {"qc": {"perception_failed": True, "obstacle_bumped": False}, "error": str(exc)}
                write_json(episode / "perception.json", result)
                rows.append({"episode": str(episode), **result})
    write_review(rows, args.out)
    print(f"Processed {len(rows)} episodes; QC failures: {sum(any(row['qc'].values()) for row in rows)}")


if __name__ == "__main__":
    main()
