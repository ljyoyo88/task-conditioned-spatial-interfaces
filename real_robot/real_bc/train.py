"""Offline training; SDK forward kinematics is used only for height calibration."""
import argparse
from dataclasses import replace
import hashlib
import os
from pathlib import Path
import platform
import time

# Set before importing torch; also validated by configure_runtime for CUDA.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from . import INTERFACE_VERSION
from .config import EARLIER_SIM_FINAL_UPDATES, FINAL_UPDATES, SIM_FINAL_UPDATES, TrainConfig, chunk_steps, learning_rate
from .dataset import TrainingData, load_episodes
from .features import Normalizer, load_vertices
from .io_utils import file_sha256, json_sha256, write_json
from .model import SlotTransformer, masked_mse
from .runtime import configure_runtime
from .z_floor import calibrate_training_floor, load_piper_fk


def configure(config):
    return configure_runtime(config.device, config.threads)


def model_hash(model):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        digest.update(key.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def save_checkpoint(path, checkpoint):
    path = Path(path)
    temporary = path.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


@torch.inference_mode()
def fit_metrics(model, data, device):
    model.eval()
    losses, physical = [], []
    scale = torch.tensor(data.normalizer.arrays["action", "std"] + 1e-8, device=device)
    for start in range(0, len(data.slots), 192):
        indices = torch.arange(start, min(start + 192, len(data.slots)))
        slots, state, labels, pads = data.batch(indices, device)
        prediction = model(slots, state)
        losses.append(masked_mse(prediction, labels, pads).cpu())
        delta = ((prediction - labels) * scale).masked_fill(pads[:, :, None], 0)
        physical.append((delta.square().sum(1) / (~pads).sum(1)[:, None]).cpu())
    losses, physical = torch.cat(losses), torch.cat(physical)
    episodes = []
    for ep, offset, length in zip(data.episodes, data.offsets.tolist(), data.lengths.tolist()):
        error = physical[offset:offset + length].mean(0)
        episodes.append({"path": str(ep.path), "condition": ep.condition,
                         "normalized_action_mse": float(losses[offset:offset + length].mean()),
                         "joint_mse_rad2": float(error[:6].mean()),
                         "gripper_mse_m2": float(error[6])})
    fields = ("normalized_action_mse", "joint_mse_rad2", "gripper_mse_m2")
    conditions = {}
    for condition in sorted({ep.condition for ep in data.episodes}):
        rows = [row for row in episodes if row["condition"] == condition]
        conditions[condition] = {field: sum(row[field] for row in rows) / len(rows) for field in fields}
        conditions[condition]["episodes"] = len(rows)
    return {"scope": "training diagnostics only; never checkpoint selection",
            "episode_balanced_normalized_mse": sum(x[fields[0]] for x in episodes) / len(episodes),
            "conditions": conditions, "episodes": episodes}


def source_hashes():
    return {path.name: file_sha256(path) for path in sorted(Path(__file__).parent.glob("*.py"))}


def train_one(episodes, report, output_root, config, resume=None):
    if report.get("preprocessing") != config.data_options():
        raise ValueError("Data preprocessing differs from training config; reload episodes with this config")
    if report.get("configuration_errors"):
        raise ValueError("Dataset configuration errors; inspect dataset_report.json")
    fps = report["sampling_rate"]["control_hz"]
    if fps is None:
        raise ValueError("No accepted episodes from which to measure the control frequency")
    config = replace(config, fps=fps, horizon=chunk_steps(fps), n_action_steps=chunk_steps(fps))
    floor_calibration = calibrate_training_floor(episodes, load_piper_fk())
    backend_settings = configure(config)
    folder = Path(output_root).expanduser().resolve() / f"{config.arm}_seed{config.seed}"
    saved = None
    if resume is None:
        folder.mkdir(parents=True, exist_ok=False)
    else:
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["interface_version"] != INTERFACE_VERSION:
            raise ValueError("Checkpoint interface version mismatch")
        if json_sha256(saved["config"]) != json_sha256(config.to_dict()):
            raise ValueError("Resume requires the exact original training configuration")
        if saved["dataset_fingerprint"] != report["fingerprint"]:
            raise ValueError("Data, QC or mesh changed since checkpoint; refusing to resume")
        if saved.get("z_floor_calibration") != floor_calibration:
            raise ValueError("Training FK calibration changed since checkpoint; refusing to resume")
        if saved["source_sha256"] != source_hashes():
            raise ValueError("Training source changed since checkpoint; start a new run")
        if Path(resume).resolve().parent != folder or not folder.is_dir():
            raise ValueError("Resume into the existing checkpoint run directory")
        if (folder / "final.pt").exists():
            raise ValueError("This run already has a final checkpoint; refusing to overwrite")
        if saved["step"] > config.updates:
            raise ValueError("Checkpoint exceeds the update budget")

    normalizer = Normalizer.fit(episodes) if saved is None else Normalizer(saved["normalization"])
    data = TrainingData(episodes, normalizer, config)
    torch.manual_seed(config.seed)
    model = SlotTransformer(config.horizon).to(config.device)
    initial_hash = model_hash(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.peak_lr,
                                 betas=config.betas, weight_decay=config.weight_decay)
    sampler = torch.Generator().manual_seed(1000 + config.seed)
    start = 0
    sample_digest = "00" * 32
    elapsed_before = 0.0
    if saved is not None:
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        sampler.set_state(saved["sampler_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if config.device == "cuda:0":
            torch.cuda.set_rng_state(saved["cuda_rng"], device=0)
        start, sample_digest = saved["step"], saved["sampler_sequence_sha256"]
        initial_hash, elapsed_before = saved["initial_parameter_hash"], saved["training_seconds"]
        # Discard only log rows newer than the recovery point, preventing duplicate steps.
        log_path = folder / "metrics.jsonl"
        if log_path.exists():
            import json
            lines = [line for line in log_path.read_text().splitlines()
                     if json.loads(line)["update"] <= start]
            log_path.write_text("".join(line + "\n" for line in lines))

    contract = {"interface_version": INTERFACE_VERSION,
                "channel_order": ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper"],
                "units": ["rad"] * 6 + ["m"],
                "observation": "follower measured state[t]",
                "action": f"absolute lowdim.action[t:t+{config.horizon}]; loader applies no additional shift; source semantics in episode meta",
                "target_symmetry": config.target_symmetry,
                "geometry_frame": "camera", "geometry_time": "initial frame, constant per episode",
                "target_center": "R_target @ target_local_center_m + t_target; legacy centered mesh defaults to zero",
                "destination_input": False, "fps": config.fps, "requested_horizon_seconds": 0.5,
                "horizon_seconds": config.horizon / config.fps,
                "n_action_steps": config.n_action_steps, "anchor_stride": 1,
                "padding": "repeat final action; padded steps excluded from MSE",
                "s_ablation": "zero obstacle slot AFTER normalization, including presence"}
    architecture = {"slot_width": 13, "geometry_slots": 2, "role_embeddings": 2,
                    "target_channels": 9, "obstacle_channels": 7, "state_width": 32,
                    "state_channels": 7, "hidden": 128, "heads": 4, "layers": 2,
                    "feedforward": 256, "dropout": 0.0, "norm_first": True,
                    "slot_activation": "GELU", "head": [384, 512, 512, config.horizon * 7],
                    "head_activation": "SiLU", "history": False}
    runtime = {"python": platform.python_version(), "torch": str(torch.__version__),
               "numpy": str(np.__version__), "platform": platform.platform(),
               "precision": "float32", "deterministic_algorithms": True,
               "interop_threads": 1, "tf32": False, **backend_settings}
    sources = source_hashes()
    budget = {"earlier_reference_final_update": EARLIER_SIM_FINAL_UPDATES,
              "reference_final_update": SIM_FINAL_UPDATES, "user_selected_final_update": FINAL_UPDATES,
              "audit_sha256": file_sha256(Path(__file__).with_name("budget_audit.json"))}
    if saved is None:
        write_json(folder / "config.json", {"training": config.to_dict(), "contract": contract,
                                            "architecture": architecture, "runtime": runtime,
                                            "source_sha256": sources,
                                            "sampling_rate": report["sampling_rate"],
                                            "z_floor_calibration": floor_calibration,
                                            "budget": budget,
                                            "formal_recipe": config.updates == FINAL_UPDATES})
        write_json(folder / "dataset_report.json", {**report, "z_floor_calibration": floor_calibration})
        write_json(folder / "train_episodes.json", report["used"])
        write_json(folder / "normalization.json", normalizer.stats)

    common = {"interface_version": INTERFACE_VERSION, "config": config.to_dict(),
              "contract": contract, "architecture": architecture, "normalization": normalizer.stats,
              "episodes": report["used"], "dataset_fingerprint": report["fingerprint"],
              "sampling_rate": report["sampling_rate"], "control_hz": config.fps,
              "min_flange_z_mm": floor_calibration["min_flange_z_mm"],
              "z_floor_calibration": floor_calibration,
              "obstacle_vertices_m": report["obstacle_vertices_m"],
              "common_start_state": np.median(np.stack([ep.state[0] for ep in episodes]), axis=0).tolist(),
              "longest_demo_s": max(ep.duration_s for ep in episodes),
              "time_limit_s": 1.5 * max(ep.duration_s for ep in episodes),
              "source_sha256": sources, "initial_parameter_hash": initial_hash,
              "budget": budget,
              "runtime": runtime, "formal_recipe": config.updates == FINAL_UPDATES}
    started = time.monotonic()
    step = start
    try:
        import json
        with (folder / "metrics.jsonl").open("a") as log:
            for step in range(start + 1, config.updates + 1):
                lr = learning_rate(step, config)
                for group in optimizer.param_groups:
                    group["lr"] = lr
                indices = data.indices(sampler)
                sample_digest = hashlib.sha256(bytes.fromhex(sample_digest) + indices.numpy().tobytes()).hexdigest()
                slots, state, target, pads = data.batch(indices, config.device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = masked_mse(model(slots, state), target, pads).mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss at update {step}")
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip,
                                                      error_if_nonfinite=True)
                optimizer.step()
                elapsed = elapsed_before + time.monotonic() - started
                if step == 1 or step % config.log_every == 0 or step == config.updates:
                    row = {"arm": config.arm, "seed": config.seed, "update": step,
                           "loss": float(loss.detach()), "lr": lr, "gradient_norm": float(norm),
                           "seconds": elapsed}
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    write_json(folder / "progress.json", row)
                    print(json.dumps(row), flush=True)
                if step % config.diagnostic_every == 0 and step != config.updates:
                    write_json(folder / "train_diagnostic.json", {
                        "update": step, **fit_metrics(model, data, config.device)})
                if step % config.checkpoint_every == 0 or step == config.updates:
                    checkpoint = {**common, "step": step, "model": model.state_dict(),
                                  "optimizer": optimizer.state_dict(), "sampler_rng": sampler.get_state(),
                                  "torch_rng": torch.get_rng_state(), "training_seconds": elapsed,
                                  "sampler_sequence_sha256": sample_digest,
                                  "cuda_rng": torch.cuda.get_rng_state(0) if config.device == "cuda:0" else None}
                    save_checkpoint(folder / "checkpoint_latest.pt", checkpoint)
        fit = fit_metrics(model, data, config.device)
        write_json(folder / "fit.json", fit)
        save_checkpoint(folder / "final.pt", {**common, "step": step, "model": model.state_dict(),
                                              "sampler_sequence_sha256": sample_digest})
        result = {"status": "COMPLETE", "arm": config.arm, "seed": config.seed, "updates": step,
                  "formal_recipe": config.updates == FINAL_UPDATES,
                  "training_seconds": elapsed_before + time.monotonic() - started,
                  "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                  "initial_parameter_hash": initial_hash, "final_parameter_hash": model_hash(model),
                  "sampler_sequence_sha256": sample_digest, "dataset_fingerprint": report["fingerprint"],
                  "checkpoint_sha256": file_sha256(folder / "final.pt"),
                  "training_episodes": len(episodes), "anchors": len(data.slots),
                  "train_mse": fit["episode_balanced_normalized_mse"]}
        write_json(folder / "result.json", result)
        return result
    except BaseException as exc:
        write_json(folder / "result.json", {"status": "FAILED", "attempted_update": step,
                                            "error": repr(exc), "recovery": "checkpoint_latest.pt if present"})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--obstacle-mesh", type=Path)
    parser.add_argument("--mesh-scale", type=float, default=1.0, help="mesh units to metres")
    parser.add_argument("--arms", nargs="+", choices=("S", "SG"))
    parser.add_argument("--seeds", nargs="+", type=int, choices=(17, 18, 19))
    parser.add_argument("--device", choices=("cpu", "cuda:0"))
    parser.add_argument("--threads", type=int)
    parser.add_argument("--updates", type=int, help="default 120000; shorter runs are marked nonformal")
    parser.add_argument("--check-data", action="store_true", help="write QC report; do not train")
    from .target_symmetry import TARGET_SYMMETRIES
    parser.add_argument("--target-symmetry", choices=TARGET_SYMMETRIES,
                        help="target rotation feature contract; v3 uses d2_camera_v1")
    parser.add_argument("--trim-stationary", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--trim-velocity-threshold", type=float, help="joint speed in rad/s (default 0.02)")
    parser.add_argument("--trim-gripper-velocity-threshold", type=float, help="gripper speed in m/s (default 0.002)")
    parser.add_argument("--trim-min-frames", type=int, help="minimum consecutive stationary intervals (default 5)")
    parser.add_argument("--obstacle-bump-threshold-mm", type=float, help="obstacle center motion QC threshold (default 10 mm)")
    parser.add_argument("--resume", type=Path, help="resume one checkpoint_latest.pt with its saved config")
    args = parser.parse_args()
    saved = None
    if args.resume:
        if any(value is not None for value in (args.arms, args.seeds, args.device, args.threads, args.updates,
                args.trim_stationary, args.trim_velocity_threshold, args.trim_gripper_velocity_threshold,
                args.trim_min_frames, args.obstacle_bump_threshold_mm, args.target_symmetry)):
            parser.error("--resume uses its saved configuration; omit training/preprocessing overrides")
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
    if saved is not None:
        base = TrainConfig(**saved["config"])
    else:
        options = {name: value for name, value in {
            "device": args.device, "threads": args.threads, "updates": args.updates,
            "trim_stationary": args.trim_stationary, "trim_velocity_threshold_rad_s": args.trim_velocity_threshold,
            "trim_gripper_velocity_threshold_m_s": args.trim_gripper_velocity_threshold,
            "trim_min_frames": args.trim_min_frames,
            "target_symmetry": args.target_symmetry,
            "obstacle_bump_threshold_m": (args.obstacle_bump_threshold_mm / 1000
                                            if args.obstacle_bump_threshold_mm is not None else None),
        }.items() if value is not None}
        base = TrainConfig(**options)
    vertices = load_vertices(args.obstacle_mesh, args.mesh_scale) if args.obstacle_mesh else None
    if vertices is None and saved is not None and saved["obstacle_vertices_m"] is not None:
        vertices = np.asarray(saved["obstacle_vertices_m"], dtype=np.float64)
    episodes, report = load_episodes(args.data_root, vertices, base)
    args.out.mkdir(parents=True, exist_ok=True)
    write_json(args.out / "dataset_report.json", report)
    print(f"Accepted {len(episodes)} episodes; excluded {len(report['excluded'])}; "
          f"conditions={report['condition_counts']}", flush=True)
    for warning in report["warnings"]:
        print(f"Data warning: {warning}", flush=True)
    if report["configuration_errors"]:
        parser.error(f"Missing mesh configuration. See {args.out / 'dataset_report.json'}")
    if not episodes:
        parser.error(f"No accepted episodes. See {args.out / 'dataset_report.json'}")
    if args.check_data:
        return
    if saved is not None:
        train_one(episodes, report, args.out, base, args.resume)
        return
    arms, seeds = args.arms or ["S", "SG"], args.seeds or [17, 18, 19]
    if len(set(arms)) != len(arms) or len(set(seeds)) != len(seeds):
        parser.error("Duplicate arms or seeds")
    # Precheck every destination before starting a potentially long set of runs.
    for seed in seeds:
        for arm in arms:
            if (args.out / f"{arm}_seed{seed}").exists():
                parser.error(f"Run already exists: {arm}_seed{seed}; use a new --out or --resume")
    for seed in seeds:
        for arm in arms:
            train_one(episodes, report, args.out, replace(base, arm=arm, seed=seed))


if __name__ == "__main__":
    main()
