from dataclasses import replace
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from real_bc.config import EARLIER_SIM_FINAL_UPDATES, FINAL_UPDATES, SIM_FINAL_UPDATES, TrainConfig, learning_rate
from real_bc.dataset import TrainingData, action_chunk, load_episodes
from real_bc.features import (Normalizer, Scene, load_vertices, obstacle_slot, pack_inputs,
                              scene_from_perception, target_slot)
from real_bc.io_utils import read_json, write_json
from real_bc.model import SlotTransformer, masked_mse
from real_bc.policy import Policy
from real_bc.tests.synthetic import box_vertices, generate
from real_bc import train


@pytest.fixture
def dataset(tmp_path):
    root = generate(tmp_path / "data")
    episodes, report = load_episodes(root, box_vertices())
    assert len(episodes) == 3 and report["excluded"] == []
    return root, episodes, report


def test_geometry_uses_all_vertices_and_column_major_rotation(tmp_path):
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, [1, 2, 3]
    np.testing.assert_array_equal(target_slot(transform), [1, 2, 3, 0, 1, 0, -1, 0, 0])
    vertices = box_vertices()
    mesh = tmp_path / "mesh.obj"
    mesh.write_text("\n".join("v " + " ".join(map(str, vertex * 1000)) for vertex in vertices))
    np.testing.assert_allclose(load_vertices(mesh, 0.001), vertices)
    points = vertices @ rotation.T + transform[:3, 3]
    expected = np.r_[1, (points.min(0) + points.max(0)) / 2, np.ptp(points, axis=0)]
    np.testing.assert_allclose(obstacle_slot(transform, vertices), expected, atol=1e-7)


@pytest.mark.parametrize("signs", [[1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
def test_obstacle_symmetry_invariance(signs):
    rotation, _ = np.linalg.qr(np.random.default_rng(17).normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = rotation, [0.2, -0.1, 0.7]
    symmetry = np.diag([*signs, 1])
    vertices = box_vertices() + [0.17, -0.08, 0.045]
    center = (vertices.min(0) + vertices.max(0)) / 2
    translation = np.eye(4)
    translation[:3, 3] = center
    transformed = transform @ translation @ symmetry @ np.linalg.inv(translation)
    np.testing.assert_allclose(obstacle_slot(transform, vertices),
                               obstacle_slot(transformed, vertices), atol=1e-6, rtol=0)
    assert not np.allclose(obstacle_slot(transform, vertices), obstacle_slot(transform @ symmetry, vertices))


def test_s_has_no_obstacle_information_and_no_metadata_leak(dataset):
    _, episodes, _ = dataset
    normalizer = Normalizer.fit(episodes)
    state = episodes[0].state[0]
    no_obstacle = episodes[0].scene
    high_obstacle = episodes[2].scene
    for a, b in zip(pack_inputs(no_obstacle, state, normalizer, "S"),
                    pack_inputs(high_obstacle, state, normalizer, "S")):
        np.testing.assert_array_equal(a, b)
    slots, state32 = pack_inputs(high_obstacle, state, normalizer, "S")
    assert not slots[1].any() and not state32[7:].any()
    assert pack_inputs(high_obstacle, state, normalizer, "SG")[0][1, 0] == 1
    assert not pack_inputs(no_obstacle, state, normalizer, "SG")[0][1].any()
    perception = read_json(episodes[2].path / "perception.json")
    original = scene_from_perception(perception, "high", box_vertices())
    perception.update(destination=[999, 999, 999], placement="different", stage="transport")
    perception["T_obs_last"][0][3] += 5
    modified = scene_from_perception(perception, "high", box_vertices())
    np.testing.assert_array_equal(original.target, modified.target)
    np.testing.assert_array_equal(original.obstacle, modified.obstacle)


def test_chunk_padding_masks_and_anchor_stride(dataset):
    _, episodes, _ = dataset
    ep = episodes[0]
    chunk, pad = action_chunk(ep.action, 45, 15)
    np.testing.assert_array_equal(chunk, np.repeat(ep.action[-1:], 15, axis=0))
    np.testing.assert_array_equal(pad, [False] + [True] * 14)
    data = TrainingData(episodes, Normalizer.fit(episodes), TrainConfig())
    assert data.lengths.tolist() == [46, 46, 46]
    np.testing.assert_allclose(data.state[:46, :7], data.normalizer.normalize("state", ep.state))
    np.testing.assert_array_equal(data.pads[45], pad)
    target = torch.zeros(2, 15, 7)
    prediction = torch.ones_like(target, requires_grad=True)
    pads = torch.tensor([[False] + [True] * 14, [False] * 15])
    loss = masked_mse(prediction, target, pads)
    torch.testing.assert_close(loss, torch.ones(2))
    loss.mean().backward()
    assert prediction.grad[0, 1:].count_nonzero() == 0
    target[0, 1:] = 1e30
    torch.testing.assert_close(masked_mse(prediction, target, pads), loss)
    with pytest.raises(ValueError, match="at least one"):
        masked_mse(prediction, target, torch.ones(2, 15, dtype=torch.bool))


def test_qc_filtering_units_timestamps_and_training_only_statistics(dataset):
    root, original, _ = dataset
    expected = Normalizer.fit(original).stats
    reasons = {}
    for i, reason in enumerate(("discarded", "keep", "perception", "bumped", "units", "time", "missing")):
        path = root / f"ep_{100+i:04d}_high"
        if reason == "discarded":
            path = path.with_name(path.name + "_DISCARDED")
        shutil.copytree(original[2].path, path)
        meta, perception = read_json(path / "meta.json"), read_json(path / "perception.json")
        if reason == "keep":
            meta["keep"] = False
        if reason == "perception":
            perception["qc"]["perception_failed"] = True
        if reason == "bumped":
            perception["T_obs_last"][0][3] += 0.02
        if reason == "units":
            meta["units"]["joints"] = "degree"
        if reason == "time":
            with np.load(path / "lowdim.npz") as source:
                arrays = dict(source)
            arrays["t"][5] = arrays["t"][4]
            np.savez(path / "lowdim.npz", **arrays)
        write_json(path / "meta.json", meta)
        write_json(path / "perception.json", perception)
        if reason == "missing":
            (path / "perception.json").unlink()
        reasons[path.name] = reason
    episodes, report = load_episodes(root, box_vertices())
    assert len(episodes) == 3 and len(report["excluded"]) == 7
    assert set(Path(item["path"]).name for item in report["excluded"]) == set(reasons)
    assert Normalizer.fit(episodes).stats == expected
    no_mesh, report = load_episodes(root)
    assert len(no_mesh) == 1 and no_mesh[0].condition == "none"


def test_normalization_round_trip_and_training_statistics(dataset):
    _, episodes, _ = dataset
    normalizer = Normalizer.fit(episodes)
    values = np.concatenate([episode.action for episode in episodes])
    np.testing.assert_allclose(normalizer.arrays["action", "mean"], values.astype(np.float64).mean(0), atol=1e-8)
    np.testing.assert_allclose(normalizer.denormalize_action(normalizer.normalize("action", values)),
                               values, atol=3e-8, rtol=1e-6)
    assert normalizer.arrays["obstacle", "mean"][0] == 0
    assert normalizer.arrays["obstacle", "std"][0] == 1


def test_inherited_lr_schedule():
    config = TrainConfig()
    assert EARLIER_SIM_FINAL_UPDATES == 60000
    assert SIM_FINAL_UPDATES == FINAL_UPDATES == config.updates == 120000
    assert learning_rate(1, config) == pytest.approx(1e-6)
    assert learning_rate(300, config) == pytest.approx(3e-4)
    for step in (12000, 12001, 60000, 120000):
        assert learning_rate(step, config) == pytest.approx(1e-5)
    assert learning_rate(200, replace(config, updates=200)) == learning_rate(200, config)
    with pytest.raises(ValueError):
        TrainConfig(device="cuda:1")


def test_200_step_training_both_arms_and_checkpoint_reload(dataset, tmp_path):
    _, episodes, report = dataset
    results = []
    for arm in ("S", "SG"):
        config = TrainConfig(arm=arm, updates=200, threads=2, log_every=50)
        results.append(train.train_one(episodes, report, tmp_path / "runs", config))
        folder = tmp_path / "runs" / f"{arm}_seed17"
        checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
        assert checkpoint["step"] == 200 and checkpoint["formal_recipe"] is False
        budget = checkpoint["budget"]
        assert budget["reference_final_update"] == budget["user_selected_final_update"] == 120000
        assert budget["earlier_reference_final_update"] == 60000
        assert budget == read_json(folder / "config.json")["budget"]
        assert budget["audit_sha256"] == train.file_sha256(Path(train.__file__).with_name("budget_audit.json"))
        assert len(checkpoint["episodes"]) == 3
        rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines()]
        assert np.isfinite([row["loss"] for row in rows]).all()
        assert rows[-1]["loss"] < rows[0]["loss"]
        policy = Policy(folder / "final.pt")
        episode = episodes[2]
        policy.begin_episode(read_json(episode.path / "perception.json"), episode.condition)
        chunk = policy.predict_chunk(episode.state[0])
        assert chunk.shape == (15, 7) and np.isfinite(chunk).all()
        data = TrainingData(episodes, Normalizer(checkpoint["normalization"]), config)
        slots, state, _, _ = data.batch(torch.tensor([int(data.offsets[2])]))
        with torch.inference_mode():
            expected = policy.normalizer.denormalize_action(policy.model(slots, state)[0].numpy())
        np.testing.assert_array_equal(chunk, expected)
        other = Policy(folder / "final.pt")
        other.begin_episode(read_json(episode.path / "perception.json"), episode.condition)
        np.testing.assert_array_equal(chunk, other.predict_chunk(episode.state[0]))
        # Cached execution consumes exactly 15 commands and then predicts from new state.
        for i in range(15):
            np.testing.assert_array_equal(policy.act(episode.state[i]), chunk[i])
        np.testing.assert_array_equal(policy.act(episode.state[15]), policy.predict_chunk(episode.state[15])[0])
        policy.reset()
        with pytest.raises(RuntimeError, match="begin_episode"):
            policy.act(episode.state[0])
    assert results[0]["initial_parameter_hash"] == results[1]["initial_parameter_hash"]
    assert results[0]["sampler_sequence_sha256"] == results[1]["sampler_sequence_sha256"]
    assert results[0]["dataset_fingerprint"] == results[1]["dataset_fingerprint"]


@pytest.mark.parametrize("interruption_step", [4, 8])
def test_exact_resume_and_changed_data_rejection(dataset, tmp_path, monkeypatch, interruption_step):
    _, episodes, report = dataset
    config = TrainConfig(updates=8, threads=2, checkpoint_every=4, log_every=4)
    expected = train.train_one(episodes, report, tmp_path / "full", config)
    original_save = train.save_checkpoint

    def interrupt_after_checkpoint(path, checkpoint):
        original_save(path, checkpoint)
        if checkpoint["step"] == interruption_step:
            raise RuntimeError("simulated interruption")

    monkeypatch.setattr(train, "save_checkpoint", interrupt_after_checkpoint)
    with pytest.raises(RuntimeError, match="simulated"):
        train.train_one(episodes, report, tmp_path / "resume", config)
    monkeypatch.setattr(train, "save_checkpoint", original_save)
    checkpoint = tmp_path / "resume" / "SG_seed17" / "checkpoint_latest.pt"
    altered_report = {**report, "fingerprint": "changed"}
    with pytest.raises(ValueError, match="Data, QC or mesh changed"):
        train.train_one(episodes, altered_report, tmp_path / "resume", config, checkpoint)
    resumed = train.train_one(episodes, report, tmp_path / "resume", config, checkpoint)
    assert resumed["final_parameter_hash"] == expected["final_parameter_hash"]
    assert resumed["sampler_sequence_sha256"] == expected["sampler_sequence_sha256"]


def test_imports_never_require_hardware():
    code = '''
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".")[0] in {"lerobot", "piper_sdk", "pyrealsense2", "sam2", "estimater"}:
        raise AssertionError("hardware/perception import: " + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import real_bc.train, real_bc.policy, real_bc.predict
import real_bc.deploy_bc, real_bc.perception_prep, real_bc.eval_summary
'''
    subprocess.run([sys.executable, "-c", code], check=True,
                   cwd=Path(__file__).resolve().parents[2])
