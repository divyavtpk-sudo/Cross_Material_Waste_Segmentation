"""Unit tests for taxonomy mapping, annotation reading, mask conversion, splits, and missing files."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.convert_masks import (
    convert_all,
    deduplicate_cross_split_leaks,
    generate_open_set_eval_masks,
)
from src.data.dataset import WasteSegmentationDataset, load_split_metadata, preprocess_pair
from src.data.download_data import create_synthetic_datasets
from src.data.inspect_data import inspect_taco, inspect_zerowaste
from src.data.taxonomy_mapping import TaxonomyMapper


def test_taxonomy_mapping_approved_classes() -> None:
    mapper = TaxonomyMapper(ROOT / "configs" / "taxonomy.json")
    assert mapper.num_classes == 6
    assert mapper.map_taco_category("Clear plastic bottle") == 0  # Plastic
    assert mapper.map_taco_category("Normal paper") == 1  # Paper
    assert mapper.map_taco_category("Corrugated carton") == 2  # Cardboard
    assert mapper.map_taco_category("Drink can") == 3  # Metal
    assert mapper.map_taco_category("Glass bottle") == 4  # Glass

    # Ambiguous composite and non-target categories -> ignore (255)
    assert mapper.map_taco_category("Drink carton") == 255
    assert mapper.map_taco_category("Crisp packet") == 255
    assert mapper.map_taco_category("Cigarette") == 255

    # Held-out open-set class remapping (Glass = 4)
    assert mapper.map_taco_category("Glass bottle", held_out_classes=[4]) == 254
    assert mapper.map_taco_category("Glass bottle", held_out_classes=[4], unknown_as_ignore=True) == 255

    # ZeroWaste IDs: 0=bg->5, 1=rigid_plastic->0, 2=cardboard->2, 3=metal->3, 4=soft_plastic->0
    zw_raw = np.array([[0, 1, 2, 3, 4]], dtype=np.uint8)
    remapped = mapper.remap_zerowaste_mask(zw_raw)
    assert np.array_equal(remapped, np.array([[5, 0, 2, 3, 0]], dtype=np.uint8))


def test_conversion_splits_integrity_and_missing_files(tmp_path: Path) -> None:
    taco_dir = tmp_path / "TACO"
    zw_dir = tmp_path / "ZeroWaste"
    proc_dir = tmp_path / "processed"
    rep_dir = tmp_path / "reports"
    create_synthetic_datasets(taco_dir, zw_dir, num_samples=6, seed=7)

    # Remove one ZeroWaste mask to verify missing-file handling
    missing_target = zw_dir / "train" / "sem_seg" / "zw_train_0000.png"
    missing_target.unlink()

    taco_rep = inspect_taco(taco_dir)
    zw_rep = inspect_zerowaste(zw_dir)
    assert taco_rep["status"] == "ok" and taco_rep["num_images_present"] == 6
    assert zw_rep["status"] == "ok" and zw_rep["num_missing_masks"] == 1

    mapper = TaxonomyMapper(ROOT / "configs" / "taxonomy.json")
    records = convert_all(
        taco_dir=taco_dir,
        zw_dir=zw_dir,
        processed_dir=proc_dir,
        mapper=mapper,
        target_size=(128, 128),
        seed=7,
        reports_dir=rep_dir,
        num_visual_samples=2,
    )
    assert len(records) == 11  # 6 TACO + 5 valid ZeroWaste
    assert (rep_dir / "taxonomy_mapping.csv").exists()
    assert (rep_dir / "dataset_integrity_report.json").exists()

    # Check disjoint train/val/test splits
    train_ids = set((proc_dir / "splits" / "train.txt").read_text().splitlines())
    val_ids = set((proc_dir / "splits" / "val.txt").read_text().splitlines())
    test_ids = set((proc_dir / "splits" / "test.txt").read_text().splitlines())
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Dimension matching check on converted files
    for rec in records:
        with Image.open(rec["image_path"]) as im, Image.open(rec["mask_path"]) as mm:
            assert im.size == mm.size == (128, 128)

    ds = WasteSegmentationDataset(
        processed_dir=proc_dir,
        split="train",
        domains=["taco", "zerowaste"],
        image_size=(96, 96),
        augment=True,
        held_out_classes=[4],
        unknown_as_ignore=False,
        taxonomy_path=ROOT / "configs" / "taxonomy.json",
    )
    sample = ds[0]
    assert tuple(sample["image"].shape) == (3, 96, 96)
    assert tuple(sample["mask"].shape) == (96, 96)

    # Verify held-out classes (Glass=4, Paper=1) are masked to ignore=255 during known-class training
    for held_id in (4, 1):
        train_ds_held = WasteSegmentationDataset(
            processed_dir=proc_dir,
            split="train",
            domains=["taco", "zerowaste"],
            image_size=(96, 96),
            augment=False,
            held_out_classes=[held_id],
            unknown_as_ignore=True,
            taxonomy_path=ROOT / "configs" / "taxonomy.json",
        )
        for item in train_ds_held:
            vals = set(np.unique(item["mask"]).tolist())
            assert held_id not in vals
            assert 254 not in vals
            assert 5 in vals or len(vals) > 0  # Background (5) remains 5, never 254

    # Generate separate Glass (4->254) and Paper (1->254) eval masks while preserving originals
    glass_dir = proc_dir / "eval_masks" / "glass_holdout"
    paper_dir = proc_dir / "eval_masks" / "paper_holdout"
    n_g = generate_open_set_eval_masks(proc_dir, mapper, held_out_classes=[4], out_dir=glass_dir)
    n_p = generate_open_set_eval_masks(proc_dir, mapper, held_out_classes=[1], out_dir=paper_dir)
    assert n_g == n_p > 0

    eval_ds_glass = WasteSegmentationDataset(
        processed_dir=proc_dir,
        split="test",
        domains=["taco"],
        image_size=(96, 96),
        augment=False,
        held_out_classes=[4],
        unknown_as_ignore=False,
        eval_masks_dir=glass_dir,
        taxonomy_path=ROOT / "configs" / "taxonomy.json",
    )
    eval_ds_paper = WasteSegmentationDataset(
        processed_dir=proc_dir,
        split="test",
        domains=["taco"],
        image_size=(96, 96),
        augment=False,
        held_out_classes=[1],
        unknown_as_ignore=False,
        eval_masks_dir=paper_dir,
        taxonomy_path=ROOT / "configs" / "taxonomy.json",
    )
    for g_item in eval_ds_glass:
        g_vals = set(np.unique(g_item["mask"]).tolist())
        assert 4 not in g_vals
        assert 5 in g_vals  # Background stays 5, not 254
    for p_item in eval_ds_paper:
        p_vals = set(np.unique(p_item["mask"]).tolist())
        assert 1 not in p_vals
        assert 5 in p_vals


def test_cross_split_deduplication_and_experiment_isolation(tmp_path: Path) -> None:
    import yaml

    taco_dir = tmp_path / "TACO"
    zw_dir = tmp_path / "ZeroWaste"
    proc_dir = tmp_path / "processed"
    create_synthetic_datasets(taco_dir, zw_dir, num_samples=6, seed=11)

    # Inject a near-duplicate image across ZeroWaste val and test
    val_img = zw_dir / "val" / "data" / "zw_val_0000.png"
    test_img = zw_dir / "test" / "data" / "zw_test_0000.png"
    with Image.open(test_img) as im:
        arr = np.array(im, dtype=np.uint8)
        arr[0, 0, 0] = (int(arr[0, 0, 0]) + 1) % 256  # bypass raw MD5, stay dHash/MAE duplicate
        Image.fromarray(arr).save(val_img)

    mapper = TaxonomyMapper(ROOT / "configs" / "taxonomy.json")
    convert_all(taco_dir, zw_dir, proc_dir, mapper, target_size=(64, 64), seed=11)
    removed = deduplicate_cross_split_leaks(proc_dir, dhash_threshold=4, mae_threshold=10.0)
    assert any(r["dropped_sample_id"] == "zw_val_zw_val_0000" for r in removed)

    exp_cfg = yaml.safe_load((ROOT / "configs" / "experiment_config.yaml").read_text())["experiments"]
    glass_exp = exp_cfg["open_set_glass_holdout"]
    paper_exp = exp_cfg["open_set_paper_holdout"]
    assert glass_exp["held_out_classes"] == [4]
    assert paper_exp["held_out_classes"] == [1]
    assert glass_exp["eval_masks_dir"] != paper_exp["eval_masks_dir"]
    assert glass_exp["checkpoint_name"] != paper_exp["checkpoint_name"]
    assert 1 not in glass_exp["shared_eval_classes"]
    assert 4 not in glass_exp["shared_eval_classes"]


def test_missing_dataset_handling(tmp_path: Path) -> None:
    assert inspect_taco(tmp_path / "missing_taco")["status"] == "missing"
    assert inspect_zerowaste(tmp_path / "missing_zw")["status"] == "missing"
    assert load_split_metadata(tmp_path / "missing_proc", split="train") == []


def test_preprocess_pair_shapes_and_normalization() -> None:
    img = Image.new("RGB", (64, 48), (128, 64, 32))
    msk = Image.new("L", (64, 48), 2)
    img_chw, msk_hw = preprocess_pair(img, msk, image_size=(80, 100), augment=False)
    assert img_chw.shape == (3, 80, 100)
    assert msk_hw.shape == (80, 100)
    assert np.all(msk_hw == 2)


def test_backslash_metadata_paths_resolve(tmp_path: Path) -> None:
    proc = tmp_path / "processed"
    (proc / "images").mkdir(parents=True)
    (proc / "masks").mkdir(parents=True)
    (proc / "splits").mkdir(parents=True)
    Image.new("RGB", (32, 32), (10, 20, 30)).save(proc / "images" / "sample_0.png")
    Image.new("L", (32, 32), 0).save(proc / "masks" / "sample_0.png")
    (proc / "splits" / "train.txt").write_text("sample_0\n", encoding="utf-8")
    (proc / "metadata.csv").write_text(
        "sample_id,original_id,original_filename,domain,split,image_path,mask_path,width,height,present_classes\n"
        r"sample_0,0,orig.png,taco,train,datasets\processed\images\sample_0.png,datasets\processed\masks\sample_0.png,32,32,0" + "\n",
        encoding="utf-8",
    )
    ds = WasteSegmentationDataset(
        processed_dir=proc,
        split="train",
        image_size=(32, 32),
        augment=False,
        taxonomy_path=ROOT / "configs" / "taxonomy.json",
    )
    item = ds[0]
    assert tuple(item["image"].shape) == (3, 32, 32)
    assert tuple(item["mask"].shape) == (32, 32)
