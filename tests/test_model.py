"""Unit tests for segmentation backbone, prototype bank, and open-set model."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

torch = pytest.importorskip("torch")

from src.models.open_set_model import OpenSetWasteSegmenter
from src.models.prototype_module import PrototypeModule
from src.models.segmentation_model import WasteSegmentationModel
from src.training.losses import WasteSegmentationLoss
from src.training.prototypes import update_prototypes_ema


def test_open_set_model_forward_and_predict() -> None:
    seg = WasteSegmentationModel(
        num_classes=6,
        embedding_dim=64,
        backend="lightweight",
        encoder_weights=None,
    )
    proto = PrototypeModule(num_classes=6, embedding_dim=64, temperature=0.1)
    model = OpenSetWasteSegmenter(
        seg_model=seg,
        prototype_module=proto,
        use_prototypes=True,
        unknown_threshold=0.5,
        unknown_index=254,
    )

    x = torch.randn(2, 3, 64, 64)
    out = model(x)
    assert out["logits"].shape == (2, 6, 64, 64)
    assert out["embeddings"].shape == (2, 64, 64, 64)
    assert out["unknown_score"].shape == (2, 64, 64)

    norms = torch.linalg.norm(out["embeddings"], dim=1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

    pred = model.predict(x, unknown_threshold=0.1, enable_open_set=True)
    assert pred["pred_mask"].shape == (2, 64, 64)


def test_loss_and_ema_prototype_update() -> None:
    seg = WasteSegmentationModel(num_classes=4, embedding_dim=32, backend="lightweight", encoder_weights=None)
    proto = PrototypeModule(num_classes=4, embedding_dim=32, temperature=0.1)
    model = OpenSetWasteSegmenter(seg_model=seg, prototype_module=proto)
    criterion = WasteSegmentationLoss(num_classes=4, ignore_index=255)

    x = torch.randn(2, 3, 32, 32)
    targets = torch.randint(0, 4, (2, 32, 32))
    targets[0, :4, :4] = 255
    targets[1, :4, :4] = 254  # unknown pixel ignored in supervised loss

    out = model(x)
    loss, breakdown = criterion(out, targets)
    assert torch.isfinite(loss)
    assert "loss_ce" in breakdown and "loss_proto" in breakdown

    loss.backward()
    update_prototypes_ema(model.prototype_module, out["embeddings"], targets, momentum=0.9)
    assert torch.all(model.prototype_module.prototype_initialized)


def test_background_class_5_distinct_from_unknown_254() -> None:
    seg = WasteSegmentationModel(num_classes=6, embedding_dim=32, backend="lightweight", encoder_weights=None)
    proto = PrototypeModule(num_classes=6, embedding_dim=32, temperature=0.1)
    model = OpenSetWasteSegmenter(
        seg_model=seg,
        prototype_module=proto,
        use_prototypes=True,
        unknown_threshold=0.55,
        unknown_index=254,
    )
    model.eval()

    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model.predict(x, unknown_threshold=0.99, enable_open_set=True)
    # With high threshold, predictions are strictly in 0..5 (never 254), and Background=5 is a valid class
    assert int(out["pred_mask"].max().item()) <= 5
    assert out["logits"].shape[1] == 6


def test_deeplabv3plus_resnet50_and_resume_training(tmp_path: Path) -> None:
    import yaml
    from src.data.convert_masks import convert_all
    from src.data.download_data import create_synthetic_datasets
    from src.data.taxonomy_mapping import TaxonomyMapper
    from src.database.db_manager import DatabaseManager
    from src.training.train import run_training

    # Verify true DeepLabV3+ ResNet50 architecture instantiation
    seg = WasteSegmentationModel(
        num_classes=6,
        embedding_dim=64,
        backend="torchvision",
        architecture="deeplabv3plus",
        encoder_name="resnet50",
        encoder_weights=None,
    )
    assert seg.backend_used == "torchvision_deeplabv3plus"
    x = torch.randn(2, 3, 64, 64)
    out = seg(x)
    assert out["logits"].shape == (2, 6, 64, 64)
    assert out["embeddings"].shape == (2, 64, 64, 64)

    # Prepare tiny synthetic processed dataset in tmp_path
    taco_dir = tmp_path / "TACO"
    zw_dir = tmp_path / "ZeroWaste"
    proc_dir = tmp_path / "processed"
    create_synthetic_datasets(taco_dir, zw_dir, num_samples=6, seed=13)
    mapper = TaxonomyMapper(ROOT / "configs" / "taxonomy.json")
    convert_all(taco_dir, zw_dir, proc_dir, mapper, target_size=(64, 64), seed=13)

    db_path = tmp_path / "waste_project.db"
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    cfg["paths"]["database_path"] = str(db_path)
    cfg["paths"]["processed_dir"] = str(proc_dir)
    cfg["paths"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    cfg["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg["paths"]["taxonomy_file"] = str(ROOT / "configs" / "taxonomy.json")
    cfg["data"]["image_size"] = [64, 64]
    cfg["data"]["num_workers"] = 0
    cfg["model"]["backend"] = "lightweight"
    cfg["model"]["encoder_weights"] = None
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg))

    exp_file = ROOT / "configs" / "experiment_config.yaml"

    # Train 1 epoch, then resume to epoch 2 and verify SQLite registration
    best_path = run_training(
        config_path=cfg_file,
        experiment_path=exp_file,
        exp_name="zerowaste_to_taco",
        epochs_override=1,
        batch_size_override=2,
        device_override="cpu",
        register_db=True,
    )
    last_path = tmp_path / "checkpoints" / "zerowaste_to_taco_last.pt"
    assert best_path.exists() and last_path.exists()

    resumed_path = run_training(
        config_path=cfg_file,
        experiment_path=exp_file,
        exp_name="zerowaste_to_taco",
        epochs_override=2,
        batch_size_override=2,
        device_override="cpu",
        resume_path=last_path,
        register_db=True,
    )
    ckpt = torch.load(resumed_path, map_location="cpu")
    assert ckpt["epoch"] == 2
    assert len(ckpt["history"]) == 2

    db = DatabaseManager(db_path=db_path)
    assert len(db.list_model_versions()) == 1
    assert len(db.list_experiments()) == 1


def test_evaluate_all_and_msp_ablation_pipeline(tmp_path: Path) -> None:
    import yaml
    from src.data.convert_masks import convert_all, generate_open_set_eval_masks
    from src.data.download_data import create_synthetic_datasets
    from src.data.taxonomy_mapping import TaxonomyMapper
    from src.database.db_manager import DatabaseManager
    from src.evaluation.evaluate_all import evaluate_all_checkpoints
    from src.training.train import run_training

    taco_dir = tmp_path / "TACO"
    zw_dir = tmp_path / "ZeroWaste"
    proc_dir = tmp_path / "processed"
    create_synthetic_datasets(taco_dir, zw_dir, num_samples=6, seed=19)
    mapper = TaxonomyMapper(ROOT / "configs" / "taxonomy.json")
    convert_all(taco_dir, zw_dir, proc_dir, mapper, target_size=(64, 64), seed=19)
    glass_dir = proc_dir / "eval_masks" / "glass_holdout"
    generate_open_set_eval_masks(proc_dir, mapper, held_out_classes=[4], out_dir=glass_dir)

    db_path = tmp_path / "waste_project.db"
    cfg = yaml.safe_load((ROOT / "configs" / "config.yaml").read_text())
    cfg["paths"]["database_path"] = str(db_path)
    cfg["paths"]["processed_dir"] = str(proc_dir)
    cfg["paths"]["checkpoints_dir"] = str(tmp_path / "checkpoints")
    cfg["paths"]["logs_dir"] = str(tmp_path / "logs")
    cfg["paths"]["tables_dir"] = str(tmp_path / "results" / "tables")
    cfg["paths"]["graphs_dir"] = str(tmp_path / "results" / "graphs")
    cfg["paths"]["taxonomy_file"] = str(ROOT / "configs" / "taxonomy.json")
    cfg["data"]["image_size"] = [64, 64]
    cfg["data"]["num_workers"] = 0
    cfg["model"]["backend"] = "lightweight"
    cfg["model"]["encoder_weights"] = None
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(yaml.safe_dump(cfg))

    exp_raw = yaml.safe_load((ROOT / "configs" / "experiment_config.yaml").read_text())
    exp_raw["experiments"]["zerowaste_to_taco_msp_only"]["eval_masks_dir"] = str(glass_dir)
    exp_file = tmp_path / "experiment_config.yaml"
    exp_file.write_text(yaml.safe_dump(exp_raw))

    run_training(
        config_path=cfg_file,
        experiment_path=exp_file,
        exp_name="zerowaste_to_taco_msp_only",
        epochs_override=1,
        batch_size_override=2,
        device_override="cpu",
        register_db=True,
    )

    rows = evaluate_all_checkpoints(
        checkpoints_dir=tmp_path / "checkpoints",
        experiment_config=exp_file,
        tables_dir=tmp_path / "results" / "tables",
        graphs_dir=tmp_path / "results" / "graphs",
        device_str="cpu",
    )
    assert len(rows) >= 1
    assert (tmp_path / "results" / "tables" / "paper_comparison_table.csv").exists()
    assert (tmp_path / "results" / "tables" / "paper_comparison_table.md").exists()
    assert (tmp_path / "results" / "graphs" / "paper_ablation_comparison.png").exists()
    taco_rows = [r for r in rows if r["eval_split"] == "taco_test"]
    assert taco_rows and taco_rows[0]["false_rejection_rate"] is not None
    assert DatabaseManager(db_path=db_path).list_experiments()
