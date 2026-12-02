#!/usr/bin/env python
"""Self-Supervised Pretraining (MCMD) script for ALIGNN without altering backbone architecture."""

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
from dgl.dataloading import GraphDataLoader
from jarvis.db.jsonutils import dumpjson, loadjson
from torch import nn

from alignn.config import FEATURESET_SIZE, TrainingConfig
from alignn.data import get_id_train_val_test
from alignn.models.alignn import ALIGNN, ALIGNNConfig
from alignn.models.alignn_atomwise import ALIGNNAtomWise, ALIGNNAtomWiseConfig
from alignn.models.ssl import ALIGNNSSL, ALIGNNSSLConfig
from alignn.ssl_data import (
    CrystalSSLPerturbation,
    SSLStructureDataset,
    load_ssl_dataset_array,
)
from alignn.utils import group_decay, setup_optimizer


def _build_backbone(config: TrainingConfig) -> nn.Module:
    model_map = {
        "alignn": ALIGNN,
        "alignn_atomwise": ALIGNNAtomWise,
    }
    cls = model_map.get(config.model.name)
    if cls is None:
        raise ValueError(
            f"Unsupported model '{config.model.name}' for SSL. "
            "Use 'alignn' or 'alignn_atomwise'."
        )
    return cls(config.model)


def _get_dataset_fn(use_lmdb: bool):
    if use_lmdb:
        from alignn.lmdb_dataset import get_torch_dataset
    else:
        from alignn.dataset import get_torch_dataset
    return get_torch_dataset


def _build_ssl_loaders(
    config: TrainingConfig,
    ssl_cfg: ALIGNNSSLConfig,
    train_array: List[Dict[str, Any]],
    val_array: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[GraphDataLoader, Optional[GraphDataLoader]]:
    line_graph = config.compute_line_graph > 0
    get_torch_dataset = _get_dataset_fn(config.use_lmdb)

    if val_array is None:
        val_ratio = config.val_ratio if config.val_ratio is not None else 0.1
        n_train = config.n_train
        n_val = config.n_val
        if n_train is not None and n_val is None:
            n_val = max(0, len(train_array) - n_train)
            train_ratio = None
        elif n_train is None:
            train_ratio = 1.0 - val_ratio
        else:
            train_ratio = None

        id_train, id_val, _ = get_id_train_val_test(
            total_size=len(train_array),
            split_seed=config.random_seed or 123,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=0.0,
            n_train=n_train,
            n_val=n_val,
            n_test=0,
            keep_data_order=config.keep_data_order,
        )
        dataset_train = [train_array[i] for i in id_train]
        dataset_val = [train_array[i] for i in id_val]
    else:
        dataset_train = train_array
        dataset_val = val_array

    train_base = get_torch_dataset(
        dataset=dataset_train,
        id_tag=config.id_tag,
        atom_features=config.atom_features,
        target="target",
        neighbor_strategy=config.neighbor_strategy,
        use_canonize=config.use_canonize,
        name="ssl_train",
        line_graph=line_graph,
        cutoff=config.cutoff,
        cutoff_extra=config.cutoff_extra,
        max_neighbors=config.max_neighbors,
        classification=False,
        output_dir=config.output_dir,
        tmp_name=f"{config.filename}_ssl_train",
        dtype=config.dtype,
    )

    val_base = None
    if dataset_val:
        val_base = get_torch_dataset(
            dataset=dataset_val,
            id_tag=config.id_tag,
            atom_features=config.atom_features,
            target="target",
            neighbor_strategy=config.neighbor_strategy,
            use_canonize=config.use_canonize,
            name="ssl_val",
            line_graph=line_graph,
            cutoff=config.cutoff,
            cutoff_extra=config.cutoff_extra,
            max_neighbors=config.max_neighbors,
            classification=False,
            output_dir=config.output_dir,
            tmp_name=f"{config.filename}_ssl_val",
            dtype=config.dtype,
        )

    std_mean = getattr(train_base, "atom_feature_mean", None)
    std_std = getattr(train_base, "atom_feature_std", None)

    perturbation = CrystalSSLPerturbation(
        atom_features=config.atom_features,
        mask_ratio=ssl_cfg.mask_ratio,
        mask_token_prob=ssl_cfg.mask_token_prob,
        random_token_prob=ssl_cfg.random_token_prob,
        keep_token_prob=ssl_cfg.keep_token_prob,
        coord_noise_sigma=ssl_cfg.coord_noise_sigma,
        num_species=ssl_cfg.num_species,
        standardize_mean=std_mean,
        standardize_std=std_std,
    )

    train_ssl = SSLStructureDataset(
        train_base, perturbation=perturbation, line_graph=line_graph
    )
    collate_fn = (
        SSLStructureDataset.collate_line_graph
        if line_graph
        else SSLStructureDataset.collate
    )

    train_loader = GraphDataLoader(
        train_ssl,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=len(train_ssl) >= config.batch_size and config.batch_size > 1,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
    )

    val_loader = None
    if val_base is not None:
        val_ssl = SSLStructureDataset(
            val_base, perturbation=perturbation, line_graph=line_graph
        )
        val_loader = GraphDataLoader(
            val_ssl,
            batch_size=config.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            drop_last=False,
            num_workers=config.num_workers,
            pin_memory=config.pin_memory,
        )

    return train_loader, val_loader


def _unpack_batch(batch, line_graph: bool, device: torch.device):
    if line_graph:
        g, lg, lat, vol_per_atom = batch
        g = g.to(device)
        lg = lg.to(device)
        lat = lat.to(device)
        vol_per_atom = vol_per_atom.to(device)
        return g, (g, lg, lat), vol_per_atom
    g, lat, vol_per_atom = batch
    g = g.to(device)
    lat = lat.to(device)
    vol_per_atom = vol_per_atom.to(device)
    return g, (g, lat), vol_per_atom


def train_ssl_dgl(
    config: TrainingConfig,
    train_array: List[Dict[str, Any]],
    val_array: Optional[List[Dict[str, Any]]] = None,
    device: Optional[torch.device] = None,
    use_amp: bool = True,
    clip_grad_norm: float = 5.0,
) -> Dict[str, Any]:
    """Run MCMD self-supervised pretraining on an unmodified ALIGNN backbone."""
    os.makedirs(config.output_dir, exist_ok=True)
    ssl_cfg = config.ssl or ALIGNNSSLConfig()
    config.ssl = ssl_cfg

    if config.random_seed is not None:
        random.seed(config.random_seed)
        np.random.seed(config.random_seed)
        torch.manual_seed(config.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.random_seed)

    TORCH_DTYPES = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "bfloat": torch.bfloat16,
    }
    torch.set_default_dtype(TORCH_DTYPES[config.dtype])

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ensure atom_input_features matches chosen atom_features set
    if config.atom_features in FEATURESET_SIZE:
        config.model.atom_input_features = FEATURESET_SIZE[config.atom_features]
    if getattr(config.model, "calculate_gradient", False):
        config.model.calculate_gradient = False
        config.model.gradwise_weight = 0.0

    with open(os.path.join(config.output_dir, "config.json"), "w") as f:
        json.dump(config.dict(), f, indent=4)

    line_graph = config.compute_line_graph > 0
    train_loader, val_loader = _build_ssl_loaders(
        config=config,
        ssl_cfg=ssl_cfg,
        train_array=train_array,
        val_array=val_array,
    )

    backbone = _build_backbone(config)
    ssl_model = ALIGNNSSL(backbone=backbone, ssl_config=ssl_cfg).to(device)
    print(
        f"[SSL] Backbone: {config.model.name} | "
        f"Backbone params: {sum(p.numel() for p in backbone.parameters()):,} | "
        f"Total SSL params: {sum(p.numel() for p in ssl_model.parameters()):,}",
        flush=True,
    )

    params = group_decay(ssl_model)
    optimizer = setup_optimizer(params, config)
    if config.scheduler == "onecycle" and len(train_loader) > 0:
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config.learning_rate,
            epochs=config.epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.3,
        )
        step_per_batch = True
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.epochs),
            eta_min=1e-6,
        )
        step_per_batch = False

    amp_enabled = use_amp and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    history = {"train": [], "val": []}
    best_val_loss = float("inf")

    try:
        for epoch in range(1, config.epochs + 1):
            t0 = time.time()
            ssl_model.train()
            tr_totals = {
                "loss": 0.0,
                "loss_atom": 0.0,
                "loss_coord": 0.0,
                "loss_vol": 0.0,
                "atom_accuracy": 0.0,
            }
            n_batches = 0

            for batch in train_loader:
                g, model_input, vol_per_atom = _unpack_batch(
                    batch, line_graph, device
                )
                optimizer.zero_grad(set_to_none=True)

                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    outputs = ssl_model(model_input)
                    loss_dict = ssl_model.compute_loss(g, outputs, vol_per_atom)
                    loss = loss_dict["loss"]

                scaler.scale(loss).backward()
                if clip_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        ssl_model.parameters(), clip_grad_norm
                    )
                scaler.step(optimizer)
                scaler.update()

                if step_per_batch:
                    scheduler.step()

                for k in tr_totals:
                    tr_totals[k] += float(loss_dict[k].item())
                n_batches += 1

            if not step_per_batch:
                scheduler.step()

            tr_metrics = {
                k: v / max(1, n_batches) for k, v in tr_totals.items()
            }
            tr_metrics["epoch"] = epoch
            history["train"].append(tr_metrics)

            val_metrics = None
            metric_for_best = tr_metrics["loss"]
            if val_loader is not None and len(val_loader) > 0:
                ssl_model.eval()
                val_totals = {
                    "loss": 0.0,
                    "loss_atom": 0.0,
                    "loss_coord": 0.0,
                    "loss_vol": 0.0,
                    "atom_accuracy": 0.0,
                }
                v_batches = 0
                with torch.no_grad():
                    for batch in val_loader:
                        g, model_input, vol_per_atom = _unpack_batch(
                            batch, line_graph, device
                        )
                        outputs = ssl_model(model_input)
                        loss_dict = ssl_model.compute_loss(
                            g, outputs, vol_per_atom
                        )
                        for k in val_totals:
                            val_totals[k] += float(loss_dict[k].item())
                        v_batches += 1

                val_metrics = {
                    k: v / max(1, v_batches) for k, v in val_totals.items()
                }
                val_metrics["epoch"] = epoch
                history["val"].append(val_metrics)
                metric_for_best = val_metrics["loss"]

            elapsed = time.time() - t0
            msg = (
                f"Epoch [{epoch:3d}/{config.epochs:3d}] ({elapsed:.1f}s) | "
                f"Train Loss: {tr_metrics['loss']:.4f} "
                f"(Atom: {tr_metrics['loss_atom']:.4f}, "
                f"Coord: {tr_metrics['loss_coord']:.4f}, "
                f"Vol: {tr_metrics['loss_vol']:.4f}, "
                f"Acc: {tr_metrics['atom_accuracy'] * 100:.1f}%)"
            )
            if val_metrics is not None:
                msg += (
                    f" | Val Loss: {val_metrics['loss']:.4f} "
                    f"(Acc: {val_metrics['atom_accuracy'] * 100:.1f}%)"
                )
            print(msg, flush=True)

            if config.write_checkpoint:
                ckpt = {
                    "epoch": epoch,
                    "model_state_dict": ssl_model.state_dict(),
                    "backbone_state_dict": ssl_model.backbone.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": metric_for_best,
                }
                torch.save(
                    ckpt,
                    os.path.join(config.output_dir, "current_ssl_model.pt"),
                )
                torch.save(
                    ssl_model.backbone.state_dict(),
                    os.path.join(config.output_dir, "last_backbone.pt"),
                )
                if metric_for_best < best_val_loss:
                    best_val_loss = metric_for_best
                    torch.save(
                        ckpt,
                        os.path.join(config.output_dir, "best_ssl_model.pt"),
                    )
                    torch.save(
                        ssl_model.backbone.state_dict(),
                        os.path.join(config.output_dir, "best_backbone.pt"),
                    )

            dumpjson(
                filename=os.path.join(config.output_dir, "ssl_history.json"),
                data=history,
            )
    finally:
        if config.use_lmdb:
            train_loader.dataset.close()
            if val_loader is not None:
                val_loader.dataset.close()

    return history


def parse_args():
    parser = argparse.ArgumentParser(
        description="ALIGNN Self-Supervised Pretraining (MCMD)"
    )
    parser.add_argument("--config_name", default=None, help="Path to JSON config")
    parser.add_argument("--root_dir", default=None, help="Folder with structures")
    parser.add_argument("--csv_path", default=None, help="CSV with CIF column")
    parser.add_argument("--val_csv_path", default=None, help="Optional val CSV")
    parser.add_argument("--dataset", default=None, help="JARVIS dataset name")
    parser.add_argument("--file_format", default="poscar", help="poscar/cif/xyz/pdb")
    parser.add_argument("--cif_col", default="cif", help="CIF column name in CSV")
    parser.add_argument("--id_col", default="material_id", help="ID column in CSV")
    parser.add_argument(
        "--model_name",
        default=None,
        choices=["alignn", "alignn_atomwise"],
        help="Backbone model name",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--mask_ratio", type=float, default=None)
    parser.add_argument("--coord_noise_sigma", type=float, default=None)
    parser.add_argument("--weight_atom", type=float, default=None)
    parser.add_argument("--weight_coord", type=float, default=None)
    parser.add_argument("--weight_volume", type=float, default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--no_lmdb", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.config_name is not None:
        config_dict = loadjson(args.config_name)
        config = TrainingConfig(**config_dict)
    else:
        config = TrainingConfig(
            model=ALIGNNConfig(name="alignn"),
            learning_rate=1e-3,
            weight_decay=1e-5,
            num_workers=0,
        )

    if args.model_name is not None:
        if args.model_name == "alignn":
            config.model = ALIGNNConfig(name="alignn")
        else:
            config.model = ALIGNNAtomWiseConfig(
                name="alignn_atomwise",
                calculate_gradient=False,
                gradwise_weight=0.0,
            )

    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.learning_rate = args.lr
    if args.output_dir is not None:
        config.output_dir = args.output_dir
    if args.no_lmdb:
        config.use_lmdb = False

    ssl_cfg = config.ssl or ALIGNNSSLConfig()
    if args.mask_ratio is not None:
        ssl_cfg.mask_ratio = args.mask_ratio
    if args.coord_noise_sigma is not None:
        ssl_cfg.coord_noise_sigma = args.coord_noise_sigma
    if args.weight_atom is not None:
        ssl_cfg.weight_atom = args.weight_atom
    if args.weight_coord is not None:
        ssl_cfg.weight_coord = args.weight_coord
    if args.weight_volume is not None:
        ssl_cfg.weight_volume = args.weight_volume
    config.ssl = ssl_cfg

    train_array = load_ssl_dataset_array(
        root_dir=args.root_dir,
        csv_path=args.csv_path,
        dataset_name=args.dataset or (None if (args.root_dir or args.csv_path) else config.dataset),
        file_format=args.file_format,
        cif_col=args.cif_col,
        id_col=args.id_col,
        id_key=config.id_tag,
        limit=args.limit,
    )
    val_array = None
    if args.val_csv_path is not None:
        val_array = load_ssl_dataset_array(
            csv_path=args.val_csv_path,
            cif_col=args.cif_col,
            id_col=args.id_col,
            id_key=config.id_tag,
            limit=args.limit,
        )

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    train_ssl_dgl(
        config=config,
        train_array=train_array,
        val_array=val_array,
        device=device,
        use_amp=not args.no_amp,
    )


if __name__ == "__main__":
    main()
