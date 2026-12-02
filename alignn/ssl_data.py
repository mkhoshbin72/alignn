"""Self-supervised perturbation engine and DGL dataset wrapper for ALIGNN."""

import csv
import json
import os
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import dgl
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from jarvis.core.atoms import Atoms
from jarvis.core.specie import chem_data, get_node_attributes
from jarvis.db.figshare import data as jdata
from jarvis.db.jsonutils import loadjson

from alignn.graphs import StructureDataset, compute_bond_cosines


class CrystalSSLPerturbation:
    """Applies stochastic atom masking and coordinate noise to DGL crystal graphs."""

    def __init__(
        self,
        atom_features: str = "cgcnn",
        mask_ratio: float = 0.15,
        mask_token_prob: float = 0.80,
        random_token_prob: float = 0.10,
        keep_token_prob: float = 0.10,
        coord_noise_sigma: float = 0.05,
        num_species: int = 120,
        standardize_mean: Optional[torch.Tensor] = None,
        standardize_std: Optional[torch.Tensor] = None,
    ):
        """Initialize element feature lookup and perturbation hyperparameters."""
        self.atom_features = atom_features
        self.mask_ratio = mask_ratio
        self.mask_token_prob = mask_token_prob
        self.random_token_prob = random_token_prob
        self.keep_token_prob = keep_token_prob
        self.coord_noise_sigma = coord_noise_sigma
        self.num_species = num_species

        lookup_np = StructureDataset._get_attribute_lookup(atom_features)
        self.feature_lookup = torch.tensor(lookup_np, dtype=torch.float32)
        self.standardize_mean = standardize_mean
        self.standardize_std = standardize_std

        valid_zs = []
        for el, info in chem_data.items():
            z = int(info["Z"])
            if z < len(lookup_np) and z < num_species:
                attr = get_node_attributes(el, atom_features)
                if attr is not None:
                    valid_zs.append(z)
        self.valid_zs = np.array(sorted(set(valid_zs)), dtype=np.int64)

    def _transform_feat(self, feat: torch.Tensor) -> torch.Tensor:
        if self.standardize_mean is not None and self.standardize_std is not None:
            mean = self.standardize_mean.to(device=feat.device, dtype=feat.dtype)
            std = self.standardize_std.to(device=feat.device, dtype=feat.dtype)
            return (feat - mean) / std
        return feat

    def _infer_atomic_numbers(self, atom_feats: torch.Tensor) -> torch.Tensor:
        """Infer atomic numbers from node features if g.ndata['atomic_number'] is absent."""
        lookup = self._transform_feat(
            self.feature_lookup.to(device=atom_feats.device, dtype=atom_feats.dtype)
        )
        valid_idx = torch.tensor(self.valid_zs, device=atom_feats.device, dtype=torch.long)
        valid_lookup = lookup[valid_idx]
        dists = torch.cdist(atom_feats.float(), valid_lookup.float())
        nearest = dists.argmin(dim=1)
        return valid_idx[nearest]

    def perturb_atom_types(
        self,
        atomic_numbers: torch.Tensor,
        atom_feats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply BERT-style masking to atom features while preserving ground-truth Z."""
        n_atoms = atomic_numbers.size(0)
        gt_species = atomic_numbers.view(-1).clone().long()
        perturbed_feats = atom_feats.clone()

        mask_indices = torch.zeros(n_atoms, dtype=torch.bool, device=atom_feats.device)
        mask_token_flags = torch.zeros(n_atoms, dtype=torch.bool, device=atom_feats.device)

        if n_atoms == 0:
            return perturbed_feats, mask_indices, mask_token_flags, gt_species

        num_to_mask = max(1, int(np.round(n_atoms * self.mask_ratio)))
        perm = np.random.permutation(n_atoms)[:num_to_mask]
        mask_indices[perm] = True

        lookup = self._transform_feat(
            self.feature_lookup.to(device=atom_feats.device, dtype=atom_feats.dtype)
        )

        for idx in perm:
            prob = np.random.rand()
            if prob < self.mask_token_prob:
                mask_token_flags[idx] = True
                perturbed_feats[idx] = 0.0
            elif prob < (self.mask_token_prob + self.random_token_prob):
                rand_z = int(np.random.choice(self.valid_zs))
                perturbed_feats[idx] = lookup[rand_z]
            else:
                pass  # Keep unchanged

        return perturbed_feats, mask_indices, mask_token_flags, gt_species

    def perturb_dgl_graph(
        self,
        g: dgl.DGLGraph,
        lg: Optional[dgl.DGLGraph],
        lat: torch.Tensor,
    ) -> Tuple[dgl.DGLGraph, Optional[dgl.DGLGraph], torch.Tensor, torch.Tensor]:
        """Apply MATM and ECD perturbations to a single crystal DGLGraph (and line graph)."""
        g = g.clone()
        if lg is not None:
            lg = lg.clone()

        atom_feats = g.ndata["atom_features"]
        if "atomic_number" in g.ndata:
            atomic_numbers = g.ndata["atomic_number"].view(-1).long()
        else:
            atomic_numbers = self._infer_atomic_numbers(atom_feats)

        (
            perturbed_feats,
            mask_indices,
            mask_token_flags,
            gt_species,
        ) = self.perturb_atom_types(atomic_numbers, atom_feats)

        g.ndata["atom_features"] = perturbed_feats
        g.ndata["ssl_mask_indices"] = mask_indices
        g.ndata["ssl_mask_token"] = mask_token_flags
        g.ndata["ssl_gt_atomic_number"] = gt_species.clamp(
            min=0, max=self.num_species - 1
        )

        n_atoms = g.num_nodes()
        edge_dtype = g.edata["r"].dtype if g.num_edges() > 0 else atom_feats.dtype
        if n_atoms > 0 and self.coord_noise_sigma > 0.0:
            delta_coords = (
                torch.randn((n_atoms, 3), dtype=edge_dtype)
                * self.coord_noise_sigma
            )
            if g.num_edges() > 0:
                u, v = g.edges()
                noisy_r = g.edata["r"] + (delta_coords[v] - delta_coords[u])
                g.edata["r"] = noisy_r
                if lg is not None and lg.num_nodes() == g.num_edges():
                    lg.ndata["r"] = noisy_r
                    if lg.num_edges() > 0:
                        lg.apply_edges(compute_bond_cosines)
        else:
            delta_coords = torch.zeros((n_atoms, 3), dtype=edge_dtype)

        g.ndata["ssl_delta_coords_gt"] = delta_coords

        if "V" in g.ndata and g.ndata["V"].numel() > 0:
            vol = float(g.ndata["V"][0].item())
        else:
            vol = float(torch.abs(torch.det(lat.float())).item())
        vol_per_atom = torch.tensor(
            vol / max(1, n_atoms), dtype=edge_dtype
        )

        return g, lg, lat, vol_per_atom


class SSLStructureDataset(Dataset):
    """Wraps a StructureDataset or TorchLMDBDataset to apply on-the-fly SSL perturbations."""

    def __init__(
        self,
        base_dataset: Dataset,
        perturbation: CrystalSSLPerturbation,
        line_graph: bool = True,
    ):
        """Initialize SSL dataset wrapper."""
        self.base_dataset = base_dataset
        self.perturbation = perturbation
        self.line_graph = line_graph
        self.ids = getattr(base_dataset, "ids", list(range(len(base_dataset))))
        self.prepare_batch = getattr(base_dataset, "prepare_batch", None)

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        sample = self.base_dataset[idx]
        if self.line_graph:
            g, lg, lat, _ = sample
            return self.perturbation.perturb_dgl_graph(g, lg, lat)
        g, lat, _ = sample
        g_p, _, lat_p, vol_per_atom = self.perturbation.perturb_dgl_graph(
            g, None, lat
        )
        return g_p, lat_p, vol_per_atom

    def close(self):
        """Close underlying LMDB environment if present."""
        if hasattr(self.base_dataset, "close"):
            self.base_dataset.close()

    @staticmethod
    def collate(samples: List[Tuple[dgl.DGLGraph, torch.Tensor, torch.Tensor]]):
        """Collate crystal graphs without line graphs."""
        graphs, lattices, labels = map(list, zip(*samples))
        return dgl.batch(graphs), torch.stack(lattices), torch.stack(labels)

    @staticmethod
    def collate_line_graph(
        samples: List[
            Tuple[dgl.DGLGraph, dgl.DGLGraph, torch.Tensor, torch.Tensor]
        ]
    ):
        """Collate crystal graphs and line graphs."""
        graphs, line_graphs, lattices, labels = map(list, zip(*samples))
        return (
            dgl.batch(graphs),
            dgl.batch(line_graphs),
            torch.stack(lattices),
            torch.stack(labels),
        )


def _load_atoms_from_file(file_path: str, file_format: str) -> Atoms:
    if file_format == "poscar":
        return Atoms.from_poscar(file_path)
    if file_format == "cif":
        return Atoms.from_cif(file_path)
    if file_format == "xyz":
        return Atoms.from_xyz(file_path, box_size=500)
    if file_format == "pdb":
        return Atoms.from_pdb(file_path, max_lat=500)
    raise NotImplementedError("File format not implemented", file_format)


def load_ssl_dataset_array(
    root_dir: Optional[str] = None,
    csv_path: Optional[str] = None,
    dataset_name: Optional[str] = None,
    file_format: str = "poscar",
    cif_col: str = "cif",
    id_col: str = "material_id",
    id_key: str = "jid",
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load crystal structures for unlabeled SSL pretraining."""
    dataset: List[Dict[str, Any]] = []

    if csv_path is not None:
        df = pd.read_csv(csv_path)
        if limit is not None:
            df = df.iloc[:limit]
        for idx, row in df.iterrows():
            cif_str = str(row[cif_col])
            atoms = Atoms.from_cif(from_string=cif_str)
            jid = str(row[id_col]) if id_col in row else f"sample_{idx}"
            dataset.append(
                {
                    "jid": jid,
                    "atoms": atoms.to_dict(),
                    "target": 0.0,
                }
            )
        return dataset

    if root_dir is not None:
        id_prop_json = os.path.join(root_dir, "id_prop.json")
        id_prop_json_zip = os.path.join(root_dir, "id_prop.json.zip")
        id_prop_csv = os.path.join(root_dir, "id_prop.csv")

        if os.path.exists(id_prop_json_zip):
            dat = json.loads(
                zipfile.ZipFile(id_prop_json_zip).read("id_prop.json")
            )
            for idx, entry in enumerate(dat):
                if limit is not None and idx >= limit:
                    break
                dataset.append(
                    {
                        "jid": entry.get(id_key, f"sample_{idx}"),
                        "atoms": entry["atoms"],
                        "target": 0.0,
                    }
                )
            return dataset

        if os.path.exists(id_prop_json):
            dat = loadjson(id_prop_json)
            for idx, entry in enumerate(dat):
                if limit is not None and idx >= limit:
                    break
                dataset.append(
                    {
                        "jid": entry.get(id_key, f"sample_{idx}"),
                        "atoms": entry["atoms"],
                        "target": 0.0,
                    }
                )
            return dataset

        if os.path.exists(id_prop_csv):
            with open(id_prop_csv, "r") as f:
                rows = [row for row in csv.reader(f) if row]
            for idx, row in enumerate(rows):
                if limit is not None and idx >= limit:
                    break
                file_name = row[0]
                file_path = os.path.join(root_dir, file_name)
                atoms = _load_atoms_from_file(file_path, file_format)
                dataset.append(
                    {
                        "jid": file_name,
                        "atoms": atoms.to_dict(),
                        "target": 0.0,
                    }
                )
            return dataset

        # Fallback: scan folder directly for structure files without id_prop
        root = Path(root_dir)
        struct_files = sorted(
            p for p in root.iterdir() if p.is_file() and not p.name.endswith(".json")
        )
        for idx, path in enumerate(struct_files):
            if limit is not None and idx >= limit:
                break
            try:
                atoms = _load_atoms_from_file(str(path), file_format)
                dataset.append(
                    {
                        "jid": path.name,
                        "atoms": atoms.to_dict(),
                        "target": 0.0,
                    }
                )
            except Exception:
                continue
        if dataset:
            return dataset
        raise FileNotFoundError(
            f"No valid structure files or id_prop files found in {root_dir}"
        )

    if dataset_name is not None:
        raw = jdata(dataset_name)
        if limit is not None:
            raw = raw[:limit]
        for idx, entry in enumerate(raw):
            dataset.append(
                {
                    "jid": entry.get(id_key, f"sample_{idx}"),
                    "atoms": entry["atoms"],
                    "target": 0.0,
                }
            )
        return dataset

    raise ValueError(
        "Provide one of `root_dir`, `csv_path`, or `dataset_name`."
    )
