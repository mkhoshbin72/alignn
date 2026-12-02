"""Self-Supervised Learning (SSL) wrapper for ALIGNN without modifying backbone architecture.

Implements Masked Crystal Modeling & Denoising (MCMD):
1. Masked Atom Type Modeling (MATM): Cross-entropy on masked atom species.
2. Equivariant Coordinate Denoising (ECD): E(3)-equivariant vector prediction of 3D displacements.
3. Unit Cell Volume Regression: Global auxiliary task for normalized unit cell volume per atom.
"""

from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple, Union
import dgl
import torch
from torch import nn
from torch.nn import functional as F

from alignn.models.alignn import ALIGNN
from alignn.models.alignn_atomwise import ALIGNNAtomWise
from alignn.utils import BaseSettings


class ALIGNNSSLConfig(BaseSettings):
    """Hyperparameter schema for MCMD self-supervised pretraining."""

    name: Literal["alignn_ssl"] = "alignn_ssl"
    num_species: int = 120
    mask_ratio: float = 0.15
    mask_token_prob: float = 0.80
    random_token_prob: float = 0.10
    keep_token_prob: float = 0.10
    coord_noise_sigma: float = 0.05
    weight_atom: float = 1.0
    weight_coord: float = 5.0
    weight_volume: float = 0.1
    learnable_mask_token: bool = True


class EquivariantDenoisingHead(nn.Module):
    """E(3)-equivariant coordinate denoising head.

    Computes invariant scalar weights for each directed edge and projects them
    along normalized relative bond vectors r_ij = r_j - r_i:
        delta_r_i = sum_{j in N(i)} w_ij * (r_ij / ||r_ij||)
    """

    def __init__(self, hidden_dim: int):
        """Initialize edge scalar MLP."""
        super().__init__()
        self.edge_scalar_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        h_nodes: torch.Tensor,
        h_edges: torch.Tensor,
        edge_index: torch.Tensor,
        edge_vec: torch.Tensor,
    ) -> torch.Tensor:
        """Predict 3D atomic displacement vectors."""
        num_nodes = h_nodes.size(0)
        num_edges = edge_index.size(1)

        if num_edges == 0:
            return torch.zeros(
                num_nodes, 3, device=h_nodes.device, dtype=h_nodes.dtype
            )

        src, dst = edge_index[0], edge_index[1]

        edge_feat = torch.cat(
            [h_nodes[src], h_nodes[dst], h_edges], dim=-1
        )
        scalar_weights = self.edge_scalar_mlp(edge_feat)

        edge_dist = torch.norm(edge_vec, dim=-1, keepdim=True) + 1e-8
        unit_vec = (edge_vec / edge_dist).to(dtype=scalar_weights.dtype)

        edge_displacements = scalar_weights * unit_vec

        pred_delta = torch.zeros(
            num_nodes,
            3,
            device=h_nodes.device,
            dtype=edge_displacements.dtype,
        )
        pred_delta.index_add_(0, src, edge_displacements)
        return pred_delta.float()


class ALIGNNSSL(nn.Module):
    """Self-Supervised wrapper around an unmodified ALIGNN or ALIGNNAtomWise backbone."""

    def __init__(
        self,
        backbone: Union[ALIGNN, ALIGNNAtomWise],
        ssl_config: Optional[ALIGNNSSLConfig] = None,
    ):
        """Initialize SSL pretext heads while preserving the backbone architecture."""
        super().__init__()
        self.backbone = backbone
        self.ssl_config = ssl_config or ALIGNNSSLConfig()

        hidden_dim = backbone.config.hidden_features
        atom_input_dim = backbone.config.atom_input_features

        if self.ssl_config.learnable_mask_token:
            self.mask_atom_feat = nn.Parameter(torch.zeros(atom_input_dim))
        else:
            self.register_buffer(
                "mask_atom_feat", torch.zeros(atom_input_dim)
            )

        self.atom_type_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.ssl_config.num_species),
        )
        self.coord_denoising_head = EquivariantDenoisingHead(
            hidden_dim=hidden_dim
        )
        self.volume_head = nn.Sequential(
            nn.Linear(hidden_dim, max(1, hidden_dim // 2)),
            nn.SiLU(),
            nn.Linear(max(1, hidden_dim // 2), 1),
        )

    def forward(
        self,
        data: Union[
            Tuple[dgl.DGLGraph, dgl.DGLGraph, torch.Tensor],
            Tuple[dgl.DGLGraph, torch.Tensor],
        ],
    ) -> Dict[str, torch.Tensor]:
        """Run backbone feature extraction and all three SSL pretext heads."""
        if len(data) == 3:
            g, lg, lat = data
            has_lg = True
        else:
            g, lat = data
            lg = None
            has_lg = False

        src, dst = g.edges()
        edge_index = torch.stack([src, dst], dim=0)
        edge_vec = g.edata["r"]

        g_in = g.local_var()
        if "ssl_mask_token" in g_in.ndata:
            mask_tok = g_in.ndata["ssl_mask_token"].bool()
            if mask_tok.any():
                atom_feats = g_in.ndata["atom_features"]
                mask_vec = self.mask_atom_feat.to(
                    device=atom_feats.device, dtype=atom_feats.dtype
                )
                g_in.ndata["atom_features"] = torch.where(
                    mask_tok.unsqueeze(-1),
                    mask_vec.unsqueeze(0).expand_as(atom_feats),
                    atom_feats,
                )

        backbone_input = (g_in, lg, lat) if has_lg else (g_in, lat)
        backbone_out = self.backbone(backbone_input, return_features=True)
        if isinstance(backbone_out, tuple):
            _, feats = backbone_out
        else:
            feats = backbone_out

        h_nodes = feats["h_nodes"]
        h_edges = feats["h_edges"]
        h_graph = feats["h_graph"]

        pred_atom_logits = self.atom_type_head(h_nodes)
        pred_delta_coords = self.coord_denoising_head(
            h_nodes=h_nodes,
            h_edges=h_edges,
            edge_index=edge_index,
            edge_vec=edge_vec,
        )
        pred_volume = self.volume_head(h_graph).squeeze(-1)

        return {
            "pred_atom_logits": pred_atom_logits,
            "pred_delta_coords": pred_delta_coords,
            "pred_volume": pred_volume,
            "h_nodes": h_nodes,
            "h_edges": h_edges,
            "h_graph": h_graph,
        }

    def compute_loss(
        self,
        g: dgl.DGLGraph,
        outputs: Dict[str, torch.Tensor],
        vol_per_atom: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Compute MATM, ECD, and volume regression losses."""
        pred_logits = outputs["pred_atom_logits"]
        pred_delta = outputs["pred_delta_coords"]
        pred_vol = outputs["pred_volume"]

        mask_indices = g.ndata["ssl_mask_indices"].bool()
        gt_species = g.ndata["ssl_gt_atomic_number"].view(-1).long()

        if mask_indices.any():
            masked_logits = pred_logits[mask_indices]
            masked_targets = gt_species[mask_indices]
            loss_atom = F.cross_entropy(masked_logits, masked_targets)
            with torch.no_grad():
                pred_labels = masked_logits.argmax(dim=-1)
                atom_acc = (pred_labels == masked_targets).float().mean()
        else:
            loss_atom = torch.tensor(0.0, device=pred_logits.device)
            atom_acc = torch.tensor(1.0, device=pred_logits.device)

        gt_delta = g.ndata["ssl_delta_coords_gt"].to(
            device=pred_delta.device, dtype=pred_delta.dtype
        )
        loss_coord = F.mse_loss(pred_delta, gt_delta)

        gt_vol = vol_per_atom.view(-1).to(
            device=pred_vol.device, dtype=pred_vol.dtype
        )
        loss_vol = F.mse_loss(pred_vol.view(-1), gt_vol)

        total_loss = (
            self.ssl_config.weight_atom * loss_atom
            + self.ssl_config.weight_coord * loss_coord
            + self.ssl_config.weight_volume * loss_vol
        )

        return {
            "loss": total_loss,
            "loss_atom": loss_atom,
            "loss_coord": loss_coord,
            "loss_vol": loss_vol,
            "atom_accuracy": atom_acc,
        }


def extract_backbone_state_dict(
    state_dict: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """Extract pure backbone state_dict from a raw or SSL/DDP checkpoint."""
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module.") :]
        cleaned[k] = v

    backbone_state = {}
    for k, v in cleaned.items():
        if k.startswith("backbone."):
            backbone_state[k[len("backbone.") :]] = v

    if backbone_state:
        return backbone_state

    ssl_prefixes = (
        "atom_type_head.",
        "coord_denoising_head.",
        "volume_head.",
        "mask_atom_feat",
    )
    return {
        k: v
        for k, v in cleaned.items()
        if not any(k.startswith(p) for p in ssl_prefixes)
    }


def load_pretrained_backbone(
    checkpoint_path: Union[str, Path],
    model: nn.Module,
    device: Union[str, torch.device] = "cpu",
    strict: bool = False,
) -> Dict[str, Any]:
    """Load SSL-pretrained backbone weights into an unmodified ALIGNN/ALIGNNAtomWise model."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        raw_state = ckpt["model_state_dict"]
    elif isinstance(ckpt, dict) and "backbone_state_dict" in ckpt:
        raw_state = ckpt["backbone_state_dict"]
    else:
        raw_state = ckpt

    backbone_state = extract_backbone_state_dict(raw_state)
    missing, unexpected = model.load_state_dict(backbone_state, strict=strict)
    return {
        "num_loaded": len(backbone_state),
        "missing_keys": missing,
        "unexpected_keys": unexpected,
    }
