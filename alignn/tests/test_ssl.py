"""Tests for MCMD self-supervised learning compatibility in ALIGNN."""

import pytest

torch = pytest.importorskip("torch")
dgl = pytest.importorskip("dgl")
jarvis_atoms = pytest.importorskip("jarvis.core.atoms")

from alignn.graphs import Graph, StructureDataset
from alignn.models.alignn import ALIGNN, ALIGNNConfig
from alignn.models.alignn_atomwise import ALIGNNAtomWise, ALIGNNAtomWiseConfig
from alignn.models.ssl import (
    ALIGNNSSL,
    ALIGNNSSLConfig,
    load_pretrained_backbone,
)
from alignn.ssl_data import CrystalSSLPerturbation


def _sample_crystal_graph():
    box = [[2.715, 2.715, 0], [0, 2.715, 2.715], [2.715, 0, 2.715]]
    coords = [[0, 0, 0], [0.25, 0.25, 0.25]]
    elements = ["Si", "Si"]
    atoms = jarvis_atoms.Atoms(
        lattice_mat=box, coords=coords, elements=elements
    )
    g, lg = Graph.atom_dgl_multigraph(
        atoms=atoms,
        cutoff=5.0,
        max_neighbors=12,
        atom_features="cgcnn",
        compute_line_graph=True,
    )
    lat = torch.tensor(atoms.lattice_mat, dtype=torch.float32)
    return g, lg, lat


def test_backbone_forward_unchanged_and_return_features():
    g, lg, lat = _sample_crystal_graph()

    model = ALIGNN(ALIGNNConfig(name="alignn", hidden_features=32, alignn_layers=2, gcn_layers=2))
    model.eval()
    with torch.no_grad():
        out_default = model((g, lg, lat))
        out_feat, feats = model((g, lg, lat), return_features=True)

    assert torch.allclose(out_default, out_feat)
    assert feats["h_nodes"].shape == (g.num_nodes(), 32)
    assert feats["h_edges"].shape == (g.num_edges(), 32)
    assert feats["h_graph"].shape == (1, 32)


def test_ssl_perturbation_and_loss_alignn_and_atomwise(tmp_path):
    g, lg, lat = _sample_crystal_graph()
    pert = CrystalSSLPerturbation(
        atom_features="cgcnn", mask_ratio=0.5, coord_noise_sigma=0.05
    )
    g_p, lg_p, lat_p, vol_per_atom = pert.perturb_dgl_graph(g, lg, lat)

    bg = dgl.batch([g_p, g_p.clone()])
    blg = dgl.batch([lg_p, lg_p.clone()])
    blat = torch.stack([lat_p, lat_p])
    bvol = torch.stack([vol_per_atom, vol_per_atom])

    for backbone in [
        ALIGNN(
            ALIGNNConfig(
                name="alignn",
                hidden_features=32,
                alignn_layers=2,
                gcn_layers=2,
            )
        ),
        ALIGNNAtomWise(
            ALIGNNAtomWiseConfig(
                name="alignn_atomwise",
                atom_input_features=92,
                hidden_features=32,
                alignn_layers=2,
                gcn_layers=2,
                calculate_gradient=False,
                gradwise_weight=0.0,
            )
        ),
    ]:
        ssl_model = ALIGNNSSL(backbone=backbone, ssl_config=ALIGNNSSLConfig())
        out = ssl_model((bg, blg, blat))
        losses = ssl_model.compute_loss(bg, out, bvol)
        assert torch.isfinite(losses["loss"])
        losses["loss"].backward()

        ckpt_path = tmp_path / f"{backbone.config.name}_ssl.pt"
        torch.save({"model_state_dict": ssl_model.state_dict()}, ckpt_path)

        fresh = type(backbone)(backbone.config)
        info = load_pretrained_backbone(ckpt_path, fresh, strict=True)
        assert info["missing_keys"] == []
        assert info["unexpected_keys"] == []
