"""End-to-end exact geometry with disjoint batch maps and disjoint coordinate reductions."""
import json

import numpy as np
import pytest

from maxrl import full_model_extension_tiles as tiles
from maxrl.full_model_panel import method_weights
from maxrl.full_model_vectors import parameter_layout, write_puzzle_vector, write_reference_vector
from maxrl.model import load_policy
from maxrl.schema import Response


def test_local_batch_tiles_reconstruct_all_products_over_two_coordinate_stripes(tmp_path, monkeypatch):
    import torch
    monkeypatch.setattr(tiles, "BLOCK_COORDS", 7)
    monkeypatch.setattr(tiles, "TILE_WIDTH", 3)
    monkeypatch.setattr(tiles, "BLOB_LIMIT", 130)
    rng = np.random.default_rng(32551)
    p, d = 5, 21
    layout = [("model.embed_tokens.weight", 0, 3), ("model.layers.0.self_attn.q_proj.weight", 3, 9),
              ("model.layers.0.mlp.up_proj.weight", 9, 13), ("model.layers.0.self_attn.k_norm.weight", 13, 17),
              ("model.norm.weight", 17, 21)]
    subsets = {"all": np.arange(d), "attention": [*range(3,9), *range(13,17)], "mlp": list(range(9,13)),
               "final_rmsnorm": list(range(17,21))}
    candidates = rng.normal(size=(64, p, d)).astype(np.float32)
    references = rng.normal(size=(64, d)).astype(np.float32)
    candidates[rng.random((64,p)) < .4] = 0
    candidates[4] = 0
    # Four contiguous ownership blocks with unequal even/odd reference group counts.
    sets = np.split(np.arange(64), [15,34,48])
    maps, half = [], np.zeros((2,d), dtype=np.float64)
    for m, ids in enumerate(sets):
        folder = tmp_path/f"map-{m}"
        maps.append(folder)
        folder.mkdir()
        (folder/"map.json").write_text(json.dumps(dict(layout=layout,batches=ids.tolist())))
        for b in ids:
            paths = {}
            for x in range(p):
                if candidates[b,x].any():
                    paths[x] = tmp_path/f"row-{x}"
                    candidates[b,x].tofile(paths[x])
            tiles.write_batch(folder,int(b),paths,layout,p)
        for parity,s in enumerate(("even","odd")):
            selected = [b for b in ids if b%2==parity]
            local_mean = np.mean(references[selected],axis=0,dtype=np.float64).astype(np.float32)
            path = tmp_path/"reference"
            local_mean.tofile(path)
            tiles.write_reference(folder,s,path,layout)
            half[parity] += local_mean.astype(np.float64) * len(selected)/32
    weights = method_weights(np.array([1.,.25,.5,.5,.25]),
                             dict(assigned=rng.uniform(.2,2,p),known_t=rng.uniform(.5,3,p),
                                  difficulty=rng.uniform(.2,1.3,p)))
    partitions = [(0,10),(10,d)]
    # Exercise NumPy and the same torch.bmm implementation used on CUDA, locally on CPU.
    parts = [tiles.reduce_tiles(maps,layout,weights,p,slab,device=device)
             for slab,device in zip(partitions, ["cpu", torch.device("cpu")])]
    X = candidates.astype(np.float64)
    for kind,idx in subsets.items():
        g = X[:,:,idx]
        h = half[:,idx]
        R = h.mean(0)
        wanted = (g @ g.transpose(0,2,1), g @ R, h @ h.T, R@R)
        for i,expected in enumerate(wanted):
            np.testing.assert_allclose(parts[0][i][kind]+parts[1][i][kind],expected,atol=1e-12)
        for name,w in weights.items():
            variant = np.einsum("vp,bpd->vbd",w,g)
            observed = sum(out[4][kind][name] for out in parts)
            np.testing.assert_allclose(observed,variant @ variant.transpose(0,2,1),atol=1e-12)
    # Tampering in a mapped coordinate is caught during its stripe's single read.
    path = maps[0]/"batch-0"/"part-0000.f32"
    with path.open("r+b") as f:
        byte = f.read(1)
        f.seek(0)
        f.write(bytes([byte[0]^1]))
    with pytest.raises(ValueError,match="fingerprint"):
        tiles.reduce_tiles(maps,layout,weights,p,(0,1))


def test_direct_model_map_matches_registered_writer_byte_for_byte(tiny,tmp_path,monkeypatch):
    monkeypatch.setattr(tiles,"BLOCK_COORDS",97)
    monkeypatch.setattr(tiles,"BLOB_LIMIT",1200)
    model,_ = load_policy(tiny,device="cpu")
    layout = parameter_layout(model)
    d = layout[-1][2]
    def row(pid,j):
        return Response(pid,[3,4],[j,6,1],[-1,-2,-3],[1,1,1],[0,0,1],1,"tiny",f"{pid}/{j}","map")
    groups = {0:[row("a",3),row("a",4)],1:[],2:[row("c",5)]}
    tiles.write_batch_gradients(tmp_path,0,model,groups,layout,3)
    tiles.write_reference_gradients(tmp_path,"even",model,[groups[0],[],groups[2],[]],layout)
    for sub, rows, reference in [("batch-0",[groups[0],groups[2]],False),
                               ("reference-even",[[groups[0],[],groups[2],[]]],True)]:
        reader = tiles._MapRows(tmp_path/sub,d)
        try:
            actual = np.concatenate([reader.read(k,hi-lo) for k,(lo,hi)
                                    in enumerate(tiles._blocks(d,tiles.BLOCK_COORDS))],axis=1)
        finally:
            reader.close()
        for i,group in enumerate(rows):
            path = tmp_path/"expected"
            (write_reference_vector if reference else write_puzzle_vector)(model,group,path)
            assert actual[i].tobytes() == path.read_bytes()
