"""MSST BS-RoFormer checkpoint (.ckpt + config yaml) -> <out>/model.safetensors (float32, this port's layout) +
config.json. Needs torch only to read the pickle. Usage: convert.py CKPT YAML OUT_DIR"""
import json, sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bs_roformer_mlx import BSRoFormer, Config

ckpt, yml, out = sys.argv[1:4]
c = Config.from_msst_yaml(yml)
sd = torch.load(ckpt, map_location="cpu", weights_only=True)
sd = sd.get("state_dict", sd)
sd = {k: v.float().numpy() for k, v in sd.items()}
w = BSRoFormer.remap(sd, c)
used = sum(v.size for v in w.values())
total = sum(v.size for k, v in sd.items() if not k.endswith("rotary_embed.freqs"))
assert used == total, (used, total)
Path(out).mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(Path(out) / "model.safetensors"), {k: mx.array(np.ascontiguousarray(v)) for k, v in w.items()},
                    metadata={"source": Path(ckpt).name, "format": "bs_roformer_mlx"})
d = asdict(c); d["freqs_per_bands"] = list(c.freqs_per_bands)
(Path(out) / "config.json").write_text(json.dumps(d, indent=1))
print(f"wrote {out}: {len(w)} tensors, {used / 1e6:.2f} M parameters")
