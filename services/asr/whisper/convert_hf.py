"""HF Whisper checkpoint (model.safetensors + config.json) -> mlx_whisper float16 weights, with the checkpoint's own
alignment heads (generation_config.json) stored in the weights (mlx_whisper keeps them as a parameter).
Usage: .venv/bin/python -I services/asr/whisper/convert_hf.py SRC_DIR OUT_DIR [dtype]   (then save_q8.py on OUT_DIR)"""
import json, sys
from dataclasses import asdict
from pathlib import Path
import mlx.core as mx
from mlx.utils import tree_flatten
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "mlx-whisper/src/whisper"))   # ain-soph/mlx-examples checkout
import convert as C

src, out = Path(sys.argv[1]), Path(sys.argv[2])
dtype = getattr(mx, sys.argv[3] if len(sys.argv) > 3 else "float16")
model = C.convert(str(src), dtype)
heads = json.loads((src / "generation_config.json").read_text())["alignment_heads"]
import numpy as np
model.alignment_heads = mx.array(np.array(heads, dtype=np.int64))
cfg = asdict(model.dims); cfg["model_type"] = "whisper"
out.mkdir(parents=True, exist_ok=True)
mx.save_safetensors(str(out / "weights.safetensors"), dict(tree_flatten(model.parameters())), metadata={"format": "mlx"})
(out / "config.json").write_text(json.dumps(cfg, indent=4))
print(cfg, "heads", heads)
