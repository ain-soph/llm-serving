"""lab260/TTS-Suitability-Classifier model.onnx -> torch/model.safetensors with named PyTorch weights for tts_suitability.py.
Every weight is read from the ONNX graph by the node that consumes it (anonymous MatMul / Conv initializers and
Identity aliases resolved); the pooling constants (frame count of the export trace) are stored as metadata.
Usage (needs the onnx package, which has no Python 3.15 wheel: run it with any Python <= 3.14 + onnx, numpy, torch,
safetensors): python -I convert_tts_suitability.py ~/models/tts-suitability-classifier/model.onnx \
    ~/models/tts-suitability-classifier/torch/model.safetensors"""
import json, re, sys
import numpy as np, onnx, torch
from onnx import numpy_helper
from safetensors.torch import save_file

m = onnx.load(sys.argv[1])
g = m.graph
init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
alias = {n.output[0]: n.input[0] for n in g.node if n.op_type == "Identity"}
consts = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node if n.op_type == "Constant"}
def val(name):
    while name in alias: name = alias[name]
    return init[name] if name in init else consts[name]
W = {}
def put(key, a):
    assert key not in W, key
    W[key] = torch.from_numpy(np.ascontiguousarray(a.astype(np.float32)))
for n in g.node:
    nm = n.name
    if n.op_type == "Conv":
        if "/feature_extractor/layers/" in nm:
            i = int(re.search(r"layers\.(\d+)/conv", nm).group(1)); p = f"fe.{i}.conv"
        elif "/pos_encoder/" in nm:
            p = "pos.conv"
        else:
            raise SystemExit(nm)
        put(p + ".weight", val(n.input[1])); put(p + ".bias", val(n.input[2]))
    elif n.op_type == "LayerNormalization":
        if "/feature_extractor/layers/" in nm:
            p = "fe.%d.ln" % int(re.search(r"layers\.(\d+)/layer_norm", nm).group(1))
        elif "/post_extract_layer_norm/" in nm:
            p = "post_ln"
        elif "/encoder/layer_norm/" in nm:
            p = "final_ln"
        else:
            mm = re.search(r"/encoder/layers\.(\d+)/(self_attn|ffn)_layer_norm/", nm)
            p = f"layers.{mm.group(1)}.{'attn' if mm.group(2) == 'self_attn' else 'ffn'}_ln"
        eps = [onnx.helper.get_attribute_value(a) for a in n.attribute if a.name == "epsilon"][0]
        assert abs(eps - 1e-5) < 1e-9, eps
        put(p + ".weight", val(n.input[1])); put(p + ".bias", val(n.input[2]))
    elif n.op_type == "MatMul" and not "/sdpa/" in nm:
        mm = re.search(r"/encoder/layers\.(\d+)/(self_attn/(q|k|v|output)_proj|ffn/(inner|output)_proj)/MatMul", nm)
        if mm:
            sub = mm.group(3) or ("ffn_" + mm.group(4))
            p = f"layers.{mm.group(1)}.{sub}"
        elif "/model_dim_proj/" in nm:
            p = "proj"
        elif "/final_proj/" in nm:
            p = "head"
        else:
            raise SystemExit(nm)
        put(p + ".weight", val(n.input[1]).T)   # ONNX MatMul x @ W[in, out] -> nn.Linear weight [out, in]
        adds = [x for x in g.node if x.op_type == "Add" and n.output[0] in x.input]
        b = [x for x in adds[0].input if x != n.output[0]][0]
        put(p + ".bias", val(b))
pool = {k: consts[k].tolist() for k in ("/Constant_4_output_0", "/Constant_6_output_0")}
meta = {"source": "lab260/TTS-Suitability-Classifier model.onnx", "pool_frames": str(int(pool["/Constant_4_output_0"][0][0])),
        "pool_divisor": str(float(pool["/Constant_6_output_0"][0][0]))}
save_file(W, sys.argv[2], metadata=meta)
print(len(W), "tensors", sum(v.numel() for v in W.values()), meta)
