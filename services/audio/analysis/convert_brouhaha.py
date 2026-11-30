"""Convert the official Brouhaha checkpoint (brouhaha-vad models/best/checkpoints/best.ckpt) to a plain safetensors
state dict for services/audio/analysis/brouhaha.py. Runs in a reference env, not the serving env:
  uv venv --python 3.10 ref && uv pip install "torch==2.4.1" "pyannote.audio==3.3.0" "speechbrain<1.0" "numpy<2" safetensors
  uv pip install --no-deps -e brouhaha-vad      # github.com/marianne-m/brouhaha-vad @9132cbe (MIT)
  ref/bin/python convert_brouhaha.py brouhaha-vad/models/best/checkpoints/best.ckpt ~/models/brouhaha
The SincNet front end's 80 band-pass filters are computed here once with the official asteroid ParamSincFB code
(they depend only on the learned low/band parameters) and stored as an ordinary conv weight."""
import json, sys, hashlib
from pathlib import Path
import torch
from safetensors.torch import save_file
from pyannote.audio import Model
ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
model = Model.from_pretrained(ckpt, strict=False).eval()
sd = {k: v.detach().float().contiguous() for k, v in model.state_dict().items()}
fb = model.sincnet.conv1d[0].filterbank
with torch.no_grad():
    filt = fb.filters().detach().float().contiguous()
for k in list(sd):
    if k.startswith("sincnet.conv1d.0."): sd.pop(k)
sd["sincnet.sinc.weight"] = filt
save_file(sd, str(out / "brouhaha.safetensors"))
cfg = dict(sample_rate=16000, sincnet=dict(model.hparams.sincnet), lstm=dict(model.hparams.lstm), linear=dict(model.hparams.linear),
           duration=model.specifications.duration, classes=list(model.specifications.classes),
           snr_range=[-15, 80], c50_range=[-10, 60], vad_onset=0.78,
           source="github.com/marianne-m/brouhaha-vad@9132cbe models/best/checkpoints/best.ckpt",
           source_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(), kernel=list(filt.shape),
           receptive_field=dict(start=model.receptive_field.start, duration=model.receptive_field.duration, step=model.receptive_field.step))
(out / "config.json").write_text(json.dumps(cfg, indent=1))
print(json.dumps(cfg, indent=1)); print({k: tuple(v.shape) for k, v in sd.items()})
