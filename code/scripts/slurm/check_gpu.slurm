#!/bin/bash
# Check the Slurm cluster environment on a GPU (a slice of an A100), as build_env.pbs checks
# the PBS cluster one: imports and versions, CUDA, a U-Net trained one step under autocast,
# the three pretrained Sentinel-1 encoders (from $TORCH_HOME), and the smoke test.
#   sbatch --dependency=afterok:<build_env job> scripts/slurm/check_gpu.slurm
#SBATCH -A SLURM_PROJECT
#SBATCH -p gpu-a100-mig
#SBATCH --gres=gpu:1g.10gb:1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:45:00
#SBATCH -J checkgpu
#SBATCH -o /data/gpfs/projects/SLURM_PROJECT/vinuni/logs/%x_%j.out
source /data/gpfs/projects/SLURM_PROJECT/vinuni/code/scripts/slurm/env.sh
cd "$V/code"
python - <<'PY'
import numpy, peft, rasterio, segmentation_models_pytorch as smp, timm, torch, torchgeo, torchvision
print("torch", torch.__version__, "CUDA", torch.version.cuda, "cuDNN", torch.backends.cudnn.version(),
      "available", torch.cuda.is_available())
print("device", torch.cuda.get_device_name(0))
print("torchvision", torchvision.__version__, "torchgeo", torchgeo.__version__, "smp", smp.__version__,
      "peft", peft.__version__, "timm", timm.__version__, "numpy", numpy.__version__,
      "rasterio", rasterio.__version__, "GDAL", rasterio.__gdal_version__)
x = torch.randn(8, 512, 512, device="cuda")
print("CUDA matmul", float((x @ x.transpose(-1, -2)).mean()))
m = smp.Unet("resnet50", encoder_weights=None, in_channels=2, classes=3).cuda()
with torch.autocast(device_type="cuda"):
    y = m(torch.randn(2, 2, 256, 256, device="cuda"))
y.float().mean().backward()
print("U-Net forward and backward under autocast:", tuple(y.shape))
PY
python - <<'PY'
import sys
sys.path.insert(0, "src")
from foundation import build_seg_model          # weights from $TORCH_HOME, the files the PBS cluster jobs load
for w in ("moco", "softcon", "decur"):
    build_seg_model(pretrained=True, in_channels=2, classes=1, weights=w)
PY
python scripts/smoke_test.py
