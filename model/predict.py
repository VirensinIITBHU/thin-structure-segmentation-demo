"""Segment solar filaments in a full-disk H-alpha image.

    python predict.py --weights resnet34_unet_native2048.pt sun.jpg
    python predict.py --weights resnet34_unet_resized512.pt --input-size 512 sun.jpg
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from unet import ResNet34UNet

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("image")
ap.add_argument("--weights", required=True)
ap.add_argument("--input-size", type=int, default=2048, help="512 for the resized512 weights")
args = ap.parse_args()

img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
if img is None:
    raise SystemExit(f"cannot read {args.image}")
if img.shape != (2048, 2048):               # the models were trained on 2048 px full-disk images
    img = cv2.resize(img, (2048, 2048), interpolation=cv2.INTER_AREA)

model = ResNet34UNet(pretrained=False, conv1_mode="sum")
model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
device = "cuda" if torch.cuda.is_available() else "cpu"
model.eval().to(device)

x = torch.from_numpy(img).float()[None, None].to(device) / 255.0
if args.input_size != 2048:
    x = F.interpolate(x, size=(args.input_size, args.input_size), mode="area")
with torch.no_grad():
    prob = torch.sigmoid(model(x))
prob = F.interpolate(prob, size=(2048, 2048), mode="bilinear", align_corners=False)
mask = (prob[0, 0] > 0.5).cpu().numpy().astype(np.uint8)

# drop connected regions smaller than 64 px
_, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
keep = stats[:, cv2.CC_STAT_AREA] >= 64
keep[0] = False
mask = keep[labels].astype(np.uint8)

out = Path(args.image).stem + "_mask.png"
cv2.imwrite(out, mask * 255)
print(f"{int(keep.sum())} filaments -> {out}")
