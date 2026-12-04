import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import prepare_image
from .model import UNet


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description="用训练好的 FGML-DG 模型分割单张 NPZ 灰度切片")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="输出含 label 的 NPZ")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    normalization = parser.add_mutually_exclusive_group()
    normalization.add_argument("--normalized", dest="normalized", action="store_true",
                               help="输入已归一化到 [-1, 1]")
    normalization.add_argument("--raw", dest="normalized", action="store_false",
                               help="按切片强度预处理输入")
    parser.set_defaults(normalized=None)
    args = parser.parse_args()
    if args.output.suffix.lower() != ".npz":
        parser.error("--output 必须使用 .npz 后缀")
    if args.output.resolve() in (args.input.resolve(), args.checkpoint.resolve()):
        parser.error("输出必须与输入文件和模型权重使用不同路径")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = UNet(width=checkpoint["width"], num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model"])
    model.to(args.device).eval()
    with np.load(args.input, allow_pickle=False) as sample:
        image = sample["image"]
    normalized = args.normalized
    if normalized is None:
        normalized = checkpoint["input_pre_normalized"]
    tensor = prepare_image(image, checkpoint["image_size"], normalized=normalized)
    _, (probabilities,) = model(tensor.unsqueeze(0).to(args.device))
    if image.ndim == 3:
        image = image[0] if image.shape[0] == 1 else image[..., 0]
    probabilities = F.interpolate(probabilities, size=image.shape, mode="bilinear", align_corners=False)
    if checkpoint["num_classes"] == 1:
        labels = (probabilities[0, 0] > 0.5).long()
    else:
        labels = probabilities[0].argmax(dim=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as output:
        np.savez_compressed(output, label=labels.cpu().numpy())
    print(f"分割结果已保存至 {args.output.resolve()}")


if __name__ == "__main__":
    main()
