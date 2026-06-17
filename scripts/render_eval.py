import csv
import os
from argparse import ArgumentParser

import torch
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.general_utils import safe_state


def evaluate_split(scene, gaussians, pipe, background, kernel_size, split, out_dir, max_images=None):
    cameras = scene.getTestCameras() if split == "test" else scene.getTrainCameras()
    if max_images is not None:
        cameras = cameras[:max_images]

    split_dir = os.path.join(out_dir, split)
    render_dir = os.path.join(split_dir, "renders")
    gt_dir = os.path.join(split_dir, "gt")
    os.makedirs(render_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    rows = []
    total_l1 = 0.0
    total_psnr = 0.0
    total_ssim = 0.0

    for idx, cam in enumerate(tqdm(cameras, desc=f"Rendering {split}")):
        with torch.no_grad():
            pkg = render(cam, gaussians, pipe, background, kernel_size)
            image = torch.clamp(pkg["render"], 0.0, 1.0)
            gt = torch.clamp(cam.original_image.cuda(), 0.0, 1.0)

            l1_value = l1_loss(image, gt).mean().item()
            psnr_value = psnr(image, gt).mean().item()
            ssim_value = ssim(image, gt).mean().item()

        name = f"{idx:04d}_{cam.image_name}"
        save_image(image, os.path.join(render_dir, f"{name}.png"))
        save_image(gt, os.path.join(gt_dir, f"{name}.png"))

        rows.append({
            "index": idx,
            "image_name": cam.image_name,
            "l1": l1_value,
            "psnr": psnr_value,
            "ssim": ssim_value,
        })
        total_l1 += l1_value
        total_psnr += psnr_value
        total_ssim += ssim_value

    count = max(len(rows), 1)
    summary = {
        "split": split,
        "count": len(rows),
        "l1": total_l1 / count,
        "psnr": total_psnr / count,
        "ssim": total_ssim / count,
    }

    with open(os.path.join(split_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "image_name", "l1", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(rows)

    return summary


def main():
    parser = ArgumentParser(description="Render and evaluate a trained 3DGS checkpoint")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--split", choices=["test", "train", "both"], default="test")
    parser.add_argument("--output_dir", type=str, default="")
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    safe_state(args.quiet)

    dataset = lp.extract(args)
    pipe = pp.extract(args)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size

    iteration_label = scene.loaded_iter if scene.loaded_iter is not None else args.iteration
    out_dir = args.output_dir or os.path.join(dataset.model_path, f"eval_iteration_{iteration_label}")
    os.makedirs(out_dir, exist_ok=True)

    splits = ["test", "train"] if args.split == "both" else [args.split]
    summaries = [
        evaluate_split(scene, gaussians, pipe, background, kernel_size, split, out_dir, args.max_images)
        for split in splits
    ]

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "count", "l1", "psnr", "ssim"])
        writer.writeheader()
        writer.writerows(summaries)

    for item in summaries:
        print(
            f"{item['split']}: count={item['count']} "
            f"L1={item['l1']:.6f} PSNR={item['psnr']:.4f} SSIM={item['ssim']:.4f}"
        )
    print(f"Saved renders and metrics to: {out_dir}")


if __name__ == "__main__":
    main()
