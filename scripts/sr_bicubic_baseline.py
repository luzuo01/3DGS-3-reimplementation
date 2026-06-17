import csv
import os
import time
from argparse import ArgumentParser

import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from scene.cameras import Camera
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim


def camera_at_resolution(cam, height, width):
    return Camera(
        colmap_id=cam.colmap_id,
        R=cam.R,
        T=cam.T,
        FoVx=cam.FoVx,
        FoVy=cam.FoVy,
        image_name=cam.image_name,
        uid=cam.uid,
        resolution=(height, width),
        data_device=cam.data_device,
    )


def timed_render(cam, gaussians, pipe, background, kernel_size):
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        image = torch.clamp(render(cam, gaussians, pipe, background, kernel_size)["render"], 0.0, 1.0)
    torch.cuda.synchronize()
    return image, time.perf_counter() - start


def main():
    parser = ArgumentParser(description="4x bicubic super-resolution baseline for trained 3DGS renders")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--split", choices=["test", "train"], default="test")
    parser.add_argument("--scale", type=int, default=4)
    parser.add_argument("--lr_width", type=int, default=640)
    parser.add_argument("--max_images", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="")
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

    cameras = scene.getTestCameras() if args.split == "test" else scene.getTrainCameras()
    if args.max_images is not None:
        cameras = cameras[:args.max_images]

    iteration_label = scene.loaded_iter if scene.loaded_iter is not None else args.iteration
    out_dir = args.output_dir or os.path.join(
        dataset.model_path,
        f"sr_bicubic_x{args.scale}_iteration_{iteration_label}",
    )
    dirs = {
        "lr": os.path.join(out_dir, "lr"),
        "bicubic": os.path.join(out_dir, "bicubic_x4"),
        "hr_ref": os.path.join(out_dir, "hr_reference"),
        "compare": os.path.join(out_dir, "compare"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)

    rows = []
    total_l1 = 0.0
    total_psnr = 0.0
    total_ssim = 0.0
    total_lr_time = 0.0
    total_hr_time = 0.0

    for idx, cam in enumerate(tqdm(cameras, desc=f"SR bicubic {args.split}")):
        aspect = cam.image_height / cam.image_width
        lr_w = args.lr_width
        lr_h = int(round(lr_w * aspect))
        lr_h = max(2, lr_h // 2 * 2)
        hr_h = lr_h * args.scale
        hr_w = lr_w * args.scale

        lr_cam = camera_at_resolution(cam, lr_h, lr_w)
        hr_cam = camera_at_resolution(cam, hr_h, hr_w)

        lr, lr_time = timed_render(lr_cam, gaussians, pipe, background, kernel_size)
        hr_ref, hr_time = timed_render(hr_cam, gaussians, pipe, background, kernel_size)
        torch.cuda.synchronize()
        up_start = time.perf_counter()
        bicubic = F.interpolate(
            lr.unsqueeze(0),
            size=(hr_h, hr_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0).clamp(0.0, 1.0)
        torch.cuda.synchronize()
        sr_time = lr_time + (time.perf_counter() - up_start)

        l1_value = l1_loss(bicubic, hr_ref).mean().item()
        psnr_value = psnr(bicubic, hr_ref).mean().item()
        ssim_value = ssim(bicubic, hr_ref).mean().item()

        name = f"{idx:04d}_{cam.image_name}"
        save_image(lr, os.path.join(dirs["lr"], f"{name}.png"))
        save_image(bicubic, os.path.join(dirs["bicubic"], f"{name}.png"))
        save_image(hr_ref, os.path.join(dirs["hr_ref"], f"{name}.png"))
        save_image(torch.cat([bicubic, hr_ref], dim=2), os.path.join(dirs["compare"], f"{name}_bicubic_vs_hr.png"))

        rows.append({
            "index": idx,
            "image_name": cam.image_name,
            "lr_resolution": f"{lr_w}x{lr_h}",
            "hr_resolution": f"{hr_w}x{hr_h}",
            "l1": l1_value,
            "psnr": psnr_value,
            "ssim": ssim_value,
            "sr_seconds": sr_time,
            "hr_seconds": hr_time,
            "sr_fps": 1.0 / sr_time if sr_time > 0 else 0.0,
            "hr_fps": 1.0 / hr_time if hr_time > 0 else 0.0,
        })
        total_l1 += l1_value
        total_psnr += psnr_value
        total_ssim += ssim_value
        total_lr_time += sr_time
        total_hr_time += hr_time

    count = max(len(rows), 1)
    summary = {
        "split": args.split,
        "count": len(rows),
        "scale": args.scale,
        "lr_width": args.lr_width,
        "l1": total_l1 / count,
        "psnr": total_psnr / count,
        "ssim": total_ssim / count,
        "sr_fps": count / total_lr_time if total_lr_time > 0 else 0.0,
        "hr_fps": count / total_hr_time if total_hr_time > 0 else 0.0,
    }

    with open(os.path.join(out_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(
        f"Bicubic x{args.scale}: count={summary['count']} "
        f"PSNR={summary['psnr']:.4f} SSIM={summary['ssim']:.4f} "
        f"SR_FPS={summary['sr_fps']:.2f} HR_FPS={summary['hr_fps']:.2f}"
    )
    print(f"Saved baseline outputs to: {out_dir}")


if __name__ == "__main__":
    main()
