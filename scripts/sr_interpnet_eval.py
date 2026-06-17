import csv
import os
import time
from argparse import ArgumentParser

import kornia
import torch
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams
from gaussian_renderer import render
from mobile.model import InterpNet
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
        pkg = render(cam, gaussians, pipe, background, kernel_size)
        image = torch.clamp(pkg["render"], 0.0, 1.0)
    torch.cuda.synchronize()
    return pkg, image, time.perf_counter() - start


def yuv_to_rgb_with_reference_y(sr_y, lr_rgb, hr_size):
    lr_yuv = kornia.color.rgb_to_yuv(lr_rgb)
    up_yuv = F.interpolate(lr_yuv.unsqueeze(0), size=hr_size, mode="bicubic", align_corners=False).squeeze(0)
    out_yuv = torch.cat([sr_y, up_yuv[1:3]], dim=0)
    return torch.clamp(kornia.color.yuv_to_rgb(out_yuv), 0.0, 1.0)


def main():
    parser = ArgumentParser(description="Evaluate trained InterpNet/GASS-like 4x super sampling")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--ckpt", type=str, required=True)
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

    model = InterpNet.load_ckpt(args.ckpt).cuda().eval()

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    kernel_size = dataset.kernel_size

    cameras = scene.getTestCameras() if args.split == "test" else scene.getTrainCameras()
    if args.max_images is not None:
        cameras = cameras[:args.max_images]

    iteration_label = scene.loaded_iter if scene.loaded_iter is not None else args.iteration
    out_dir = args.output_dir or os.path.join(
        dataset.model_path,
        f"sr_interpnet_x{args.scale}_iteration_{iteration_label}",
    )
    dirs = {
        "lr": os.path.join(out_dir, "lr"),
        "interpnet": os.path.join(out_dir, "interpnet_x4"),
        "bicubic": os.path.join(out_dir, "bicubic_x4"),
        "hr_ref": os.path.join(out_dir, "hr_reference"),
        "compare": os.path.join(out_dir, "compare"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)

    rows = []
    totals = {
        "interp_l1": 0.0,
        "interp_psnr": 0.0,
        "interp_ssim": 0.0,
        "bicubic_l1": 0.0,
        "bicubic_psnr": 0.0,
        "bicubic_ssim": 0.0,
        "interp_time": 0.0,
        "bicubic_time": 0.0,
        "hr_time": 0.0,
    }

    for idx, cam in enumerate(tqdm(cameras, desc=f"InterpNet SR {args.split}")):
        aspect = cam.image_height / cam.image_width
        lr_w = args.lr_width
        lr_h = int(round(lr_w * aspect))
        lr_h = max(2, lr_h // 2 * 2)
        hr_h = lr_h * args.scale
        hr_w = lr_w * args.scale

        lr_cam = camera_at_resolution(cam, lr_h, lr_w)
        hr_cam = camera_at_resolution(cam, hr_h, hr_w)

        lrpkg, lr_rgb, lr_time = timed_render(lr_cam, gaussians, pipe, background, kernel_size)
        _, hr_ref, hr_time = timed_render(hr_cam, gaussians, pipe, background, kernel_size)

        torch.cuda.synchronize()
        bicubic_start = time.perf_counter()
        bicubic = F.interpolate(lr_rgb.unsqueeze(0), size=(hr_h, hr_w), mode="bicubic", align_corners=False).squeeze(0).clamp(0.0, 1.0)
        torch.cuda.synchronize()
        bicubic_time = lr_time + (time.perf_counter() - bicubic_start)

        lryuv = kornia.color.rgb_to_yuv(lrpkg["render"])
        lrgx_yuv = kornia.color.rgb_to_yuv(lrpkg["dcolor_dp"][0:3, ...])
        lrgy_yuv = kornia.color.rgb_to_yuv(lrpkg["dcolor_dp"][3:6, ...])
        edgemap = (kornia.filters.laplacian(lrpkg["expected_depth"][None, 0:1, :, :], 3).abs() > 0.02).float()
        model_input = torch.cat(
            [
                lryuv[None, 0:1, :, :],
                lrgx_yuv[None, 0:1, :, :],
                lrgy_yuv[None, 0:1, :, :],
                edgemap,
            ],
            dim=1,
        )

        torch.cuda.synchronize()
        interp_start = time.perf_counter()
        with torch.no_grad():
            sr_y = torch.clamp(model(model_input)[0], 0.0, 1.0)
            interp_rgb = yuv_to_rgb_with_reference_y(sr_y, lr_rgb, (hr_h, hr_w))
        torch.cuda.synchronize()
        interp_time = lr_time + (time.perf_counter() - interp_start)

        interp_l1 = l1_loss(interp_rgb, hr_ref).mean().item()
        interp_psnr = psnr(interp_rgb, hr_ref).mean().item()
        interp_ssim = ssim(interp_rgb, hr_ref).mean().item()
        bicubic_l1 = l1_loss(bicubic, hr_ref).mean().item()
        bicubic_psnr = psnr(bicubic, hr_ref).mean().item()
        bicubic_ssim = ssim(bicubic, hr_ref).mean().item()

        name = f"{idx:04d}_{cam.image_name}"
        save_image(lr_rgb, os.path.join(dirs["lr"], f"{name}.png"))
        save_image(interp_rgb, os.path.join(dirs["interpnet"], f"{name}.png"))
        save_image(bicubic, os.path.join(dirs["bicubic"], f"{name}.png"))
        save_image(hr_ref, os.path.join(dirs["hr_ref"], f"{name}.png"))
        save_image(torch.cat([bicubic, interp_rgb, hr_ref], dim=2), os.path.join(dirs["compare"], f"{name}_bicubic_interpnet_hr.png"))

        row = {
            "index": idx,
            "image_name": cam.image_name,
            "lr_resolution": f"{lr_w}x{lr_h}",
            "hr_resolution": f"{hr_w}x{hr_h}",
            "interp_l1": interp_l1,
            "interp_psnr": interp_psnr,
            "interp_ssim": interp_ssim,
            "bicubic_l1": bicubic_l1,
            "bicubic_psnr": bicubic_psnr,
            "bicubic_ssim": bicubic_ssim,
            "interp_seconds": interp_time,
            "bicubic_seconds": bicubic_time,
            "hr_seconds": hr_time,
            "interp_fps": 1.0 / interp_time if interp_time > 0 else 0.0,
            "bicubic_fps": 1.0 / bicubic_time if bicubic_time > 0 else 0.0,
            "hr_fps": 1.0 / hr_time if hr_time > 0 else 0.0,
        }
        rows.append(row)
        totals["interp_l1"] += interp_l1
        totals["interp_psnr"] += interp_psnr
        totals["interp_ssim"] += interp_ssim
        totals["bicubic_l1"] += bicubic_l1
        totals["bicubic_psnr"] += bicubic_psnr
        totals["bicubic_ssim"] += bicubic_ssim
        totals["interp_time"] += interp_time
        totals["bicubic_time"] += bicubic_time
        totals["hr_time"] += hr_time

    count = max(len(rows), 1)
    summary = {
        "split": args.split,
        "count": len(rows),
        "scale": args.scale,
        "lr_width": args.lr_width,
        "interp_l1": totals["interp_l1"] / count,
        "interp_psnr": totals["interp_psnr"] / count,
        "interp_ssim": totals["interp_ssim"] / count,
        "bicubic_l1": totals["bicubic_l1"] / count,
        "bicubic_psnr": totals["bicubic_psnr"] / count,
        "bicubic_ssim": totals["bicubic_ssim"] / count,
        "interp_fps": count / totals["interp_time"] if totals["interp_time"] > 0 else 0.0,
        "bicubic_fps": count / totals["bicubic_time"] if totals["bicubic_time"] > 0 else 0.0,
        "hr_fps": count / totals["hr_time"] if totals["hr_time"] > 0 else 0.0,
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
        f"InterpNet x{args.scale}: count={summary['count']} "
        f"PSNR={summary['interp_psnr']:.4f} SSIM={summary['interp_ssim']:.4f} FPS={summary['interp_fps']:.2f}"
    )
    print(
        f"Bicubic  x{args.scale}: PSNR={summary['bicubic_psnr']:.4f} "
        f"SSIM={summary['bicubic_ssim']:.4f} FPS={summary['bicubic_fps']:.2f}"
    )
    print(f"HR render FPS={summary['hr_fps']:.2f}")
    print(f"Saved InterpNet SR outputs to: {out_dir}")


if __name__ == "__main__":
    main()
