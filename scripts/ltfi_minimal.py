import csv
import os
import random
import time
from argparse import ArgumentParser

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm

from arguments import ModelParams, PipelineParams
from gaussian_renderer import render
from scene import GaussianModel, Scene
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.loss_utils import l1_loss, ssim
from utils.motion_vectors import CudaForwardMotionVector
from mv_tools.fwd_warper import depth_aware_forward_warp


class TinyLTFI(nn.Module):
    def __init__(self, channels=32):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(6, channels, 3, padding=1),
            nn.PReLU(channels),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.PReLU(channels),
        )
        self.down = nn.Sequential(
            nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1),
            nn.PReLU(channels * 2),
            nn.Conv2d(channels * 2, channels * 2, 3, padding=1),
            nn.PReLU(channels * 2),
        )
        self.up = nn.ConvTranspose2d(channels * 2, channels, 2, stride=2)
        self.out = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.PReLU(channels),
            nn.Conv2d(channels, 3, 3, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, prev_img, next_img):
        x = torch.cat([prev_img, next_img], dim=1)
        e1 = self.enc1(x)
        d = self.down(e1)
        u = self.up(d)
        if u.shape[-2:] != e1.shape[-2:]:
            u = F.interpolate(u, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        residual = self.out(torch.cat([u, e1], dim=1))
        avg = 0.5 * (prev_img + next_img)
        return torch.clamp(0.5 * avg + 0.5 * residual, 0.0, 1.0)


def render_pkg(cam, gaussians, pipe, background, kernel_size, size):
    with torch.no_grad():
        pkg = render(cam, gaussians, pipe, background, kernel_size, resolution=size)
    pkg["render"] = torch.clamp(pkg["render"], 0.0, 1.0)
    return pkg


def render_rgb(cam, gaussians, pipe, background, kernel_size, size):
    return render_pkg(cam, gaussians, pipe, background, kernel_size, size)["render"]


def make_triplets(cameras):
    triplets = []
    for idx in range(1, len(cameras) - 1):
        triplets.append((idx - 1, idx, idx + 1))
    return triplets


def render_triplet(cameras, triplet, gaussians, pipe, background, kernel_size, size):
    a, b, c = triplet
    prev_pkg = render_pkg(cameras[a], gaussians, pipe, background, kernel_size, size)
    mid_pkg = render_pkg(cameras[b], gaussians, pipe, background, kernel_size, size)
    next_pkg = render_pkg(cameras[c], gaussians, pipe, background, kernel_size, size)
    return prev_pkg, mid_pkg, next_pkg


def forward_motion_vector_at_depth_size(pre_cam, pre_depth_map, post_cam):
    height, width = pre_depth_map.shape[-2:]
    old_width, old_height = pre_cam.image_width, pre_cam.image_height
    try:
        pre_cam.image_width = width
        pre_cam.image_height = height
        return CudaForwardMotionVector(pre_cam, pre_depth_map, post_cam)
    finally:
        pre_cam.image_width = old_width
        pre_cam.image_height = old_height


def motion_compensated_mid(prev_cam, mid_cam, next_cam, prev_pkg, next_pkg):
    prev_img = prev_pkg["render"]
    next_img = next_pkg["render"]
    prev_depth = prev_pkg["expected_depth"]
    next_depth = next_pkg["expected_depth"]

    prev_mv, prev_projected_depth = forward_motion_vector_at_depth_size(prev_cam, prev_depth, mid_cam)
    next_mv, next_projected_depth = forward_motion_vector_at_depth_size(next_cam, next_depth, mid_cam)

    prev_warped, prev_mask = depth_aware_forward_warp(prev_img, prev_mv.permute(2, 0, 1), prev_projected_depth.permute(2, 0, 1))
    next_warped, next_mask = depth_aware_forward_warp(next_img, next_mv.permute(2, 0, 1), next_projected_depth.permute(2, 0, 1))

    prev_rgb, prev_occ = prev_warped[:3], prev_warped[3:4].clamp(0.0, 1.0)
    next_rgb, next_occ = next_warped[:3], next_warped[3:4].clamp(0.0, 1.0)
    weights = prev_occ + next_occ
    warped = (prev_rgb * prev_occ + next_rgb * next_occ) / weights.clamp_min(1e-6)
    fallback = 0.5 * (prev_img + next_img)
    valid = (weights > 0.0).float()
    return torch.clamp(warped * valid + fallback * (1.0 - valid), 0.0, 1.0), valid


def train(args, scene, gaussians, pipe, background, kernel_size):
    cameras = scene.getTrainCameras()
    triplets = make_triplets(cameras)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    model = TinyLTFI(args.channels).cuda().train()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    os.makedirs(args.output_dir, exist_ok=True)

    for step in tqdm(range(1, args.iterations + 1), desc="Training TinyLTFI"):
        triplet = random.choice(triplets)
        prev_pkg, mid_pkg, next_pkg = render_triplet(
            cameras, triplet, gaussians, pipe, background, kernel_size, (args.height, args.width)
        )
        prev_img, mid_img, next_img = prev_pkg["render"], mid_pkg["render"], next_pkg["render"]
        pred = model(prev_img.unsqueeze(0), next_img.unsqueeze(0))[0]
        loss = F.charbonnier_loss(pred, mid_img) if hasattr(F, "charbonnier_loss") else torch.sqrt((pred - mid_img).pow(2) + 1e-6).mean()
        loss = loss + 0.2 * (1.0 - ssim(pred, mid_img).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % args.log_interval == 0:
            print(f"step={step} loss={loss.item():.6f}")
        if step % args.save_interval == 0:
            torch.save({"model_state_dict": model.state_dict(), "channels": args.channels}, os.path.join(args.output_dir, f"ltfi_{step}.pth"))

    ckpt = os.path.join(args.output_dir, "ltfi_final.pth")
    torch.save({"model_state_dict": model.state_dict(), "channels": args.channels}, ckpt)
    print(f"Saved TinyLTFI checkpoint to: {ckpt}")
    return ckpt


def evaluate(args, ckpt, scene, gaussians, pipe, background, kernel_size):
    model = TinyLTFI(args.channels).cuda().eval()
    state = torch.load(ckpt, weights_only=True)
    model.load_state_dict(state["model_state_dict"])

    cameras = scene.getTestCameras()
    triplets = make_triplets(cameras)
    if args.max_eval_triplets:
        triplets = triplets[: args.max_eval_triplets]

    eval_dir = os.path.join(args.output_dir, "eval")
    dirs = {
        "prev": os.path.join(eval_dir, "prev"),
        "next": os.path.join(eval_dir, "next"),
        "gt_mid": os.path.join(eval_dir, "gt_mid"),
        "avg": os.path.join(eval_dir, "avg_baseline"),
        "warp": os.path.join(eval_dir, "motion_warp"),
        "ltfi": os.path.join(eval_dir, "ltfi"),
        "compare": os.path.join(eval_dir, "compare"),
    }
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)

    rows = []
    totals = {
        "avg_l1": 0.0,
        "avg_psnr": 0.0,
        "avg_ssim": 0.0,
        "warp_l1": 0.0,
        "warp_psnr": 0.0,
        "warp_ssim": 0.0,
        "ltfi_l1": 0.0,
        "ltfi_psnr": 0.0,
        "ltfi_ssim": 0.0,
        "avg_time": 0.0,
        "warp_time": 0.0,
        "ltfi_time": 0.0,
    }

    for i, triplet in enumerate(tqdm(triplets, desc="Evaluating TinyLTFI")):
        prev_pkg, mid_pkg, next_pkg = render_triplet(
            cameras, triplet, gaussians, pipe, background, kernel_size, (args.height, args.width)
        )
        prev_img, mid_img, next_img = prev_pkg["render"], mid_pkg["render"], next_pkg["render"]

        torch.cuda.synchronize()
        avg_start = time.perf_counter()
        avg_pred = 0.5 * (prev_img + next_img)
        torch.cuda.synchronize()
        avg_time = time.perf_counter() - avg_start

        torch.cuda.synchronize()
        warp_start = time.perf_counter()
        with torch.no_grad():
            warp_pred, _ = motion_compensated_mid(
                cameras[triplet[0]], cameras[triplet[1]], cameras[triplet[2]], prev_pkg, next_pkg
            )
        torch.cuda.synchronize()
        warp_time = time.perf_counter() - warp_start

        torch.cuda.synchronize()
        ltfi_start = time.perf_counter()
        with torch.no_grad():
            ltfi_pred = model(prev_img.unsqueeze(0), next_img.unsqueeze(0))[0]
        torch.cuda.synchronize()
        ltfi_time = time.perf_counter() - ltfi_start

        row = {
            "index": i,
            "prev": triplet[0],
            "mid": triplet[1],
            "next": triplet[2],
            "avg_l1": l1_loss(avg_pred, mid_img).mean().item(),
            "avg_psnr": psnr(avg_pred, mid_img).mean().item(),
            "avg_ssim": ssim(avg_pred, mid_img).mean().item(),
            "warp_l1": l1_loss(warp_pred, mid_img).mean().item(),
            "warp_psnr": psnr(warp_pred, mid_img).mean().item(),
            "warp_ssim": ssim(warp_pred, mid_img).mean().item(),
            "ltfi_l1": l1_loss(ltfi_pred, mid_img).mean().item(),
            "ltfi_psnr": psnr(ltfi_pred, mid_img).mean().item(),
            "ltfi_ssim": ssim(ltfi_pred, mid_img).mean().item(),
            "avg_seconds": avg_time,
            "warp_seconds": warp_time,
            "ltfi_seconds": ltfi_time,
            "avg_fps": 1.0 / avg_time if avg_time > 0 else 0.0,
            "warp_fps": 1.0 / warp_time if warp_time > 0 else 0.0,
            "ltfi_fps": 1.0 / ltfi_time if ltfi_time > 0 else 0.0,
        }
        rows.append(row)
        totals["avg_l1"] += row["avg_l1"]
        totals["avg_psnr"] += row["avg_psnr"]
        totals["avg_ssim"] += row["avg_ssim"]
        totals["warp_l1"] += row["warp_l1"]
        totals["warp_psnr"] += row["warp_psnr"]
        totals["warp_ssim"] += row["warp_ssim"]
        totals["ltfi_l1"] += row["ltfi_l1"]
        totals["ltfi_psnr"] += row["ltfi_psnr"]
        totals["ltfi_ssim"] += row["ltfi_ssim"]
        totals["avg_time"] += avg_time
        totals["warp_time"] += warp_time
        totals["ltfi_time"] += ltfi_time

        name = f"{i:04d}_{triplet[0]}_{triplet[1]}_{triplet[2]}"
        save_image(prev_img, os.path.join(dirs["prev"], f"{name}.png"))
        save_image(next_img, os.path.join(dirs["next"], f"{name}.png"))
        save_image(mid_img, os.path.join(dirs["gt_mid"], f"{name}.png"))
        save_image(avg_pred, os.path.join(dirs["avg"], f"{name}.png"))
        save_image(warp_pred, os.path.join(dirs["warp"], f"{name}.png"))
        save_image(ltfi_pred, os.path.join(dirs["ltfi"], f"{name}.png"))
        save_image(
            torch.cat([avg_pred, warp_pred, ltfi_pred, mid_img], dim=2),
            os.path.join(dirs["compare"], f"{name}_avg_warp_ltfi_gt.png"),
        )

    count = max(len(rows), 1)
    summary = {
        "count": len(rows),
        "width": args.width,
        "height": args.height,
        "avg_l1": totals["avg_l1"] / count,
        "avg_psnr": totals["avg_psnr"] / count,
        "avg_ssim": totals["avg_ssim"] / count,
        "warp_l1": totals["warp_l1"] / count,
        "warp_psnr": totals["warp_psnr"] / count,
        "warp_ssim": totals["warp_ssim"] / count,
        "ltfi_l1": totals["ltfi_l1"] / count,
        "ltfi_psnr": totals["ltfi_psnr"] / count,
        "ltfi_ssim": totals["ltfi_ssim"] / count,
        "avg_fps": count / totals["avg_time"] if totals["avg_time"] > 0 else 0.0,
        "warp_fps": count / totals["warp_time"] if totals["warp_time"] > 0 else 0.0,
        "ltfi_fps": count / totals["ltfi_time"] if totals["ltfi_time"] > 0 else 0.0,
    }

    with open(os.path.join(eval_dir, "metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    with open(os.path.join(eval_dir, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        writer.writeheader()
        writer.writerow(summary)

    print(
        f"Avg baseline: PSNR={summary['avg_psnr']:.4f} SSIM={summary['avg_ssim']:.4f} FPS={summary['avg_fps']:.2f}"
    )
    print(
        f"Motion warp:  PSNR={summary['warp_psnr']:.4f} SSIM={summary['warp_ssim']:.4f} FPS={summary['warp_fps']:.2f}"
    )
    print(
        f"TinyLTFI:     PSNR={summary['ltfi_psnr']:.4f} SSIM={summary['ltfi_ssim']:.4f} FPS={summary['ltfi_fps']:.2f}"
    )
    print(f"Saved LTFI eval outputs to: {eval_dir}")


def main():
    parser = ArgumentParser(description="Minimal LTFI/frame interpolation reproduction")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--iteration", type=int, default=-1)
    parser.add_argument("--mode", choices=["train", "eval", "train_eval"], default="train_eval")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--output_dir", type=str, default="F:/Playground/outputs/garden/ltfi_minimal")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=414)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--log_interval", type=int, default=100)
    parser.add_argument("--save_interval", type=int, default=1000)
    parser.add_argument("--max_eval_triplets", type=int, default=0)
    parser.add_argument("--seed", type=int, default=114514)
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

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt = args.ckpt
    if args.mode in ("train", "train_eval"):
        ckpt = train(args, scene, gaussians, pipe, background, kernel_size)
    if args.mode in ("eval", "train_eval"):
        if not ckpt:
            raise ValueError("--ckpt is required for eval mode")
        evaluate(args, ckpt, scene, gaussians, pipe, background, kernel_size)


if __name__ == "__main__":
    main()
