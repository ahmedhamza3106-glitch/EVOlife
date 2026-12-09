"""brief002_visuals.py - headless GIFs and screenshot strips for the BRIEF-002 pilot.

Two steps (run step 1 once per condition, in parallel if you like, then step 2 once):

  1) render: simulate one condition headless with the normal viewer drawing code, save
     * snapshots of the whole arena at chosen times (for a "screenshot strip"), and
     * a sequence of frames (whole arena + a zoom on one biome) after a warm-up period.
       python tools/brief002_visuals.py render --condition DEP_PATCH --k 3 --seed 1 --out <dir>

  2) combine: put the conditions side by side and write the GIFs / PNG strips.
       python tools/brief002_visuals.py combine --out <dir> --labels BASE DEP_k3 DEP_PATCH_k3

Uses pygame's dummy video driver (no window), so it runs in a cloud sandbox. Nothing here changes
the simulation: it only draws an Ecosystem built exactly as the runner builds it.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / "src", ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np  # noqa: E402
import pygame  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import brief002_runner as runner  # noqa: E402
import main as viewer_module  # noqa: E402
from engine import PatchConfig  # noqa: E402

ARENA_SIZE: Tuple[int, int] = (720, 450)       # px of the drawn arena (keeps the 2400x1500 aspect ratio)
HINT_STRIP: int = 28                            # px at the bottom where the viewer prints its key hints
ZOOM_BIOME: int = 1                             # biome shown in the zoom view (1 = top-right = Meadow)
LABEL_HEIGHT: int = 26                          # px for the caption above each panel


def _viewer(world, seed: int) -> "viewer_module.Viewer":
    size = (viewer_module.PANEL_WIDTH + ARENA_SIZE[0], ARENA_SIZE[1] + HINT_STRIP)
    return viewer_module.Viewer(seed=seed, size=size, headless=True, world=world)


def _grab(viewer: "viewer_module.Viewer") -> np.ndarray:
    """Draw the arena only and return it as an RGB array (H, W, 3) without the hint strip."""
    viewer.draw_arena()
    rgb = pygame.surfarray.array3d(viewer.screen).transpose(1, 0, 2)
    return rgb[:ARENA_SIZE[1], :ARENA_SIZE[0]].copy()


def render(condition: str, k: float, patches: PatchConfig, seed: int, snap_times: Sequence[float],
           warmup: float, record: float, frames_per_second: float, out: Path) -> Path:
    world = runner.build_world(condition, k, patches)
    label = runner.run_label(condition, k)
    viewer = _viewer(world, seed)
    eco = viewer.eco
    engine = eco.engine
    snaps: List[np.ndarray] = []
    full: List[np.ndarray] = []
    zoom: List[np.ndarray] = []
    times: List[float] = []
    targets = sorted(snap_times)
    end = max(warmup + record, max(targets) if targets else 0.0)
    next_frame = warmup
    x0, y0, x1, y1 = engine.biome_rect(ZOOM_BIOME)
    try:
        while eco.time < end - 1e-9 and not eco.extinct:
            eco.step()
            if targets and eco.time >= targets[0]:
                targets.pop(0)
                viewer.fit_camera()
                snaps.append(_grab(viewer))
            if warmup <= eco.time <= warmup + record and eco.time >= next_frame:
                next_frame += 1.0 / frames_per_second
                viewer.fit_camera()
                full.append(_grab(viewer))
                viewer.cam_x, viewer.cam_y = (x0 + x1) / 2, (y0 + y1) / 2
                viewer.zoom = min(ARENA_SIZE[0] / (x1 - x0), ARENA_SIZE[1] / (y1 - y0)) * 0.98
                zoom.append(_grab(viewer))
                times.append(eco.time)
    finally:
        viewer.shutdown()
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{label}_seed{seed:02d}.npz"
    np.savez_compressed(path, snaps=np.array(snaps), snap_times=np.array(sorted(snap_times)[:len(snaps)]),
                        full=np.array(full), zoom=np.array(zoom), times=np.array(times),
                        extinct=np.array(eco.extinct), end_time=np.array(eco.time))
    print(f"{label} seed {seed}: {len(snaps)} snapshots, {len(full)} frames, end t={eco.time:.1f} s, "
          f"pop={eco.population}")
    return path


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _captioned(rgb: np.ndarray, text: str) -> Image.Image:
    img = Image.new("RGB", (rgb.shape[1], rgb.shape[0] + LABEL_HEIGHT), (24, 26, 32))
    img.paste(Image.fromarray(rgb), (0, LABEL_HEIGHT))
    ImageDraw.Draw(img).text((8, 4), text, fill=(235, 235, 240), font=_font(16))
    return img


def _row(images: Sequence[Image.Image], gap: int = 6) -> Image.Image:
    w = sum(i.width for i in images) + gap * (len(images) - 1)
    h = max(i.height for i in images)
    row = Image.new("RGB", (w, h), (12, 12, 16))
    x = 0
    for i in images:
        row.paste(i, (x, 0))
        x += i.width + gap
    return row


def combine(out: Path, labels: Sequence[str], seed: int, gif_fps: float, scale: float, every: int = 1) -> None:
    if every < 1:
        raise ValueError(f"--every must be >= 1, got {every}")
    data = {lab: np.load(out / f"{lab}_seed{seed:02d}.npz") for lab in labels}
    n = min(len(d["full"]) for d in data.values())
    for view in ("full", "zoom"):
        if n == 0:
            break
        frames = []
        for f in range(0, n, every):
            panels = []
            for lab in labels:
                d = data[lab]
                where = "whole arena" if view == "full" else "zoom: Meadow biome"
                panels.append(_captioned(d[view][f], f"{lab}  |  {where}  |  t = {d['times'][f]:.0f} s"))
            img = _row(panels)
            if scale != 1.0:
                img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
            frames.append(img.convert("P", palette=Image.ADAPTIVE, colors=128))
        path = out / f"pilot_{view}_seed{seed:02d}.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(1000 / gif_fps), loop=0,
                       optimize=True)
        print(f"wrote {path} ({len(frames)} frames)")
    rows = []
    for lab in labels:
        d = data[lab]
        panels = [_captioned(img, f"{lab}  t = {t:.0f} s") for img, t in zip(d["snaps"], d["snap_times"])]
        if panels:
            rows.append(_row(panels))
    if rows:
        w, h = max(r.width for r in rows), sum(r.height for r in rows) + 6 * (len(rows) - 1)
        strip = Image.new("RGB", (w, h), (12, 12, 16))
        y = 0
        for r in rows:
            strip.paste(r, (0, y))
            y += r.height + 6
        if scale != 1.0:
            strip = strip.resize((int(strip.width * scale), int(strip.height * scale)), Image.LANCZOS)
        path = out / f"pilot_strip_seed{seed:02d}.png"
        strip.save(path)
        print(f"wrote {path}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    d = PatchConfig()
    parser = argparse.ArgumentParser(description="BRIEF-002 pilot visuals (headless)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render")
    r.add_argument("--condition", choices=list(runner.CONDITIONS), required=True)
    r.add_argument("--k", type=float, default=runner.DEFAULT_K)
    r.add_argument("--n-patches", type=int, default=3)
    r.add_argument("--radius", type=float, default=d.radius)
    r.add_argument("--speed", type=float, default=d.speed)
    r.add_argument("--contrast", type=float, default=d.contrast)
    r.add_argument("--turn-sigma", type=float, default=d.turn_sigma)
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--snap-times", type=float, nargs="*", default=[5.0, 150.0, 600.0])
    r.add_argument("--warmup", type=float, default=600.0, help="simulated s before frames are recorded")
    r.add_argument("--record", type=float, default=120.0, help="simulated s of recorded frames")
    r.add_argument("--fps-sim", type=float, default=1.0, help="frames per simulated second")
    r.add_argument("--out", type=Path, required=True)
    c = sub.add_parser("combine")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--labels", nargs="+", required=True)
    c.add_argument("--seed", type=int, default=1)
    c.add_argument("--gif-fps", type=float, default=12.0)
    c.add_argument("--scale", type=float, default=0.75)
    c.add_argument("--every", type=int, default=1, help="keep every N-th frame (smaller GIF)")
    args = parser.parse_args(argv)
    if args.cmd == "render":
        patches = PatchConfig(n_patches=args.n_patches, radius=args.radius, speed=args.speed,
                              contrast=args.contrast, turn_sigma=args.turn_sigma)
        render(args.condition, args.k, patches, args.seed, args.snap_times, args.warmup, args.record,
               args.fps_sim, args.out)
    else:
        combine(args.out, args.labels, args.seed, args.gif_fps, args.scale, args.every)
    return 0


if __name__ == "__main__":
    sys.exit(main())
