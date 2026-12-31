"""Lightweight FastAPI server exposing the wound band-aid pipeline to the React UI.

Run locally with:
    python3 -m uvicorn wound_bandage.server:app --reload --port 8000
"""

from __future__ import annotations

import base64
import gc
import os
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .bandage import render_dressing
from .compositing import composite, estimate_light_direction, light_in_sprite_frame, ring_mask
from .config import Settings
from .detect import detect
from .detect_onnx import clear_session_cache
from .errors import BandageError
from .geometry import (
    Placement,
    fit_inside,
    measure_wound,
    placement_mask,
    plan_placement,
    rect_corners,
)
from .imageio import downscale, load_image
from .mask import refine_mask
from .metrics import placement_metrics, realism_metrics
from .pipeline import _mask_overlay, crop_around, run_placement
from .variants import build_variants

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLES_DIR = REPO_ROOT / "samples"
OUTPUTS_DIR = REPO_ROOT / "outputs"
UI_DIST_DIR = REPO_ROOT / "ui" / "dist"
LOW_MEMORY = os.environ.get("BANDAGE_LOW_MEMORY") == "1"
MAX_SIDE = int(os.environ.get("BANDAGE_MAX_SIDE", "1400"))
_PIPELINE_LOCK = threading.Lock()

app = FastAPI(title="Wound Band-Aid Placement API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _encode_png_data_url(image: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("failed to encode PNG output")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _depth_colormap(depth: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray | None:
    if depth is None:
        return None
    norm = np.clip(depth, 0.0, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    if colored.shape[:2] != shape:
        colored = cv2.resize(colored, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return colored


def _sample_catalog() -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    specs = [
        ("arms", "forearm_abrasion.jpg", "Forearm Abrasion"),
        ("arms", "forearm_abrasion_day2.jpg", "Forearm Abrasion (Day 2)"),
        ("arms", "forearm_scratch.jpg", "Forearm Scratch"),
        ("arms", "forearm_laceration.jpg", "Forearm Laceration (Refusal)"),
        ("real_world", "real_world/hand_abrasion_16_hours_45_minutes_after_injury.jpg", "Palm Abrasion"),
        ("real_world", "real_world/finger_abrasion.jpg", "Finger Abrasion (Wrap)"),
        ("real_world", "real_world/wound_on_knee.jpg", "Knee Wound (Hairy Skin)"),
        ("real_world", "real_world/72_hour_old_abrasion.jpg", "72h Old Abrasion"),
        ("real_world", "real_world/bicycle_injury_hand_abrasion_day_1.jpg", "Outdoor Hand Abrasion"),
        ("real_world", "real_world/abrasion_on_hand_20050906.jpg", "Large Hand Abrasion (Refusal)"),
        ("controls", "web/c01_hand_dark.jpg", "Clean Dark Hand"),
        ("controls", "web/c02_palm_clean.jpg", "Clean Palm"),
        ("controls", "web/c03_arms_clean.jpg", "Clean Forearms"),
        ("controls", "web/c06_hand_pale.jpg", "Clean Pale Hand"),
        ("controls", "web/b01_bandaid_forearm.jpg", "Already Bandaged Arm"),
    ]
    for group, rel, label in specs:
        p = SAMPLES_DIR / rel
        if p.is_file():
            items.append(
                {
                    "id": rel,
                    "group": group,
                    "label": label,
                    "filename": p.name,
                    "url": f"/api/samples/{rel}",
                }
            )
    return items


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    return {"samples": _sample_catalog()}


@app.get("/api/samples/{rel_path:path}")
def get_sample(rel_path: str) -> FileResponse:
    candidate = (SAMPLES_DIR / rel_path).resolve()
    if not str(candidate).startswith(str(SAMPLES_DIR.resolve())) or not candidate.is_file():
        raise HTTPException(status_code=404, detail="sample not found")
    return FileResponse(candidate)


@app.get("/api/outputs/{rel_path:path}")
def get_output(rel_path: str) -> FileResponse:
    candidate = (OUTPUTS_DIR / rel_path).resolve()
    if not str(candidate).startswith(str(OUTPUTS_DIR.resolve())) or not candidate.is_file():
        raise HTTPException(status_code=404, detail="output not found")
    return FileResponse(candidate)


@app.get("/api/approach")
def get_approach() -> dict[str, Any]:
    path = REPO_ROOT / "APPROACH.md"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    words = len(text.split())
    return {"markdown": text, "word_count": words}


@app.get("/api/report")
def get_report() -> dict[str, Any]:
    path = OUTPUTS_DIR / "report.md"
    text = path.read_text(encoding="utf-8") if path.is_file() else ""
    grids = []
    for name in ("forearm_abrasion", "forearm_abrasion_day2", "forearm_scratch"):
        vp = OUTPUTS_DIR / name / "variants.png"
        if vp.is_file():
            grids.append(
                {
                    "name": name,
                    "label": name.replace("_", " ").title(),
                    "url": f"/api/outputs/{name}/variants.png",
                }
            )
    return {"markdown": text, "grids": grids}


def _decode_upload(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode uploaded image")
    return img


def _run_traced(
    image: np.ndarray,
    settings: Settings,
    include_variants: bool = False,
) -> dict[str, Any]:
    steps: list[dict[str, Any]] = []
    warnings: list[str] = []

    t0 = time.perf_counter()
    full_shape = image.shape
    work = downscale(image, settings.output_long_side)
    # Adjust seed points if downscaled
    seeds = settings.detection.seed_points
    if seeds and full_shape[:2] != work.shape[:2]:
        scale = work.shape[1] / float(full_shape[1])
        settings = settings.with_overrides(
            detection=replace(
                settings.detection,
                seed_points=tuple((x * scale, y * scale) for x, y in seeds),
                seed_radius_px=settings.detection.seed_radius_px * scale,
            )
        )
    steps.append(
        {
            "id": "load",
            "label": "Load & Downscale",
            "status": "ok",
            "ms": round((time.perf_counter() - t0) * 1000),
            "detail": f"{work.shape[1]}x{work.shape[0]} px",
        }
    )

    # Step 1: Detection
    t1 = time.perf_counter()
    try:
        detection = detect(work, settings)
    except BandageError as err:
        steps.append(
            {
                "id": "detect",
                "label": "WoundTrace ONNX",
                "status": "refused",
                "ms": round((time.perf_counter() - t1) * 1000),
                "detail": str(err),
            }
        )
        return {
            "refused": True,
            "error_type": type(err).__name__,
            "reason": str(err),
            "original": _encode_png_data_url(work),
            "steps": steps,
            "width": int(work.shape[1]),
            "height": int(work.shape[0]),
        }
    steps.append(
        {
            "id": "detect",
            "label": "WoundTrace ONNX",
            "status": "ok",
            "ms": round((time.perf_counter() - t1) * 1000),
            "detail": detection.source,
        }
    )

    # Step 2: Mask & Geometry
    t2 = time.perf_counter()
    wound_mask, _ = refine_mask(work, detection.box, settings.mask, detection.coarse_mask)
    geometry = measure_wound(wound_mask)
    placement = plan_placement(geometry, settings.placement, work.shape, detection.arm_width_px)
    placement = fit_inside(placement, work.shape, settings.placement.margin_px)
    if float((detection.limb_mask > 0).mean()) >= 0.95:
        warnings.append(
            "Limb fills the frame, so the 80 mm sizing assumption produces a larger dressing."
        )
    if detection.limb_mask is not None and detection.limb_mask.any():
        on_skin = 1.0
        for _ in range(5):
            fp = placement_mask(placement, work.shape) > 0
            on_skin = float((fp & (detection.limb_mask > 0)).sum()) / max(int(fp.sum()), 1)
            if on_skin >= 0.97:
                break
            placement = fit_inside(
                placement.scaled(0.88), work.shape, settings.placement.margin_px
            )
            warnings.append(f"Shrunk to stay on skin ({on_skin:.0%} overlap)")
        if on_skin < 0.35:
            reason = (
                f"the detected region sits mostly off skin ({on_skin:.0%} skin overlap); "
                "refusing to place a band-aid on background or shadow"
            )
            steps.append(
                {
                    "id": "gates",
                    "label": "Mask & Skin Gates",
                    "status": "refused",
                    "ms": round((time.perf_counter() - t2) * 1000),
                    "detail": reason,
                }
            )
            return {
                "refused": True,
                "error_type": "NoSkinFoundError",
                "reason": reason,
                "original": _encode_png_data_url(work),
                "steps": steps,
                "width": int(work.shape[1]),
                "height": int(work.shape[0]),
            }
    steps.append(
        {
            "id": "gates",
            "label": "Mask & Skin Gates",
            "status": "ok",
            "ms": round((time.perf_counter() - t2) * 1000),
            "detail": f"{int((wound_mask > 0).sum()):,} wound px",
        }
    )

    # Step 3: Depth Anything V2
    t3 = time.perf_counter()
    depth: np.ndarray | None = None
    mode = "FLAT"
    try:
        if LOW_MEMORY:
            clear_session_cache()
            gc.collect()
        from .depth import detect_narrow_limb_wrap, estimate_depth

        depth = estimate_depth(work, settings.detection.onnx)
        if LOW_MEMORY:
            clear_session_cache()
            gc.collect()
        wrap = detect_narrow_limb_wrap(
            depth, wound_mask, geometry.center, geometry.length, geometry.width
        )
        if wrap is not None:
            wrap_angle, cross_span, _ = wrap
            ys, xs = np.nonzero(wound_mask > 0)
            rad = np.deg2rad(wrap_angle)
            ux, uy = np.cos(rad), np.sin(rad)
            vx, vy = -np.sin(rad), np.cos(rad)
            dx = xs.astype(np.float32) - geometry.center[0]
            dy = ys.astype(np.float32) - geometry.center[1]
            span_u = float((dx * ux + dy * uy).max() - (dx * ux + dy * uy).min())
            span_v = float((dx * vx + dy * vy).max() - (dx * vx + dy * vy).min())
            wrap_length = max(cross_span * 1.32, span_u * 1.35)
            wrap_width = max(span_v * 1.28, wrap_length * 0.65)
            wrap_placement = Placement(
                center=geometry.center,
                length=wrap_length,
                width=wrap_width,
                angle_deg=wrap_angle,
                corners=rect_corners(geometry.center, wrap_length, wrap_width, wrap_angle),
            )
            placement = fit_inside(wrap_placement, work.shape, settings.placement.margin_px)
            mode = "WRAP"
            warnings.append(
                f"Wrapped perpendicularly across narrow limb at {wrap_angle:.0f}° "
                f"(cross-section {cross_span:.0f}px)"
            )
        steps.append(
            {
                "id": "depth",
                "label": "Depth Anything V2",
                "status": "ok",
                "ms": round((time.perf_counter() - t3) * 1000),
                "detail": f"Mode: {mode}",
            }
        )
    except BandageError as err:
        warnings.append(f"depth map skipped: {err}")
        steps.append(
            {
                "id": "depth",
                "label": "Depth Anything V2",
                "status": "skipped",
                "ms": round((time.perf_counter() - t3) * 1000),
                "detail": str(err),
            }
        )

    # Step 4: Render & Composite
    t4 = time.perf_counter()
    light = estimate_light_direction(work.astype(np.float32) / 255.0, wound_mask)
    sprite = render_dressing(
        placement.length,
        placement.width,
        settings.render,
        light_direction=light_in_sprite_frame(light, placement),
        pixel_scale=max(1.0, float(max(work.shape[:2])) / 1400.0),
    )
    blend = composite(
        work,
        sprite.sprite,
        placement,
        settings.blend,
        wound_mask,
        lift=sprite.lift,
        light=light,
        limb_mask=detection.limb_mask,
        depth=depth,
    )
    warnings.extend(blend.warnings)
    steps.append(
        {
            "id": "composite",
            "label": "Render & VFX Blend",
            "status": "ok",
            "ms": round((time.perf_counter() - t4) * 1000),
            "detail": f"{settings.render.style} · {placement.angle_deg:.1f}°",
        }
    )

    # Step 5: Metrics
    t5 = time.perf_counter()
    bandage_mask = blend.footprint
    m = placement_metrics(wound_mask, bandage_mask)
    ring = ring_mask(bandage_mask, max(4, int(0.12 * placement.length)), wound_mask)
    if depth is not None:
        from .depth import depth_foreground_mask

        fg_eval = ring & (depth_foreground_mask(depth, wound_mask, margin=0.14) > 0.5)
        if int(fg_eval.sum()) >= 64:
            ring = fg_eval
    r = realism_metrics(blend.image, bandage_mask, ring)
    steps.append(
        {
            "id": "metrics",
            "label": "Quality Metrics",
            "status": "ok",
            "ms": round((time.perf_counter() - t5) * 1000),
            "detail": f"ΔE00 {r.seam_delta_e00:.2f} · grad {r.boundary_gradient_ratio:.2f}",
        }
    )

    # Visual overlays
    overlay = work.astype(np.float32)
    w_bool = wound_mask > 0
    overlay[w_bool] = overlay[w_bool] * 0.45 + np.array([40.0, 40.0, 220.0]) * 0.55
    contours, _ = cv2.findContours(bandage_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (60.0, 220.0, 60.0), 2)
    mask_vis = np.clip(overlay, 0, 255).astype(np.uint8)
    depth_vis = _depth_colormap(depth, work.shape[:2])
    crop_vis = crop_around(blend.image, placement.center, 1.15 * placement.length)

    variants_out: list[dict[str, Any]] = []
    if include_variants:
        for v_name, v_settings in build_variants(settings).items():
            try:
                v_reuse = None if "mask" in v_name else detection
                vr = run_placement(work, v_settings, detection=v_reuse)
                v_thumb = downscale(vr.image, 420)
                variants_out.append(
                    {
                        "name": v_name,
                        "image": _encode_png_data_url(v_thumb),
                        "exposed_pct": round(vr.metrics.exposed_fraction * 100.0, 2),
                        "coverage_index": round(vr.metrics.coverage_index, 3),
                        "seam_delta_e00": round(vr.realism.seam_delta_e00, 2),
                        "grad_ratio": round(vr.realism.boundary_gradient_ratio, 2),
                    }
                )
            except BandageError as verr:
                variants_out.append({"name": v_name, "error": str(verr)})

    return {
        "refused": False,
        "mode": mode,
        "detector": detection.source,
        "width": int(work.shape[1]),
        "height": int(work.shape[0]),
        "placement": {
            "center_x": round(float(placement.center[0]), 1),
            "center_y": round(float(placement.center[1]), 1),
            "length_px": round(float(placement.length), 1),
            "width_px": round(float(placement.width), 1),
            "angle_deg": round(float(placement.angle_deg), 1),
        },
        "metrics": {
            "exposed_pct": round(m.exposed_fraction * 100.0, 2),
            "over_pct": round(m.over_fraction * 100.0, 1),
            "coverage_index": round(m.coverage_index, 3),
            "wound_px": int(m.wound_px),
            "seam_delta_e00": round(r.seam_delta_e00, 2),
            "boundary_gradient_ratio": round(r.boundary_gradient_ratio, 2),
            "noise_sigma_ratio": round(r.noise_sigma_ratio, 2),
        },
        "warnings": warnings,
        "steps": steps,
        "total_ms": int(sum(s["ms"] for s in steps)),
        "images": {
            "original": _encode_png_data_url(work),
            "result": _encode_png_data_url(blend.image),
            "mask": _encode_png_data_url(mask_vis),
            "depth": _encode_png_data_url(depth_vis) if depth_vis is not None else None,
            "crop": _encode_png_data_url(crop_vis),
        },
        "variants": variants_out,
    }


@app.post("/api/place")
async def api_place(
    file: UploadFile | None = File(default=None),
    sample_id: str | None = Form(default=None),
    style: str = Form(default="photo"),
    rotation_offset: float = Form(default=0.0),
    point_x: float | None = Form(default=None),
    point_y: float | None = Form(default=None),
    include_variants: bool = Form(default=False),
) -> JSONResponse:
    if file is not None:
        raw = await file.read()
        image = _decode_upload(raw)
    elif sample_id:
        candidate = (SAMPLES_DIR / sample_id).resolve()
        if not str(candidate).startswith(str(SAMPLES_DIR.resolve())) or not candidate.is_file():
            raise HTTPException(status_code=404, detail="sample not found")
        image = load_image(candidate)
    else:
        raise HTTPException(status_code=400, detail="provide an image upload or sample_id")

    base = Settings()
    render_cfg = replace(base.render, style="procedural" if style == "procedural" else "photo")
    place_cfg = replace(base.placement, rotation_offset_deg=float(rotation_offset))
    det_cfg = base.detection
    if point_x is not None and point_y is not None:
        det_cfg = replace(det_cfg, seed_points=((float(point_x), float(point_y)),))
    settings = base.with_overrides(
        output_long_side=min(base.output_long_side, MAX_SIDE),
        render=render_cfg,
        placement=place_cfg,
        detection=det_cfg,
    )

    try:
        with _PIPELINE_LOCK:
            payload = _run_traced(image, settings, include_variants=include_variants)
    except BandageError as err:
        return JSONResponse(
            status_code=422,
            content={
                "refused": True,
                "error_type": type(err).__name__,
                "reason": str(err),
            },
        )
    finally:
        if LOW_MEMORY:
            clear_session_cache()
            gc.collect()
    status = 422 if payload.get("refused") else 200
    return JSONResponse(status_code=status, content=payload)


# Serve built React frontend in production if present.
if UI_DIST_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(UI_DIST_DIR), html=True), name="ui")
