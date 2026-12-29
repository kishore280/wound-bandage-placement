"""Command line interface.

Three commands: ``place`` for one photo, ``demo`` for the whole sample set plus
the variance report, and ``synthetic`` for a drawn arm with a known wound mask
that the tests and CI can rely on.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .config import Settings
from .errors import BandageError
from .imageio import downscale, load_image, save_image
from .metrics import segmentation_metrics
from .pipeline import process_file, run_placement
from .report import Table, markdown_table, write_report
from .synthetic import render_arm_photo
from .variants import build_variants

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
TILE_SIZE = 260


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bandage",
        description="Find a wound on an arm and place a band-aid on it so it looks placed.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    place = subparsers.add_parser("place", help="place one band-aid on one photo")
    place.add_argument("--image", required=True, help="path to the photo")
    place.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    place.add_argument("--label", default=None, help="output folder name (default: file stem)")
    _add_shared_flags(place)

    demo = subparsers.add_parser(
        "demo", help="run every sample, write side-by-sides and the variance report"
    )
    demo.add_argument("--samples", default="samples", help="folder of photos (default: samples)")
    demo.add_argument("--out", default="outputs", help="output directory (default: outputs)")
    demo.add_argument(
        "--skip-variance", action="store_true", help="only run the baseline per sample"
    )
    _add_shared_flags(demo)

    licensed = subparsers.add_parser(
        "licensed",
        help="run a folder of openly licensed wound photos and tabulate the failures",
    )
    licensed.add_argument("--samples", default="samples/licensed", help="folder of photos")
    licensed.add_argument("--masks", default="samples/licensed/masks", help="reference masks")
    licensed.add_argument("--out", default="outputs/licensed", help="output directory")
    licensed.add_argument("--report", default="outputs/licensed_report.md")
    licensed.add_argument(
        "--extra-samples",
        default=None,
        help="a second folder to evaluate without writing any image out (for a set "
        "whose licence does not allow redistributing the pixels)",
    )
    licensed.add_argument(
        "--sweep-folder",
        action="append",
        default=None,
        help="folder to sample at random for a detection rate (detection only); "
        "repeat for a second folder",
    )
    licensed.add_argument(
        "--compare-color",
        action="store_true",
        help="also run the classical colour detector on the same photographs and "
        "write the before/after section",
    )
    licensed.add_argument(
        "--sweep-json",
        action="append",
        default=None,
        help="reuse a detection-rate measurement saved by an earlier run instead of "
        "sampling the folder again; repeatable",
    )
    licensed.add_argument("--sweep-count", type=int, default=0)
    licensed.add_argument("--sweep-seed", type=int, default=0)
    _add_shared_flags(licensed)

    web = subparsers.add_parser(
        "web",
        help="run the casual web photo set and tabulate every refusal",
    )
    web.add_argument("--samples", default="samples/web", help="folder of photographs")
    web.add_argument("--out", default="outputs/web", help="output directory")
    web.add_argument("--report", default="outputs/web_report.md")
    _add_shared_flags(web)

    synthetic = subparsers.add_parser(
        "synthetic", help="write a drawn arm photo with a known wound mask"
    )
    synthetic.add_argument("--out", default="outputs/synthetic_arm.png")
    synthetic.add_argument("--seed", type=int, default=7)

    return parser


def _add_shared_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--detector",
        choices=("trace", "onnx", "color"),
        default="trace",
        help="wound mask source: WoundTrace, trained on smartphone wound photos with "
        "healthy skin as negatives (default); WoundVision V6, the previous clinical "
        "model, kept for the before-and-after comparison; or the classical colour "
        "detector, which is a demonstration and not fit for use",
    )
    parser.add_argument(
        "--no-refine",
        dest="refine",
        action="store_false",
        help="WoundTrace only: skip the GrabCut snap of the model's outline. On by "
        "default; it is what keeps the darkest clean hand from being dressed",
    )
    parser.add_argument("--output-long-side", type=int, default=1400)
    parser.add_argument("--min-score", type=float, default=4.0)
    parser.add_argument("--threshold-sigma", type=float, default=2.6)
    parser.add_argument("--darkness-weight", type=float, default=0.55)
    parser.add_argument("--min-red-excess", type=float, default=2.5)
    parser.add_argument("--min-area-fraction", type=float, default=0.0015)
    parser.add_argument("--max-area-fraction", type=float, default=0.15)
    parser.add_argument("--min-cover", type=float, default=1.35)
    parser.add_argument("--max-cover", type=float, default=2.20)
    parser.add_argument("--rotation", type=float, default=0.0, help="extra rotation in degrees")
    parser.add_argument("--margin-px", type=int, default=6)
    parser.add_argument("--feather-blur", type=float, default=2.4)
    parser.add_argument("--no-shadow", action="store_true")
    parser.add_argument("--no-grain", action="store_true")
    parser.add_argument(
        "--point",
        action="append",
        default=None,
        metavar="X,Y",
        help="seed the wound at these image pixels instead of detecting it "
        "automatically; repeatable. Automatic detection is the default",
    )
    parser.add_argument(
        "--radius",
        type=float,
        default=0.0,
        help="with --point, the wound's rough radius in pixels (default: 3%% of the "
        "short side)",
    )
    parser.add_argument("--poisson", action="store_true", help="add a Poisson blend on top")
    parser.add_argument("--json", action="store_true", help="print a machine-readable summary")


def settings_from_args(args: argparse.Namespace) -> Settings:
    """Apply the command line on top of the defaults."""
    # The 1:1 pass is on by default: a composite is judged at 100%, and the
    # display-scale numbers alone are what let earlier rounds pass while the image
    # failed.
    base = Settings(output_long_side=args.output_long_side, native_metrics=True)
    seeds: tuple[tuple[float, float], ...] = ()
    if getattr(args, "point", None):
        parsed = []
        for item in args.point:
            try:
                x_text, y_text = item.split(",")
                parsed.append((float(x_text), float(y_text)))
            except ValueError as error:
                raise BandageError(
                    f"--point wants X,Y in image pixels, got {item!r}"
                ) from error
        seeds = tuple(parsed)
    return base.with_overrides(
        detection=replace(
            base.detection,
            mode=args.detector,
            seed_points=seeds,
            seed_radius_px=getattr(args, "radius", 0.0),
            min_score=args.min_score,
            threshold_sigma=args.threshold_sigma,
            darkness_weight=args.darkness_weight,
            onnx=replace(base.detection.onnx, refine=args.refine),
        ),
        gates=replace(
            base.gates,
            min_red_excess=args.min_red_excess,
            min_area_fraction=args.min_area_fraction,
            max_area_fraction=args.max_area_fraction,
        ),
        placement=replace(
            base.placement,
            min_cover_factor=args.min_cover,
            max_cover_factor=args.max_cover,
            rotation_offset_deg=args.rotation,
            margin_px=args.margin_px,
        ),
        blend=replace(
            base.blend,
            feather_blur_sigma=args.feather_blur,
            contact_opacity=0.0 if args.no_shadow else base.blend.contact_opacity,
            cast_opacity=0.0 if args.no_shadow else base.blend.cast_opacity,
            ambient_opacity=0.0 if args.no_shadow else base.blend.ambient_opacity,
            add_grain=not args.no_grain,
            seamless_clone=args.poisson,
        ),
    )


def _crop_tile(image: np.ndarray, centre: tuple[float, float], size: float) -> np.ndarray:
    height, width = image.shape[:2]
    half = max(24, int(size * 0.9))
    x0 = int(np.clip(centre[0] - half, 0, max(0, width - 2 * half)))
    y0 = int(np.clip(centre[1] - half, 0, max(0, height - 2 * half)))
    crop = image[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
    return cv2.resize(crop, (TILE_SIZE, TILE_SIZE), interpolation=cv2.INTER_AREA)


def _variant_strip(tiles: Sequence[tuple[str, np.ndarray]]) -> np.ndarray:
    """One labelled tile per variant, laid out in a grid."""
    columns = 4
    rows = (len(tiles) + columns - 1) // columns
    header = 26
    canvas = np.full(
        (rows * (TILE_SIZE + header), columns * TILE_SIZE, 3), 24, dtype=np.uint8
    )
    for index, (label, tile) in enumerate(tiles):
        row, column = divmod(index, columns)
        top = row * (TILE_SIZE + header)
        left = column * TILE_SIZE
        canvas[top : top + header, left : left + TILE_SIZE] = 24
        cv2.putText(
            canvas,
            label,
            (left + 6, top + header - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        canvas[top + header : top + header + TILE_SIZE, left : left + TILE_SIZE] = tile
    return canvas


def command_place(args: argparse.Namespace) -> int:
    settings = settings_from_args(args)
    summary = process_file(args.image, args.out, settings, args.label)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"{summary['sample']}: wound {summary['wound_length_px']:.0f}x"
            f"{summary['wound_width_px']:.0f}px at {summary['wound_angle_deg']:.0f} deg, "
            f"band-aid {summary['bandage_length_px']:.0f}x{summary['bandage_width_px']:.0f}px"
        )
        print(
            f"  coverage index {summary['metrics']['coverage_index']:.3f} "
            f"(exposed {summary['metrics']['exposed_fraction']:.1%}, "
            f"over-covered {summary['metrics']['over_fraction']:.1%})"
        )
        print(f"  side by side: {summary['paths']['compare']}")
        for warning in summary["warnings"]:
            print(f"  warning: {warning}")
    return 0


def _variance_tables(
    samples: Sequence[Path], settings: Settings, out_dir: Path
) -> tuple[Table, Table]:
    # The variance rows only read coverage and mask agreement, never the 1:1
    # realism numbers, so the variants skip the native-resolution pass. It is the
    # most expensive part of a placement and it would be thrown away here.
    variants = {
        name: variant.with_overrides(native_metrics=False)
        for name, variant in build_variants(settings).items()
    }
    placement_rows: list[tuple[str, ...]] = []
    accuracy_rows: list[tuple[str, ...]] = []

    from .detect import detect as detect_wound_for

    for sample in samples:
        base_mask: np.ndarray | None = None
        tiles: list[tuple[str, np.ndarray]] = []
        image = downscale(load_image(sample), settings.output_long_side)
        shared = detect_wound_for(image, settings)
        for name, variant in variants.items():
            # Only the variants that change the detector need their own pass.
            reuse = shared if variant.detection == settings.detection else None
            try:
                result = run_placement(image, variant, reuse)
            except BandageError as error:
                placement_rows.append((sample.stem, name, "-", "-", "-", f"failed: {error}"))
                continue
            if base_mask is None:
                base_mask = result.wound_mask
            agreement = segmentation_metrics(result.wound_mask, base_mask)
            metrics = result.metrics
            placement_rows.append(
                (
                    sample.stem,
                    name,
                    f"{metrics.coverage_index:.3f}",
                    f"{metrics.exposed_fraction:.1%}",
                    f"{metrics.over_fraction:.1%}",
                    f"{agreement.dice:.3f}",
                )
            )
            tiles.append(
                (
                    name,
                    _crop_tile(result.image, result.placement.center, result.placement.length),
                )
            )
        if tiles:
            save_image(out_dir / sample.stem / "variants.png", _variant_strip(tiles))

    # The drawn arm is what the classical detector was built for; the pretrained
    # segmentation model has never seen a cartoon arm and correctly reports nothing
    # on one, so this table pins the colour detector and its note says so.
    image, truth = render_arm_photo()
    colour_variants = {
        name: variant.with_overrides(
            native_metrics=False,
            detection=replace(variant.detection, mode="color"),
        )
        for name, variant in build_variants(settings).items()
    }
    for name, variant in colour_variants.items():
        try:
            result = run_placement(image, variant)
        except BandageError as error:
            accuracy_rows.append((name, "-", "-", "-", "-", f"failed: {error}"))
            continue
        accuracy = segmentation_metrics(result.wound_mask, truth)
        accuracy_rows.append(
            (
                name,
                f"{accuracy.dice:.3f}",
                f"{accuracy.iou:.3f}",
                f"{accuracy.area_error:.1%}",
                f"{result.metrics.coverage_index:.3f}",
                f"{result.metrics.exposed_fraction:.1%}",
            )
        )

    placement_table = Table(
        title="Placement variances on the photographs",
        headers=(
            "sample",
            "variant",
            "coverage index",
            "wound exposed",
            "skin over-covered",
            "mask Dice vs baseline",
        ),
        rows=tuple(placement_rows),
        note=(
            "Coverage index = (3 x exposed wound + skin covered) / wound area, so leaving "
            "wound visible is penalised three times as hard as covering healthy skin. "
            "Dice here compares each variant's mask with the baseline mask on the same "
            "photo: it measures how much the setting moves the mask, not accuracy, "
            "because these photographs have no ground-truth mask."
        ),
    )
    accuracy_table = Table(
        title="Detector accuracy on synthetic ground truth",
        headers=("variant", "Dice", "IoU", "area error", "coverage index", "wound exposed"),
        rows=tuple(accuracy_rows),
        note=(
            "The synthetic arm is drawn with a known wound mask, so these numbers are "
            "accuracy against ground truth rather than agreement."
        ),
    )
    return placement_table, accuracy_table


def command_demo(args: argparse.Namespace) -> int:
    settings = settings_from_args(args)
    samples_dir = Path(args.samples)
    if not samples_dir.is_dir():
        raise BandageError(f"samples folder not found: {samples_dir}")
    samples = sorted(
        path for path in samples_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not samples:
        raise BandageError(f"no images in {samples_dir}")

    out_dir = Path(args.out)
    summaries = []
    placed: list[Path] = []
    refused: list[tuple[str, str]] = []
    for sample in samples:
        try:
            summary = process_file(sample, out_dir, settings)
        except BandageError as error:
            # One photograph the detector refuses does not stop the demo, but it is
            # reported and it leaves no output behind: a stale result from an
            # earlier run would be worse than no result.
            refused.append((sample.stem, str(error)))
            shutil.rmtree(out_dir / sample.stem, ignore_errors=True)
            print(f"{sample.stem}: refused ({error})")
            continue
        placed.append(sample)
        summaries.append(summary)
        print(
            f"{summary['sample']}: coverage index "
            f"{summary['metrics']['coverage_index']:.3f} -> {summary['paths']['compare']}"
        )
        for warning in summary["warnings"]:
            print(f"  warning: {warning}")
    if refused:
        print(
            f"{len(refused)} of {len(samples)} photographs refused: "
            + ", ".join(name for name, _ in refused)
        )
    if not placed:
        return 2

    if args.skip_variance:
        return 0

    placement_table, accuracy_table = _variance_tables(placed, settings, out_dir)
    def _native(summary: dict, key: str) -> str:
        native = summary.get("realism_native")
        if not native:
            return "n/a"
        return f"{native[key]:.2f}"

    def _scale(summary: dict) -> str:
        native_size = summary.get("native_size")
        if not native_size:
            return "n/a"
        return f"{native_size[0] / summary['image_size'][0]:.2f}x"

    realism_table = Table(
        title="Composite realism: display scale and 1:1",
        headers=(
            "sample",
            "dE00 seam",
            "gradient ratio",
            "noise ratio",
            "dE00 seam @1:1",
            "gradient ratio @1:1",
            "noise ratio @1:1",
            "native scale",
        ),
        rows=tuple(
            (
                str(summary["sample"]),
                f"{summary['realism']['seam_delta_e00']:.2f}",
                f"{summary['realism']['boundary_gradient_ratio']:.2f}",
                f"{summary['realism']['noise_sigma_ratio']:.2f}",
                _native(summary, "seam_delta_e00"),
                _native(summary, "boundary_gradient_ratio"),
                _native(summary, "noise_sigma_ratio"),
                _scale(summary),
            )
            for summary in summaries
        ),
        note=(
            "Seam dE00 is the colour step across the dressing's edge, so a large value "
            "is expected here: a plaster is a different material from skin, and a value "
            "near zero would mean the patch had been tinted to skin and stopped reading "
            "as a dressing. Boundary gradient ratio compares the gradient on the edge "
            "with the gradient inside the patch, and 1.0 means no visible step. Noise "
            "sigma ratio compares the patch's grain with the arm's. None of these score "
            "the segmentation; Dice and IoU score the mask, not the composite."
        ),
    )
    report_path = write_report(
        out_dir / "report.md",
        title="Band-aid placement: variance report",
        intro=(
            "Every row is one run of the same pipeline with one setting changed. "
            "Numbers are computed on the image the pipeline actually worked on, after "
            f"downscaling to a long side of {settings.output_long_side}px."
        ),
        tables=(placement_table, accuracy_table, realism_table),
    )
    print()
    print(markdown_table(placement_table.headers, placement_table.rows))
    print()
    print(markdown_table(accuracy_table.headers, accuracy_table.rows))
    print()
    print(markdown_table(realism_table.headers, realism_table.rows))
    print()
    print(f"report: {report_path}")
    return 0


def command_web(args: argparse.Namespace) -> int:
    from .web import load_labels, render_report, run_web_set

    settings = settings_from_args(args)
    folder = Path(args.samples)
    if not folder.is_dir():
        raise BandageError(f"no such folder: {folder}")
    results = run_web_set(folder, settings, Path(args.out))
    labels = load_labels(folder)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(render_report(results, labels, settings))
    for result in results:
        mark = "placed" if result.placed else ("detected" if result.detected else "refused")
        print(f"{result.name}: {mark} {result.message}".rstrip())
    print(f"report: {report_path}")
    return 0


def command_licensed(args: argparse.Namespace) -> int:
    from .licensed import (
        comparison_section,
        evaluate_folder,
        sweep,
        write_licensed_report,
    )

    settings = settings_from_args(args)
    folder = Path(args.samples)
    if not folder.is_dir():
        raise BandageError(f"samples folder not found: {folder}")
    masks = Path(args.masks) if args.masks else None
    results = evaluate_folder(folder, settings, Path(args.out), masks)
    if args.extra_samples:
        extra = Path(args.extra_samples)
        if extra.is_dir():
            # No out_dir: nothing from this folder may be written into the repo.
            results += evaluate_folder(extra, settings, None, None)
    sweeps = []
    cached: list[dict[str, object]] = []
    for saved in args.sweep_json or []:
        loaded = json.loads(Path(saved).read_text())
        cached.extend(loaded if isinstance(loaded, list) else [loaded])
    sweeps.extend(s for s in cached if s.get("detector") == settings.detection.mode)
    for folder_name in args.sweep_folder or []:
        if args.sweep_count > 0:
            sweeps.append(
                sweep(Path(folder_name), settings, args.sweep_count, args.sweep_seed)
            )
    comparison = []
    if args.compare_color and settings.detection.mode != "color":
        # The same folder and the same random samples through the classical
        # detector, so the before/after numbers are measured rather than recalled.
        from dataclasses import replace as _replace

        colour = settings.with_overrides(
            detection=_replace(settings.detection, mode="color")
        )
        baseline = evaluate_folder(folder, colour, None, masks)
        if args.extra_samples:
            extra = Path(args.extra_samples)
            if extra.is_dir():
                baseline += evaluate_folder(extra, colour, None, None)
        baseline_sweeps = [s for s in cached if s.get("detector") == "color"]
        for folder_name in args.sweep_folder or []:
            if args.sweep_count > 0:
                baseline_sweeps.append(
                    sweep(Path(folder_name), colour, args.sweep_count, args.sweep_seed)
                )
        comparison = comparison_section(results, baseline, sweeps, baseline_sweeps)
    report = write_licensed_report(results, Path(args.report), sweeps, comparison)
    hits = sum(1 for r in results if r.verdict == "hit")
    print(f"{hits}/{len(results)} placed cleanly; report: {report}")
    for result in results:
        print(
            f"  {result.name}: detected={'yes' if result.detected else 'no'} "
            f"placed={'yes' if result.placed else 'no'} {result.verdict}"
            + (f" [{result.gate}]" if result.gate else "")
        )
    if args.json:
        print(
            json.dumps(
                {
                    "results": [asdict(r) for r in results],
                    "sweeps": sweeps,
                    "report": str(report),
                },
                indent=2,
            )
        )
    return 0


def command_synthetic(args: argparse.Namespace) -> int:
    image, mask = render_arm_photo(seed=args.seed)
    target = save_image(args.out, image)
    save_image(Path(args.out).with_name(Path(args.out).stem + "_mask.png"), mask)
    print(f"synthetic arm written to {target}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "place": command_place,
        "demo": command_demo,
        "licensed": command_licensed,
        "web": command_web,
        "synthetic": command_synthetic,
    }
    try:
        return handlers[args.command](args)
    except BandageError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
