"""Running the pipeline over an openly licensed wound photo set.

The four photographs in ``samples/`` were chosen to show the pipeline working.
This module is the other half: a folder of clinical photographs that nobody
chose for this program, run end to end, with the failures kept in the table
rather than dropped from it.

Three things it records that the normal report does not:

* **which gate rejected a photo.** A miss is reported with the gate, the number
  that failed and its limit, so the failure can be argued with;
* **whether that rejection was right.** For a wound photo a rejection is a false
  negative; for a healthy control it is the correct answer. Where the dataset
  carries a mask, the rejected candidate is compared with it, which separates
  "the gate turned away the wound itself" from "the wound never scored high
  enough and the gate was judging something else";
* **the dressing's scale against the frame.** The millimetre sizing assumes an
  80 mm limb, so a tight crop of a foot makes the strip absurdly large. That is
  a real limit of the method and it belongs in the numbers, not in a footnote.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from .config import GateConfig, Settings
from .detect_color import diagnose_wound
from .errors import BandageError
from .imageio import downscale, load_image
from .metrics import dice
from .pipeline import run_placement

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class CaseResult:
    """One photograph, through the pipeline, with the failure kept in the record."""

    name: str
    group: str  # "limb", "foot", "healthy" or "fuseg"
    detected: bool
    placed: bool
    gate: str
    gate_numbers: str
    verdict: str
    gt_dice: float | None
    seam_delta_e00: float | None
    gradient_ratio: float | None
    noise_ratio: float | None
    coverage_index: float | None
    strip_fraction: float | None
    message: str


def _group_of(name: str) -> str:
    """Group from the file name: h* are the healthy controls, 09/10 are feet."""
    stem = Path(name).stem.lower()
    if stem.startswith("h"):
        return "healthy"
    if stem.startswith("fuseg"):
        return "fuseg"
    if stem[:2] in {"09", "10"}:
        return "foot"
    return "limb"


def _load_mask(mask_path: Path | None, shape: tuple[int, int]) -> np.ndarray | None:
    """A reference mask at the photograph's own resolution, or None."""
    if mask_path is None or not mask_path.exists():
        return None
    raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw is None:
        return None
    height, width = shape
    if raw.shape[:2] != (height, width):
        raw = cv2.resize(raw, (width, height), interpolation=cv2.INTER_NEAREST)
    return (raw > 127).astype(np.uint8)


def _gate_name(diagnosis: object, gates: GateConfig) -> str:
    """The gate a rejection is attributable to, from the numbers that failed."""
    verdict = getattr(diagnosis, "best", None)
    if verdict is None:
        return "score threshold"
    if verdict.touches_frame:
        return "frame contact"
    if verdict.area_fraction < gates.min_area_fraction:
        return "area fraction (below floor)"
    if verdict.area_fraction > gates.max_area_fraction:
        return "area fraction (above ceiling)"
    if verdict.red_excess < gates.min_red_excess:
        return "a* contrast"
    if verdict.solidity < gates.min_solidity:
        return "solidity"
    if verdict.skin_border_overlap > gates.max_skin_border_overlap:
        return "skin border overlap"
    return "gate"


def _gate_numbers(verdict: object) -> str:
    if verdict is None:
        return ""
    return (
        f"area {verdict.area_fraction:.2%}, "
        f"a*+{verdict.red_excess:.1f}, "
        f"solidity {verdict.solidity:.2f}, "
        f"border {verdict.skin_border_overlap:.0%}"
    )


def evaluate_image(
    path: Path,
    settings: Settings,
    mask_path: Path | None = None,
    group: str | None = None,
) -> CaseResult:
    """Run one photograph and keep every number that explains the outcome."""
    full = load_image(path)
    image = downscale(full, settings.output_long_side)
    reference = _load_mask(mask_path, image.shape[:2])
    diagnosis = diagnose_wound(image, settings.detection, settings.gates)
    detected = bool(diagnosis.accepted)

    placed = False
    seam = gradient = noise = coverage = strip_fraction = None
    message = diagnosis.message
    gt_dice = None
    if detected:
        try:
            result = run_placement(image, settings)
        except BandageError as error:
            message = f"detected but not placed: {error}"
        else:
            placed = True
            seam = float(result.realism.seam_delta_e00)
            gradient = float(result.realism.boundary_gradient_ratio)
            noise = float(result.realism.noise_sigma_ratio)
            coverage = float(result.metrics.coverage_index)
            strip_fraction = float(
                result.placement.length / max(image.shape[:2])
            )
            if reference is not None:
                gt_dice = float(dice(result.wound_mask, reference))
            if result.warnings:
                message = "; ".join(result.warnings)

    resolved_group = group or _group_of(path.name)
    # A healthy control is the only group known to contain no wound. The others
    # are wound photographs; FUSeg's masks are held by the challenge, so those
    # rows are scored on detection and placement but not on Dice.
    wound_present = resolved_group != "healthy"
    if not detected and not wound_present:
        verdict = "correct rejection"
    elif not detected and reference is not None:
        # Was the rejected candidate the wound, or something else?
        candidate = diagnosis.candidate_mask
        if candidate is None:
            verdict = "false negative (nothing proposed)"
        else:
            overlap = float(dice(candidate, reference))
            verdict = (
                "false negative (gate rejected the wound)"
                if overlap >= 0.30
                else f"false negative (gate rejected something else, Dice {overlap:.2f} to the wound)"
            )
    elif detected and not wound_present:
        verdict = "false positive (no wound in this photo)"
    elif detected and reference is not None:
        if gt_dice is None or gt_dice >= 0.25:
            verdict = "hit"
        else:
            # Something was found and dressed, but not the marked wound.
            verdict = f"dressed the wrong region (Dice {gt_dice:.2f} with the marked wound)"
    elif detected:
        verdict = "hit (detected and placed; no mask to score)"
    else:
        verdict = "false negative (no mask to score against)"

    return CaseResult(
        name=path.name,
        group=resolved_group,
        detected=detected,
        placed=placed,
        gate="" if detected else _gate_name(diagnosis, settings.gates),
        gate_numbers="" if detected else _gate_numbers(diagnosis.best),
        verdict=verdict,
        gt_dice=gt_dice,
        seam_delta_e00=seam,
        gradient_ratio=gradient,
        noise_ratio=noise,
        coverage_index=coverage,
        strip_fraction=strip_fraction,
        message=message,
    )


def evaluate_folder(
    folder: Path,
    settings: Settings,
    out_dir: Path | None = None,
    masks_dir: Path | None = None,
) -> list[CaseResult]:
    """Every image in a folder, in file order, with crops written for the hits."""
    images = sorted(
        path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    results: list[CaseResult] = []
    for path in images:
        mask = None
        if masks_dir is not None:
            for suffix in (".jpg", ".png"):
                candidate = masks_dir / (path.stem + suffix)
                if candidate.exists():
                    mask = candidate
                    break
        results.append(evaluate_image(path, settings, mask))
        if out_dir is not None:
            _write_case_image(path, settings, out_dir)
    return results


def _write_case_image(path: Path, settings: Settings, out_dir: Path) -> None:
    """Write the side-by-side and the 1:1 crop for one photo, when it places."""
    from .pipeline import process_file

    try:
        process_file(path, out_dir, settings)
    except BandageError:
        return


def sweep(
    folder: Path,
    settings: Settings,
    count: int,
    seed: int = 0,
    healthy: bool = False,
) -> dict[str, object]:
    """Detection-only pass over a random sample, for a rate rather than a story.

    The ten photographs in the table are chosen for variety by eye, which is
    exactly the kind of choice that flatters a detector. This runs the detector
    alone over a random sample and reports how often it fires, so the table can
    be read against a base rate.
    """
    images = sorted(
        path for path in folder.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not images:
        return {"sampled": 0}
    rng = np.random.default_rng(seed)
    take = min(count, len(images))
    chosen = [images[i] for i in rng.choice(len(images), size=take, replace=False)]
    fired = 0
    gates: dict[str, int] = {}
    for path in chosen:
        image = downscale(load_image(path), settings.output_long_side)
        diagnosis = diagnose_wound(image, settings.detection, settings.gates)
        if diagnosis.accepted:
            fired += 1
        else:
            key = (
                "score threshold"
                if diagnosis.best is None
                else _gate_name(diagnosis, settings.gates)
            )
            gates[key] = gates.get(key, 0) + 1
    return {
        "folder": folder.name,
        "sampled": take,
        "fired": fired,
        "rate": fired / take,
        "healthy": healthy,
        "rejections": gates,
    }


def write_licensed_report(
    results: Sequence[CaseResult],
    path: Path,
    sweeps: Sequence[dict[str, object]] = (),
) -> Path:
    """A markdown table per group plus the JSON behind it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    lines.append("# Licensed wound photographs: what breaks and why")
    lines.append("")
    lines.append(
        "Every row is the shipped pipeline, default settings, run on a photograph "
        "nobody chose for this program. Seam and gradient numbers are computed on "
        "the photograph's own pixels; these photographs are 331 px square, so the "
        "dressing is only about 40 px wide and the 1:1 judgement here is limited by "
        "the source resolution, not by the renderer."
    )
    lines.append("")
    groups = (
        ("limb", "Lower limbs and arms"),
        ("foot", "Feet (a foot is not the target: the limb-width ruler assumes an arm)"),
        ("fuseg", "FUSeg (numbers only: no pixels are redistributed)"),
        ("healthy", "Healthy controls (no wound present)"),
    )
    header = (
        "| photo | detected | placed | GT Dice | seam dE00 | gradient ratio | "
        "strip/frame | gate | verdict |"
    )
    rule = "|---|---|---|---|---|---|---|---|---|"
    for key, title in groups:
        rows = [r for r in results if r.group == key]
        if not rows:
            continue
        lines.append(f"## {title}")
        lines.append("")
        lines.append(header)
        lines.append(rule)
        for r in rows:
            lines.append(
                "| {name} | {det} | {placed} | {dice} | {seam} | {grad} | {strip} | "
                "{gate} | {verdict} |".format(
                    name=r.name,
                    det="yes" if r.detected else "no",
                    placed="yes" if r.placed else "no",
                    dice="-" if r.gt_dice is None else f"{r.gt_dice:.2f}",
                    seam="-" if r.seam_delta_e00 is None else f"{r.seam_delta_e00:.2f}",
                    grad="-" if r.gradient_ratio is None else f"{r.gradient_ratio:.2f}",
                    strip="-" if r.strip_fraction is None else f"{r.strip_fraction:.2f}",
                    gate=r.gate or "-",
                    verdict=r.verdict,
                )
            )
        lines.append("")
        notes = [r for r in rows if r.gate_numbers]
        if notes:
            lines.append("Gate numbers behind the misses:")
            lines.append("")
            for r in notes:
                lines.append(f"- `{r.name}`: {r.gate_numbers}")
            lines.append("")
    if sweeps:
        lines.append("## Detection rate on random samples")
        lines.append("")
        lines.append("| folder | sampled | detector fired | rate | rejections |")
        lines.append("|---|---|---|---|---|")
        for s in sweeps:
            if not s.get("sampled"):
                continue
            rejections = ", ".join(
                f"{k} {v}" for k, v in sorted(s["rejections"].items())
            )
            lines.append(
                f"| {s['folder']} | {s['sampled']} | {s['fired']} | "
                f"{s['rate']:.0%} | {rejections or '-'} |"
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(
        json.dumps([asdict(r) for r in results], indent=2) + "\n", encoding="utf-8"
    )
    return path
