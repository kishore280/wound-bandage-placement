# Approach

This tool detects a wound in a photograph, places a realistic fabric band-aid
over it, and writes the original and result side by side.

Detection uses **WoundTrace**, a pretrained LR-ASPP MobileNetV3-Large ONNX
segmenter (512x512 input, CPU via `onnxruntime`), trained on wound datasets plus
1,242 healthy-skin negatives so clean skin is not dressed. Inputs are
letterboxed with ImageNet normalization and thresholded at 0.5, then filtered by
plausibility assertions (non-empty, 0.15%–15% of frame, away from edges, one
dominant region). For faint everyday wounds the detector misses, `--point`
provides a seeded fallback that refines the boundary locally and still refuses
clean skin.

Geometry and compositing are deterministic on CPU with no PyTorch dependency. A
quantized **Depth Anything V2 Small** ONNX model (25 MB) supplies relative
depth, surface normals, smooth foreground clipping, and narrow-limb detection so
finger wounds wrap perpendicularly across the digit. The dressing uses a
bundled flexible-fabric RGBA sprite de-biased to neutral khaki-beige (with a
procedural fallback); narrow wraps sample the clean woven wing so no pad seam
crosses the limb.

Illumination is estimated using ring-only normalized convolution so the
occluded dark wound never bleeds through the opaque plaster. Blending combines
intrinsic-inspired chroma matching, Lambertian depth shading, skin-crease
ambient occlusion, a directional hairline contact shadow, per-pixel shallow
depth-of-field blur matching, post-remap unsharp masking, camera-matched grain,
and a sub-pixel lit edge rim.

Evaluated on real-world internet photos alongside clinical controls, the
pipeline avoids dressing healthy skin while cutting seam error sharply (palm
ΔE00 ≈ 1.0, wrapped finger ΔE00 ≈ 7.4). Code is MIT; model weights are
hash-pinned externally.
