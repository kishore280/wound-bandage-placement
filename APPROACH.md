# Approach

It takes a photo of a wound, finds it, places a band-aid and writes both side
by side.

Detection is a pretrained segmentation model, not colour thresholds: WoundTrace,
an LR-ASPP network on a MobileNetV3-Large backbone, 512x512 input, ONNX on CPU via
onnxruntime. It is trained on wound photographs plus 1,242 healthy-skin
photographs as negatives, which is why it does not dress clean skin: 0 of
6 clean arms and 0 of 120 healthy feet. The classical detector I began with fired
on 78% of wound photos and 84% of healthy feet: a detection meant nothing.

The input pipeline is the model's own: letterbox to 512 keeping the aspect
ratio, ImageNet normalisation, threshold 0.5. The mask must then pass assertions,
not thresholds: non-empty, 0.15% to 15% of the frame, clear of the edge, one
dominant region, or the program exits with the reason.

On 27 ordinary web photographs it dresses clinical-style wounds and stops there.
Of the 11 with a visible wound, 4 were dressed, none on the wrong region, 7
refused; all four misses I tested went on with a tap, and no clean arm was dressed.
A tap is therefore the fallback: `--point` names the wound, the model finds the
boundary in a crop around it, and a region indistinguishable from skin is refused.

Downstream is deterministic: the mask becomes a minimum-area rectangle; the
dressing is sized from a real 72 by 19 mm strip, drawn, warped with a taper, and
blended with a chroma and light match and three shadow passes.

On ten openly licensed wound photographs and four healthy controls: 6 of 10 placed
on the wound, 0 of 4 controls dressed, against 4 of 10 and 4 of 4 before. Weights
are hash-pinned, never committed; the repository is MIT, the weights
non-commercial, provenance recorded.
