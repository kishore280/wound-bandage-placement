# Approach

It takes a photo of a wound, finds it, places a band-aid and writes both side
by side.

Detection is a pretrained segmentation model, not colour thresholds: WoundVision
V6 stage 1, a ResNet18 U-Net, 320x320 input, ONNX on CPU via onnxruntime. The
classical detector I began with fired on 78% of wound photos and 84% of healthy
feet, so a detection meant nothing; the model is now the only detector, and the
colour path stays behind a flag.

At 320px a 4000px photo puts a 1 cm wound on two pixels, so the frame is run whole
and again in four half-frame crops, combined by maximum. The mask must then pass
assertions, not tuned thresholds: non-empty, 0.15% to 15% of the frame, clear of
the edge, one dominant region, or the program exits with the reason.

On 27 ordinary web photographs it dresses clinical-style wounds and stops there.
Of the 11 with a visible wound, 5 were dressed automatically, 2 on the wrong region
and 4 refused; all four went on with a tap, and no clean arm was dressed. So the
fallback is a tap: `--point` names the wound, the model finds the boundary in a
crop around it, and a region indistinguishable from skin is refused.

Downstream is deterministic: the mask becomes a minimum-area rectangle; the
dressing is sized from a real 72 by 19 mm strip, drawn, warped with a taper, and
blended with a chroma and light match, plus three shadow passes.

On ten openly licensed wound photographs and four healthy controls: 9 of 10 placed
on the wound, 0 of 4 controls dressed, against 4 of 10 and 4 of 4 before.
The miss is linear erythema under intact skin. Weights are hash-pinned and never
committed; the model card is MIT, provenance recorded.
