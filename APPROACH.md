# Approach

It takes a photo of an arm with a wound, finds the wound, places a band-aid and
writes both side by side.

Detection is a pretrained segmentation model, not colour thresholds: WoundVision
V6 stage 1, a ResNet18 U-Net, 320x320 input, ONNX on CPU through onnxruntime. The
classical detector I began with fired on 78% of 120 wound photos and 84% of 120
healthy feet: a detection meant nothing. The model is now the only
detector; the colour path survives behind a flag as a demonstration.

The model works at 320px, so a 4000px photo puts a 1 cm wound on two pixels: the
frame is run whole and again in four half-frame crops, combined by maximum. The
mask must then pass assertions, not tuned thresholds: non-empty, 0.15% to 15% of
the frame, clear of the frame edge, one dominant region. If it fails, the program
exits with the reason and writes nothing.

When automatic detection cannot see a small wound, a tap does: `--point` names it,
the model finds the boundary in a crop around the tap, and a region
indistinguishable from the surrounding skin is refused rather than dressed.

Downstream is deterministic: the mask becomes a minimum-area rectangle; the
dressing is sized in millimetres from a real 72 by 19 mm strip; it is drawn,
warped with a taper along the far edge, and blended with a chroma and light match,
three shadow passes, grain from flat skin, and a feathered edge.

On ten openly licensed wound photographs and four healthy controls: 9 of 10 placed
on the marked wound, 0 of 4 controls dressed, against 4 of 10 and 4 of 4 before.
The miss is linear erythema under intact skin. Weights are downloaded at first
run and hash-pinned, never committed; the model card is MIT, its training-data
provenance recorded.
