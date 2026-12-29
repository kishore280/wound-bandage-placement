# Approach

It takes a photo of an arm with a wound, finds the wound, places a band-aid and
writes both side by side.

No YOLO: the path is classical. The arm is found with a broad skin chroma mask, then each pixel is compared with its own
neighbourhood, a top-hat on redness plus a black-hat on brightness, so uneven
lighting drops out. The best blob must pass gates: area 0.15 to 15 percent of the
frame, at least 2.5 Lab units redder than the skin around it, one solid blob,
clear of the frame edge, then GrabCut refines it. A text-prompted detector plus SAM
sits behind a flag.

The mask becomes a minimum-area rectangle: centre, length, width, angle. The
dressing is sized in millimetres from a real 72 by 19 mm strip, using the visible
width of the limb as the only scale the photo carries. Drawn, not pasted, warped
on with a taper along the far edge. The pad is an open-weave gauze at
a physical 0.85 mm pitch with real apertures, lit with the arm's measured light;
the strip carries two folds and a lifted corner whose shadow falls on the skin.
Grain is lifted from the flattest patch of the photo.

Blending runs black level, chroma and light match, shadow, grain, then a
feathered edge. Assumptions: the limb is about 80 mm wide, so sizing is
approximate, and the wound is redder or darker than the skin.

Measured limits, ten openly licensed photographs
(`outputs/licensed_report.md`): four placed on the marked wound, three on the
wrong region, two rejected for touching the frame, all four healthy controls
dressed. It fires on 78% of 120 wound photos and 84% of 120
healthy feet: close to indiscriminate there, and dark skin falls outside the fixed
chroma band.
