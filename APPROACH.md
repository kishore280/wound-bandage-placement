# Approach

The program takes a photo of an arm with a wound, finds the wound, places a
band-aid on it and writes the original and the result side by side.

I did not use a YOLO model: there are no public wound weights, and one trained on
foot ulcers would not transfer to an arm. The default path is classical. The arm
is found with a broad skin chroma mask, then each pixel is compared with its own
neighbourhood, a top-hat on redness plus a black-hat on brightness, so uneven
lighting drops out. The best blob must pass gates: area between 0.15 and 15
percent of the frame, at least 2.5 Lab units redder than the skin around it, one
solid blob, clear of the frame edge. GrabCut refines it. A text-prompted detector
plus SAM sits behind a flag for photos where colour does not separate the wound.

The mask becomes a minimum-area rectangle: centre, length, width, angle. The
dressing is sized in millimetres from a real 72 by 19 mm strip, using the visible
width of the limb as the only scale the photo carries. It is drawn, not pasted
from a stock image, then warped on with a slight taper along the far edge. The
pad is an open-weave gauze at a physical 0.85 mm pitch with real apertures, lit
with the arm's measured light; the strip carries two folds and a lifted corner
whose shadow falls on the skin. Grain is lifted from the flattest patch of the
photo.

Blending: black level, chroma and light match, shadow passes, grain, then a
feathered edge filled with the patch's own colour.

Assumptions: the limb is about 80 mm wide, so sizing is approximate; the wound is
redder or darker than the skin; one dressing covers it.

Measured limits, on ten openly licensed photographs
(`outputs/licensed_report.md`): four placed on the marked wound, three dressed
the wrong region, two were rejected for touching the frame, one never scored, and
all four healthy controls got a band-aid. On 120 random wound photos the detector
fires 78% of the time and on 120 healthy feet 84%: on that dataset it is close to
indiscriminate, and dark skin falls outside its fixed chroma band.
