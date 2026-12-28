# Research questions from NeMO on SPE3R

Started 27 Dec 2026. Each entry: the question, what we saw, what is still open.

## 1. A better 3D shape than the learned hull (major result)
- **Question:** how can a few-shot method build the real shape of a satellite, with thin panels, gaps and booms, instead of a blob?
- **Seen:** NeMO's encoder predicts a smooth hull for every satellite we looked at (6). It is learned, not a setting. 32 references instead of 8 or zooming in do not change it. For juice the hull is far from the real shape (29% of its points float in empty space); for stardust it fits much better (6%), and NeMO works there.
- **Seen:** with perfect CAD points, pixels in the right place rise from 27% to 49% on juice and from 56% to 77% on rosetta (180 deg turns counted as correct).
- **Seen (scale and position, 40 images each, distance within 10% of the truth, no correction factor):** stardust 2 -> 36, proba_2 0 -> 36, rosetta 0 -> 13, juice 0 -> 6, acrimsat 0 -> 5, near_07 0 -> 4 (NeMO's points -> CAD points). A correct shape gives the right scale directly, but only where the decoder also works.
- **Seen (second problem, after the hull):** on the failing satellites the decoder shrinks the shape by a different amount in every image, also with CAD points, so PnP puts the satellite too close.
- **Explained:** the shrinking comes from mixing up equal-looking panels, see 2.
- **Open:** ideas for the hull: retrain on satellite-like shapes, or replace the points with a shape rebuilt online (outlines, SLAM, NeRF).

## 2. Symmetric satellites: which panel is it?
- **Question:** can a single image tell identical panels apart, or does it take tracking over time?
- **Seen:** DINOv2 finds the right spot on a panel, but not which panel. On acrimsat, NeMO blends several turns together instead of choosing one. The paper also names symmetric objects as a limitation and blames the training.

- **Seen:** on acrimsat the panel features barely tell the panels apart: even a classifier trained on 300 labelled images names the right one in 35% of patches (guessing: 25%). NeMO's 3D points do no better than guessing, also with CAD points.
- **Open:** which other parts (body, antennas, dish) show the turn? This was not measured.

- **Major result, the cause of the failures on acrimsat, near_07 and much of juice and rosetta:** the decoder has to give ONE 3D place per pixel. If a pixel fits two or four equal-looking panels, it predicts something in between, which is near the middle of the satellite. So the panels shrink towards the middle, their confidence drops to about 0, PnP only gets the body, and scale and rotation fail.
- **Test:** painting each panel a different colour (references and test images) fixes acrimsat and near_07 almost completely (rotation 37 and 39 of 40, scale 40 and 39 of 40), also with NeMO's own points. Painting all panels the same colour changes almost nothing, so visibility is not the reason. See `out/why_shrink/`.
- **Still wrong after painting:** the roll around the long axis on juice and rosetta (rotation 19 and 16 of 40).
- **Ideas:** predict several possible places per pixel instead of one average; choose one turn first and use only references that fit it; use the previous pose from tracking to choose the turn; train with a loss that accepts equal-looking turns.

- **Key point (Nicki):** if the image does not contain the information, no single-image method can know the turn. The method should then report all turns that fit, not an average. NeMO's averaging is the avoidable part.
- **Related work** (abstracts and search summaries only, except HAT, read in large part): several poses per image (Manhardt et al., ICCV 2019, arXiv 1812.00287); filter that keeps a rotation distribution over time (PoseRBPF, 1905.09304); choosing the next view (ActivePose, 2509.11364; Yang et al., 2503.03726); several hypotheses in object SLAM (2108.01225).
- **Closest work:** HAT (Lopo, Dehban, Ventura, Lisbon, Sept 2026, arXiv 2609.21597): several pose candidates per image, DROID-SLAM motion picks the consistent one, for near-symmetric spacecraft. Needs a metric CAD model. Possible gap: the same without CAD, for an unknown satellite, with the model built online.
- **Idea (Nicki):** zoom in on the bus first (dish, bus shape give the rotation), then use the full view for the panels, with the constraint that both are connected.
- **Tested with enlarged SPE3R images, no paint: no gain.** Rosetta stays at 5 of 60, also with 16 references; dawn, smart_1 and bepi_mtm show no clear gain either, juice gets worse. The crop itself is correct (true 3D points give 60 of 60), and zoomed crops cost little on stardust and proba_2. The bus is only about 84 pixels wide, so enlarging it adds no detail, and strong light and shadow change how it looks. See `out/bus_zoom/`.
- **Open:** the same with real close-ups (camera nearer or higher resolution). SPE3R cannot answer this.

## 3. Heavy shadow
- **Question:** how to estimate pose when most of the satellite is dark?
- **Seen:** even good satellites miss mostly in dark images. Set aside for now. Legrand's NeRF work varies the lighting and could help here.

## 4. Thin parts that decide the rotation
- **Question:** how to use antennas and booms that are about 1 pixel wide?
- **Seen:** on juice and rosetta the long axis is mostly right and the roll around it is wrong. DINOv2 works on 14 px patches, SPE3R images are 256 px.

- **Explained (partly):** the wrong roll on rosetta and juice is not a true symmetry, because the dish, booms and body show the right roll. It is also not the thin shape: true 3D points for the same pixels give the right rotation every time, and nearly always with small errors added. NeMO places the pixels wrongly around the long axis: points across the panel and body are squeezed towards the axis, like the panels that collapse to the middle (see 2).
- **Seen:** marking the panel ends fixes the long axis. Marking front and back as well does not fix the roll, so NeMO does not combine "this end" and "this side" into the right roll.
- **Seen (Nicki's idea):** the blob adds to this. In NeMO's rosetta model the dish is merged into the hull, a similar bulge sits on the opposite side where nothing is, and the panel tips are missing. Such a model looks almost the same after a half turn. But the roll stays wrong with CAD points too, so the blob is not the only cause. See `out/rosetta_model/`.
- **Explained:** the dish is too hard to see. Painting it bright yellow (panel ends painted in both cases) raises the right rotations from 26 to 49 of 80 with NeMO's own points and from 22 to 56 of 80 with CAD points. So NeMO can use a small part when it stands out, and the hull is the smaller problem for the roll. See `out/dish/`.
- **Seen:** the dish alone is not enough. Without painted panel ends only 11 (NeMO's points) and 22 (CAD points) of 80 are right, because the ends still get mixed up.
- **Open:** what makes a real dish stand out: higher resolution, better lighting, or features made for small parts?

## 5. Metric scale and a usable object frame
- **Question:** how to get metric scale and a fixed frame, so that an arm can grasp a point annotated once?
- **Seen:** NeMO's scale is arbitrary and not tied to object size. The sideways position is good (2 to 7 cm). The error is almost all in distance, which is the same as scale. True 3D points through the same PnP give about 1 cm, so the PnP step and camera data are fine. The hull is a large part of the problem (see 1).

## Ideas: getting the effect of the paint on real images (brainstorm, none tested)
1. **Try every colouring:** label the panels once in the references, paint the test image in every possible order, run NeMO on each, keep the most consistent pose. For truly symmetric satellites any winner is fine.
2. **Let tracking carry the colours:** follow each panel's mask from frame to frame, so panel A stays panel A.
3. **Label the dish by hand in the references,** find it in new images with a segmentation or matching model.
4. **Skip NeMO for the marked parts:** use dish centre and panel corners directly as PnP points, for each possible order.

## Idea (Nicki, 2026-12-27): find the parts, then the pose from their arrangement
- Each part (bus, panel, dish) may be a simple blob; the pose comes from where the parts sit relative to each other. Fits what NeMO does badly (thin parts, hull) and gives small parts like the dish an equal vote.
- Does not solve by itself: which equal panel is which (try each assignment, or tracking), hidden parts, metric scale. Part centres alone are too few/too much in a line on two-panel craft: need outlines, panel axes or corners too.
- Closest work (search summaries only, papers not read yet):
  - Park & D'Amico, AIAA SciTech 2024, "Rapid abstraction of spacecraft 3D structure from single 2D image": introduced SPE3R; CNN gives pose + coarse shape as superquadrics from ONE image. Must read before the call.
  - arXiv 2507.19459 (Stanford): those primitives initialise 3D Gaussian splatting. A follow-on paper on body-axis ambiguities is cited in arXiv 2605.00147 (find it).
  - SpaceSense-Bench 2603.09320: 136 satellites, 7 part classes, 6DoF poses; small parts hard.
  - 2606.15427: frozen SAM3 with text prompts for body/solar array/antenna/thruster. SwiM 2507.10775: part masks.
  - ShapeShift 2304.04861: pose relative to a fitted primitive.
- Possible gap (unverified): few-shot part model + part assignment kept consistent over time, no CAD.
- **Tested (2026-12-27, `out/parts_pose/parts.py`, overlays there):** one ellipsoid per part, built from 8 reference masks with known poses; pose = search for the best mask overlap, every panel order tried. No NeMO, no image features. PERFECT part masks from CAD. Right within 20 deg, equal turns count: acrimsat 39/40, rosetta 32/40.
  - Outline only, parts not told apart: 15/20 and 12/20. Sloppy masks (each part shifted up to 4 px, grown/shrunk 2 px): acrimsat 18/20, rosetta 8/20.
  - Rosetta misses: dish hidden (1/4 right), or the search did not reach the true pose although it scores better (6 of 8).
  - **Open:** are real part masks good enough, mainly for rosetta's dish and thin panels? How to get reference poses for an unknown satellite?

## MAIN RESULT (2026-12-27): coloured panels on all satellites, notebook settings (`out/painted_eval/`, `compare.py -v`)
40 satellites with several panels, 50 images each. Own colour per panel vs original vs all panels one colour:
- Rotation within 20 deg (equal turns count): 57% original, 64% one colour, 84% own colours. Notebook median 25.2 / 19.9 / 7.6 deg.
- Distance within 10%: 51 / 58 / 85%. Satellites with >=80% right: 9 / 15 / 31.
- 9 satellites with a single panel: colouring changes nothing (78% -> 78%). So the mix-up between equal panels is the main cause, not visibility.
- Still weak with colours: long thin panels + tiny bus (rosetta 30%, bepi_mtm 30%, smart_1 34%, juice 40%, deep_space_1 46%, dawn 54%): roll around the long axis.
- For rosetta, juice, dawn, smart_1, bepi_mtm the ORIGINAL images give no usable distance either (0-12% within 10%) and never a confident image.
- **Warning for tracking initialisation:** with colours NeMO becomes confident on 4 of these 5 although the roll is often wrong. Confidence does not cover the roll.
- Colours need CAD + true pose: diagnosis, not a method.

## Options to break the panel mix-up WITHOUT CAD / true pose (2026-12-27, ideas, none tested)
Decoder side (new image): (1) paint every possible panel order, run the decoder on each, keep the best fit; (2) paint from the previous pose: label NeMO's own 3D points by panel, project them with the last pose; (3) retrain the decoder to output several answers. Picking after PnP alone is too late: the points are already averaged.
Encoder side (references must agree on panel names): (4) take references from a short video and follow the panels; (5) add references one by one, each time try both colourings and keep the one that fits the model so far; (6) name panels by hand (only where a human can tell them apart).
Panel masks: segmentation model instead of CAD. Not solved by any of these: roll when bus/dish give no information.
- **Open:** encoder and decoder were always painted together, so which half suffers more is not separated yet.

## The field, checked 2026-12-27 (texts in out/paper/field/)
- **Closest to Nicki's plan: Francesch Huc & D'Amico (Stanford), arXiv 2610.07231, IEEE Aerospace 2027.** Unknown spacecraft, one camera: SuperPoint+LightGlue -> learned odometry -> MSCKF with loop closure. Up to scale (range only with known manoeuvres). Median attitude ~2.5 deg in simulation. No shape model is built. SMART-1 excluded (dark, too little texture); symmetric craft can give wrong loop closures, only rejected by gates; filter over-confident; box from the true mask.
- **SPE3R+** (Oct 2026, purl.stanford.edu/rn464ph6457, CC BY-NC-SA): 103 craft, real scale, 1920x1200 grayscale, masks, metric depth, 5000 images each. Random views as far as described; the paper renders its trajectories separately.
- HAT 2609.21597: several poses + SLAM motion for near-symmetric craft, needs metric CAD.
- UCLouvain/KU Leuven: NeRF reconstruction with illumination + pose uncertainty 2605.18447, offline, calls ONLINE reconstruction an open problem; CAD-free pose via NeRF 2605.19649. Legrand's thesis defended 18 June 2026.
- General field: object pose without CAD, tracking + reconstruction from video (Point2Pose ECCV 2026 RGB-D, GRC-Pose 2609.39116 RGB). 2610.11815 names well-separated alternative poses of symmetric objects as its limitation.
- Detry's page: 2026 papers mostly robot manipulation / probabilistic shared control; space PhD position open, start spring 2027 (page updated 18 Dec 2026).
- **Candidate gap (not proven):** online tracking + model building of an unknown craft that keeps several answers while views are ambiguous. Check against 2303.07872, 2107.09265 (ambiguity-aware object SLAM).
