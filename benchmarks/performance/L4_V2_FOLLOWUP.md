# Inference V2 follow-up on NVIDIA L4

This supersedes the open-work list in [the pilot](L4_V2.md). Partial acceptance.
The same pilot clip, weights and probe hashes were verified. Python 3.13.18,
Torch 2.14.1+cu130, CUDA 13.0, Ultralytics 8.4.253, OpenCV 4.14.
The notebook retains the raw streams, failures, environment and sample hashes.
The 300-frame fixture is synthetic. Street uses the first 125 frames of
[OpenCV vtest.avi](https://github.com/opencv/opencv/blob/4.x/samples/data/vtest.avi)
transcoded with ffmpeg -vcodec mpeg4 -q:v 3. Source SHA-256
45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf.

## Paired YOLOv8n FP16 results

Run l4_probe.py as in the pilot with --repeat 4 and --batch 1 or 16.
Use --frames 125 --batch 16 for Street. O calls upstream with an explicit OpenCV
reader and Python batching. N0 and M0 consume Native and Managed streams.
M2 accesses both boxes and image. Medians in FPS, ordered as in the probe.
All three parity passes compare every output to O within absolute tolerance
0.0001. The 1080p run matched 1,405 boxes, 300 or 19 forward calls. An
independent OpenCV pass checked exact pixels, frame indices, access and plot
after close with rereading disabled at both batch sizes.

| Revision | Input | Batch | O | N0 | N1 | M0 | M1 | M2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
|327f5c9|MP4|1|78.02|89.595|89.904|84.788|83.428|84.122|
|327f5c9|RAM|1|93.794|91.889|92.942|89.789|90.340|89.346|
|327f5c9|MP4|16|235.188|356.437|348.303|339.38|344.059|344.255|
|327f5c9|RAM|16|433.358|429.311|428.47|406.946|405.83|406.967|
|7612c87|MP4|1|80.408|88.945|87.227|83.219|84.973|87.628|
|7612c87|RAM|1|99.312|97.104|96.318|94.477|91.711|89.807|
|7612c87|MP4|16|256.34|376.629|365.877|362.156|352.154|357.705|
|7612c87|RAM|16|455.109|444.202|437.790|426.209|424.44|426.05|
|f034b47|Street MP4|16|346.495|384.649|391.216|374.790|360.762|365.403|
|f034b47|Street RAM|16|441.708|440.478|438.029|420.059|417.149|409.331|

Paired median ratio 95% percentile intervals, 10,000 bootstrap draws per
comparison, NumPy seed 42. Four pairs give low resolution. P meets the
proposed threshold, B is below target, I is inconclusive. The pilot revisions
ran separately, so there is no paired claim of improvement over H or 627b26b.
B1 MP4 M0 fell from the pilot's 87.724 to 83.219 FPS. B16 MP4 M0 was
364.410 in the pilot. Only M2 B1 versus the original H probe shows a large
and consistent gain (23.677 to 87.628 FPS). N1 still includes the pilot
float64 cast and cannot isolate the updated hook's transfer cost.

| Confirmation | N0/O ≥ .98 | M0/O ≥ .97 | M0/N0 ≥ .98 |
|---|---|---|---|
|MP4 B1|P 1.0540–1.1552|P .9896–1.1096|B .8771–.9713|
|RAM B1|I .9658–1.0104|I .9314–.9898|I .9459–.9882|
|MP4 B16|P 1.3588–1.4991|P 1.3677–1.4321|I .9124–1.0539|
|RAM B16|B .9521–.9768|B .9096–.9402|B .9553–.9718|
|Street MP4 B16|P 1.0411–1.1505|P 1.0643–1.1088|I .9376–1.0651|
|Street RAM B16|I .9512–1.0093|I .9168–.9831|I .9301–1.0003|

## Detector coverage

v2_matrix.py uses 10 in-memory 640 by 384 images alternating a resized bus
photo and its mirror. Two runs per mode and batch, one process per detector.
N is Native, M is Managed, F reads image and boxes, P is packed. Each row
checks delivered count, forward sizes, pixels and Managed/packed box parity.
These are smoke measurements. Native output work varies by backend and the
matrix does not compare to independent upstream models. Torch and Keras
Tiny YOLO fixtures use initialized weights. A star indicates that CUDA
placement was requested but the parameter check could not verify it.

| Case | Model | B1 N/M/F/P FPS | B4 N/M/F/P FPS |
|---|---|---|---|
|02|DETR|9.30/9.09/9.15/9.15|8.71/8.59/8.49/8.38|
|03|Florence-2|1.38/1.35/1.36/1.38|2.71/2.72/2.78/2.80|
|04|Grounding DINO|3.47/3.44/3.42/3.43|3.57/3.56/3.57/3.59|
|06|KerasCV YOLOv8|8.93/8.32/8.29/8.24|28.27/25.97/26.29/26.16|
|07|D-FINE *|3.78/3.69/3.65/3.53|12.89/12.26/12.20/11.80|
|09|Keras Tiny YOLO|57.84/31.83/29.58/26.88|154.48/51.56/45.43/40.04|
|12|RF-DETR *|50.35/47.61/48.86/51.04|148.44/147.89/147.78/143.67|
|14|TF SSD *|38.14/41.76/41.69/41.35|Unsupported fixed batch|
|15|Torch Tiny YOLO|140.66/48.08/43.56/37.74|204.31/55.42/48.97/42.70|
|16|Faster R-CNN|42.88/42.58/41.50/41.70|49.48/48.13/48.40/48.13|
|17|YOLOv8n|102.20/97.40/96.34/98.56|231.95/222.25/222.67/224.88|
|18|YOLO-World|74.71/73.73/72.89/72.32|208.91/188.92/197.34/200.18|
|19|YOLO11n|77.78/75.64/75.63/74.90|209.11/201.67/192.91/188.78|

Initial matrix at 327f5c9. World used OpenAI CLIP at 7612c87. RF-DETR
1.13 used pyDeprecate in an isolated target. KerasCV 0.9 ran with Keras
3.8 and KerasHub 0.18.1 in a separate target. Both retries at f034b47.
Blocked profiles include Detectron2 (missing extension), LocateAnything
(requires Python 3.11.8), MMDetection (Torch 2.1.2 and NumPy below 2),
PaddleDetection (missing Paddle) and SuperGradients (missing 3.6.1).

Case 08 RetinaNet initially rejected bbox_regression. After 5d6683c,
a separate Native run at f034b47 verified both bbox_regression and
cls_logits for B1 and B4 on Torch. The combined Managed/packed runs on
Torch and TensorFlow timed out before the first timed sample. No FPS
or Managed parity claim for this model. Street matched 1,024 boxes.

## Decisions and verification

* W00–W03. The bounded reader now covers B>1 and dispatches BGR input once.
  Native skips annotation work. No extra forwards in the measured cases.
  The sequential experiments do not attribute gains to individual edits.
* W04–W05. Keep processor-ready contiguous RGB and BGR conversions. Scratch
  reuse shortened contiguous conversion from 713 to 577 microseconds, but
  corrupted a retained view. No shared scratch pool for arbitrary processors.
* W06–W09. Keep six-column conversion at the ownership boundary, tracked-row
  validation, generated label indexing, direct YOLO source binding, checked
  session label cache and nested configuration isolation. Instrumented B1
  host medians in microseconds were 371.14 for packed YOLO formatting,
  74.87 for to_numpy, 14.01 for packing, 10.18 for vocabulary binding
  and 21.14 for annotation. The names helper ran once. These nested host
  timings include synchronization and must not be added together.
* W10. Pinned double-buffer D2H took 51.9/85.8/87.1/89.3 microseconds
  versus 12.3/36.8/37.4/41.6 synchronous at 0/1/32/300 rows.
  Keep synchronous transfers. No full GPU timeline or stream-overlap claim.
* W11. An Ultralytics BYTETracker shim passed xyxy/conf/class and BGR
  through examples/outputs/external_tracks.py. Street gave 981 matched
  observations in 125 frames, no duplicate ID per frame and unchanged boxes.
  Adapter p50/p95 were 1.754/2.209 ms. No independent ReID accuracy test.
* W12–W14. Both YOLOv8n and YOLO11n delivered 37 JPEG frames at B1/B16,
  including the final five-frame batch, across Native, Managed, packed,
  plot and write. Bounding boxes matched upstream, Managed pixels matched
  OpenCV, and the reopened MP4 contained 37 frames. Timings include checks.
  Peak RSS reached 2,350,224 and 2,403,248 KiB respectively. Retaining
  every 1080p frame still costs about 5.93 MiB per frame. Stream for long
  inputs. These runs do not establish a long-duration memory plateau.

Local full discovery at 41a9ab2 reported 21 failures and 159 errors in
1,157 tests. Intermediate discovery after the first fixes reported 15
failures and 118 errors in 1,166 tests, 86 skipped. All 133 failing names
also failed on the earlier checkout. Remaining issues included 96 profile
errors, missing optional dependencies and stale contract tests.
After migrating those assertions, separate focused suites ran 98/98
and 89/98 with 9 skips using isolated torchvision for the latter. A prior
focused run had 154 passed and 9 skipped. Suites overlap. Colab ran 45/45.
Full discovery has not passed. Do not interpret these as release approval.

The notebook output contains 36 raw records/files as base64 gzip JSON.
Verify SHA-256 of decompressed bytes before loading JSON
`92d95100555b69f3f5c031fefaa2d69b1252ebb9886f3ed539c201187fd38df4`.
The matrix keeps separate directories for retries. A record marked
started with no samples after timeout is incomplete.
