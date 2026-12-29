# Evaluation protocol

Frozen before scoring test-dev. No test-dev labels enter the detector, scheduler or review policy.

- 1,280 pinned VisDrone train images. YOLO11n with the first 10 modules frozen, 10 epochs at 640. Select best Ultralytics checkpoint on val. Two groups only.
- Compare the stock and adapted ONNX detectors at 0.25, same C++ runner. Pick an additional per-class operating point on 548 validation images. Maximize TP at precision ≥ 0.85 and TP ≥ 200 on the 0.05:0.01:0.95 grid. If infeasible, maximize precision subject to the sample floor and disclose.
- Human triage on single-pass adapted detections at that point. A validation-trained ExtraTrees model ranks frames by estimated FP + FN. Primary budget = 20% of test-dev frames. Compare coverage against uniform sampling in expectation, descending accepted count and descending count of 0.025–0.25 candidates. Report actual counts, not time or labor saved.
- Separate compute experiment. Reuse the same 20% queue, rescan the two highest priority overlapping quadrants per selected frame. Use the same class thresholds for new boxes, with tile score floor 0.1 and NMS 0.5. Compare single pass, selective, uniform in expectation at equal calls, and all frames rescanned. Do not combine the two effects. No post-refinement human coverage claim.
- Test-dev = 1,610. IoU ≥ 0.5 same-group greedy descending score, ignore unmatched predictions with ≥50% of predicted area in a void region. Report micro scores and original-image area < 1,024 px². These are custom diagnostic metrics, not official VisDrone leaderboard AP.
