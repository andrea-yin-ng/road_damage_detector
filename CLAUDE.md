# Project rules (DATA 255, Group 4: Road Damage Detection)
- Build our own detector. Never use torchvision.models.detection, YOLO, or any pretrained detector.
- Only pretrained piece: ResNet-34 ImageNet weights in src/model/backbone.py.
- Allowed utilities: torchvision.ops (nms, batched_nms, sigmoid_focal_loss, generalized_box_iou_loss), pycocotools/torchmetrics for mAP.
- Every run trains for the SAME number of steps (not epochs), same seed (42), same data/manifest.csv.
- Do not change the manifest's slice or split, or dataset.py's data contract.
- Every new piece gets a small test in tests/. Run the tests before saying something works.
- Keep NOTES.md updated: for each file, explain in plain language what it does, why, and how it was tested.
- Work in the chunk I give you, then stop and show me the result.
- Git commits: You may create Git commits when I ask you to. Do not include any AI attribution, co-author trailers, or lines such as Co-authored-by: Claude in commit messages. Commits should be attributed only to me.