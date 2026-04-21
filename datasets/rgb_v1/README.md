# RGB_V1 Dataset Registration

This project does not duplicate the RGB_V1 images into the repo.

The baseline training scripts resolve dataset paths from [datasets/registry.yaml](/F:/code/drone_mil_yolov8-main/drone_mil_yolov8-main/datasets/registry.yaml):

- `rgb_v1` -> `F:\UAV_PROJECT\DATA\YOLO\RGB_V1`
- `rgb_v1_dryrun` -> `F:\UAV_PROJECT\DATA\YOLO\RGB_V1_DRYRUN`

Current fixed assumptions:

- Modality: RGB only
- Classes:
  - `0 drone`
  - `1 bird`
  - `2 airplane`
  - `3 helicopter`
- Split policy: video/sequence-level split only
- Source lineage:
  - Anti-UAV300 RGB
  - Drone-detection-dataset `Video_V`

Recommended workflow:

1. Build or refresh the dataset outside this repo.
2. Keep `datasets/registry.yaml` pointing at the desired dataset root.
3. Run the baseline scripts from the repo root with the project `.venv`.
