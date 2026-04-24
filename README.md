# Drone-mil YOLOv8

Lightweight drone detection pipeline trained on the public drone_mil dataset.


## PROJECT STRUCTURE
```
1_data/         # dataset + YAML
2_code/         # training & utilities
3_scripts/      # runnable shell entry-points
4_logs/         # training logs, curves
5_predictions/  # sample inference outputs
.gitignore  
README.md 
```
  
## DATASET
The project uses the drone_mil dataset (Roboflow CC BY 4.0 license).

– 7,261 images (640x640 resolution)  
– 1 class: drone  
– A smaller 500-image sample is also provided under 1_data/z_SAMPLE/ for quick experiments.  

