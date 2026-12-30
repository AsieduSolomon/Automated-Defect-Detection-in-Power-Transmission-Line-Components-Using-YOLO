# Insulator Defect Detection System

A computer vision system that detects and classifies the condition of power transmission line insulators from images, built to support automated visual inspection of transmission infrastructure using deep learning object detection.

## Background and Motivation

Insulators are critical components on transmission lines, providing electrical isolation between conductors and supporting structures. Over time, insulators degrade through mechanical stress, pollution buildup, and electrical flashover events, which can lead to line faults, unplanned outages, and in severe cases, cascading failures on the network.

Inspection of insulators is traditionally done manually, either from the ground using binoculars, by line crews physically climbing towers, or by reviewing drone or helicopter footage frame by frame. This process is slow, labor-intensive, exposes personnel to safety risk when physical access is required, and is prone to human error from fatigue or inconsistent judgment, especially across the thousands of insulators on a typical distribution or transmission network.

This project addresses that gap by training an object detection model to automatically identify and classify insulator condition from images, with the goal of making inspection faster, more consistent, and safer, while surfacing a web interface that a non-technical user (a field engineer or inspection team) could use directly.

## System Overview

The project has three stages:

1. **Data preparation.** Images of transmission line insulators were collected and manually annotated with bounding boxes for three condition classes.
2. **Model training and evaluation.** A YOLOv8 object detection model was fine-tuned on the annotated dataset and evaluated on held-out validation and test splits.
3. **Deployment.** The trained model was wrapped in a Gradio web application for interactive, real-time inspection.

## Data Collection

No public, ready-made dataset of African transmission-line defects existed to train on, so the images had to be assembled directly. Two complementary sources were used.

The first was ground-based photography captured along accessible transmission and distribution routes, documenting insulators (and other visible hardware) in their normal, in-service state. This source makes up the bulk of the "good insulator" images, since most in-service hardware is healthy at any given time.

The second source was retired, decommissioned hardware collected at a utility equipment yard, photographed directly rather than waiting to encounter active in-field failures. This is where most of the "broken insulator" and "flashover damage" examples came from, since physically damaged components that have already been swapped out are far easier to find and photograph in volume than catching a live failure in progress on a line.

Combining the two sources was a deliberate choice to address the class imbalance problem up front: if the dataset only drew from live in-service photography, damaged examples would be extremely rare, since network operators replace failed insulators quickly once found. Sourcing confirmed-damaged units directly from decommissioned stock made it possible to build a dataset with meaningful representation of both failure classes rather than an almost entirely "good" dataset.

All images were manually annotated afterward with bounding boxes and class labels, in YOLO's normalized text-label format, by visually reviewing each image and marking insulator locations and condition.

## Dataset

The dataset consists of 1,596 images, annotated in YOLO format (normalized bounding box coordinates plus a class label per object), split as follows:

| Split | Images |
|---|---|
| Training | 1,117 |
| Validation | 239 |
| Test | 240 |

Across all splits there are 16,804 individually annotated insulator instances, labeled into three classes:

| Class | Instances | Share of dataset |
|---|---|---|
| Good Insulator | 13,060 | 77.7% |
| Flashover Damage | 2,564 | 15.3% |
| Broken Insulator | 1,180 | 7.0% |

The dataset is naturally imbalanced, since healthy insulators vastly outnumber damaged ones in real-world imagery, which is typical for defect-detection problems and was accounted for during training (via the loss weighting built into YOLO's training objective) and during evaluation (by reporting per-class metrics rather than only an aggregate score, so that performance on the rarer, more safety-critical classes is visible rather than hidden behind the majority class).

Exploratory analysis was run before training to sanity-check the data: class distribution across splits, bounding box size and aspect ratio distributions (to understand how large or small insulators typically appear in frame), and visual spot-checks of annotated sample images to confirm label quality.

## Model and Training

- **Architecture:** YOLOv8-medium (Ultralytics), initialized from COCO-pretrained weights and fine-tuned on the insulator dataset.
- **Input resolution:** 640 x 640.
- **Training length:** 10 epochs, with early-stopping patience of 20 epochs (training completed its full schedule without triggering early stop).
- **Optimizer:** Automatic optimizer selection (Ultralytics' auto mode), momentum 0.937, weight decay 0.0005, with a 3-epoch warmup.
- **Loss weighting:** Box loss gain 7.5, classification loss gain 0.5, distribution focal loss gain 1.5.
- **Augmentation:** Mosaic augmentation, horizontal flip (50% probability), HSV color jitter (hue, saturation, value), and random translation and scaling, used to improve generalization given the moderate dataset size and class imbalance.
- **Hardware:** Trained on CPU, with a full 10-epoch run taking approximately 10 hours.

## Evaluation Methodology

Performance was measured on two held-out sets that the model never saw during training, the validation set (used to monitor training and pick the best checkpoint) and a separate test set (used only once, for a final, unbiased measure of real-world performance). Standard object detection metrics were used:

- **mAP@0.5**, mean average precision at an IoU threshold of 0.5, the standard measure of how well predicted boxes match ground truth.
- **mAP@0.5:0.95**, the stricter average across IoU thresholds from 0.5 to 0.95, which rewards tighter, more precise bounding boxes.
- **Precision and recall**, both overall and broken out per class, since a high overall score can hide poor performance on a rare but important class (in this case, correctly catching broken or flashed-over insulators matters more than correctly catching healthy ones).

## Results

**Overall performance:**

| Metric | Validation | Test (unseen) |
|---|---|---|
| mAP@0.5 | 85.8% | 85.7% |
| mAP@0.5:0.95 | 69.0% | 68.4% |
| Mean Precision | 86.8% | 87.0% |
| Mean Recall | 84.4% | 83.0% |

**Per-class performance (test set):**

| Class | Precision | Recall | mAP@0.5 |
|---|---|---|---|
| Good Insulator | 83.7% | 93.5% | 92.0% |
| Broken Insulator | 90.1% | 73.1% | 78.3% |
| Flashover Damage | 87.1% | 82.3% | 86.9% |

The model generalizes well from validation to the unseen test set, with results differing by less than a percentage point across every overall metric, which suggests the model learned genuine visual features of insulator condition rather than overfitting to the training data.

Notably, broken insulators (the rarest class at 7% of the dataset) still achieve 90.1% precision, meaning that when the model flags an insulator as broken, it is right the large majority of the time, which matters in a real deployment since false alarms erode trust in an automated system faster than missed detections do. Recall on that class (73.1%) is lower than on the other two, meaning some broken insulators are still missed, which is the clearest area for future improvement (see Limitations below).

The training run also produced supporting diagnostic plots: training and validation loss curves (to check for overfitting), a confusion matrix (to see which classes are confused with which), precision-recall curves per class, and an F1-score-versus-confidence-threshold curve (used to select the deployed model's default confidence threshold).

## Web Application

The trained model is deployed behind a Gradio-based web interface, intended to be usable by a field engineer with no machine learning background:

- **Single-image detection:** upload one image and get back an annotated copy with bounding boxes drawn, a plain-language summary of what was detected, and a confidence score for each detection.
- **Adjustable thresholds:** confidence and IoU threshold sliders let the user trade off sensitivity (catching more potential defects) against precision (fewer false alarms), depending on how the output will be used.
- **Batch processing:** multiple images can be uploaded and processed in one pass, useful for reviewing a full inspection run (e.g., a set of drone images from one tower or one line section) at once.
- **Detection history:** a running log of recent detections, so a user can review what has been processed in a session without re-uploading images.

## Impact

For a utility or transmission operator, a system like this has three practical effects. First, it reduces the manual effort and time needed to review inspection imagery, since a model can screen large batches of images in seconds rather than requiring an inspector to examine each one. Second, it can improve consistency, since a trained model applies the same criteria to every image, whereas human reviewers can vary with fatigue, experience, or time pressure. Third, it supports safety, since it reduces how often personnel need to physically approach or climb infrastructure purely to visually assess insulator condition, particularly useful when paired with drone-captured imagery.

## Limitations and Future Work

- The model was trained for only 10 epochs on CPU hardware due to compute constraints. Additional epochs and GPU training would likely improve performance further, particularly recall on the broken-insulator class.
- The dataset, while reasonably large, remains imbalanced toward the "good" class, which is realistic but means continued data collection on damaged insulators specifically would be the highest-value next step.
- The model has not yet been validated on imagery from new, unseen transmission lines or geographic locations beyond the original dataset's source, which would be the natural next step before any operational deployment.
- Real-time deployment on drone or edge hardware (rather than the current server-side web app) was not part of this project's scope but is a logical extension.

## Tech Stack

- **Model:** YOLOv8 (Ultralytics)
- **Training and analysis:** Python, PyTorch, OpenCV, NumPy, Pandas, Matplotlib, Seaborn, scikit-learn
- **Interface:** Gradio

## Repository Contents

- Model training and evaluation notebook (data analysis, training configuration, metrics, and diagnostic plots)
- Gradio web application for interactive and batch inference
- Trained model weights

Dataset images are not included in this repository due to size and licensing considerations.
