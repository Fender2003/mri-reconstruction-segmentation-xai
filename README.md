MRI Reconstruction, Segmentation and XAI Reliability

An evaluation pipeline for assessing the reliability of an end-to-end MRI reconstruction, cardiac segmentation, and explainable AI (XAI) workflow.

Pipeline Overview

MRI Ground Truth
       |
       v
K-space Undersampling
       |
       v
Zero-Filled Reconstruction
       |
       v
Reconstruction Network
       |
       v
Data Consistency
       |
       v
Reconstructed MRI
       |
       v
Segmentation Network
       |
       v
Predicted Cardiac Structures
       |
       +----------------------+
       |                      |
       v                      v
 Segmentation             Grad-CAM
    Dice                     |
                             v
                    XAI Spatial Metrics
                             |
                             v
                    XAI Faithfulness
                             |
                             v
                    XAI Reliability
       |                      |
       +----------+-----------+
                  v
          Full Pipeline
           Reliability

Main Evaluation Components

1. MRI Reconstruction

The reconstruction stage evaluates recovery of MRI images from undersampled k-space data.

Metrics:

L1 error

PSNR

L1 improvement over zero-filled reconstruction

PSNR improvement over zero-filled reconstruction

Current validation configuration:

Acceleration factor: 2

Center fraction: 0.08

Sampling seed: 42

