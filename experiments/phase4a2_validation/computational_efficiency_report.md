# Computational Efficiency & Resource Utilization Report (Phase 4A.2)

## 1. Feature Extraction Pipeline Benchmark (MediaPipe Face Mesh + Farneback Optical Flow)
- **Total Clips Processed:** 300
- **Total Frames Processed:** 43,566 frames
- **Average Extraction Latency per Clip:** 7.03s $\pm$ 2.15s
- **Median Extraction Latency:** 6.34s (Min: 2.25s, Max: 14.78s)
- **Processing Throughput (FPS):** 21.4 frames/sec (Median: 22.2 fps)
- **Multi-Process Scaling:** 6 parallel worker processes achieved complete end-to-end extraction across 300 videos in under 3 minutes.

## 2. Model Inference Latency (Config C Random Forest 29 Features)
- **Batch Inference Time (300 clips):** 9.01 ms
- **Per-Sample Prediction Latency:** **0.030 ms / video**
- **Inference Throughput:** 33,307 predictions / second

## 3. Tracking Failures & Face Dropouts
- **Successful Extractions:** 300 / 300 (100.0%)
- **Failed Extractions (0 face detected):** 0 / 300 (0.0%)
- **Conclusion:** MediaPipe Landmarker achieved 100% face-tracking retention across the independent evaluation cohort.
