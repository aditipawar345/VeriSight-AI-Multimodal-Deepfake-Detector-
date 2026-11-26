# Latency Breakdown & Computational Profiling Report (Phase 4A.3)

## 1. Hardware & Test Setup
- **Operating System:** Windows 10
- **Processor:** Intel64 Family 6 Model 154 Stepping 4, GenuineIntel (8 Logical Cores)
- **Host Memory:** 16.0 GB RAM
- **Benchmark Scope:** 20 representative video clips evaluated with 3 repetitions each (Total = 60 benchmarked runs).
- **Video Window:** Standardized 150-frame evaluation window (6.0 seconds at 25 FPS).

---

## 2. Component Latency Breakdown Table

| Processing Stage | Implementation / Framework | Unit | Mean Latency | Median Latency | Standard Deviation | 95th Percentile ($p_{95}$) | Percentage of Total Time |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Video Frame Decoding** | OpenCV `VideoCapture` (BGR Frame Matrix) | ms | **32.9 ms** | **33.2 ms** | 7.4 ms | **44.1 ms** | 1.5% |
| **2. Facial Landmark Tracking** | MediaPipe FaceLandmarker (XNNPACK CPU) | ms | **1268.7 ms** | **1268.4 ms** | 187.8 ms | **1478.9 ms** | 57.9% |
| **3. Visual Feature Extraction** | Optical Flow (Farneback) + Texture + Geometry | ms | **882.7 ms** | **799.2 ms** | 499.2 ms | **1050.7 ms** | 40.3% |
| **4. Classifier Decision** | Frozen Random Forest (200 trees, 29 features) | ms | **7.633 ms** | **7.292 ms** | 1.715 ms | **8.656 ms** | < 0.1% |
| **Total End-to-End Latency** | Full Pipeline (Video In $\to$ Prediction Out) | **sec** | **2.19 s** | **2.12 s** | 0.57 s | **2.55 s** | **100.0%** |

---

## 3. Throughput & Bottleneck Analysis
- **Overall Processing Throughput:** **61.0 frames/sec** (Median: **62.4 FPS**).
- **Real-Time Threshold:** Because human video is recorded at 25-30 FPS, single-threaded processing at ~62.4 FPS operates near real-time.
- **Primary Computational Bottlenecks:**
  1. **Facial Landmark Mesh Inference:** Consumes **~57.9%** of processing budget.
  2. **Farneback Dense Optical Flow:** Consumes **~40.3%** of processing budget.
- **Clarification on Classifier Latency:**
  The random forest classifier itself requires only **7.633 ms** per video to generate a prediction. However, total video-processing latency is dominated by video decoding, MediaPipe face mesh tracking, and optical flow extraction, averaging **2.19 seconds per 6-second video clip**.
