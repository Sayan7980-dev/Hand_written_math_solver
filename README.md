# Unified Handwritten Math Worksheet Solver

A hybrid deep learning and computer vision system that automatically detects, parses, evaluates, and typesets handwritten mathematical worksheets from raw images. Designed as a single unified pipeline (`UnifiedMathSystem`), it handles single-line equations, multi-line sheets, comma-separated rows, and mixed text-and-math pages through an interactive drag-and-drop Gradio interface.

---

## Key Features

- **Automatic Layout & Region Routing:** Segments full-page images into distinct `MATH` and `TEXT` regions, isolating handwritten names, notes, or question labels so they never trigger false-positive math evaluations.
- **Custom 16-Class CNN Recognition:** Uses a locally trained TensorFlow/Keras CNN (`math_solver_model.h5`) with aspect-ratio-preserving square padding and uniform stroke dilation for `28×28` character classification (`0–9`, `+`, `-`, `*`, `%`, `[`, `]`).
- **Geometric Special Symbol & 2D Spatial Parsing:**
  - Geometrically fuses multi-part symbols outside the 16-class vocabulary: division (`÷`), equals (`=`), and decimal points (`.`).
  - Detects 2D spatial exponents (e.g., $2^3 \rightarrow 2\text{**}3$) using relative bounding-box elevation and scale.
- **Confidence-Gated Hybrid Verification:** Triggers targeted character verification when local CNN softmax confidence falls below `85%`, paired with an equation-level cross-check to eliminate overconfident misclassifications.
- **Digital LaTeX Solution Sheet:** Generates a side-by-side output showing the annotated worksheet on the left and a clean, textbook-style LaTeX solution sheet on the right.
- **Zero-Config Gradio Web UI:** Supports unlimited drag-and-drop image testing without modifying file paths or re-running cells.

---

## System Architecture

```text
Input Image
   │
   ▼
[Stage 1: Layout & Region Detection]
   ├── TEXT Region ──► Transcribe & Render as Note (Zero CNN False Positives)
   └── MATH Region ──► [Stage 2: OpenCV Segmentation & Geometric Symbol Fusion]
                           │  • Adaptive Thresholding + Contour Filtering
                           │  • Overlapping Box Fusion & Geometric '÷', '=', '.'
                           ▼
                       [Local 16-Class CNN + 2D Exponent Parser]
                           │  • Confidence-Gated Verification (< 85%)
                           │  • Equation-Level Cross-Check & Evaluation
                           ▼
                       [Stage 3: Unified Side-by-Side Output]
                           • Annotated Worksheet + Digital LaTeX Solution Sheet
