# Unified Handwritten Math Worksheet Solver

A hybrid deep learning and computer vision system that automatically detects, parses, evaluates, and typesets handwritten mathematical worksheets from raw images. Built as a single unified pipeline (`UnifiedMathSystem`), it handles single-line equations, multi-line sheets, comma-separated rows, and mixed text-and-math pages through an interactive drag-and-drop Gradio interface.

---

## Key Features

- **Automatic Layout & Region Routing:** Segments full-page images into distinct `MATH` and `TEXT` regions, isolating handwritten names, notes, or question labels so they never trigger false-positive math evaluations.
- **Custom 16-Class CNN Recognition:** Uses a locally trained TensorFlow/Keras CNN (`math_solver_model.h5`) with aspect-ratio-preserving square padding and uniform stroke dilation for `28×28` character classification (`0–9`, `+`, `-`, `*`, `%`, `[`, `]`).
- **Geometric Special Symbol & 2D Spatial Parsing:**
  - Geometrically fuses multi-part symbols outside the 16-class vocabulary: division (`÷`), equals (`=`), and decimal points (`.`).
  - Detects 2D spatial exponents (e.g., $2^3 \rightarrow 2\text{**}3$) using relative bounding-box elevation and scale.
- **Confidence-Gated Hybrid Verification:** Triggers targeted character verification when local CNN softmax confidence falls below `85%`, paired with an equation-level cross-check to catch overconfident CNN misclassifications.
- **Auto-Grader Support:** When an `=` sign is present in a handwritten equation, evaluates both sides and stamps `CORRECT` or `WRONG (Ans: ...)` directly on the worksheet.
- **Digital LaTeX Solution Sheet:** Generates a side-by-side output showing the annotated worksheet on the left and a clean, textbook-style LaTeX solution sheet on the right.
- **Zero-Config Gradio Web UI:** Supports unlimited drag-and-drop image testing without modifying file paths or re-running scripts.

---

## System Architecture

```text
Input Image
   │
   ▼
[Stage 1: Layout & Region Detection (Gemini Flash Lite)]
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
```

---

## Sample Outputs

### 1. Comma-Separated Single Row (Hybrid Verification & LaTeX)
![Comma-Separated Output](assets/image.jpg)

### 2. Text-Only Negative Test Case (Zero False Positives)
![Text-Only Output](assets/name0ut.jpg)

---

## Prerequisites

To run this project, you need:
- **Python 3.10+**
- **Trained CNN Weights:** `math_solver_model.h5` (included in this repository)
- **Google Gemini API Key:** Required by `gemini-3.5-flash-lite` for layout segmentation, text transcription, and hybrid equation verification. You can generate a free API key from [Google AI Studio](https://aistudio.google.com/).

---

## Setup & Usage

### Option 1: Run Locally

1. **Clone the repository and install dependencies:**
   ```bash
   git clone [https://github.com/Sayan7980-dev/Hand_written_digit_recognition.git](https://github.com/Sayan7980-dev/Hand_written_digit_recognition.git)
   cd Hand_written_digit_recognition
   pip install -r requirements.txt
   ```

2. **Set your Gemini API key:**
   - **Windows (PowerShell):**
     ```powershell
     $env:GEMINI_API_KEY="your_api_key_here"
     ```
   - **Linux / macOS:**
     ```bash
     export GEMINI_API_KEY="your_api_key_here"
     ```

3. **Launch the Gradio app:**
   ```bash
   python math_solver.py
   ```
   Open the local or public Gradio URL printed in the terminal and drag-and-drop any handwritten worksheet image.

---

### Option 2: Run in Google Colab

1. Upload `math_solver.py` and `math_solver_model.h5` to `/content/`.
2. Click the **Secrets** (key icon) in the left sidebar, add a secret named `GEMINI_API_KEY` with your Google AI Studio key, and toggle **Notebook access** ON.
3. Install dependencies and run:
   ```bash
   !pip install -q google-genai gradio
   !python math_solver.py
   ```
4. Click the generated `gradio.live` link to open the drag-and-drop interface.

---

## Repository Structure

```text
├── README.md
├── requirements.txt
├── math_solver.py              # UnifiedMathSystem class + Gradio UI
├── math_solver_model.h5        # Trained 16-class CNN weights
└── assets/
    ├── image.jpg               # Comma-separated math output
    └── name0ut.jpg             # Text-only negative test output
```

---

## Author

**Sayan Nath**
