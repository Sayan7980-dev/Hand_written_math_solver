import os
import json
import re
import cv2
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
import gradio as gr
from PIL import Image
from google import genai
from google.genai import types


def _get_api_key():
    try:
        from google.colab import userdata
        key = userdata.get('GEMINI_API_KEY')
        if key:
            return key
    except Exception:
        pass
    return os.environ.get('GEMINI_API_KEY')


class UnifiedMathSystem:
    def __init__(self, model_path, class_names, white_bg=True, llm_model="gemini-3.5-flash-lite"):
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = class_names
        self.white_bg = white_bg
        self.llm_model = llm_model
        self.client = genai.Client(api_key=_get_api_key())
        self.digit_indices = [i for i, c in enumerate(class_names) if c.isdigit()]

    # --- STAGE 1: Automatic Layout & Region Detection ---
    def _detect_layout_regions(self, img_bgr):
        pil_img = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        prompt = """
        Analyze this handwritten page and segment every distinct region.
        - Every math equation, expression, or calculation must have "type": "MATH" and "text": "".
        - Every non-math word, name, letter label, or text note (such as "S", "NATH", "Sayan Nath", "Q1") must have "type": "TEXT" and its exact transcribed text in "text".
        Return ONLY a JSON list of objects with keys:
        - "type": "MATH" or "TEXT"
        - "text": string
        - "box_2d": [ymin, xmin, ymax, xmax] normalized from 0 to 1000.
        """
        try:
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=[prompt, pil_img],
                config=types.GenerateContentConfig(response_mime_type="application/json")
            )
            data = json.loads(response.text)
            if isinstance(data, dict) and "regions" in data:
                regions = data["regions"]
            elif isinstance(data, list):
                regions = data
            else:
                regions = []

            valid_regions = []
            for r in regions:
                if isinstance(r, dict) and "box_2d" in r and len(r["box_2d"]) == 4:
                    reg_type = str(r.get("type", "MATH")).upper()
                    if reg_type not in ("MATH", "TEXT"):
                        reg_type = "MATH"
                    valid_regions.append({
                        "type": reg_type,
                        "text": str(r.get("text", "")).strip(),
                        "box_2d": [int(v) for v in r["box_2d"]]
                    })
            if valid_regions:
                valid_regions.sort(key=lambda r: (r["box_2d"][0] // 80, r["box_2d"][1]))
                return valid_regions
        except Exception as e:
            print(f"Layout detector fallback triggered: {e}")

        return [{"type": "MATH", "text": "", "box_2d": [0, 0, 1000, 1000]}]

    def _transcribe_text_region(self, crop_bgr):
        pil_img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        prompt = "Transcribe the handwritten text or letters in this image accurately. Reply with ONLY the text."
        try:
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=[prompt, pil_img]
            )
            return response.text.strip()
        except Exception:
            return ""

    def _vision_char_verify(self, crop_bgr, allowed_classes):
        pil_img = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
        prompt = (
            f"Identify this single handwritten math symbol. "
            f"Reply with ONLY one exact character from: {', '.join(allowed_classes)}. "
            f"No spaces, punctuation, or explanation."
        )
        try:
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=[prompt, pil_img]
            )
            guess = response.text.strip()
            return guess if guess in allowed_classes else None
        except Exception:
            return None

    def _verify_equation(self, roi_bgr, cnn_expr):
        """Equation-level cross-check to catch overconfident CNN misclassifications."""
        pil_img = Image.fromarray(cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB))
        prompt = (
            f"Read the handwritten math expression in this image. "
            f"A local CNN read it as: '{cnn_expr}'. "
            f"If the CNN made any mistake, return the corrected Python math expression "
            f"(use ** for exponents, * for multiplication, / for division, = if present). "
            f"Reply with ONLY the raw expression string, no spaces or explanation."
        )
        try:
            response = self.client.models.generate_content(
                model=self.llm_model,
                contents=[prompt, pil_img]
            )
            cleaned = response.text.strip().replace(' ', '').replace('^', '**')
            return cleaned if cleaned else cnn_expr
        except Exception:
            return cnn_expr

    def _merge_overlapping_boxes(self, boxes):
        changed = True
        while changed:
            changed = False
            merged, used = [], set()
            for i in range(len(boxes)):
                if i in used:
                    continue
                x1, y1, w1, h1 = boxes[i]
                for j in range(i + 1, len(boxes)):
                    if j in used:
                        continue
                    x2, y2, w2, h2 = boxes[j]
                    if not (x1 + w1 + 4 < x2 or x2 + w2 + 4 < x1 or y1 + h1 + 4 < y2 or y2 + h2 + 4 < y1):
                        nx, ny = min(x1, x2), min(y1, y2)
                        nw = max(x1 + w1, x2 + w2) - nx
                        nh = max(y1 + h1, y2 + h2) - ny
                        x1, y1, w1, h1 = nx, ny, nw, nh
                        used.add(j)
                        changed = True
                merged.append((x1, y1, w1, h1))
                used.add(i)
            boxes = merged
        return boxes

    def _merge_special_symbols(self, boxes):
        """Geometrically detects '÷' (bar + top/bottom dots) and '=' (two stacked bars)."""
        merged, used = [], set()

        # 1. Detect '÷' (horizontal bar with a small dot above and below)
        for i in range(len(boxes)):
            if i in used:
                continue
            x, y, w, h = boxes[i]
            if w > h * 2.0:
                cx = x + w / 2
                top_dot, bot_dot = None, None
                for j in range(len(boxes)):
                    if j == i or j in used:
                        continue
                    dx, dy, dw, dh = boxes[j]
                    dcx = dx + dw / 2
                    if dw < w * 0.6 and dh < w * 0.6 and abs(dcx - cx) < w * 0.45:
                        if 0 < (y - (dy + dh)) < w * 0.9:
                            top_dot = j
                        elif 0 < (dy - (y + h)) < w * 0.9:
                            bot_dot = j
                if top_dot is not None and bot_dot is not None:
                    xs = [x, boxes[top_dot][0], boxes[bot_dot][0]]
                    ys = [y, boxes[top_dot][1], boxes[bot_dot][1]]
                    x2s = [x + w, boxes[top_dot][0] + boxes[top_dot][2], boxes[bot_dot][0] + boxes[bot_dot][2]]
                    y2s = [y + h, boxes[top_dot][1] + boxes[top_dot][3], boxes[bot_dot][1] + boxes[bot_dot][3]]
                    merged.append((min(xs), min(ys), max(x2s) - min(xs), max(y2s) - min(ys), '/'))
                    used.update([i, top_dot, bot_dot])

        # 2. Detect '=' (two vertically stacked horizontal bars)
        for i in range(len(boxes)):
            if i in used:
                continue
            x1, y1, w1, h1 = boxes[i]
            found_pair = False
            if w1 > h1 * 2.0:
                for j in range(i + 1, len(boxes)):
                    if j in used:
                        continue
                    x2, y2, w2, h2 = boxes[j]
                    if w2 > h2 * 2.0 and abs(x1 - x2) < max(w1, w2) * 0.5 and abs(y1 - y2) < max(w1, w2) * 1.2:
                        nx, ny = min(x1, x2), min(y1, y2)
                        nw = max(x1 + w1, x2 + w2) - nx
                        nh = max(y1 + h1, y2 + h2) - ny
                        merged.append((nx, ny, nw, nh, '='))
                        used.update([i, j])
                        found_pair = True
                        break
            if not found_pair:
                merged.append((x1, y1, w1, h1, None))
        return merged

    def _to_latex(self, expr, ans):
        tex = re.sub(r'\*\*(\d+)', r'^{\1}', expr)
        tex = tex.replace('*', r' \times ').replace('/', r' \div ')
        if '=' in tex:
            return f"${tex}$   [{ans}]"
        return f"${tex} = {ans}$"

    def _format_num(self, val):
        if isinstance(val, float) and val.is_integer():
            return str(int(val))
        if isinstance(val, float):
            return f"{val:.2f}".rstrip('0').rstrip('.')
        return str(val)

    # --- STAGE 2 & 3: CNN Recognition + Equation Verification + Unified Rendering ---
    def process_page(self, image_path, zone_mode="MATH_EQUATION", use_hybrid=True):
        img = cv2.imread(image_path)
        if img is None:
            return None, f"Could not load image: {image_path}"

        clean_img = img.copy()
        img_h, img_w = img.shape[:2]
        allowed_classes = [c for c in self.class_names if c.isdigit()] if zone_mode == "DIGITS_ONLY" else self.class_names

        regions = self._detect_layout_regions(clean_img)

        results = []
        latex_entries = []
        eq_count = 0

        for reg in regions:
            ymin, xmin, ymax, xmax = reg["box_2d"]
            pad = 12
            rx1 = max(0, min(img_w - 1, int(xmin * img_w / 1000) - pad))
            ry1 = max(0, min(img_h - 1, int(ymin * img_h / 1000) - pad))
            rx2 = max(rx1 + 1, min(img_w, int(xmax * img_w / 1000) + pad))
            ry2 = max(ry1 + 1, min(img_h, int(ymax * img_h / 1000) + pad))

            if reg["type"] == "TEXT":
                roi_text_bgr = clean_img[ry1:ry2, rx1:rx2]
                label_txt = reg.get("text", "").strip()
                if not label_txt and roi_text_bgr.size > 0:
                    label_txt = self._transcribe_text_region(roi_text_bgr)
                cv2.rectangle(img, (rx1, ry1), (rx2, ry2), (140, 140, 140), 2)
                if label_txt:
                    cv2.putText(img, f"Text: {label_txt}", (rx1, max(18, ry1 - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 90, 90), 2)
                    latex_entries.append(("Note:", label_txt, None))
                    results.append(f"Text: {label_txt}")
                continue

            roi_bgr = clean_img[ry1:ry2, rx1:rx2]
            if roi_bgr.size == 0:
                continue

            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 14)
            binary = cv2.dilate(binary, np.ones((3, 3), np.uint8), iterations=1)

            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            raw_boxes = []
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                if (w * h < 45) or (w < 6 and h < 6):
                    continue
                raw_boxes.append((x, y, w, h))

            if not raw_boxes:
                continue

            raw_boxes = self._merge_overlapping_boxes(raw_boxes)
            line = sorted(self._merge_special_symbols(raw_boxes), key=lambda b: b[0])
            median_h = np.median([b[3] for b in line])
            median_bottom = np.median([b[1] + b[3] for b in line])

            tokens = []
            for i, (x, y, w, h, forced_char) in enumerate(line):
                gx, gy = rx1 + x, ry1 + y

                # Geometric '=' or '÷'
                if forced_char in ('=', '/'):
                    sym_label = '÷' if forced_char == '/' else '='
                    tokens.append({'char': forced_char, 'top2': forced_char, 'conf': 1.0, 'box': (gx, gy, w, h)})
                    cv2.rectangle(img, (gx, gy), (gx + w, gy + h), (255, 165, 0), 2)
                    cv2.putText(img, sym_label, (gx, max(20, gy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
                    continue

                # Geometric Decimal Point '.'
                if (w < median_h * 0.4 and h < median_h * 0.4) and (y > median_bottom - median_h * 0.45):
                    tokens.append({'char': '.', 'top2': '.', 'conf': 1.0, 'box': (gx, gy, w, h)})
                    cv2.rectangle(img, (gx, gy), (gx + w, gy + h), (255, 165, 0), 2)
                    cv2.putText(img, ".", (gx, max(20, gy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 165, 0), 2)
                    continue

                # Square padding & uniform 28x28 stroke thickness
                char_roi = binary[y:y + h, x:x + w]
                side = int(max(w, h) * 1.4)
                square = np.zeros((side, side), dtype=np.uint8)
                square[(side - h) // 2:(side - h) // 2 + h, (side - w) // 2:(side - w) // 2 + w] = char_roi
                roi_resized = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)
                roi_resized = cv2.dilate(roi_resized, np.ones((2, 2), np.uint8), iterations=1)
                if self.white_bg:
                    roi_resized = 255 - roi_resized

                probs = self.model.predict((roi_resized / 255.0).reshape(1, 28, 28, 1), verbose=0)[0]

                # Field-Aware Probability Masking
                if zone_mode == "DIGITS_ONLY":
                    mask = np.zeros_like(probs)
                    mask[self.digit_indices] = 1.0
                    probs = probs * mask

                top2_idx = np.argsort(probs)[-2:][::-1]
                pred_char = self.class_names[top2_idx[0]]
                backup_char = self.class_names[top2_idx[1]]
                conf = float(probs[top2_idx[0]])

                # Confidence-Gated Hybrid Verification
                if use_hybrid and conf < 0.85:
                    p = 8
                    crop = clean_img[max(0, gy - p):min(img_h, gy + h + p), max(0, gx - p):min(img_w, gx + w + p)]
                    verified = self._vision_char_verify(crop, allowed_classes)
                    if verified is not None:
                        pred_char = verified
                        conf = 0.99

                # 2D Spatial Exponent Detection
                if i > 0 and pred_char.isdigit() and tokens[-1]['char'].isdigit():
                    px, py, pw, ph = tokens[-1]['box']
                    if (gy + h / 2) < (py + ph * 0.35) and h < ph * 0.75:
                        tokens.append({'char': '**', 'top2': '**', 'conf': 1.0, 'box': (gx, gy, w, h)})

                tokens.append({'char': pred_char, 'top2': backup_char, 'conf': conf, 'box': (gx, gy, w, h)})

                color = (0, 255, 0) if conf > 0.90 else (0, 255, 255) if conf > 0.70 else (0, 0, 255)
                cv2.rectangle(img, (gx, gy), (gx + w, gy + h), color, 2)
                cv2.putText(img, f"{pred_char}({conf:.0%})", (gx, max(20, gy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

            # Equation-Level Cross-Check (catches overconfident CNN errors)
            cnn_raw_expr = "".join(t['char'] for t in tokens).replace('[', '(').replace(']', ')')
            verified_expr = self._verify_equation(roi_bgr, cnn_raw_expr) if use_hybrid else cnn_raw_expr

            try:
                expr = verified_expr
                if '=' in expr:
                    lhs, rhs = expr.split('=', 1)
                    val_lhs, val_rhs = eval(lhs), eval(rhs)
                    is_ok = abs(val_lhs - val_rhs) < 1e-6
                    ans = "CORRECT" if is_ok else f"WRONG (Ans: {self._format_num(val_lhs)})"
                else:
                    ans, is_ok = self._format_num(eval(expr)), True
                healed = (verified_expr != cnn_raw_expr)
            except Exception:
                expr, ans, is_ok, healed = cnn_raw_expr, "Syntax Error", False, False

            eq_count += 1
            lx, ly, lw, lh = tokens[-1]['box']
            badge = f" -> {ans}" + (" [Verified]" if healed else "")
            badge_color = (0, 180, 0) if is_ok else (0, 0, 255)
            cv2.putText(img, badge, (lx + lw + 10, ly + lh // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, badge_color, 2)

            results.append(f"Eq {eq_count}: {expr} => {ans}")
            latex_entries.append((f"Eq {eq_count}:", self._to_latex(expr, ans), is_ok))

        # Unified Side-by-Side Output
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6), gridspec_kw={'width_ratios': [1.6, 1]})
        ax1.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax1.set_title(f"Annotated Worksheet | Equations Solved: {eq_count}", fontsize=13, color='navy')
        ax1.axis('off')

        ax2.set_facecolor('#f9f9fb')
        ax2.set_title("Digital Solution Sheet", fontsize=13, color='darkgreen')
        ax2.set_xticks([])
        ax2.set_yticks([])

        y_pos = 0.88
        step = min(0.14, 0.80 / max(1, len(latex_entries)))
        for prefix, content, status in latex_entries:
            if status is None:
                ax2.text(0.06, y_pos, f"{prefix} {content}", fontsize=11, style='italic', color='#666666', transform=ax2.transAxes)
            else:
                ax2.text(0.06, y_pos, prefix, fontsize=13, fontweight='bold', color='#333333', transform=ax2.transAxes)
                ax2.text(0.24, y_pos, content, fontsize=15, color=('#006400' if status else '#b22222'), transform=ax2.transAxes)
            y_pos -= step

        plt.tight_layout()
        fig.canvas.draw()
        out_img = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
        plt.close(fig)
        return out_img, "\n".join(results)


if __name__ == "__main__":
    CLASS_NAMES = ['%', '*', '+', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '[', ']']
    MODEL_PATH = 'math_solver_model.h5' if os.path.exists('math_solver_model.h5') else '/content/math_solver_model.h5'

    system = UnifiedMathSystem(MODEL_PATH, CLASS_NAMES, white_bg=True)

    def solve_uploaded_image(image_path):
        if image_path is None:
            return None, "Please upload an image."
        return system.process_page(image_path)

    demo = gr.Interface(
        fn=solve_uploaded_image,
        inputs=gr.Image(type="filepath", label="Upload Handwritten Worksheet"),
        outputs=[
            gr.Image(label="Annotated Worksheet & Digital Solution Sheet"),
            gr.Textbox(label="Solved Output", lines=4)
        ],
        title="Handwritten Math Equation Solver",
        description="Drag and drop any single-line, multi-line, or mixed text+math photo."
    )

    demo.launch(share=True)
