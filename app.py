# app.py
# Gradio web application for the Insulator Defect Detection System

import os
import gradio as gr
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO
from PIL import Image
from datetime import datetime
import matplotlib.pyplot as plt
from collections import Counter

# ============================================
# CONFIGURATION
# ============================================

# Path to the trained model weights. Defaults to a local "models" folder
# relative to this script, but can be overridden with an environment
# variable if you keep weights elsewhere.
MODEL_PATH = os.environ.get(
    "INSULATOR_MODEL_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "insulator_detection_best.pt"),
)

# Class names and colors
CLASS_NAMES = {
    0: "Good Insulator",
    1: "Broken Insulator",
    2: "Flashover Damage"
}

CLASS_COLORS = {
    0: (0, 255, 0),      # Green
    1: (0, 0, 255),      # Red
    2: (0, 165, 255)     # Orange
}

# Detection history storage
detection_history = []

# ============================================
# LOAD MODEL
# ============================================

print("Loading YOLOv8 model...")
model = YOLO(MODEL_PATH)
print("Model loaded successfully!")

# ============================================
# DETECTION FUNCTION
# ============================================

def detect_insulators(image, confidence_threshold=0.5, iou_threshold=0.45):
    """
    Run insulator defect detection on input image

    Args:
        image: Input image (numpy array or PIL Image)
        confidence_threshold: Minimum confidence for detections
        iou_threshold: IoU threshold for NMS

    Returns:
        annotated_image: Image with bounding boxes drawn
        detection_summary: Text summary of detections
        confidence_data: DataFrame with confidence scores
        detection_count: Count of detections per class
    """

    # Convert PIL to numpy if needed
    if isinstance(image, Image.Image):
        image = np.array(image)

    # Run inference
    results = model(image, conf=confidence_threshold, iou=iou_threshold)

    # Get annotated image
    annotated_image = results[0].plot()

    # Extract detection information
    detections = results[0].boxes
    detection_list = []
    class_counts = Counter()

    if detections is not None and len(detections) > 0:
        for box in detections:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = CLASS_NAMES[cls_id]
            detection_list.append({
                'Class': class_name,
                'Confidence': f"{conf:.2%}",
                'Class ID': cls_id
            })
            class_counts[cls_id] += 1

    # Create detection summary text
    if detection_list:
        summary_lines = ["=" * 40, "DETECTION RESULTS", "=" * 40]
        for det in detection_list:
            summary_lines.append(f"• {det['Class']}: {det['Confidence']}")
        summary_lines.append("=" * 40)
        summary_lines.append(f"Total defects detected: {len(detection_list)}")
        detection_summary = "\n".join(summary_lines)
    else:
        detection_summary = "=" * 40 + "\nNO DEFECTS DETECTED\n" + "=" * 40 + "\n\nAll insulators in this image appear to be in good condition."

    # Create confidence data table
    if detection_list:
        confidence_df = pd.DataFrame(detection_list)
    else:
        confidence_df = pd.DataFrame(columns=['Class', 'Confidence', 'Class ID'])

    # Create detection count dictionary
    detection_count = {
        'Good Insulator': class_counts.get(0, 0),
        'Broken Insulator': class_counts.get(1, 0),
        'Flashover Damage': class_counts.get(2, 0)
    }

    # Store in history (for demo purposes, limit to last 20)
    detection_history.insert(0, {
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'total_detections': len(detection_list),
        'broken': class_counts.get(1, 0),
        'flashover': class_counts.get(2, 0),
        'good': class_counts.get(0, 0)
    })
    if len(detection_history) > 20:
        detection_history.pop()

    return annotated_image, detection_summary, confidence_df, detection_count

# ============================================
# BATCH PROCESSING FUNCTION
# ============================================

def process_batch(files, confidence_threshold=0.5):
    """Process multiple images and return a gallery of results"""
    if files is None:
        return None, "No files selected"

    results_images = []
    summary_text = f"Processing {len(files)} images...\n\n"
    total_defects = 0

    for file in files:
        image = cv2.imread(file.name)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = model(image_rgb, conf=confidence_threshold)
        annotated = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        results_images.append(annotated_rgb)

        detections = results[0].boxes
        if detections is not None:
            total_defects += len(detections)

    summary_text += f"Total defects found across {len(files)} images: {total_defects}\n"
    summary_text += f"Average defects per image: {total_defects/len(files):.1f}"

    return results_images, summary_text

# ============================================
# REAL TIME CAMERA FUNCTION
# ============================================

def process_webcam(frame, confidence_threshold=0.5):
    """Process webcam feed in real time"""
    if frame is None:
        return None, "No frame captured"

    # Run inference
    results = model(frame, conf=confidence_threshold)

    # Get annotated frame
    annotated_frame = results[0].plot()

    # Count detections
    detections = results[0].boxes
    if detections is not None:
        status = f"Detected: {len(detections)} insulator(s)"
    else:
        status = "No defects detected"

    return annotated_frame, status

# ============================================
# DETECTION HISTORY VISUALIZATION
# ============================================

def get_detection_history():
    """Return detection history as DataFrame for visualization"""
    if not detection_history:
        return pd.DataFrame()

    df = pd.DataFrame(detection_history)
    return df

def plot_history_chart():
    """Generate a bar chart of detection history"""
    if not detection_history:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.text(0.5, 0.5, "No detection history yet.\nRun some detections first!",
                ha='center', va='center', fontsize=14)
        ax.axis('off')
        return fig

    df = pd.DataFrame(detection_history)
    df_limited = df.head(10)  # Last 10 detections

    fig, ax = plt.subplots(figsize=(10, 6))

    x = range(len(df_limited))
    width = 0.25

    ax.bar([i - width for i in x], df_limited['broken'], width, label='Broken', color='red', alpha=0.7)
    ax.bar(x, df_limited['flashover'], width, label='Flashover', color='orange', alpha=0.7)
    ax.bar([i + width for i in x], df_limited['good'], width, label='Good', color='green', alpha=0.7)

    ax.set_xlabel('Detection Session (Most Recent First)', fontsize=12)
    ax.set_ylabel('Number of Insulators', fontsize=12)
    ax.set_title('Detection History - Last 10 Sessions', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([f"{i+1}" for i in x], rotation=45)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    return fig

# ============================================
# ANALYZE SPECIFIC DEFECT TYPE
# ============================================

def analyze_defect_type(image, defect_type):
    """Analyze image for specific defect type only"""
    class_map = {
        "Broken Insulator": 1,
        "Flashover Damage": 2,
        "Good Insulator Only": 0
    }

    target_class = class_map.get(defect_type, None)
    if target_class is None:
        return image, "Invalid defect type selected"

    if isinstance(image, Image.Image):
        image = np.array(image)

    results = model(image, conf=0.5)

    # Filter detections for target class only
    boxes = results[0].boxes
    if boxes is not None and len(boxes) > 0:
        filtered_indices = [i for i, box in enumerate(boxes) if int(box.cls[0]) == target_class]
        if filtered_indices:
            filtered_boxes = boxes[filtered_indices]
            # Create a custom visualization with filtered boxes
            annotated = results[0].plot()
            summary = f"Found {len(filtered_boxes)} {defect_type}(s)"
        else:
            annotated = np.array(image)
            summary = f"No {defect_type} detected"
    else:
        annotated = np.array(image)
        summary = f"No {defect_type} detected"

    return annotated, summary

# ============================================
# CREATE GRADIO INTERFACE
# ============================================

# Custom CSS for better styling
custom_css = """
.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}
h1 {
    text-align: center;
    color: #2c3e50;
    margin-bottom: 10px;
}
footer {
    visibility: hidden;
}
"""

with gr.Blocks(title="Insulator Defect Detection System", theme=gr.themes.Soft(), css=custom_css) as demo:

    gr.Markdown("""
    # 🔌 Insulator Defect Detection System
    ### Powered by YOLOv8 Deep Learning Model
    Upload an image of a power line insulator to detect defects including broken shells and flashover damage.
    """)

    gr.Markdown("---")

    with gr.Tabs():

        # ==================== TAB 1: SINGLE IMAGE DETECTION ====================
        with gr.TabItem("📸 Single Image Detection"):
            with gr.Row():
                with gr.Column(scale=1):
                    input_image = gr.Image(label="Upload Insulator Image", type="pil")

                    with gr.Row():
                        conf_slider = gr.Slider(
                            minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                            label="Confidence Threshold", info="Higher values = fewer false positives"
                        )
                        iou_slider = gr.Slider(
                            minimum=0.1, maximum=0.9, value=0.45, step=0.05,
                            label="IoU Threshold", info="Controls overlapping box removal"
                        )

                    detect_btn = gr.Button("🔍 Detect Defects", variant="primary", size="lg")

                    with gr.Row():
                        clear_btn = gr.Button("🗑 Clear", variant="secondary")
                        example_btn = gr.Button("📋 Load Example", variant="secondary")

                with gr.Column(scale=1):
                    output_image = gr.Image(label="Detection Result", type="numpy")

            with gr.Row():
                with gr.Column(scale=2):
                    detection_summary = gr.Textbox(label="📊 Detection Report", lines=10)

                with gr.Column(scale=1):
                    confidence_table = gr.Dataframe(
                        label="📈 Detection Details",
                        headers=["Class", "Confidence", "Class ID"],
                        interactive=False
                    )

            with gr.Row():
                defect_stats = gr.JSON(label="📉 Defect Count Summary")

            # Event handlers
            detect_btn.click(
                fn=detect_insulators,
                inputs=[input_image, conf_slider, iou_slider],
                outputs=[output_image, detection_summary, confidence_table, defect_stats]
            )

            clear_btn.click(
                fn=lambda: [None, "", None, None],
                outputs=[input_image, detection_summary, confidence_table, defect_stats]
            )

        # ==================== TAB 2: BATCH PROCESSING ====================
        with gr.TabItem("📁 Batch Processing"):
            gr.Markdown("### Process Multiple Images at Once")

            with gr.Row():
                with gr.Column(scale=1):
                    batch_files = gr.File(
                        label="Select Multiple Images",
                        file_count="multiple",
                        file_types=["image"]
                    )
                    batch_conf = gr.Slider(
                        minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                        label="Confidence Threshold"
                    )
                    batch_btn = gr.Button("🚀 Process Batch", variant="primary")

                with gr.Column(scale=1):
                    batch_summary = gr.Textbox(label="Batch Summary", lines=10)

            batch_gallery = gr.Gallery(
                label="Batch Results",
                columns=3,
                rows=2,
                height="auto"
            )

            batch_btn.click(
                fn=process_batch,
                inputs=[batch_files, batch_conf],
                outputs=[batch_gallery, batch_summary]
            )

        # ==================== TAB 3: REAL TIME CAMERA ====================
        with gr.TabItem("🎥 Real Time Camera"):
            gr.Markdown("### Live Webcam Detection")
            gr.Markdown("*Note: This requires a working webcam. Click 'Start' to begin detection.*")

            with gr.Row():
                webcam_conf = gr.Slider(
                    minimum=0.1, maximum=0.9, value=0.5, step=0.05,
                    label="Confidence Threshold"
                )

            webcam = gr.Image(sources="webcam", label="Webcam Feed", streaming=True)
            webcam_output = gr.Image(label="Detection Result")
            webcam_status = gr.Textbox(label="Status", lines=2)

            webcam.stream(
                fn=process_webcam,
                inputs=[webcam, webcam_conf],
                outputs=[webcam_output, webcam_status]
            )

        # ==================== TAB 4: DETECTION HISTORY ====================
        with gr.TabItem("📜 Detection History"):
            gr.Markdown("### Session Detection History")

            with gr.Row():
                history_btn = gr.Button("🔄 Refresh History", variant="primary")
                history_chart = gr.Plot(label="Detection History Chart")

            history_table = gr.Dataframe(
                label="Recent Detections",
                headers=["Timestamp", "Total Detections", "Broken", "Flashover", "Good"],
                interactive=False
            )

            def update_history():
                df = get_detection_history()
                chart = plot_history_chart()
                return chart, df

            history_btn.click(
                fn=update_history,
                inputs=[],
                outputs=[history_chart, history_table]
            )

            # Load initial history
            history_btn.click(None, None, None)

        # ==================== TAB 5: DEFECT TYPE ANALYZER ====================
        with gr.TabItem("🔬 Defect Type Analyzer"):
            gr.Markdown("### Analyze for Specific Defect Type Only")

            with gr.Row():
                with gr.Column(scale=1):
                    analyze_image = gr.Image(label="Upload Image", type="pil")
                    defect_selector = gr.Dropdown(
                        choices=["Broken Insulator", "Flashover Damage", "Good Insulator Only"],
                        label="Select Defect Type to Detect",
                        value="Broken Insulator"
                    )
                    analyze_btn = gr.Button("🔍 Analyze", variant="primary")

                with gr.Column(scale=1):
                    analyze_output = gr.Image(label="Filtered Result")
                    analyze_summary = gr.Textbox(label="Analysis Result", lines=5)

            analyze_btn.click(
                fn=analyze_defect_type,
                inputs=[analyze_image, defect_selector],
                outputs=[analyze_output, analyze_summary]
            )

        # ==================== TAB 6: MODEL INFO ====================
        with gr.TabItem("ℹ️ Model Information"):
            gr.Markdown("""
            ## Model Specifications

            | Parameter | Value |
            |-----------|-------|
            | **Architecture** | YOLOv8m (Medium) |
            | **Input Size** | 640 × 640 pixels |
            | **Training Epochs** | 10 |
            | **Training Time** | ~10 hours on CPU |
            | **Validation mAP@0.5** | 85.8% |
            | **Validation mAP@0.5:0.95** | 69.0% |

            ## Class Performance

            | Class | Precision | Recall | mAP@0.5 |
            |-------|-----------|--------|---------|
            | Good Insulator | 84.3% | 96.1% | 93.5% |
            | Broken Insulator | 92.4% | 74.9% | 81.1% |
            | Flashover Damage | 83.6% | 82.1% | 82.9% |

            ## How to Use This System

            1. **Single Image Detection**: Upload an image and adjust confidence threshold if needed
            2. **Batch Processing**: Upload multiple images for bulk analysis
            3. **Real Time Camera**: Use your webcam for live detection
            4. **Detection History**: View statistics from your previous detections
            5. **Defect Type Analyzer**: Focus on finding specific types of defects

            ## Interpretation of Results

            - **Green boxes**: Good condition insulators (no defects)
            - **Red boxes**: Broken insulator shells
            - **Orange boxes**: Flashover damage (electrical discharge damage)

            The confidence score (0-1) indicates how certain the model is about its detection.
            Higher thresholds reduce false positives but may miss some genuine defects.
            """)

    gr.Markdown("---")
    gr.Markdown("""
    <div style="text-align: center; color: #7f8c8d; font-size: 12px;">
    Insulator Defect Detection using YOLOv8
    </div>
    """)

# ============================================
# LAUNCH THE APPLICATION
# ============================================

if __name__ == "__main__":
    print("\n" + "="*50)
    print("INSULATOR DEFECT DETECTION SYSTEM")
    print("="*50)
    print(f"Model loaded from: {MODEL_PATH}")
    print("\nLaunching Gradio interface...")
    print("The application will open in your default web browser.")
    print("To stop the server, press Ctrl+C in this terminal.")
    print("="*50 + "\n")

    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False  # Set to True if you want a public link
    )
