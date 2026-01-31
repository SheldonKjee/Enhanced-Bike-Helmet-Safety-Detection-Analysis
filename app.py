# Python In-built packages
from pathlib import Path
import PIL
import numpy as np
import time
import cv2
import math
from functools import lru_cache

# External packages
import streamlit as st
import plotly.graph_objects as go

# Local Modules
import settings
import helper

# Performance optimization: Cache model loading
@st.cache_resource
def get_model(model_path):
    """Load and cache the ML model for better performance."""
    return helper.load_model(model_path)

# Setting page layout with custom theme
st.set_page_config(
    page_title="Bike Helmet Safety Detection Dashboard",
    page_icon="🏍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for lighter theme
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    .safety-status {
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        font-size: 20px;
        font-weight: bold;
        margin: 10px 0;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
    }
    .sidebar .sidebar-content {
        background-color: #ffffff;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    .stSelectbox > div > div {
        background-color: white;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for analytics
if 'analytics_data' not in st.session_state:
    st.session_state.analytics_data = {
        'total_detections': 0,
        'total_bikes': 0,
        'total_helmets': 0,
        'total_heads': 0,
        'helmet_head_matches': 0,
        'detection_history': [],
        'risk_scores': [],
        'overcrowding_violations': 0,
        'unprotected_riders': 0
    }

# Use settings for thresholds
HELMET_HEAD_THRESHOLD = getattr(settings, 'HELMET_HEAD_MATCH_THRESHOLD', 100)
OVERCROWDING_THRESHOLD = getattr(settings, 'OVERCROWDING_THRESHOLD', 150)
MAX_HISTORY = getattr(settings, 'MAX_DETECTION_HISTORY', 100)

def fix_image_channels(image):
    """Fix image channel issues for model prediction."""
    if isinstance(image, PIL.Image.Image):
        # Convert PIL to numpy array
        img_array = np.array(image)
    else:
        img_array = image
    
    # Handle different channel configurations
    if len(img_array.shape) == 3:
        if img_array.shape[2] == 4:  # RGBA to RGB
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        elif img_array.shape[2] == 1:  # Grayscale to RGB
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    elif len(img_array.shape) == 2:  # Grayscale to RGB
        img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
    
    return img_array

def calculate_distance(box1, box2):
    """Calculate distance between centers of two bounding boxes."""
    # Get center coordinates
    x1_center = (box1[0] + box1[2]) / 2
    y1_center = (box1[1] + box1[3]) / 2
    x2_center = (box2[0] + box2[2]) / 2
    y2_center = (box2[1] + box2[3]) / 2
    
    # Calculate Euclidean distance
    distance = math.sqrt((x2_center - x1_center)**2 + (y2_center - y1_center)**2)
    return distance

def calculate_iou(box1, box2):
    """Calculate Intersection over Union (IoU) between two bounding boxes for more accurate matching."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

def is_helmet_above_head(helmet_box, head_box):
    """Check if helmet is positioned above or overlapping with head (spatially logical)."""
    helmet_bottom = helmet_box[3]
    head_top = head_box[1]
    head_center_y = (head_box[1] + head_box[3]) / 2
    
    # Helmet should be at or above head center
    return helmet_bottom >= head_top and helmet_box[1] <= head_center_y

def match_helmets_to_heads(helmet_boxes, head_boxes, threshold=100):
    """Match helmet detections to head detections using distance, IoU, and spatial logic."""
    matches = 0
    matched_helmets = set()
    matched_heads = set()
    
    # Score-based matching for better accuracy
    match_scores = []
    
    for i, helmet_box in enumerate(helmet_boxes):
        for j, head_box in enumerate(head_boxes):
            distance = calculate_distance(helmet_box, head_box)
            iou = calculate_iou(helmet_box, head_box)
            is_valid_position = is_helmet_above_head(helmet_box, head_box)
            
            # Combined score: lower distance is better, higher IoU is better
            if distance < threshold and is_valid_position:
                # Normalize distance score (inverse, so closer = higher score)
                distance_score = max(0, 1 - (distance / threshold))
                combined_score = distance_score * 0.4 + iou * 0.6
                match_scores.append((i, j, combined_score))
    
    # Sort by score (highest first) and greedily assign matches
    match_scores.sort(key=lambda x: x[2], reverse=True)
    
    for helmet_idx, head_idx, score in match_scores:
        if helmet_idx not in matched_helmets and head_idx not in matched_heads:
            matches += 1
            matched_helmets.add(helmet_idx)
            matched_heads.add(head_idx)
    
    return matches

def detect_overcrowding(bike_boxes, head_boxes, threshold=150):
    """Detect if more than 2 people are on a single bike (improved accuracy)."""
    overcrowding_count = 0
    
    for bike_box in bike_boxes:
        people_on_bike = 0
        bike_width = bike_box[2] - bike_box[0]
        bike_height = bike_box[3] - bike_box[1]
        
        # Dynamic threshold based on bike size
        adaptive_threshold = max(threshold, bike_width * 0.8, bike_height * 0.6)
        
        for head_box in head_boxes:
            # Check if head center is within or near the bike bounding box
            head_center_x = (head_box[0] + head_box[2]) / 2
            head_center_y = (head_box[1] + head_box[3]) / 2
            
            # Check horizontal overlap
            x_overlap = bike_box[0] - bike_width * 0.3 <= head_center_x <= bike_box[2] + bike_width * 0.3
            
            # Check vertical proximity (head should be above bike center)
            bike_center_y = (bike_box[1] + bike_box[3]) / 2
            y_proximity = head_center_y <= bike_center_y + bike_height * 0.5
            
            distance = calculate_distance(bike_box, head_box)
            
            if (x_overlap and y_proximity) or distance < adaptive_threshold:
                people_on_bike += 1
        
        # More than 2 people on a two-wheeler is overcrowding (legal limit in most places)
        if people_on_bike > 2:
            overcrowding_count += 1
    
    return overcrowding_count

def calculate_enhanced_risk_score(helmets, bikes, heads, helmet_head_matches, overcrowding_violations):
    """
    Enhanced risk score calculation with improved accuracy.
    Returns a score between 0-100 where 100 is safest.
    """
    if bikes == 0 and heads == 0:
        return 100  # No bikes or people detected
    
    if bikes == 0 and heads > 0:
        # People detected but no bikes - check if they have helmets
        return min((helmets / max(heads, 1)) * 100, 100)
    
    # Estimate expected helmet count (at least 1 per rider, max based on heads)
    expected_helmets = max(heads, bikes)  # At minimum, each bike should have one helmeted rider
    
    # Helmet compliance score (0-100)
    helmet_compliance = min((helmets / max(expected_helmets, 1)) * 100, 100)
    
    # Helmet-head matching accuracy (verified helmet usage)
    matching_accuracy = min((helmet_head_matches / max(heads, 1)) * 100, 100) if heads > 0 else helmet_compliance
    
    # Overcrowding penalty (20 points per violation, max 60% penalty)
    overcrowding_penalty = min(overcrowding_violations * 20, 60)
    
    # Unprotected riders penalty
    unprotected_heads = max(0, heads - helmet_head_matches)
    unprotected_penalty = min((unprotected_heads / max(heads, 1)) * 30, 30)
    
    # Calculate weighted score
    base_score = (helmet_compliance * 0.5 + matching_accuracy * 0.5)
    final_score = max(base_score - overcrowding_penalty - unprotected_penalty, 0)
    
    return round(min(final_score, 100), 1)

def calculate_helmet_compliance(helmets, heads, bikes):
    """
    Calculate helmet compliance percentage with improved logic.
    Returns percentage between 0-100.
    """
    if heads == 0 and bikes == 0:
        return 100  # No people detected
    
    # Use the maximum of heads or estimated people on bikes
    total_people = max(heads, bikes * 2)  # Assume at least 2 people per bike if no heads detected
    
    compliance = min((helmets / total_people) * 100, 100)
    return max(compliance, 0)

def calculate_detection_accuracy(helmets, helmet_head_matches):
    """
    Calculate detection accuracy percentage.
    Returns percentage between 0-100.
    """
    if helmets == 0:
        return 100  # No helmets to match
    
    accuracy = min((helmet_head_matches / helmets) * 100, 100)
    return max(accuracy, 0)

def update_analytics(detection_results):
    """Update analytics data with detection results including overcrowding detection."""
    if detection_results is None:
        return
    
    bikes = 0
    helmets = 0
    heads = 0
    helmet_boxes = []
    head_boxes = []
    bike_boxes = []

    for box in detection_results[0].boxes:
        class_id = int(box.cls)
        bbox = box.xyxy[0].cpu().numpy()
        
        if class_id == 0:  # bike/motorcycle
            bikes += 1
            bike_boxes.append(bbox)
        elif class_id == 1:  # helmet
            helmets += 1
            helmet_boxes.append(bbox)
        elif class_id == 2:  # person
            heads += 1
            head_boxes.append(bbox)
        elif class_id == 3:  # head
            heads += 1
            head_boxes.append(bbox)

    # Match helmets to heads and detect overcrowding using configurable thresholds
    helmet_head_matches = match_helmets_to_heads(helmet_boxes, head_boxes, HELMET_HEAD_THRESHOLD)
    overcrowding_violations = detect_overcrowding(bike_boxes, head_boxes, OVERCROWDING_THRESHOLD)
    
    # Calculate unprotected riders
    unprotected_riders = max(0, heads - helmet_head_matches)

    # Update session state
    st.session_state.analytics_data['total_bikes'] += bikes
    st.session_state.analytics_data['total_helmets'] += helmets
    st.session_state.analytics_data['total_heads'] += heads
    st.session_state.analytics_data['helmet_head_matches'] += helmet_head_matches
    st.session_state.analytics_data['overcrowding_violations'] += overcrowding_violations
    st.session_state.analytics_data['unprotected_riders'] = st.session_state.analytics_data.get('unprotected_riders', 0) + unprotected_riders
    st.session_state.analytics_data['total_detections'] += 1

    # Calculate enhanced risk score
    current_risk = calculate_enhanced_risk_score(helmets, bikes, heads, helmet_head_matches, overcrowding_violations)
    st.session_state.analytics_data['risk_scores'].append(current_risk)

    detection_data = {
        'timestamp': time.time(),
        'bikes': bikes,
        'helmets': helmets,
        'heads': heads,
        'helmet_head_matches': helmet_head_matches,
        'overcrowding_violations': overcrowding_violations,
        'unprotected_riders': unprotected_riders,
        'risk_score': current_risk
    }
    st.session_state.analytics_data['detection_history'].append(detection_data)

    # Keep only last MAX_HISTORY detections for performance
    if len(st.session_state.analytics_data['detection_history']) > MAX_HISTORY:
        st.session_state.analytics_data['detection_history'].pop(0)
        st.session_state.analytics_data['risk_scores'].pop(0)

def create_enhanced_dashboard():
    """Create the enhanced analytics dashboard with improved calculations."""
    st.header("🔍 Safety Analytics Dashboard")

    data = st.session_state.analytics_data

    # Calculate current metrics
    current_risk = data['risk_scores'][-1] if data['risk_scores'] else 100
    helmet_compliance = calculate_helmet_compliance(data['total_helmets'], data['total_heads'], data['total_bikes'])
    detection_accuracy = calculate_detection_accuracy(data['total_helmets'], data['helmet_head_matches'])
    avg_risk = sum(data['risk_scores']) / len(data['risk_scores']) if data['risk_scores'] else 100

    # Create 5 columns for the main cards
    col1, col2, col3, col4, col5 = st.columns(5)

    # Card 1: Safety Score
    with col1:
        delta_color = "normal" if current_risk >= 80 else "inverse"
        delta_value = None
        if len(data['risk_scores']) > 1:
            delta_value = f"{current_risk - data['risk_scores'][-2]:.1f}%"
        
        st.metric(
            label="🛡️ Safety Score",
            value=f"{current_risk:.1f}%",
            delta=delta_value,
            delta_color=delta_color
        )

    # Card 2: Total Helmets
    with col2:
        st.metric(
            label="⛑️ Total Helmets",
            value=data['total_helmets'],
            delta=None
        )

    # Card 3: Total Two Wheelers
    with col3:
        st.metric(
            label="🏍️ Two Wheelers",
            value=data['total_bikes'],
            delta=None
        )

    # Card 4: Total People
    with col4:
        st.metric(
            label="👥 Total People",
            value=data['total_heads'],
            delta=None
        )

    # Card 5: Overcrowding Violations
    with col5:
        violation_color = "inverse" if data['overcrowding_violations'] > 0 else "normal"
        st.metric(
            label="⚠️ Overcrowding",
            value=data['overcrowding_violations'],
            delta=f"{data['overcrowding_violations']} violations" if data['overcrowding_violations'] > 0 else "No violations",
            delta_color=violation_color
        )

    # Secondary metrics row
    st.markdown("---")
    col6, col7, col8, col9 = st.columns(4)
    
    with col6:
        st.metric(
            label="🎯 Helmet Compliance",
            value=f"{helmet_compliance:.1f}%",
            delta=None
        )
    
    with col7:
        st.metric(
            label="🔍 Detection Accuracy",
            value=f"{detection_accuracy:.1f}%",
            delta=None
        )
    
    with col8:
        st.metric(
            label="📈 Average Safety Score Percentage",
            value=f"{avg_risk:.1f}%",
            delta=None
        )
    
    with col9:
        total_processed = data['total_detections']
        st.metric(
            label="📊 Total Scans",
            value=total_processed,
            delta=None
        )

    # Detection Ratio Chart
    if data['total_bikes'] > 0 or data['total_helmets'] > 0 or data['total_heads'] > 0:
        st.markdown("---")
        st.subheader("Detection Distribution")
        #📊
        col_chart1, col_chart2 = st.columns(2)
        
        with col_chart1:
            # Pie chart for overall detection ratio
            labels = ['Two Wheelers', 'Helmets', 'People']
            values = [data['total_bikes'], data['total_helmets'], data['total_heads']]
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']

            fig_pie = go.Figure(data=[go.Pie(
                labels=labels,
                values=values,
                hole=0.4,
                marker_colors=colors,
                textinfo='percent+value',
                textfont_size=12
            )])
            
            fig_pie.update_layout(
                title="Detection Breakdown",
                height=300,
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.2, xanchor="center", x=0.5)
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        with col_chart2:
            # Safety metrics bar chart
            metrics = ['Safety Score', 'Helmet Compliance', 'Detection Accuracy']
            metric_values = [current_risk, helmet_compliance, detection_accuracy]
            colors_bar = ['#28a745' if v >= 80 else '#ffc107' if v >= 60 else '#dc3545' for v in metric_values]
            
            fig_bar = go.Figure(data=[go.Bar(
                x=metrics,
                y=metric_values,
                marker_color=colors_bar,
                text=[f'{v:.1f}%' for v in metric_values],
                textposition='auto'
            )])
            
            fig_bar.update_layout(
                title="Safety Metrics",
                height=300,
                yaxis_title="Percentage (%)",
                yaxis=dict(range=[0, 100])
            )
            st.plotly_chart(fig_bar, use_container_width=True)

    # Enhanced Safety Status Indicator
    st.markdown("---")
    if current_risk >= 90:
        status_color = "#10b981"
        status_text = "EXCELLENT SAFETY"
        status_icon = "✅"
        status_bg = "linear-gradient(135deg, #10b981 0%, #34d399 100%)"
    elif current_risk >= 75:
        status_color = "#06b6d4"
        status_text = "GOOD SAFETY"
        status_icon = "✅"
        status_bg = "linear-gradient(135deg, #06b6d4 0%, #22d3ee 100%)"
    elif current_risk >= 60:
        status_color = "#f59e0b"
        status_text = "MODERATE SAFETY"
        status_icon = "⚠️"
        status_bg = "linear-gradient(135deg, #f59e0b 0%, #fbbf24 100%)"
    elif current_risk >= 40:
        status_color = "#f97316"
        status_text = "LOW SAFETY"
        status_icon = "⚠️"
        status_bg = "linear-gradient(135deg, #f97316 0%, #fb923c 100%)"
    else:
        status_color = "#ef4444"
        status_text = "CRITICAL RISK"
        status_icon = "🚨"
        status_bg = "linear-gradient(135deg, #ef4444 0%, #f87171 100%)"

    st.markdown(f"""
    <div class="safety-status" style="background: {status_bg}; color: white;">
        {status_icon} SAFETY STATUS: {status_text} ({current_risk:.1f}%)
    </div>
    """, unsafe_allow_html=True)

    # Additional insights
    if data['overcrowding_violations'] > 0:
        st.warning(f"⚠️{data['overcrowding_violations']} overcrowding violation(s) detected! More than 3 people on a single two-wheeler reduces safety.")
    
    if helmet_compliance < 50:
        st.error("🚨 Low helmet compliance detected! Encourage helmet usage for better safety.")
    elif helmet_compliance < 80:
        st.warning("⚠️ Helmet compliance could be improved. Consider safety awareness campaigns.")

def process_video_frame(frame, model, confidence):
    """Process a single video frame for faster detection with channel fixing."""
    # Fix channel issues
    frame_fixed = fix_image_channels(frame)
    
    # Resize frame for faster processing
    height, width = frame_fixed.shape[:2]
    if width > 640:
        scale = 640 / width
        new_width = int(width * scale)
        new_height = int(height * scale)
        frame_fixed = cv2.resize(frame_fixed, (new_width, new_height))
    
    # Run detection
    results = model.predict(frame_fixed, conf=confidence, verbose=False)
    
    # Draw results on frame
    annotated_frame = results[0].plot()
    
    return results, annotated_frame

def process_video_with_detection(video_path, model, confidence):
    """Process video with improved speed and detection updates."""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        st.error("Error: Could not open video file.")
        return
    
    # Get video properties
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_skip = max(1, fps // 8)  # Process ~8 frames per second for better balance
    frame_count = 0
    processed_count = 0
    
    # Create placeholders for video and progress
    stframe = st.empty()
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
                
            frame_count += 1
            
            # Update progress
            progress = min(frame_count / max(total_frames, 1), 1.0)
            progress_bar.progress(progress)
            
            # Skip frames for faster processing
            if frame_count % frame_skip == 0:
                processed_count += 1
                results, annotated_frame = process_video_frame(frame, model, confidence)
                
                # Update analytics every 5th processed frame for better tracking
                if processed_count % 5 == 0:
                    update_analytics(results)
                
                # Convert BGR to RGB for display
                annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                stframe.image(annotated_frame_rgb, channels="RGB", use_container_width=True)
                
                status_text.text(f"Processing: Frame {frame_count}/{total_frames} | Analyzed: {processed_count}")
            
            time.sleep(0.01)  # Reduced delay for smoother playback
    
    finally:
        cap.release()
        progress_bar.empty()
        status_text.text(f"✅ Processing complete! Analyzed {processed_count} frames.")

# Main page heading
st.title("Enhanced Bike Helmet Safety Detection Dashboard")
st.markdown("Advanced AI-powered safety monitoring with overcrowding detection")

# Sidebar
st.sidebar.markdown("""
<h3 style="color: #1a1a2e; font-weight: 600; margin-bottom: 15px;">
    🤖 Model Configuration
</h3>
""", unsafe_allow_html=True)

model_type = st.sidebar.radio(
    "Select Task", ['Detection', 'Segmentation'])

confidence = float(st.sidebar.slider(
    "Model Confidence", 25, 100, 40)) / 100

# Advanced Settings
st.sidebar.markdown("""
<h3 style="color: #1a1a2e; font-weight: 600; margin-top: 25px; margin-bottom: 15px;">
    ⚙️ Advanced Settings
</h3>
""", unsafe_allow_html=True)
helmet_head_threshold = st.sidebar.slider(
    "Helmet-Head Matching Threshold", 50, 200, 100,
    help="Distance threshold for matching helmets to heads (pixels)"
)

overcrowding_threshold = st.sidebar.slider(
    "Overcrowding Detection Threshold", 100, 300, 150,
    help="Distance threshold for detecting people on same bike (pixels)"
)

if model_type == 'Detection':
    model_path = Path(settings.DETECTION_MODEL)
elif model_type == 'Segmentation':
    model_path = Path(settings.SEGMENTATION_MODEL)

# Load Pre-trained ML Model with caching for better performance
try:
    model = get_model(model_path)
except Exception as ex:
    st.error(f"Unable to load model. Check the specified path: {model_path}")
    st.error(ex)
    st.stop()

SOURCES_LIST = ['Image', 'Video', 'YouTube']

st.sidebar.markdown("""
<h3 style="color: #1a1a2e; font-weight: 600; margin-top: 25px; margin-bottom: 15px;">
    📁 Data Source
</h3>
""", unsafe_allow_html=True)
source_radio = st.sidebar.radio("Select Source", SOURCES_LIST)

# Reset Analytics Button
if st.sidebar.button("🔄 Reset Analytics", type="primary"):
    st.session_state.analytics_data = {
        'total_detections': 0,
        'total_bikes': 0,
        'total_helmets': 0,
        'total_heads': 0,
        'helmet_head_matches': 0,
        'detection_history': [],
        'risk_scores': [],
        'overcrowding_violations': 0,
        'unprotected_riders': 0
    }
    st.success("✅ Analytics data reset successfully!")

source_img = None

if source_radio == 'Image':
    source_img = st.sidebar.file_uploader(
        "Choose an image...", type=("jpg", "jpeg", "png", 'bmp', 'webp'))

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📷 Source Image")
        try:
            if source_img is None:
                default_image_path = str(settings.DEFAULT_IMAGE)
                default_image = PIL.Image.open(default_image_path)
                st.image(default_image_path, caption="Default Image",
                         use_container_width=True)
            else:
                uploaded_image = PIL.Image.open(source_img)
                st.image(source_img, caption="Uploaded Image",
                         use_container_width=True)
        except Exception as ex:
            st.error("Error occurred while opening the image.")
            st.error(ex)

    with col2:
        st.subheader("🔍 Detection Results")
        if source_img is None:
            try:
                default_detected_image_path = str(settings.DEFAULT_DETECT_IMAGE)
                default_detected_image = PIL.Image.open(default_detected_image_path)
                st.image(default_detected_image_path, caption='Detected Image',
                         use_container_width=True)
            except:
                st.info("Default detection image not available")
        else:
            if st.sidebar.button('🔍 Detect Objects', type="primary"):
                with st.spinner(' Analyzing the image...'):
                    try:
                        # Fix image channels before detection
                        img_array = fix_image_channels(uploaded_image)
                        
                        # Apply minor preprocessing for better detection
                        img_array = cv2.convertScaleAbs(img_array, alpha=1.1, beta=10)
                        
                        res = model.predict(img_array, conf=confidence, verbose=False)
                        boxes = res[0].boxes
                        res_plotted = res[0].plot()[:, :, ::-1]
                        st.image(res_plotted, caption='AI Detection Results',
                                 use_container_width=True)

                        # Update analytics
                        update_analytics(res)

                        # Detection Results
                        with st.expander("📊 Detailed Detection Analysis"):
                            if len(boxes) > 0:
                                class_names = {
                                    0: "🏍️ Bike/Motorcycle", 
                                    1: "⛑️ Helmet", 
                                    2: "👤 Person", 
                                    3: "🗣️ Head"
                                }
                                
                                detection_summary = {}
                                for box in boxes:
                                    class_id = int(box.cls)
                                    class_name = class_names.get(class_id, f"Class {class_id}")
                                    detection_summary[class_name] = detection_summary.get(class_name, 0) + 1
                                
                                st.markdown("**🎯 Detection Summary:**")
                                for class_name, count in detection_summary.items():
                                    st.markdown(f"- {class_name}: **{count}**")
                                
                                st.markdown("**📋 Individual Detections:**")
                                for i, box in enumerate(boxes):
                                    class_id = int(box.cls)
                                    confidence_score = float(box.conf)
                                    class_name = class_names.get(class_id, f"Class {class_id}")
                                    bbox = box.xyxy[0].cpu().numpy()
                                    st.markdown(f"**Detection {i+1}:** {class_name} "
                                              f"(Confidence: {confidence_score:.1%})")
                            else:
                                st.warning("⚠️ No objects detected in the image!")
                                
                    except Exception as ex:
                        st.error(f"❌ Error during detection: {str(ex)}")
                        st.error("Please try with a different image or check your model configuration.")

elif source_radio == 'Video':
    st.sidebar.markdown("""
    <h4 style="color: #1a1a2e; font-weight: 600; margin-top: 20px; margin-bottom: 10px;">
        📹 Video Processing
    </h4>
    """, unsafe_allow_html=True)
    video_file = st.sidebar.file_uploader("Upload a video", type=['mp4', 'avi', 'mov', 'mkv'])
    
    if video_file is not None:
        # Save uploaded video temporarily
        temp_video_path = f"temp_video.{video_file.name.split('.')[-1]}"
        with open(temp_video_path, "wb") as f:
            f.write(video_file.read())
        
        if st.sidebar.button('🎬 Process Video', type="primary"):
            st.info(" Processing video... This may take a while depending on video length.")
            process_video_with_detection(temp_video_path, model, confidence)
    else:
        st.info("📹 Please upload a video file to process.")

elif source_radio == 'YouTube':
    helper.play_youtube_video(confidence, model)

else:
    st.error("Please select a valid source type!")

# Display Enhanced Dashboard
st.markdown("---")
create_enhanced_dashboard()

# Footer
st.markdown("---")
st.markdown("""
<!-- Footer with Navigation -->
<div style="text-align: center; padding: 20px; background-color: #2c2c2c; color: #ffffff; margin-top: 40px; border-top: 4px solid #667eea;">
    <p style="margin: 10px 0; font-size: 14px;">
            Built Using : 
        <span style="margin: 0 15px;">YOLOv8</span> | 
        <span style="margin: 0 15px;">Streamlit</span> | 
        <span style="margin: 0 15px;">Computer Vision</span>
    </p>
    <p style="margin: 15px 0; font-size: 13px; color: #d0d0d0;">
        Developed by <strong>Sheldon Khongjee</strong> & <strong>MB Vaishnavi</strong>
    </p>
    <p style="margin: 8px 0; font-size: 12px; color: #a0a0a0;">
        © 2025 AI-Powered Helmet Detection System. All rights reserved.
    </p>
    <p style="margin: 5px 0; font-size: 11px; color: #808080;">
        Last Updated: Oct 27, 2025
    </p>
</div>
""", unsafe_allow_html=True)