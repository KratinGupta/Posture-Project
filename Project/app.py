import cv2  # Computer Vision library
import mediapipe as mp  # The AI framework
import numpy as np  # For math calculations
import pandas as pd  # For storing graph data
import streamlit as st  # For the User Interface
import time  # For tracking time (Blinks per minute)

# 1. Page Configuration
# This sets the browser tab title and layout width
st.set_page_config(
    page_title="Ergonomic Guardian", 
    layout="wide" #By default it is small screen in the  center.
    #But we want to use the entire screen.
)

# 2. Sidebar Setup
# We create a sidebar for user controls
st.sidebar.title("Settings") #st.sidebar pins elements to the 
#left edge of the screen, separate from the main content.
sensitivity = st.sidebar.slider("Posture Sensitivity (Angle)", 10, 30, 20)
#This creates a slider in the sidebar with min value 10, max value 30 and default value 20



# 3. Global Variables
#Streamlit runs the script from top to bottom on each interaction.
#Meaning as a button is pressed all the variables are reset.
#We need these to track data like blinks over time
if 'blink_count' not in st.session_state:
    st.session_state.blink_count = 0
#Session state stores variables across script runs.
#Later we would put blink_count in session_state
 #-------------------------------------------------


# Function 1: Calculate the Angle between three points (or vertical)
def calculate_angle(a, b):
    a = np.array(a) # Point A (Shoulder) [x, y]
    b = np.array(b) # Point B (Ear) [x, y]
    #We convert the raw list of coordinates [0.5, 0.7] into a NumPy Array. 
    #NumPy arrays are super-fast vectors that allow us to do math on the whole list at once.
    
    # We want the angle relative to the Vertical Y-axis
    # arctan2(y, x) gives the angle in radians
    radians = np.arctan2(b[1] - a[1], b[0] - a[0])
    #We use arctan2 because Standard arctan fails if dx is zero
    #(vertical line = division by zero error). arctan2 handles all 4 quadrants and vertical lines safely.
    tilt_angle = np.abs(radians * 180.0 / np.pi) 
    diff_y = b[1] - a[1] 
    diff_z = b[2] - a[2]# Convert to degrees
    slouch_rad = np.degrees(np.arctan2(diff_z, diff_y))
    slouch_angle = np.abs(slouch_rad * 180.0 / np.pi)
    
    # Normalize: Standard posture analysis usually works with 90 deg as upright
    # We map it so 90 becomes 0 (perfect) for easier reading
    neck_tilt = np.abs(90 - tilt_angle)
        
    return neck_tilt, slouch_angle

# Function 2: Euclidean Distance (for eyes)
def get_distance(p1, p2, frame_width, frame_height):
    # Convert normalized (0-1) coords to pixels
    x1, y1 = p1.x * frame_width, p1.y * frame_height
    x2, y2 = p2.x * frame_width, p2.y * frame_height
    #MediaPipe needs coordinates in percentage of the frame so we
    #needed to convert them to pixel values first.
    REAL_EYE_WIDTH = 6.3  # Average human interpupillary distance in cm
    FOCAL_LENGTH = 700  # Approximate focal length in pixels (depends on camera)
    
    # Simple Distance Formula: sqrt((x2-x1)^2 + (y2-y1)^2)
    pixel_width = np.sqrt((x2 - x1)**2 + (y2 - y1)**2)
    # pixel_dis = np.sqrt((p2.x - p1.x)**2 + (p2.y - p1.y)**2)
    distance = (REAL_EYE_WIDTH / pixel_width) * FOCAL_LENGTH  
    return distance


#--------------------------------------------------------


# 4. Define the UI Layout
# We split the screen into two columns: Left (Video) and Right (Stats)
col1, col2 = st.columns([2, 1]) #This assigns 2/3 of the width to col1 and 1/3 to col2

with col2:
    # Create empty placeholders for the metrics
    # We use .empty() so we can update these specific spots later without redrawing the whole page
    st.markdown("### 📊 Live Metrics")
    kpi1, kpi2, kpi3 = st.columns(3) # 3 mini-columns for the big numbers
    
    score_text = kpi1.empty() # Placeholder for "Ergo Score"
    angle_text = kpi2.empty() # Placeholder for "Neck Angle"
    blink_text = kpi3.empty() # Placeholder for "Blink Count"
    
    st.markdown("---") # A horizontal separator line
    st.markdown("### 📉 Fatigue Analysis")
    chart_placeholder = st.empty() # Placeholder for the live graph

# 5. Initialize MediaPipe Holistic
# This prepares the AI model. 
# min_detection_confidence=0.5 means the AI needs to be 50% sure it sees a person to return a result.
mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# We use the 'with' statement to ensure the model closes properly when the app stops
# This acts as the "Main Loop" context
placeholder = col1.empty() # The spot where the video will appear

#--------------------------------------------------------------

# 6. The Main Loop
# We open the webcam and run the analysis frame-by-frame
cap = cv2.VideoCapture(0) # 0 = Default Laptop Camera

# We define the holistic model OUTSIDE the loop so it stays loaded
with mp_holistic.Holistic(min_detection_confidence=0.5, min_tracking_confidence=0.5) as holistic:
    
    # Create an empty list to store scores for the graph
    graph_data = [] 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.error("Camera not found!")
            break

        # A. Pre-Processing
        # Convert BGR (OpenCV standard) to RGB (AI standard)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False # Lock memory for speed
        #Kinda like passing image by reference for efficiency
        # B. AI Inference
        results = holistic.process(image) # THIS IS THE MAGIC LINE
        
        # C. Post-Processing & Math
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) # Convert back to BGR for display
        
        # Get frame dimensions for distance math
        height, width, depth = image.shape
        
        current_score = 100 # Start with perfect score
        color = (0, 255, 0) # Green by default

        # Try-Except block: If no person is seen, don't crash!
        try:
            # 1. Extract Landmarks
            landmarks = results.pose_landmarks.landmark
            face_landmarks = results.face_landmarks.landmark
            
            # 2. Get Coordinates for Neck Analysis
            # Landmark 11 = Left Shoulder, 12 = Right Shoulder
            # Landmark 7 = Left Ear, 8 = Right Ear
            shoulder = [landmarks[11].x * width, landmarks[11].y * height, landmarks[11].z * depth]
            ear = [landmarks[7].x * width, landmarks[7].y * height, landmarks[7].z * depth]
            
            # 3. Calculate Angle
            neck_angle,slouch_angle = calculate_angle(shoulder, ear)
            
            # 4. Logic: Compare against User Sensitivity
            if slouch_angle > sensitivity*2:
                current_score -= 30 # Big penalty
                color = (0, 0, 255) # Turn Red
                # Optional: Add text on screen
                cv2.putText(image, "BAD POSTURE! No SLouching man!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            
            if neck_angle > sensitivity*2:
                current_score -= 20 # Big penalty
                color = (0, 0, 255) # Turn Red
                # Optional: Add text on screen
                cv2.putText(image, "BAD POSTURE! Neck Straight Soldier!", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)
            
            # 5. Distance Logic (Simplified for stability)
            left_eye = face_landmarks[33]
            right_eye = face_landmarks[263]
            dist_cm = get_distance(left_eye, right_eye, width, height)
            
            if dist_cm < 40:
                current_score -= 10
                cv2.putText(image, "TOO CLOSE!", (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,165,255), 2)

            # 6. Update Dashboard Metrics
            # We use the placeholders we created in Step 3
            score_text.metric("Ergo Score", int(current_score), delta_color="inverse")
            angle_text.metric("Neck Angle", f"{int(neck_angle)}°")
            blink_text.metric("Distance", f"{int(dist_cm)} cm")
            
            # 7. Update Graph
            graph_data.append(current_score)
            if len(graph_data) > 100: # Keep only last 100 frames
                graph_data.pop(0)
            chart_placeholder.line_chart(graph_data)

        except Exception as e:
            # If AI sees nothing, just ignore
            pass

        # D. Visualization
        # Draw the skeleton on top of the image
        mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_holistic.POSE_CONNECTIONS)
        
        # Streamlit requires RGB for display, so we convert ONE LAST TIME
        # (It's annoying, but Streamlit is web-based, OpenCV is app-based)
        final_frame = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        placeholder.image(final_frame, channels="RGB")

        # Break loop with a keyboard interrupt logic if needed, 
        # but Streamlit usually handles stopping via the "Stop" button.
        
    cap.release()