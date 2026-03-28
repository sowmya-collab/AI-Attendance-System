import streamlit as st
import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime
import pandas as pd
import threading
import time

# Global variables
KNOWN_FACE_ENCODINGS = []
KNOWN_FACE_NAMES = []
ATTENDANCE_MARKED = set()
camera_active = False
video_capture = None

def load_images(path="images"):
    """Load images from the specified folder"""
    images = []
    class_names = []
    
    if not os.path.exists(path):
        return images, class_names
    
    for filename in os.listdir(path):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(path, filename)
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
                name = os.path.splitext(filename)[0]
                class_names.append(name)
    
    return images, class_names

def encode_faces(images):
    """Convert loaded images into face encodings"""
    encodings = []
    
    for img in images:
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_img)
        
        if len(face_locations) > 0:
            face_encoding = face_recognition.face_encodings(rgb_img, face_locations)[0]
            encodings.append(face_encoding)
    
    return encodings

def mark_attendance(name):
    """Mark attendance in CSV file"""
    today = datetime.now().strftime('%Y-%m-%d')
    key = f"{name}_{today}"
    
    if key in ATTENDANCE_MARKED:
        return False
    
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    
    file_exists = os.path.isfile('attendance.csv')
    
    with open('attendance.csv', mode='a', newline='') as file:
        writer = csv.writer(file)
        
        if not file_exists:
            writer.writerow(['Name', 'Date', 'Time'])
        
        writer.writerow([name, date_str, time_str])
    
    ATTENDANCE_MARKED.add(key)
    return True

def recognize_faces(frame):
    """Recognize faces in frame"""
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
    
    face_names = []
    
    for face_encoding in face_encodings:
        matches = face_recognition.compare_faces(KNOWN_FACE_ENCODINGS, face_encoding)
        name = "Unknown"
        
        face_distances = face_recognition.face_distance(KNOWN_FACE_ENCODINGS, face_encoding)
        best_match_index = np.argmin(face_distances)
        
        if matches[best_match_index] and face_distances[best_match_index] < 0.6:
            name = KNOWN_FACE_NAMES[best_match_index]
            mark_attendance(name)
        
        face_names.append(name)
    
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        
        if name == "Unknown":
            color = (0, 0, 255)
        else:
            color = (0, 255, 0)
        
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)
    
    return frame

def load_existing_attendance():
    """Load existing attendance data"""
    if os.path.isfile('attendance.csv'):
        try:
            df = pd.read_csv('attendance.csv')
            for _, row in df.iterrows():
                key = f"{row['Name']}_{row['Date']}"
                ATTENDANCE_MARKED.add(key)
        except:
            pass

def initialize_faces():
    """Initialize face encodings"""
    global KNOWN_FACE_ENCODINGS, KNOWN_FACE_NAMES
    
    images, names = load_images()
    KNOWN_FACE_ENCODINGS = encode_faces(images)
    KNOWN_FACE_NAMES = names
    load_existing_attendance()

def get_attendance_data():
    """Get attendance data for display"""
    if os.path.isfile('attendance.csv'):
        try:
            df = pd.read_csv('attendance.csv')
            # Get today's attendance
            today = datetime.now().strftime('%Y-%m-%d')
            today_df = df[df['Date'] == today]
            return df, today_df
        except:
            return pd.DataFrame(), pd.DataFrame()
    return pd.DataFrame(), pd.DataFrame()

def main():
    st.title("🤖 AI Face Recognition Attendance System")
    st.markdown("---")
    
    # Initialize faces on startup
    if 'initialized' not in st.session_state:
        initialize_faces()
        st.session_state.initialized = True
    
    # Sidebar for controls
    st.sidebar.title("📋 Controls")
    
    # Camera control
    camera_button = st.sidebar.button("📹 Start Camera" if not camera_active else "⏹️ Stop Camera")
    
    if camera_button:
        st.session_state.camera_active = not st.session_state.camera_active
    
    # Refresh attendance button
    if st.sidebar.button("🔄 Refresh Attendance"):
        st.rerun()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📹 Live Camera Feed")
        
        # Camera feed placeholder
        camera_placeholder = st.empty()
        
        if st.session_state.get('camera_active', False):
            # Initialize camera
            video_capture = cv2.VideoCapture(0)
            
            if video_capture.isOpened():
                # Capture and display frames
                ret, frame = video_capture.read()
                if ret:
                    # Process frame
                    frame = recognize_faces(frame)
                    
                    # Convert to RGB for Streamlit
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    
                    # Display frame
                    camera_placeholder.image(frame_rgb, channels="RGB", use_container_width=True)
                else:
                    camera_placeholder.error("❌ Could not read from camera")
                
                video_capture.release()
            else:
                camera_placeholder.error("❌ Could not open camera")
        else:
            camera_placeholder.info("📹 Click 'Start Camera' to begin face recognition")
    
    with col2:
        st.subheader("📊 Today's Attendance")
        
        # Get attendance data
        all_df, today_df = get_attendance_data()
        
        if not today_df.empty:
            st.success(f"✅ {len(today_df)} people marked present today")
            
            # Show today's attendance
            for _, row in today_df.iterrows():
                st.markdown(f"✅ **{row['Name']}** - {row['Time']}")
        else:
            st.info("📝 No attendance marked today")
        
        st.markdown("---")
        st.subheader("📈 Statistics")
        
        if not all_df.empty:
            # Calculate statistics
            total_records = len(all_df)
            unique_people = all_df['Name'].nunique()
            today_count = len(today_df)
            
            st.metric("Total Records", total_records)
            st.metric("Unique People", unique_people)
            st.metric("Present Today", today_count)
        else:
            st.info("📊 No attendance data available")
    
    # Full attendance table
    st.markdown("---")
    st.subheader("📋 Complete Attendance Record")
    
    if not all_df.empty:
        # Sort by date and time (newest first)
        all_df_sorted = all_df.sort_values(['Date', 'Time'], ascending=[False, False])
        st.dataframe(all_df_sorted, use_container_width=True)
        
        # Download button
        csv = all_df_sorted.to_csv(index=False)
        st.download_button(
            label="📥 Download Attendance CSV",
            data=csv,
            file_name=f"attendance_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv"
        )
    else:
        st.info("📝 No attendance records found")
    
    # Instructions
    st.markdown("---")
    st.subheader("📖 Instructions")
    
    with st.expander("🔧 How to Use This System"):
        st.markdown("""
        1. **Add Face Images**: Place face images in the `images` folder
        2. **Naming Convention**: Use person's name as filename (e.g., `john_doe.jpg`)
        3. **Start Camera**: Click "Start Camera" to begin face recognition
        4. **Automatic Marking**: Attendance is marked automatically when faces are recognized
        5. **View Records**: Check attendance records in real-time
        
        **Supported Formats**: JPG, JPEG, PNG
        **Recognition Threshold**: 60% similarity
        """)
    
    with st.expander("📁 Project Structure"):
        st.code("""
AI-Attendance-System/
├── images/
│   ├── person1.jpg
│   ├── person2.jpg
│   └── ...
├── main.py              # Console version
├── app.py               # Streamlit GUI version
├── attendance.csv       # Generated automatically
└── requirements.txt     # Dependencies
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("🤖 **AI Face Recognition Attendance System** - Built with Streamlit & OpenCV")

if __name__ == "__main__":
    main()
