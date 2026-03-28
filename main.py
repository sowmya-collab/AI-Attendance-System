import cv2
import face_recognition
import numpy as np
import os
import csv
from datetime import datetime
import pandas as pd

# Global variables
KNOWN_FACE_ENCODINGS = []
KNOWN_FACE_NAMES = []
ATTENDANCE_MARKED = set()

def load_images(path="images"):
    """
    Load images from the specified folder
    Each image filename represents the person's name
    """
    images = []
    class_names = []
    
    if not os.path.exists(path):
        print(f"Creating directory: {path}")
        os.makedirs(path)
        return images, class_names
    
    print("Loading images...")
    for filename in os.listdir(path):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            img_path = os.path.join(path, filename)
            # Load image
            img = cv2.imread(img_path)
            if img is not None:
                images.append(img)
                # Extract name from filename (remove extension)
                name = os.path.splitext(filename)[0]
                class_names.append(name)
                print(f"Loaded: {filename} -> {name}")
    
    return images, class_names

def encode_faces(images):
    """
    Convert loaded images into face encodings
    """
    encodings = []
    
    print("Encoding faces...")
    for i, img in enumerate(images):
        # Convert BGR to RGB (face_recognition uses RGB)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Find face locations and encodings
        face_locations = face_recognition.face_locations(rgb_img)
        
        if len(face_locations) > 0:
            # Get the first face encoding (assuming one face per image)
            face_encoding = face_recognition.face_encodings(rgb_img, face_locations)[0]
            encodings.append(face_encoding)
            print(f"Encoded face {i+1}/{len(images)}")
        else:
            print(f"No face found in image {i+1}")
    
    return encodings

def mark_attendance(name):
    """
    Mark attendance in CSV file
    Prevents duplicate entries for the same person on the same day
    """
    today = datetime.now().strftime('%Y-%m-%d')
    key = f"{name}_{today}"
    
    # Check if already marked today
    if key in ATTENDANCE_MARKED:
        return False
    
    # Get current date and time
    now = datetime.now()
    date_str = now.strftime('%Y-%m-%d')
    time_str = now.strftime('%H:%M:%S')
    
    # Check if CSV file exists
    file_exists = os.path.isfile('attendance.csv')
    
    # Write to CSV
    with open('attendance.csv', mode='a', newline='') as file:
        writer = csv.writer(file)
        
        # Write header if file is new
        if not file_exists:
            writer.writerow(['Name', 'Date', 'Time'])
        
        # Write attendance record
        writer.writerow([name, date_str, time_str])
    
    # Add to marked set
    ATTENDANCE_MARKED.add(key)
    print(f"Attendance marked for {name} at {time_str}")
    return True

def recognize_faces(frame):
    """
    Recognize faces in real-time frame
    Returns frame with bounding boxes and names
    """
    # Resize frame for faster processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    
    # Convert BGR to RGB
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)
    
    # Find face locations and encodings in current frame
    face_locations = face_recognition.face_locations(rgb_small_frame)
    face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)
    
    face_names = []
    
    for face_encoding in face_encodings:
        # Compare with known faces
        matches = face_recognition.compare_faces(KNOWN_FACE_ENCODINGS, face_encoding)
        name = "Unknown"
        
        # Find best match
        face_distances = face_recognition.face_distance(KNOWN_FACE_ENCODINGS, face_encoding)
        best_match_index = np.argmin(face_distances)
        
        if matches[best_match_index]:
            # Check if the distance is within acceptable range
            if face_distances[best_match_index] < 0.6:  # Threshold for recognition
                name = KNOWN_FACE_NAMES[best_match_index]
                # Mark attendance
                mark_attendance(name)
        
        face_names.append(name)
    
    # Draw bounding boxes and labels
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale back up since we resized the frame
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4
        
        # Choose color based on recognition
        if name == "Unknown":
            color = (0, 0, 255)  # Red for unknown
        else:
            color = (0, 255, 0)  # Green for known
        
        # Draw rectangle around face
        cv2.rectangle(frame, (left, top), (right, bottom), color, 2)
        
        # Draw label with name
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), color, cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)
    
    return frame

def load_existing_attendance():
    """
    Load existing attendance data to prevent duplicates
    """
    if os.path.isfile('attendance.csv'):
        try:
            df = pd.read_csv('attendance.csv')
            for _, row in df.iterrows():
                key = f"{row['Name']}_{row['Date']}"
                ATTENDANCE_MARKED.add(key)
            print(f"Loaded {len(ATTENDANCE_MARKED)} existing attendance records")
        except Exception as e:
            print(f"Error loading attendance: {e}")

def main():
    """
    Main function to run the face recognition attendance system
    """
    print("=== AI Face Recognition Attendance System ===")
    
    # Load existing attendance data
    load_existing_attendance()
    
    # Load images and encode faces
    images, names = load_images()
    
    if len(images) == 0:
        print("No images found in 'images' folder!")
        print("Please add face images (jpg/jpeg/png) to the 'images' folder.")
        print("Each filename should be the person's name (e.g., 'john_doe.jpg')")
        return
    
    # Encode faces
    global KNOWN_FACE_ENCODINGS, KNOWN_FACE_NAMES
    KNOWN_FACE_ENCODINGS = encode_faces(images)
    KNOWN_FACE_NAMES = names
    
    if len(KNOWN_FACE_ENCODINGS) == 0:
        print("No valid faces found in images!")
        return
    
    print(f"Loaded {len(KNOWN_FACE_ENCODINGS)} faces for recognition")
    
    # Initialize webcam
    video_capture = cv2.VideoCapture(0)
    
    if not video_capture.isOpened():
        print("Error: Could not open webcam!")
        return
    
    print("Starting face recognition...")
    print("Press 'q' to quit")
    
    while True:
        # Capture frame-by-frame
        ret, frame = video_capture.read()
        
        if not ret:
            print("Error: Could not read frame from webcam!")
            break
        
        # Recognize faces in frame
        frame = recognize_faces(frame)
        
        # Display status text
        cv2.putText(frame, "AI Attendance System", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, "Press 'q' to quit", (10, frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Display the resulting frame
        cv2.imshow('Face Recognition Attendance', frame)
        
        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release the capture and close windows
    video_capture.release()
    cv2.destroyAllWindows()
    print("Attendance system stopped.")

if __name__ == "__main__":
    main()
