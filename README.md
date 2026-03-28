# 🤖 AI Face Recognition Attendance System

A real-time face recognition system that automatically marks attendance using webcam input and logs it to a CSV file.

## ✨ Features

- **Real-time Face Detection**: Uses webcam to detect and recognize faces instantly
- **Automatic Attendance Logging**: Automatically marks attendance when recognized faces appear
- **Duplicate Prevention**: Same person cannot be marked twice on the same day
- **Visual Feedback**: Shows bounding boxes and names around detected faces
- **Two Interfaces**: Both console and web-based GUI versions available
- **CSV Export**: Download attendance records in CSV format

## 🛠️ Tech Stack

- **Python 3.7+**
- **OpenCV** - Computer vision and webcam handling
- **face_recognition** - Face detection and recognition
- **NumPy** - Numerical operations
- **Pandas** - Data manipulation
- **Streamlit** - Web GUI (optional)

## 📁 Project Structure

```
AI-Attendance-System/
├── images/
│   ├── person1.jpg
│   ├── person2.jpg
│   └── ... (add your face images here)
├── main.py              # Console version
├── app.py               # Streamlit GUI version
├── attendance.csv       # Generated automatically
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## 🚀 Installation & Setup

### 1. Clone/Download the Project

```bash
# If using git
git clone <repository-url>
cd AI-Attendance-System

# Or download and extract the ZIP file
```

### 2. Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Additional System Dependencies

**On Windows:**
```bash
# Install CMake and dlib
pip install cmake
pip install dlib

# If dlib installation fails, try:
# 1. Install Visual Studio Build Tools
# 2. Or use pre-compiled wheel:
pip install https://github.com/z-mahmud22/Dlib_Windows_Python3.x/raw/main/dlib-19.24.0-cp39-cp39-win_amd64.whl
```

**On macOS:**
```bash
# Install Xcode command line tools
xcode-select --install

# Install cmake
brew install cmake
```

**On Linux (Ubuntu/Debian):**
```bash
# Install required packages
sudo apt update
sudo apt install build-essential cmake libopenblas-dev liblapack-dev libx11-dev libgtk-3-dev python3-dev
```

## 📸 Adding Face Images

1. Create an `images` folder in the project directory
2. Add face images with **person's name as filename**
3. Supported formats: `.jpg`, `.jpeg`, `.png`
4. **Important**: One clear face per image

**Example:**
```
images/
├── john_doe.jpg
├── jane_smith.png
├── alice_johnson.jpeg
└── bob_wilson.jpg
```

## 🎯 Running the System

### Option 1: Console Version (main.py)

```bash
python main.py
```

**Controls:**
- Press `q` to quit the application
- The system will automatically detect faces and mark attendance

### Option 2: Web GUI Version (app.py)

```bash
streamlit run app.py
```

**Features:**
- Start/Stop camera button
- Real-time attendance display
- Complete attendance table
- Download attendance as CSV
- Statistics dashboard

## 📊 How It Works

1. **Face Loading**: System loads all images from `images` folder
2. **Face Encoding**: Converts images to unique face encodings
3. **Real-time Detection**: Webcam continuously captures frames
4. **Face Recognition**: Compares detected faces with stored encodings
5. **Attendance Logging**: Marks attendance for recognized faces
6. **Duplicate Prevention**: Checks if person already marked today

## 🔧 Configuration

### Recognition Threshold
The system uses a 60% similarity threshold (0.6) for face recognition. You can adjust this in the code:

```python
# In recognize_faces() function
if matches[best_match_index] and face_distances[best_match_index] < 0.6:
```

### Webcam Selection
By default, the system uses webcam index 0. To change webcam:

```python
# In main() function
video_capture = cv2.VideoCapture(1)  # Change 0 to 1, 2, etc.
```

## 📋 Attendance Format

The `attendance.csv` file contains:

| Name | Date | Time |
|------|------|------|
| John Doe | 2024-01-15 | 09:15:30 |
| Jane Smith | 2024-01-15 | 09:16:45 |

## 🐛 Troubleshooting

### Common Issues

1. **"No images found" Error**
   - Ensure `images` folder exists
   - Check image filenames (use person's name)
   - Verify image formats (.jpg, .jpeg, .png)

2. **"Could not open webcam" Error**
   - Check if webcam is connected
   - Close other applications using webcam
   - Try different webcam index

3. **"No face found in image" Error**
   - Ensure images contain clear, frontal faces
   - Use good quality images with proper lighting
   - Avoid blurry or small images

4. **dlib Installation Issues**
   - Install Visual Studio Build Tools (Windows)
   - Use pre-compiled wheels if needed
   - Ensure Python version compatibility

5. **Poor Recognition Accuracy**
   - Use high-quality reference images
   - Ensure consistent lighting conditions
   - Adjust recognition threshold if needed

### Performance Tips

1. **Resize Images**: Use smaller reference images (400x400 pixels recommended)
2. **Good Lighting**: Ensure proper lighting for better recognition
3. **Face Position**: Keep faces centered and frontal in reference images
4. **Regular Updates**: Update reference images periodically

## 🔒 Privacy & Security

- All data is stored locally on your machine
- No cloud storage or external API calls
- Attendance data is saved in CSV format
- Face encodings are mathematical representations, not actual images

## 📈 Advanced Features

### Custom Integration

You can integrate this system with:
- Database systems (MySQL, PostgreSQL)
- HR management software
- Time tracking systems
- Access control systems

### Batch Processing

For processing multiple images:
```python
# Add multiple images per person
images/John_Doe/1.jpg
images/John_Doe/2.jpg
images/John_Doe/3.jpg
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open-source and available under the MIT License.

## 📞 Support

For issues and questions:
1. Check the troubleshooting section
2. Review the code comments
3. Create an issue with detailed description
4. Include error messages and system details

---

**🤖 Built with ❤️ using Python, OpenCV, and Streamlit**
