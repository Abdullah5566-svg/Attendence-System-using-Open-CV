# Attendance System using OpenCV

Classroom attendance with face recognition, plus a phone fingerprint fallback for when face recognition does not work.

## Features

- Live face recognition from a webcam (InsightFace ArcFace by default, LBPH as an option)
- Web dashboard: enroll students, train the model, start scanning, view reports, export CSV
- Manual attendance entry
- Fingerprint fallback through an Expo Go app, enabled by the teacher one student at a time
- One attendance record per student per day, saved to `attendance.csv`

## How the fingerprint fallback works

1. Face recognition fails for a student, who tells the teacher.
2. The teacher checks the student is present and clicks **Enable fingerprint** (valid for 120 seconds).
3. The student logs in to the app on the teacher's hotspot.
4. The phone checks the fingerprint and reports success to the server.
5. The record is saved with the method `Fingerprint`.

The fingerprint never leaves the phone.

## Requirements

- Windows laptop with a webcam and Mobile Hotspot
- Python 3.11 or later
- Node.js LTS
- Android phone with a saved fingerprint and Expo Go (the app uses Expo SDK 58)

## Installation

```
git clone https://github.com/Abdullah5566-svg/Attendence-System-using-Open-CV.git
cd Attendence-System-using-Open-CV
pip install flask numpy "opencv-contrib-python<5" insightface onnxruntime
cd phone-app
npm install
```

OpenCV must be below version 5, because version 5 does not include the Haar cascade files used here.

Create `secrets.toml` in the project folder. Never commit this file.

```toml
APP_PASSWORD = "choose-a-teacher-password"
ENROLL_PASSWORD = "choose-an-enrollment-password"
```

## Running

Start the dashboard from the project folder:

```
python dashboard.py
```

Open http://127.0.0.1:5000 and sign in.

For the fingerprint app, turn on the laptop's Mobile Hotspot, then run in a second Command Prompt:

```
cd phone-app
set REACT_NATIVE_PACKAGER_HOSTNAME=192.168.137.1
npx expo start --offline
```

Connect the phone to the hotspot and scan the Expo code with Expo Go. The code only opens the app.

## Usage

### Face attendance

1. **Enroll Student:** enter a name and capture photos. The model trains automatically.
2. **Mark Attendance:** click **Start live scan**.

Command-line alternative:

```
python register.py "Student Name"
python train.py
python scan.py
```

### Fingerprint attendance

1. On **Mark Attendance**, create a phone login (Student ID, name, password) once for each student.
2. Enter the Student ID and click **Enable fingerprint**.
3. In the app, keep the server as `192.168.137.1:5000`, log in and tap **Use fingerprint**.

## Project structure

| File | Purpose |
| --- | --- |
| `dashboard.py` | Flask web dashboard |
| `core.py` | Camera, face detection, recognition, attendance log |
| `scan.py` | Live face scanning |
| `register.py` | Command-line enrollment |
| `train.py` | Model training |
| `fingerprint.py` | Fingerprint fallback API |
| `config.py` | Settings |
| `phone-app/` | Expo (React Native) app |

## Limitations

- The server trusts the app's report that the fingerprint passed. A modified app could fake it.
- The phone accepts any fingerprint saved on it, so the teacher must check who is present.
- Phone traffic is plain HTTP. This project is for demonstration, not production use.
- A photo might fool the face recognition, as there is no liveness check.
- Windows Mobile Hotspot allows 8 devices at a time.

## Privacy

Face photos, trained models, attendance records, logs and passwords are personal or secret data. Keep them out of the repository.
