import cv2
from tkinter import Tk
from tkinter.filedialog import askopenfilename

#----Select Video File----
Tk().withdraw()
video_path=askopenfilename(
    title="Select a Video File",
    filetypes=[("Video Files", "*mp4;*.avi;*.mov;*.mkv;*.wmv")]
)
if not video_path:
    print("No file selected. Exiting...")
    exit()


#----Load Haar Cascade Classifier Model for face detection----
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


#----Read and Resize video----
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Error occured while opening video. Exiting...")
    exit()

target_size = (800, 500)
fps=cap.get(cv2.CAP_PROP_FPS)
print("Frames per second:", fps)


#----Processing on Video Frames only----
ret, frame = cap.read()
if not ret:
        print("Couldn't read video frame...")
        cap.release()
        exit()

resized = cv2.resize(frame, target_size)
cv2.imshow("Resized Frame", resized)
cv2.waitKey(0)
cv2.destroyAllWindows()

#Convert to grayscale
gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
cv2.imshow("Grayscale", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()


#Detect faces
faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
print("Faces Detected:", len(faces))

for (x, y, w, h) in faces:
    cv2.rectangle(resized, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("Faces Detected", resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



#----Processing on the whole video----
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    resized = cv2.resize(frame, target_size)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))


    #Blur detected faces
    for (x, y, w, h) in faces:
        roi = resized[y:y + h, x:x + w]
        blurred = cv2.GaussianBlur(roi, (51, 51), 0)
        resized[y:y + h, x:x + w] = blurred

    cv2.imshow("Blurred Faces", resized)

    if cv2.waitKey(30) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
