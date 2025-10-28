#Load image and print its dimensions
import cv2
from tkinter import Tk
from tkinter.filedialog import askopenfilename


#----Select Image File----
Tk().withdraw()
image_path=askopenfilename(
    title="Select an Image File",
    filetypes=[("Image Diles", "*.png;*.jpg;*.jpeg;*.bmp;*.tiff")]
)
if not image_path:
    print("No file selected. Exiting...")
    exit()
print("Selected file:", image_path)


#----Load Haar Cascade Classifier Model for Face Detection----
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


#----Read and Resize Image----
img=cv2.imread(image_path)
if img is None:
    print("Error loading image. Exiting...")
    exit()
resized=cv2.resize(img,(800,500))
cv2.imshow("Resized Image", resized)
cv2.waitKey(0)
cv2.destroyAllWindows()


#----Convert image to grayscale----
gray=cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
cv2.imshow("Grayscale", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()


#----Detect Multiple Faces----
faces=face_cascade.detectMultiScale(gray, scaleFactor=1.07, minNeighbors=5, minSize=(40,40))
print("Faces Detected: ", len(faces))
for(x,y,w,h) in faces:
    cv2.rectangle(resized, (x,y), (x+w, y+h), (0,255,0),2)

cv2.imshow("Faces Detected", resized)
cv2.waitKey(0)
cv2.destroyAllWindows()


#----Blur detected faces----
for(x,y,w,h) in faces:
    roi=resized[y:y+h, x:x+w]
    blurred=cv2.GaussianBlur(roi, (51,51), 0)
    resized[y:y+h, x:x+w]=blurred

cv2.imshow("Blurred Faces", resized)
cv2.waitKey(0)
cv2.destroyAllWindows()