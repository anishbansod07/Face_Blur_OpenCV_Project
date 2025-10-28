import cv2

#Intiate Webcam Feed
cap=cv2.VideoCapture(0)
while True:
    ret, frame=cap.read()
    if not ret:
        break
    cv2.imshow("Webcam Feed", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
cap.release()
cv2.destroyAllWindows()


#Face Detection in Webcam
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
cap=cv2.VideoCapture(0)
while True:
    ret, frame=cap.read()
    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray, 1.1, 4)

    for (x,y,w,h) in faces:
        cv2.rectangle(frame, (x,y), (x+w,y+h), (255,0,0),2)
    cv2.imshow("Webcam Face Detection", frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break
cap.release()
cv2.destroyAllWindows()


#Blur Detected Faces in Webcam
cap=cv2.VideoCapture(0)
while True:
    ret, frame=cap.read()
    gray=cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces=face_cascade.detectMultiScale(gray, 1.1, 5)
    for(x,y,w,h) in faces:
        roi=frame[y:y+h, x:x+w]
        frame[y:y+h, x:x+w]=cv2.GaussianBlur(roi, (51,51),0)
    cv2.imshow('Webcam Blur:', frame)
    if cv2.waitKey(1) & 0xFF==ord('q'):
        break   
cap.release()
cv2.destroyAllWindows()