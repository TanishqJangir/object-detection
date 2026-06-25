from ultralytics import YOLO
import cv2

#The eighth version of the YOLO object detection model series is used.
model = YOLO('../Yolo Weights/yolov8l.pt')#
result = model("image1.jpg", show = True) # Runs the object detection model on the image file image1.jpg.
                # The result object contains the detected objects and their bounding boxes.

screen_width = 1366
screen_height = 768

img = result[0].plot()#This method draws bounding boxes and labels on the image based on the detection results.
img_resize = cv2.resize(img, (screen_width, screen_height))  #function is used to resize the
                                                                   # image to the specified dimensions

cv2.imshow("Result",img_resize) #function is used to display the resized image in a window
cv2.waitKey(0) #Waits indefinitely for a key press before closing the image window.
                # The function argument 0 means it will wait forever until a key is pressed.