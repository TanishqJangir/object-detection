from ultralytics import YOLO
import cv2
import cvzone
import math
from sort import *

# cap = cv2.VideoCapture(0)#for one webcame = 0, for multiple = 1
# cap.set(3, 1280)
# cap.set(4, 720)

cap = cv2.VideoCapture("HighwayCars.mp4")

model = YOLO('../Yolo Weights/yolov8l.pt')

classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush","glasses"
              ]


mask = cv2.imread("HighwayCars_mask.png")

limits = [400,297,673,297]

#Tracking
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)



while True:
    success, img = cap.read()
    imgRegion = cv2.bitwise_and(img,mask);
    result = model(imgRegion, stream=True)# it will be more efficient / it will use generators
    detections = np.empty((0,5))
    for r in result:
        boxes = r.boxes
        for box in boxes:
            #Normal Bounding Box
            x1,y1,x2,y2 = box.xyxy[0]
            x1,y1,x2,y2 = int(x1), int(y1), int(x2), int(y2) # the cv2 will accept the integer value while drawing bboxes
            # cv2.rectangle(img,(x1,y1), (x2,y2),(255,0,255),2)


            #Fancy Bounding Box
            w,h = x2-x1, y2-y1
            # bbox = int(x1), int(y1), int(w), int(h)

            #To give the confidence value at the top left corner of the bounding Box.
            conf = math.ceil((box.conf[0]*100))/100  #calculation of the confidence value

            #Class Name
            cls = int(box.cls[0])#gives float value
            presentClass = classNames[cls]


            if (presentClass == "car" or presentClass == "truck" or presentClass == "bus" or presentClass == "person" or presentClass == "bike" or presentClass == "person") and conf>0.5:
                # cvzone.putTextRect(img, f"{classNames[cls]} {conf}", (max(0,x1),max(35,y1-10)),
                #                    scale=0.8, thickness=1,offset=3)#We took max so that the confidence value does not go out fo the screen.
                cvzone.cornerRect(img,(x1,y1,w,h),l=10,t=2)#it works on xywh //by default the l is 30 //
                                                                 # click on cornerRect with holding control key to change color of bbox
                                                                 # only apply rectangle it it satisfies the condition.
                currentArray = np.array([x1,y1,x2,y2,conf])
                detections = np.vstack((detections,currentArray))






    trackerResult = tracker.update(detections)
    cv2.line(img,(limits[0],limits[1]),(limits[2],limits[3]),(0,0,255),5)


    for result in trackerResult:

        x1,y2,x2,y2,id = result
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        print(result)
        w, h = x2 - x1, y2 - y1
        cvzone.cornerRect(img, (x1, y1, w, h), l=10, t=2)
        cvzone.putTextRect(img, f"{classNames[cls]} {id}", (max(0, x1), max(35, y1 - 10)),
                           scale=0.8, thickness=1, offset=3)

        cx,cy = x1+w//2, y1+h//2
        cv2.circle(img,(cx,cy),5,(255,0,255),cv2.FILLED)



    cv2.imshow("Image", img)
    # cv2.imshow("Image Region",imgRegion)
    cv2.waitKey(0)
