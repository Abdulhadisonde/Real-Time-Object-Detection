import cv2
import numpy as np
from gtts import gTTS

import os

# Load YOLO model
net = cv2.dnn.readNet("C:\project 001\project (2)\project\project\yolov7.weights", 
                      "C:\project 001\project (2)\project\project\yolov7.cfg")

layer_names = net.getLayerNames()
out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# Load COCO class labels
with open("C:\project 001\project (2)\project\project\coco.names", "r") as f:
    classes = f.read().strip().split("\n")

# User choice input
try:
    a = int(input("Make a choice:\n 1: Scan Image\n 2: Scan Video\n 3: WebCam\n"))
except ValueError:
    print("Invalid input. Please enter a number (1, 2, or 3).")
    exit()

detected_labels = set()

# Function to resize frame keeping aspect ratio
def resize_frame(frame, width=800):
    h, w = frame.shape[:2]
    aspect_ratio = h / w
    new_height = int(width * aspect_ratio)
    return cv2.resize(frame, (width, new_height))

# Handle different choices
if a == 1:
    img_path = input("Enter the full path to the image: ").strip('\"\'')
    if not img_path:
        print("Error: No image path provided. Please enter a valid image file path.")
        exit()
    if not os.path.exists(img_path):
        print("Error: The specified image path does not exist.")
        exit()

    frame = cv2.imread(img_path)
    if frame is None:
        print("Error: Could not load the image. Please check the file format or path.")
        exit()

    # Process the image for object detection
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(out_layers)

    class_ids, confidences, boxes = [], [], []

    # Process YOLO output
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]

            if confidence > 0.5:
                center_x, center_y, w, h = (detection[:4] * [width, height, width, height]).astype(int)
                x, y = center_x - w // 2, center_y - h // 2
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Apply Non-Maximum Suppression
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    if len(indices) > 0:
        indices = indices.flatten()
        for i in indices:
            x, y, w, h = boxes[i]
            class_name = classes[class_ids[i]]
            label = f"{class_name}: {confidences[i]:.2f}"

            # Draw rectangle and label on the image
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            detected_labels.add(class_name)

    # Resize the frame for better display
    frame_resized = resize_frame(frame, width=1000)

    # Display the scanned image with detections
    cv2.namedWindow("Scanned Image - Object Detection", cv2.WINDOW_NORMAL)
    cv2.imshow("Scanned Image - Object Detection", frame_resized)
    print("Press 'q' to close the window.")

    while True:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

elif a == 2:
    video_path = input("Enter the full path to the video: ").strip('\"\'')
    if not video_path:
        print("Error: No video path provided. Please enter a valid video file path.")
        exit()
    if not os.path.exists(video_path):
        print("Error: The specified video path does not exist.")
        exit()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("Error: Could not open video file. Please check the path.")
        exit()

elif a == 3:
    cap = cv2.VideoCapture(0)  # Default webcam
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        exit()

else:
    print("Invalid choice. Please enter 1, 2, or 3.")
    exit()

# For video or webcam processing
if a in [2, 3]:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to capture frame or video ended.")
            break

        height, width = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        outs = net.forward(out_layers)

        class_ids, confidences, boxes = [], [], []
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > 0.5:
                    center_x, center_y, w, h = (detection[:4] * [width, height, width, height]).astype(int)
                    x, y = center_x - w // 2, center_y - h // 2
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)

        indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        if len(indices) > 0:
            indices = indices.flatten()
            for i in indices:
                x, y, w, h = boxes[i]
                class_name = classes[class_ids[i]]
                label = f"{class_name}: {confidences[i]:.2f}"

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                detected_labels.add(class_name)

        # Resize the frame to fit the screen
        frame_resized = resize_frame(frame, width=1000)

        cv2.namedWindow("Real-Time Object Detection", cv2.WINDOW_NORMAL)
        cv2.imshow("Real-Time Object Detection", frame_resized)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# Convert detected labels to speech
if detected_labels:
    label_list = list(detected_labels)
    sentence = f"I found a {label_list[0]}." if len(label_list) == 1 else \
               "I found " + ", ".join(f"a {label}" for label in label_list[:-1]) + f", and a {label_list[-1]}."
    print(sentence)
    tts = gTTS(sentence)
    tts.save("detected_objects.mp3")
    