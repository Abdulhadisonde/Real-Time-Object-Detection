import cv2
import numpy as np
from gtts import gTTS
from playsound import playsound


# Load YOLO model
net = cv2.dnn.readNet("C:\project 001\project (2)\project\project\yolov7.weights", 
                       "C:\project 001\project (2)\project\project\yolov7.cfg")

layer_names = net.getLayerNames()
out_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]

# Load COCO class labels
with open("C:\project 001\project (2)\project\project\coco.names", "r") as f:
    classes = f.read().strip().split("\n")

# Open webcam/video stream
cap = cv2.VideoCapture(1)
detected_labels = set()  # Using a set to avoid duplicates

if not cap.isOpened():
    print("Error: Could not open video stream")
    exit()

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture frame")
        break
    
    height, width = frame.shape[:2]

    # Prepare image for YOLO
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

            if confidence > 0.5:  # Confidence threshold
                center_x, center_y, w, h = (detection[:4] * [width, height, width, height]).astype(int)
                x, y = center_x - w // 2, center_y - h // 2
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)

    # Apply Non-Maximum Suppression (NMS)
    indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

    if len(indices) > 0:  # Check if there are valid detections
        indices = indices.flatten()
        for i in indices:
            x, y, w, h = boxes[i]
            class_name = classes[class_ids[i]]
            label = f"{class_name}: {confidences[i]:.2f}"
            
            # Draw rectangle and label on the frame
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Add the detected class to the set
            detected_labels.add(class_name)

    # Display output
    cv2.imshow("Real-Time Object Detection", frame)

    # Exit on 'q' key press
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Build a sentence for detected objects
if detected_labels:
    label_list = list(detected_labels)
    if len(label_list) == 1:
        sentence = f"I found a {label_list[0]}."
    else:
        sentence = "I found " + ", ".join(f"a {label}" for label in label_list[:-1]) + f", and a {label_list[-1]}."
    print(sentence)

    # Convert the sentence to speech
    tts = gTTS(sentence)
    tts.save("detected_objects.mp3")
    playsound("detected_objects.mp3")

cap.release()
cv2.destroyAllWindows()
