import tensorflow as tf
import cv2
import numpy as np

# Load the model
model_dir = 'C:/Users/ARFAT/Downloads/faster_rcnn_resnet50_v1_640x640_coco17_tpu-8/faster_rcnn_resnet50_v1_640x640_coco17_tpu-8/saved_model'  # Replace with your model directory
model = tf.saved_model.load(model_dir)

def load_image(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Image not found or unable to load.")
    image = cv2.resize(image, (300, 300))  # Resize to the expected input size (adjust as needed)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    input_tensor = tf.convert_to_tensor(image)
    input_tensor = input_tensor[tf.newaxis, ...]  # Add batch dimension
    return input_tensor

def run_inference_for_single_image(model, image):
    output_dict = model(image)
    print("Raw Output Dictionary:", output_dict)  # Print the raw output for debugging
    output_dict = {key: value[0, :].numpy() for key, value in output_dict.items()}
    return output_dict

def visualize_detections(image, output_dict):
    num_detections = int(output_dict['num_detections'])
    detection_boxes = output_dict['detection_boxes'][:num_detections]
    detection_scores = output_dict['detection_scores'][:num_detections]
    detection_classes = output_dict['detection_classes'][:num_detections]

    for i in range(num_detections):
        if detection_scores[i] > 0.5:  # Confidence threshold
            box = detection_boxes[i]
            (ymin, xmin, ymax, xmax) = box
            (left, right, top, bottom) = (xmin * image.shape[1], xmax * image.shape[1],
                                          ymin * image.shape[0], ymax * image.shape[0])
            cv2.rectangle(image, (int(left), int(top)), (int(right), int(bottom)), (255, 0, 0), 2)
    
    cv2.imshow('Object Detection', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Main execution
image_path = 'C:/Users/ARFAT/OneDrive/Desktop/project/img/Google-Maps-Street-View-Times-Square-5197819-c12cb91362e84562af65537027aadc88.jpg'  # Replace with your image path
try:
    input_tensor = load_image(image_path)
    print("Input Tensor Shape:", input_tensor.shape)  # Debugging statement
    output_dict = run_inference_for_single_image(model, input_tensor)
    print("Output Dictionary Keys:", output_dict.keys())  # Debugging statement
    visualize_detections(cv2.cvtColor(input_tensor[0].numpy(), cv2.COLOR_RGB2BGR), output_dict)
except Exception as e:
    print("An error occurred:", e)