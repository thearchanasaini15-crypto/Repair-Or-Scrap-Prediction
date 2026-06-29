from ultralytics import YOLO

# Load YOLO model
model = YOLO("yolov8n.pt")

def is_vehicle(image_path):

    results = model(image_path)

    vehicle_classes = ["car", "truck", "bus", "motorcycle"]

    for result in results:
        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            if class_name in vehicle_classes:
                return True

    return False