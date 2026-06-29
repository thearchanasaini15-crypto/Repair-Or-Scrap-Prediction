from vehicle_detector import is_vehicle

image = "test.jpg"

if is_vehicle(image):
    print("✅ Vehicle Detected")
else:
    print("❌ No Vehicle Found")