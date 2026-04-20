from ultralytics import YOLO
import cv2
import os
from pathlib import Path


def show_cats_in_folder(images_folder, confidence_threshold=0.5):
    """
    Detect cats in all images inside a folder and show bounding boxes.
    Does NOT save any labels.
    """
    print("Loading YOLOv8s model...")
    model = YOLO("yolov8s.pt")

    coco_cat_class_id = 15  # COCO class ID for cat

    # Supported image extensions
    supported_ext = [".jpg", ".jpeg", ".png", ".bmp"]
    images = [img for img in os.listdir(images_folder)
              if img.lower().endswith(tuple(supported_ext))]

    print(f"Found {len(images)} images.")

    for img_name in images:
        img_path = os.path.join(images_folder, img_name)
        print(f"Processing: {img_name}")

        img = cv2.imread(img_path)
        if img is None:
            print(f"Skipping invalid image: {img_name}")
            continue

        results = model(img, conf=confidence_threshold, verbose=False)

        # Draw bounding boxes
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls)
                conf = float(box.conf)

                if class_id == coco_cat_class_id:
                    x1, y1, x2, y2 = map(int, box.xyxy.cpu().numpy().flatten())

                    # Draw rectangle
                    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Label text
                    cv2.putText(img, f"Cat {conf:.2f}",
                                (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.6, (0, 255, 0), 2)

        # Show image in window
        cv2.imshow("Detection", img)
        cv2.waitKey(0)  # Wait until you press any key
        cv2.destroyAllWindows()


# -------------- USAGE ----------------

images_folder = "/Users/pvsairamsaketh/Desktop/cnn/dataset/train/cats"

show_cats_in_folder(images_folder, confidence_threshold=0.5)
