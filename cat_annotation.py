from ultralytics import YOLO
import cv2
import os
from pathlib import Path

def save_yolo_label(file_path, boxes, img_width, img_height):
    """
    Save YOLO format labels to a text file.
    class x_center y_center width height
    """
    with open(file_path, "w") as f:
        for box in boxes:
            x1, y1, x2, y2, conf = box

            # Convert to YOLO normalized format
            x_center = (x1 + x2) / 2.0 / img_width
            y_center = (y1 + y2) / 2.0 / img_height
            width = (x2 - x1) / img_width
            height = (y2 - y1) / img_height

            # Always save cat as class 0
            f.write(f"0 {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")


def detect_cats_in_folder(images_folder, labels_folder, confidence_threshold=0.5):
    """
    Detect cats in all images inside a folder and save YOLO labels.
    """
    # Create label folder if not exists
    os.makedirs(labels_folder, exist_ok=True)

    print("Loading YOLOv8s model...")
    model = YOLO("yolov8s.pt")

    coco_cat_class_id = 15  # YOLO COCO cat class

    # Loop over all images in the folder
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

        height, width = img.shape[:2]

        results = model(img, conf=confidence_threshold, verbose=False)

        detected_boxes = []

        for result in results:
            for box in result.boxes:
                class_id = int(box.cls)
                conf = float(box.conf)

                if class_id == coco_cat_class_id:
                    x1, y1, x2, y2 = box.xyxy.cpu().numpy().flatten()
                    detected_boxes.append([x1, y1, x2, y2, conf])

        # Save YOLO label with same image name but .txt
        txt_name = Path(img_name).stem + ".txt"
        label_file = os.path.join(labels_folder, txt_name)

        save_yolo_label(label_file, detected_boxes, width, height)

        print(f"Saved label → {txt_name}")

    print("\n🎉 All labels generated successfully!")


# ------------------ USAGE ------------------

# Provide these two paths:
images_folder = "/Users/pvsairamsaketh/Desktop/datasets/dataset/validation/cats"
labels_folder = "/Users/pvsairamsaketh/Desktop/datasets/vallabels"

detect_cats_in_folder(images_folder, labels_folder, confidence_threshold=0.5)
