import warnings

warnings.filterwarnings('ignore')
from ultralytics import YOLO
import cv2
import numpy as np
import os
import argparse


def run_inference(args):
    # Initialize model
    model = YOLO(args.model)

    # Automatically create necessary directories
    paths = [args.save_path, args.overlay_path, args.masked_img_path, args.inpainteds_overlay_path]
    for p in paths:
        if not os.path.exists(p):
            os.makedirs(p)
            print(f"Directory created: {p}")

    # Perform inference
    results = model(
        args.source,
        imgsz=args.imgsz,
        conf=args.conf,
        iou=args.iou,
        classes=args.classes,
        augment=args.augment,
        max_det=args.max_det
    )

    for result in results:
        file_name, file_ext = os.path.splitext(os.path.basename(result.path))

        # 1. Generate and save mask image
        output_file = os.path.join(args.save_path, f'{file_name}_mask000.png')
        boxes = result.boxes
        orig_shape = result.orig_shape
        xyxy = boxes.xyxy.cpu().numpy()

        mask = np.zeros(orig_shape, dtype=np.uint8)
        for box in xyxy:
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(mask, (x1, y1), (x2, y2), color=255, thickness=-1)

        cv2.imwrite(output_file, mask)
        print(f"Mask saved to: {output_file}")

        # 2. Overlay mask on original image
        img = cv2.imread(result.path)
        overlay_color = (255, 255, 255)  # White
        overlay_alpha = 0.9

        mask_color = np.zeros_like(img)
        mask_color[:, :] = overlay_color
        mask_bool = mask.astype(bool)
        overlay = img.copy()
        overlay[mask_bool] = cv2.addWeighted(
            img, 1 - overlay_alpha, mask_color, overlay_alpha, 0
        )[mask_bool]

        overlay_file = os.path.join(args.overlay_path, f'{file_name}_mask000.png')
        cv2.imwrite(overlay_file, overlay)
        print(f"Overlay image saved to: {overlay_file}")

        # 3. Extract original image content within mask (background black)
        mask_3ch = np.stack([mask] * 3, axis=-1)
        masked_img = np.where(mask_3ch == 255, img, 0)
        masked_img_file = os.path.join(args.masked_img_path, f'{file_name}_mask000.png')
        cv2.imwrite(masked_img_file, masked_img)
        print(f"Masked area image saved to: {masked_img_file}")

        # 4. Overlay mask on repaired (inpainted) image
        repaired_file = os.path.join(args.repaired_path, f'{file_name}{file_ext}')
        if os.path.exists(repaired_file):
            repaired_img = cv2.imread(repaired_file)
            mask_3c = cv2.merge([mask, mask, mask])
            inpaint_overlay = cv2.bitwise_and(repaired_img, mask_3c)

            inpaint_overlay_file = os.path.join(args.inpainteds_overlay_path, f'{file_name}_mask000.png')
            cv2.imwrite(inpaint_overlay_file, inpaint_overlay)
            print(f"Inpainted overlay saved to: {inpaint_overlay_file}")
        else:
            print(f"Warning: Repaired file not found: {repaired_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="YOLO11 Mask Extraction and Image Processing Tool")

    # Model and Path Arguments
    parser.add_argument('--model', type=str, default='yolo11x.pt', help='The YOLO model weights')
    parser.add_argument('--source', type=str, required=True, help='Path to input image dataset')
    parser.add_argument('--save-path', type=str, default='./output/masks', help='Path to save binary masks')

    # Inference Hyperparameters
    parser.add_argument('--imgsz', type=int, default=1024, help='Inference image size')
    parser.add_argument('--conf', type=float, default=0.85, help='Confidence threshold')
    parser.add_argument('--iou', type=float, default=1.0, help='IOU threshold')
    parser.add_argument('--classes', type=int, default=0, help='Filter by class index')
    parser.add_argument('--augment', action='store_true', help='Apply test-time augmentation')
    parser.add_argument('--max-det', type=int, default=1000, help='Maximum detections per image')

    args = parser.parse_args()
    run_inference(args)