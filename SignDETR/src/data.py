import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset 
import os 
from PIL import Image 
import albumentations as A
import numpy as np
from colorama import Fore 
from matplotlib import pyplot as plt 
from utils.boxes import rescale_bboxes, stacker
from utils.setup import get_classes
from utils.logger import get_logger
from utils.rich_handlers import DataLoaderHandler
import sys 


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224


def denormalize_image(tensor: torch.Tensor) -> np.ndarray:
    """Convert an ImageNet-normalized (C, H, W) tensor back to a [0, 1] (H, W, C) array for display."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=tensor.dtype, device=tensor.device).view(3, 1, 1)
    img = (tensor * std + mean).clamp(0.0, 1.0)
    return img.permute(1, 2, 0).detach().cpu().numpy()


def _parse_yolo_annotation(line: str):
    """Parse a YOLO bbox (5 cols) or 4-corner polygon (9 cols) line into (class_id, [cx, cy, w, h])."""
    parts = line.strip().split()
    if not parts:
        return None
    class_id = int(parts[0])
    coords = [float(v) for v in parts[1:]]
    if len(coords) == 4:
        cx, cy, w, h = coords
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs = coords[0::2]
        ys = coords[1::2]
        x_min, x_max = max(0.0, min(xs)), min(1.0, max(xs))
        y_min, y_max = max(0.0, min(ys)), min(1.0, max(ys))
        cx = (x_min + x_max) / 2.0
        cy = (y_min + y_max) / 2.0
        w = x_max - x_min
        h = y_max - y_min
    else:
        raise ValueError(f"Unsupported YOLO annotation format with {len(parts)} fields: {line!r}")

    # Clamp normalized box to [0, 1] and skip degenerate boxes
    cx = float(np.clip(cx, 0.0, 1.0))
    cy = float(np.clip(cy, 0.0, 1.0))
    w = float(np.clip(w, 0.0, 1.0))
    h = float(np.clip(h, 0.0, 1.0))
    if w <= 1e-6 or h <= 1e-6:
        return None
    return class_id, [cx, cy, w, h]


class DETRData(Dataset): 
    def __init__(self, path, train=True):
        super().__init__()
        self.path = path
        self.labels_path = os.path.join(self.path, 'labels')
        self.images_path = os.path.join(self.path, 'images')
        self.label_files = os.listdir(self.labels_path) 
        self.labels = list(filter(lambda x: x.endswith('.txt'), self.label_files))
        self.train = train
        
        # Initialize logger
        self.logger = get_logger("data_loader")
        self.data_handler = DataLoaderHandler()
        
        # Log dataset initialization
        dataset_info = {
            "Dataset Path": self.path,
            "Mode": "Training" if train else "Testing",
            "Total Samples": len(self.labels),
            "Images Path": self.images_path,
            "Labels Path": self.labels_path
        }
        self.data_handler.log_dataset_stats(dataset_info)

        # Deterministic aspect-ratio-preserving preprocessing (used for eval and fallback)
        self.base_transform = A.Compose(
            [
                A.LongestMaxSize(max_size=IMAGE_SIZE),
                A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=0, fill=0),
                A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                A.ToTensorV2(),
            ],
            bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels'], clip=True),
        )

        if self.train:
            # Mild augmentations that preserve hand shape, proportions, and visibility
            self.transform = A.Compose(
                [
                    A.LongestMaxSize(max_size=IMAGE_SIZE),
                    A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=0, fill=0),
                    A.HorizontalFlip(p=0.5),
                    A.Affine(
                        scale=(0.9, 1.1),
                        translate_percent=(-0.05, 0.05),
                        rotate=(-10, 10),
                        keep_ratio=True,
                        border_mode=0,
                        fill=0,
                        p=0.3,
                    ),
                    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.3),
                    A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                    A.ToTensorV2(),
                ],
                bbox_params=A.BboxParams(
                    format='yolo',
                    label_fields=['class_labels'],
                    min_visibility=0.7,
                    clip=True,
                ),
            )
        else:
            self.transform = self.base_transform
        
        # Log transforms information
        transform_list = [
            f"LongestMaxSize ({IMAGE_SIZE}) + PadIfNeeded ({IMAGE_SIZE}x{IMAGE_SIZE}) [aspect-ratio preserved]",
            "Horizontal Flip p=0.5 (training only)",
            "Mild Affine scale/shift/rotate p=0.3, min_visibility=0.7 (training only)",
            "Mild Color Jitter (0.15/0.15/0.15/0.05) p=0.3 (training only)",
            "Normalize (ImageNet stats)",
            "Convert to Tensor"
        ]
        self.data_handler.log_transform_info(transform_list)             

    def safe_transform(self, image, bboxes, labels, max_attempts=50):
        expect_boxes = len(bboxes) > 0
        for _ in range(max_attempts):
            try:
                transformed = self.transform(image=image, bboxes=bboxes, class_labels=labels)
                if not expect_boxes or len(transformed['bboxes']) > 0:
                    return transformed
            except Exception:
                continue

        return self.base_transform(image=image, bboxes=bboxes, class_labels=labels)

    @staticmethod
    def _erase_hand_regions(image_np: np.ndarray, bounding_boxes: np.ndarray) -> np.ndarray:
        """Create a negative (no-hand) sample by masking hand bboxes with surrounding background color."""
        out = image_np.copy()
        h, w = out.shape[:2]
        for cx, cy, bw, bh in bounding_boxes:
            pad_w, pad_h = bw * 0.08, bh * 0.08
            x1 = max(0, int((cx - bw / 2.0 - pad_w) * w))
            y1 = max(0, int((cy - bh / 2.0 - pad_h) * h))
            x2 = min(w, int((cx + bw / 2.0 + pad_w) * w))
            y2 = min(h, int((cy + bh / 2.0 + pad_h) * h))
            if x2 <= x1 or y2 <= y1:
                continue
            # Sample border pixels around the hand box to match background lighting/color
            border_pixels = []
            if y1 > 0:
                border_pixels.append(out[max(0, y1 - 8):y1, x1:x2].reshape(-1, 3))
            if y2 < h:
                border_pixels.append(out[y2:min(h, y2 + 8), x1:x2].reshape(-1, 3))
            if x1 > 0:
                border_pixels.append(out[y1:y2, max(0, x1 - 8):x1].reshape(-1, 3))
            if x2 < w:
                border_pixels.append(out[y1:y2, x2:min(w, x2 + 8)].reshape(-1, 3))
            if border_pixels:
                fill_color = np.median(np.concatenate(border_pixels, axis=0), axis=0).astype(np.uint8)
            else:
                fill_color = np.median(out.reshape(-1, 3), axis=0).astype(np.uint8)
            out[y1:y2, x1:x2] = fill_color
        return out

    def __len__(self): 
        if self.train:
            return len(self.labels) + max(1, int(0.25 * len(self.labels)))
        return len(self.labels) 

    def __getitem__(self, idx): 
        is_negative = self.train and idx >= len(self.labels)
        real_idx = idx % len(self.labels)
        self.label_path = os.path.join(self.labels_path, self.labels[real_idx]) 
        self.image_name = self.labels[real_idx].split('.')[0]
        self.image_path = os.path.join(self.images_path, f'{self.image_name}.jpg') 
        
        img = Image.open(self.image_path).convert('RGB')
        with open(self.label_path, 'r') as f: 
            annotations = f.readlines()
        class_labels = []
        bounding_boxes = []
        for line in annotations:
            parsed = _parse_yolo_annotation(line)
            if parsed is not None:
                cls_id, box = parsed
                class_labels.append(cls_id)
                bounding_boxes.append(box)
        class_labels = np.array(class_labels, dtype=int) 
        bounding_boxes = np.array(bounding_boxes, dtype=float).reshape(-1, 4)

        image_np = np.array(img)
        if is_negative and len(bounding_boxes) > 0:
            image_np = self._erase_hand_regions(image_np, bounding_boxes)
            class_labels = np.empty((0,), dtype=int)
            bounding_boxes = np.empty((0, 4), dtype=float)

        augmented = self.safe_transform(image=image_np, bboxes=bounding_boxes, labels=class_labels)
        augmented_img_tensor = augmented['image']
        augmented_bounding_boxes = np.array(augmented['bboxes'], dtype=np.float32).reshape(-1, 4)
        augmented_classes = augmented['class_labels']

        labels = torch.tensor(augmented_classes, dtype=torch.long)  
        boxes = torch.tensor(augmented_bounding_boxes, dtype=torch.float32)
        return augmented_img_tensor, {'labels': labels, 'boxes': boxes}

if __name__ == '__main__':
    dataset = DETRData('data/train', train=True) 
    dataloader = DataLoader(dataset, collate_fn=stacker, batch_size=4, drop_last=True)

    X, y = next(iter(dataloader))
    print(Fore.LIGHTCYAN_EX + str(y) + Fore.RESET) 
    CLASSES = get_classes() 
    fig, ax = plt.subplots(2,2) 
    axs = ax.flatten()
    for idx, (img, annotations, ax) in enumerate(zip(X, y, axs)): 
        ax.imshow(denormalize_image(img))
        box_classes = annotations['labels'] 
        boxes = rescale_bboxes(annotations['boxes'], (224,224))
        for box_class, bbox in zip(box_classes, boxes): 
            if box_class != len(CLASSES): 
                xmin, ymin, xmax, ymax = bbox.detach().numpy()
                print(xmin, ymin, xmax, ymax) 
                ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, color=(0.000, 0.447, 0.741), linewidth=3))
                text = f'{CLASSES[box_class]}'
                ax.text(xmin, ymin, text, fontsize=15, bbox=dict(facecolor='yellow', alpha=0.5))

    fig.tight_layout() 
    plt.show()     