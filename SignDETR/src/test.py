import os
import sys
from pathlib import Path

# Point Tcl/Tk to the base Python installation when running inside a uv/venv on Windows
_tcl_dir = Path(sys.base_prefix) / "tcl"
if (_tcl_dir / "tcl8.6").is_dir() and "TCL_LIBRARY" not in os.environ:
    os.environ["TCL_LIBRARY"] = str(_tcl_dir / "tcl8.6")
if (_tcl_dir / "tk8.6").is_dir() and "TK_LIBRARY" not in os.environ:
    os.environ["TK_LIBRARY"] = str(_tcl_dir / "tk8.6")

from data import DETRData, denormalize_image
from model import DETR
import torch
from torch import load
from torch.utils.data import DataLoader 
from matplotlib import pyplot as plt 
from utils.boxes import rescale_bboxes, stacker
from utils.setup import get_classes
from utils.logger import get_logger
from utils.rich_handlers import TestHandler, DetectionHandler

# Initialize loggers and handlers
logger = get_logger("test")
test_handler = TestHandler()
detection_handler = DetectionHandler()

logger.print_banner()

CLASSES = get_classes()
num_classes = len(CLASSES)
test_dataset = DETRData('data/test', train=False) 
test_dataloader = DataLoader(test_dataset, shuffle=True, batch_size=4, collate_fn=stacker, drop_last=True) 
model = DETR(num_classes=num_classes)
model.eval()
_ckpt = 'checkpoints/best_model.pt' if os.path.isfile('checkpoints/best_model.pt') else 'pretrained/9999_model.pt'
model.load_pretrained(_ckpt)

X, y = next(iter(test_dataloader))

logger.test("Running inference on test batch...")

import time
start_time = time.time()
result = model(X) 
inference_time = (time.time() - start_time) * 1000  # Convert to ms

all_probs = result['pred_logits'].softmax(-1)
no_obj_probs = all_probs[:, :, -1]
probabilities = all_probs[:, :, :-1]
max_probs, max_classes = probabilities.max(-1)
keep_mask = (max_probs > 0.80) & (no_obj_probs < 0.20)
batch_indices, query_indices = torch.where(keep_mask) 

bboxes = rescale_bboxes(result['pred_boxes'][batch_indices, query_indices,:], (224,224))
classes = max_classes[batch_indices, query_indices]
probas = max_probs[batch_indices, query_indices]

# Log inference timing
detection_handler.log_inference_time(inference_time)

# Prepare detection results for logging
detections = []
for i in range(len(classes)):
    detections.append({
        'class': get_classes()[classes[i].item()],
        'confidence': probas[i].item(),
        'bbox': bboxes[i].detach().numpy().tolist()
    })

# Log detection results
detection_handler.log_detections(detections) 

CLASSES = get_classes()

fig, ax = plt.subplots(2,2) 
axs = ax.flatten()
for idx, (img, ax) in enumerate(zip(X, axs)): 
    ax.imshow(denormalize_image(img))
    for batch_idx, box_class, box_prob, bbox in zip(batch_indices, classes, probas, bboxes): 
        if batch_idx == idx: 
            xmin, ymin, xmax, ymax = bbox.detach().numpy()
            print(xmin, ymin, xmax, ymax) 
            ax.add_patch(plt.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, fill=False, color=(0.000, 0.447, 0.741), linewidth=3))
            text = f'{CLASSES[box_class]}: {box_prob:0.2f}'
            ax.text(xmin, ymin, text, fontsize=15, bbox=dict(facecolor='yellow', alpha=0.5))

fig.tight_layout() 
plt.show()     