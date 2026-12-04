import cv2
import queue
import threading
from django import http
import torch
from torch import load
from torchvision.ops import nms
import pythoncom
import win32com.client
from model import DETR
import albumentations as A
from utils.boxes import rescale_bboxes
from utils.setup import get_classes, get_colors
from utils.logger import get_logger
from utils.rich_handlers import DetectionHandler, create_detection_live_display
import sys
import time 


SPEECH_GAP_SECONDS = 2.5
SPOKEN_LABELS = {
    "hello": "Hello",
    "help": "Help",
    "bathroom": "Bathroom",
    "pain": "Pain",
    "name": "Name",
    "fine": "Fine",
    "lost": "Lost",
    "thankyou": "Thank you",
}


class SpeechWorker:
    """Speaks predicted sign labels one by one on a background thread with a gap between utterances."""

    def __init__(self, gap_seconds: float = SPEECH_GAP_SECONDS):
        self.gap_seconds = gap_seconds
        self._queue: queue.Queue[str] = queue.Queue(maxsize=1)
        self._busy = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def enqueue(self, label: str) -> None:
        if self._busy.is_set() or self._stop.is_set():
            return
        spoken = SPOKEN_LABELS.get(label, label)
        try:
            self._busy.set()
            self._queue.put_nowait(spoken)
        except queue.Full:
            self._busy.clear()

    def _run(self) -> None:
        pythoncom.CoInitialize()
        voice = None
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            while not self._stop.is_set():
                try:
                    text = self._queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    voice.Speak(text)
                    self._stop.wait(self.gap_seconds)
                finally:
                    self._queue.task_done()
                    self._busy.clear()
        except Exception as e:
            logger.error(f"Speech engine error: {e}")
        finally:
            if voice is not None:
                del voice
            pythoncom.CoUninitialize()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)


# Initialize logger and handlers
logger = get_logger("realtime")
detection_handler = DetectionHandler()

logger.print_banner()
logger.realtime("Initializing real-time sign language detection...")

from data import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD

transforms = A.Compose(
        [   
            A.LongestMaxSize(max_size=IMAGE_SIZE),
            A.PadIfNeeded(min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=0, fill=0),
            A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            A.ToTensorV2()
        ]
    )


def _unletterbox_bboxes(bboxes: torch.Tensor, frame_w: int, frame_h: int, target_size: int = IMAGE_SIZE) -> torch.Tensor:
    """Map xyxy boxes from letterboxed target_size x target_size space back to original frame_w x frame_h."""
    if len(bboxes) == 0:
        return bboxes
    scale = target_size / max(frame_w, frame_h)
    new_w = int(round(frame_w * scale))
    new_h = int(round(frame_h * scale))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    out = bboxes.clone()
    out[:, [0, 2]] = ((out[:, [0, 2]] - pad_x) / scale).clamp(0, frame_w)
    out[:, [1, 3]] = ((out[:, [1, 3]] - pad_y) / scale).clamp(0, frame_h)
    return out

CLASSES = get_classes() 
COLORS = get_colors() 
model = DETR(num_classes=len(CLASSES))
model.eval()
model.load_pretrained('pretrained/6999_model.pt')

logger.realtime("Starting camera capture...")
url = "http://10.126.113.222:81/stream"  # Replace with your camera URL or device index
cap = cv2.VideoCapture(0)
speech_worker = SpeechWorker(gap_seconds=SPEECH_GAP_SECONDS)

# Initialize performance tracking
frame_count = 0
fps_start_time = time.time()

while cap.isOpened(): 
    ret, frame = cap.read()
    if not ret:
        logger.error("Failed to read frame from camera")
        break
        
    # Time the inference
    inference_start = time.time()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    transformed = transforms(image=rgb_frame)
    with torch.no_grad():
        result = model(torch.unsqueeze(transformed['image'], dim=0))
    inference_time = (time.time() - inference_start) * 1000  # Convert to ms

    probabilities = result['pred_logits'].softmax(-1)[:,:,:-1] 
    max_probs, max_classes = probabilities.max(-1)
    keep_mask = max_probs > 0.95

    batch_indices, query_indices = torch.where(keep_mask) 

    frame_h, frame_w = frame.shape[:2]
    bboxes = rescale_bboxes(result['pred_boxes'][batch_indices, query_indices,:], (IMAGE_SIZE, IMAGE_SIZE))
    bboxes = _unletterbox_bboxes(bboxes, frame_w, frame_h, IMAGE_SIZE)
    classes = max_classes[batch_indices, query_indices]
    probas = max_probs[batch_indices, query_indices]

    if len(bboxes) > 0:
        keep_nms = nms(bboxes, probas, iou_threshold=0.5)
        bboxes = bboxes[keep_nms]
        classes = classes[keep_nms]
        probas = probas[keep_nms]

    # Prepare detection results for logging
    detections = []
    for bclass, bprob, bbox in zip(classes, probas, bboxes): 
        bclass_idx = int(bclass.item())
        bprob_val = float(bprob.item())
        x1,y1,x2,y2 = bbox.detach().numpy()
        
        detections.append({
            'class': CLASSES[bclass_idx],
            'confidence': bprob_val,
            'bbox': [float(x1), float(y1), float(x2), float(y2)]
        })
        
        # Draw bounding boxes on frame
        frame = cv2.rectangle(frame, (int(x1),int(y1)), (int(x2),int(y2)), COLORS[bclass_idx], 4)
        frame_text = f"{CLASSES[bclass_idx]} - {round(bprob_val,4)}"
        label_y = max(int(y1), 40)
        frame = cv2.rectangle(frame, (int(x1), label_y - 40), (int(x1) + 420, label_y), COLORS[bclass_idx], -1)
        frame = cv2.putText(frame, frame_text, (int(x1) + 5, label_y - 10), cv2.FONT_HERSHEY_DUPLEX, 1, (255,255,255), 2, cv2.LINE_AA)

    if detections:
        top_detection = max(detections, key=lambda d: d['confidence'])
        speech_worker.enqueue(top_detection['class'])

    # Calculate FPS
    frame_count += 1
    if frame_count % 30 == 0:  # Log every 30 frames
        elapsed_time = time.time() - fps_start_time
        fps = 30 / elapsed_time
        
        # Log detection results and performance
        if detections:
            detection_handler.log_detections(detections, frame_id=frame_count)
        detection_handler.log_inference_time(inference_time, fps)
        
        # Reset FPS counter
        fps_start_time = time.time()

    cv2.imshow('Frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): 
        logger.realtime("Stopping real-time detection...")
        break

speech_worker.stop()
cap.release() 
cv2.destroyAllWindows() 
