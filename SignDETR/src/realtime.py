import cv2
import numpy as np
import os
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


class CameraStream:
    """Continuously grabs frames on a background thread and yields only new frames at up to 30 FPS."""

    def __init__(self, source, width: int = 640, height: int = 480, fps: int = 30):
        backend = cv2.CAP_DSHOW if isinstance(source, int) else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(source, backend)
        if isinstance(source, int):
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cond = threading.Condition()
        self._stop = threading.Event()
        self._ret = False
        self._frame = None
        self._frame_id = 0
        self._last_read_id = 0
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self) -> None:
        while not self._stop.is_set() and self.cap.isOpened():
            ret, frame = self.cap.read()
            with self._cond:
                if not ret:
                    self._ret = False
                    self._cond.notify_all()
                    break
                self._ret = True
                self._frame = frame
                self._frame_id += 1
                self._cond.notify_all()

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def read(self, timeout: float = 1.0):
        with self._cond:
            if not self._cond.wait_for(
                lambda: self._stop.is_set() or (self._frame_id > self._last_read_id) or (not self._ret and self._frame_id > 0),
                timeout=timeout,
            ):
                # Timeout waiting for a new frame: return latest frame if available so UI stays responsive
                if self._ret and self._frame is not None:
                    return True, self._frame
                return False, None
            if not self._ret or self._frame is None:
                return False, None
            self._last_read_id = self._frame_id
            return True, self._frame

    def release(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join(timeout=1.0)
        self.cap.release()


def _preprocess_frame(
    frame: np.ndarray,
    device: torch.device,
    mean_t: torch.Tensor,
    std_t: torch.Tensor,
    target_size: int = IMAGE_SIZE,
) -> torch.Tensor:
    """Fast OpenCV letterbox resize + GPU normalization matching training preprocessing."""
    h, w = frame.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    letterboxed = cv2.copyMakeBorder(
        resized,
        pad_y,
        target_size - new_h - pad_y,
        pad_x,
        target_size - new_w - pad_x,
        cv2.BORDER_CONSTANT,
        value=(0, 0, 0),
    )
    rgb = cv2.cvtColor(letterboxed, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).to(device=device, dtype=torch.float32, non_blocking=True)
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).div_(255.0)
    return (tensor - mean_t) / std_t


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


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_cuda = device.type == "cuda"
mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1)
std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1)

CLASSES = get_classes() 
COLORS = get_colors() 
model = DETR(num_classes=len(CLASSES))
_ckpt = 'checkpoints/best_model.pt' if os.path.isfile('checkpoints/best_model.pt') else 'pretrained/9999_model.pt'
model.load_pretrained(_ckpt)
model.to(device).eval()

# Warm up GPU kernels before live loop
with torch.inference_mode():
    _dummy = torch.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), device=device)
    if use_cuda:
        with torch.amp.autocast("cuda"):
            model(_dummy)
    else:
        model(_dummy)

logger.realtime(f"Starting camera capture on {torch.cuda.get_device_name(0) if use_cuda else 'CPU'}...")
url = "http://10.185.237.222:81/stream"  # Replace with your camera URL or device index
cap = CameraStream(url, width=640, height=480, fps=30)
speech_worker = SpeechWorker(gap_seconds=SPEECH_GAP_SECONDS)

# Initialize performance tracking
frame_count = 0
fps_start_time = time.time()
current_fps = 0.0

while cap.isOpened(): 
    ret, frame = cap.read()
    if not ret:
        logger.error("Failed to read frame from camera")
        break

    # Keep display & processing at 640x480 if an external stream sends higher resolution
    if frame.shape[1] > 640 or frame.shape[0] > 480:
        frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)
    else:
        frame = frame.copy()
        
    # Time the inference
    inference_start = time.time()
    input_tensor = _preprocess_frame(frame, device, mean_t, std_t, IMAGE_SIZE)
    with torch.inference_mode():
        if use_cuda:
            with torch.amp.autocast("cuda"):
                result = model(input_tensor)
        else:
            result = model(input_tensor)
    inference_time = (time.time() - inference_start) * 1000  # Convert to ms

    pred_logits = result['pred_logits'].float().cpu()
    pred_boxes = result['pred_boxes'].float().cpu()
    all_probs = pred_logits.softmax(-1)
    no_obj_probs = all_probs[:, :, -1]
    probabilities = all_probs[:, :, :-1]
    max_probs, max_classes = probabilities.max(-1)
    keep_mask = (max_probs > 0.90) & (no_obj_probs < 0.10)

    batch_indices, query_indices = torch.where(keep_mask) 

    frame_h, frame_w = frame.shape[:2]
    bboxes = rescale_bboxes(pred_boxes[batch_indices, query_indices,:], (IMAGE_SIZE, IMAGE_SIZE))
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
        current_fps = 30 / max(elapsed_time, 1e-6)
        
        # Log detection results and performance
        if detections:
            detection_handler.log_detections(detections, frame_id=frame_count)
        detection_handler.log_inference_time(inference_time, current_fps)
        
        # Reset FPS counter
        fps_start_time = time.time()

    cv2.imshow('Frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'): 
        logger.realtime("Stopping real-time detection...")
        break

speech_worker.stop()
cap.release() 
cv2.destroyAllWindows() 
