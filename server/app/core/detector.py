"""YOLOv8n wrapper. Used ONLY from the inference thread."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np

from app.config import model_path
from app.core.protocol import COCO_IDS
from app.models.schemas import Settings

log = logging.getLogger("da.detector")

COCO_NAMES = {v: k for k, v in COCO_IDS.items()}


@dataclass(slots=True)
class Detection:
    """One object found in a picture: class, confidence, box (0..1) and, for some, distance, light colour or sign label."""
    cls: str
    conf: float
    box: tuple[float, float, float, float]  # normalised x1, y1, x2, y2
    state: str | None = None  # traffic lights: colour found by app.core.lights
    label: str | None = None  # road signs: what the sign says, e.g. "Speed limit 40"
    distance_m: float | None = None  # set for flat things (potholes, speed breakers)


def wanted_classes(settings: Settings) -> list[str]:
    """The YOLO classes to look for, from the rows switched on in Detection and alerts."""
    out: list[str] = []
    if settings.alerts.get("people") is None or settings.alerts["people"].detect:
        out.append("person")
    if settings.alerts.get("vehicles") is None or settings.alerts["vehicles"].detect:
        out.append("car")
        if settings.include_other_vehicles:
            out += ["bus", "truck", "motorcycle", "bicycle"]
    lights = settings.alerts.get("traffic_lights")
    if lights is not None and lights.detect:
        out.append("traffic light")
    signs = settings.alerts.get("traffic_signs")
    if signs is not None and signs.detect:
        out.append("stop sign")
    return out


class Detector:
    """YOLOv8n (COCO) plus our own road objects model on the GPU; used only by the inference thread."""
    def __init__(self, settings: Settings) -> None:
        """Load the models on the GPU (or CPU) and warm them up."""
        import torch
        from ultralytics import YOLO

        self.settings = settings
        device = settings.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            log.warning("CUDA not available, falling back to CPU (slow). Install torch 2.14.0+cu126.")
            device = "cpu"
        self.device = device
        self.gpu_name = torch.cuda.get_device_name(0) if device.startswith("cuda") else "cpu"
        self.model = YOLO(str(model_path(settings.model)))
        self.last_infer_ms = 0.0
        log.info("loaded %s on %s (%s)", settings.model, device, self.gpu_name)

    def warmup(self, n: int = 3) -> None:
        """Run the model a few times on a black picture so the first real picture is not slow."""
        img = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(n):
            self.predict([img])

    def predict(self, images: list[np.ndarray], classes: list[str] | None = None) -> list[list[Detection]]:
        """Run one batched call. Returns detections per image (normalised boxes)."""
        if not images:
            return []
        s = self.settings
        class_ids = [COCO_IDS[c] for c in (classes if classes is not None else wanted_classes(s))]
        t0 = time.perf_counter()
        results = self.model.predict(
            images,
            imgsz=s.imgsz,
            conf=min(s.conf, s.track_low_conf),
            iou=s.iou,
            classes=class_ids,
            device=self.device,  # no half=...: ultralytics 8.4 warns on every call (KAAM 4); False is its default
            verbose=False,
        )
        self.last_infer_ms = (time.perf_counter() - t0) * 1000 / len(images)
        out: list[list[Detection]] = []
        for r in results:
            dets: list[Detection] = []
            b = r.boxes
            if b is not None and len(b):
                xyxyn = b.xyxyn.cpu().numpy()
                cls = b.cls.cpu().numpy().astype(int)
                conf = b.conf.cpu().numpy()
                for (x1, y1, x2, y2), c, p in zip(xyxyn, cls, conf):
                    name = COCO_NAMES.get(int(c))
                    if name is None:
                        continue
                    dets.append(Detection(name, float(p), (float(x1), float(y1), float(x2), float(y2))))
            out.append(dets)
        return out

    # ---------------- our own model: potholes, speed breakers, road signs ----------------
    def load_extra(self) -> bool:
        """Load server/weights/road_objects.pt if it has been trained. False if it is missing."""
        from app.config import WEIGHTS_DIR
        from ultralytics import YOLO

        path = WEIGHTS_DIR / EXTRA_WEIGHTS
        if not path.exists():
            self.extra = None
            return False
        self.extra = YOLO(str(path))
        log.info("loaded our road objects model (%d classes)", len(self.extra.names))
        return True

    def predict_extra(self, images: list[np.ndarray]) -> list[list[Detection]]:
        """Potholes, speed breakers and road signs from our own model, as our classes."""
        from app.core.protocol import group_of
        from app.core.road_objects import map_class

        if getattr(self, "extra", None) is None or not images:
            return [[] for _ in images]
        s = self.settings
        results = self.extra.predict(images, imgsz=s.imgsz, conf=min(s.conf, s.track_low_conf), iou=s.iou,
                                     device=self.device, verbose=False)
        out: list[list[Detection]] = []
        for r in results:
            dets: list[Detection] = []
            b = r.boxes
            if b is not None and len(b):
                for (x1, y1, x2, y2), c, p in zip(b.xyxyn.cpu().numpy(), b.cls.cpu().numpy().astype(int), b.conf.cpu().numpy()):
                    mapped = map_class(str(r.names[int(c)]))
                    if mapped is None:
                        continue
                    cls, label = mapped
                    alert = s.alerts.get(group_of(cls))
                    if alert is not None and not alert.detect:
                        continue
                    dets.append(Detection(cls, float(p), (float(x1), float(y1), float(x2), float(y2)), label=label))
            out.append(dets)
        return out


EXTRA_WEIGHTS = "road_objects.pt"
