"""Evaluate one-to-one localization at a fixed confidence on the clean holdout."""
import json
import os
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory

from train_caltech import ROOT, VARIANTS

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/course_yolo/settings"))
os.environ.setdefault("YOLO_OFFLINE", "true")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionValidator
from ultralytics.utils.metrics import DetMetrics, box_iou

CONFIDENCE = 0.25
MIN_IOU = 0.50


def match(overlap):
    """Single class. Rows are targets, columns are predictions by descending score."""
    used = set()
    for column in overlap.T:
        available = [(float(v), i) for i, v in enumerate(column) if i not in used]
        if not available:
            break
        value, index = max(available)
        if value >= MIN_IOU:
            used.add(index)
            yield value


class Localization(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.pairs = []
        self.targets = self.detections = self.frames = 0

    def _process_batch(self, preds, batch):
        scores = preds["conf"]
        order = scores.argsort(descending=True)
        boxes = preds["bboxes"][order[scores[order] >= CONFIDENCE]]
        labels = batch["bboxes"]
        self.frames += 1
        self.targets += len(labels)
        self.detections += len(boxes)
        if len(boxes) and len(labels):
            self.pairs.extend(match(box_iou(labels, boxes).cpu().numpy()))
        return super()._process_batch(preds, batch)

    def get_stats(self):
        # Compute each camera's AP from its own ranked detections before stats are cleared.
        test = ROOT / "artifacts/study_data_3000_v2/photos/test.coco.json"
        cameras = {Path(x["file_name"]).stem: x["location"]
                   for x in json.loads(test.read_text())["images"]}
        names = list(self.metrics.box.image_metrics)
        assert len(names) == len(cameras) == len(self.metrics.stats["conf"])
        by_camera = {}
        for camera in sorted(set(cameras.values()), key=int):
            ids = [i for i, name in enumerate(names) if cameras[Path(name).stem] == camera]
            local = DetMetrics(names=self.metrics.names)
            local.stats = {k: [v[i] for i in ids] for k, v in self.metrics.stats.items()}
            local.process()
            by_camera[camera] = {"frames": len(ids), "map50_95": float(local.box.map)}
        result = super().get_stats()
        n = len(self.pairs)
        self.metrics.localization = {
            "cameras": by_camera, "frames": self.frames, "targets": self.targets, "predictions": self.detections,
            "tp": n, "fp": self.detections - n, "fn": self.targets - n,
            "mean_iou_tp": mean(self.pairs) if n else None,
            "median_iou_tp": median(self.pairs) if n else None,
            "matches_at_075": sum(x >= 0.75 for x in self.pairs),
        }
        return result


def main():
    torch.set_num_threads(2)
    base = ROOT / "artifacts/caltech_training/study3000_v2"
    runs = {}
    (ROOT / ".cache").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / ".cache") as tmp:
        for key in VARIANTS:
            path = base / "runs/holdout" / key
            config = json.loads((path / "run.json").read_text())
            model = YOLO(path / "weights/best.pt")
            metrics = model.val(
                data=str(base / "datasets/holdout" / (key + ".yaml")),
                split="test", device="cpu", workers=0, batch=config["batch"],
                imgsz=config["image_size"], validator=Localization,
                project=tmp, name=key, plots=False, verbose=False,
            )
            stats = metrics.localization
            if (stats["frames"], stats["targets"]) != (500, 261):
                raise ValueError("Unexpected test set")
            if abs(metrics.box.map - config["clean"]["map50_95"]) > 1e-6:
                raise ValueError(f"Holdout mAP mismatch for {key}")
            runs[key] = stats
    report = dict(version=2, split="test", confidence=CONFIDENCE, min_iou=MIN_IOU, variants=runs)
    (ROOT / "results/detection_iou_v2.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
