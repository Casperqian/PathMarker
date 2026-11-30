"""Patch-level semantic inference for the PathMarker demo notebook."""

import numpy as np
import torch
import torch.nn.functional as F

from sam3.model.data_misc import FindStage
from sam3.model.geometry_encoders import Prompt
from sam3.model_builder import build_pathmarker_semantic_model


class PatchPredictor:
    def __init__(self, checkpoint, device="cuda", resolution=1008):
        self.device = torch.device(device)
        self.resolution = resolution
        self.model = build_pathmarker_semantic_model(
            checkpoint_path=str(checkpoint),
            load_from_HF=False,
            device="cpu",
            eval_mode=True,
            enable_segmentation=True,
        ).to(self.device)

    @torch.inference_mode()
    def set_image(self, image):
        self.width, self.height = image.size
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(self.device)
        tensor = F.interpolate(
            tensor, (self.resolution, self.resolution), mode="bilinear", align_corners=False
        )
        self.image_features = self.model.backbone.forward_image((tensor - 0.5) / 0.5)

    @torch.inference_mode()
    def predict(self, text, points=(), box=None):
        """Return an H×W probability map. Points are (x, y, 0/1), box is (x0, y0, x1, y1)."""
        width, height = self.width, self.height
        points = [(x / width, y / height, label) for x, y, label in points]
        boxes = []
        if box is not None:
            x0, y0, x1, y1 = box
            boxes.append((
                (x0 + x1) / (2 * width),
                (y0 + y1) / (2 * height),
                (x1 - x0) / width,
                (y1 - y0) / height,
            ))

        point_tensor = torch.as_tensor(points, dtype=torch.float32, device=self.device).reshape(1, -1, 3)
        box_tensor = torch.as_tensor(boxes, dtype=torch.float32, device=self.device).reshape(-1, 1, 4)
        point_mask = torch.zeros((1, len(points)), dtype=torch.bool, device=self.device)
        box_mask = torch.zeros((1, len(boxes)), dtype=torch.bool, device=self.device)
        box_labels = torch.ones((len(boxes), 1), dtype=torch.long, device=self.device)
        ids = torch.zeros(1, dtype=torch.long, device=self.device)

        stage = FindStage(
            img_ids=ids,
            text_ids=ids,
            input_boxes=box_tensor,
            input_boxes_mask=box_mask,
            input_boxes_label=box_labels,
            input_points=point_tensor,
            input_points_mask=point_mask,
        )
        geometry = Prompt(
            box_embeddings=box_tensor,
            box_mask=box_mask,
            box_labels=box_labels,
            point_embeddings=point_tensor[..., :2].transpose(0, 1),
            point_mask=point_mask,
            point_labels=point_tensor[..., 2].transpose(0, 1).long(),
        )
        features = dict(self.image_features)
        features.update(self.model.backbone.forward_text([text], device=self.device))
        output = self.model.forward_grounding(features, stage, None, geometry)
        logits = output["semantic_seg"].reshape(1, 1, *output["semantic_seg"].shape[-2:])
        logits = F.interpolate(logits, (height, width), mode="bilinear", align_corners=False)
        return logits[0, 0].sigmoid().cpu().numpy()
