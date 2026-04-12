
import torch
import torch.nn as nn


class IoULoss(nn.Module):
    def __init__(self, eps: float = 1e-6, reduction: str = "mean"):
        super().__init__()
        if reduction not in {"mean", "sum"}:
            raise ValueError("reduction must be either 'mean' or 'sum'")
        self.eps = eps
        self.reduction = reduction

    def forward(self, pred_boxes: torch.Tensor, target_boxes: torch.Tensor) -> torch.Tensor:
        pred_half_w = pred_boxes[:, 2] * 0.5
        pred_half_h = pred_boxes[:, 3] * 0.5
        tgt_half_w = target_boxes[:, 2] * 0.5
        tgt_half_h = target_boxes[:, 3] * 0.5

        pred_x1 = pred_boxes[:, 0] - pred_half_w
        pred_y1 = pred_boxes[:, 1] - pred_half_h
        pred_x2 = pred_boxes[:, 0] + pred_half_w
        pred_y2 = pred_boxes[:, 1] + pred_half_h

        tgt_x1 = target_boxes[:, 0] - tgt_half_w
        tgt_y1 = target_boxes[:, 1] - tgt_half_h
        tgt_x2 = target_boxes[:, 0] + tgt_half_w
        tgt_y2 = target_boxes[:, 1] + tgt_half_h

        inter_x1 = torch.maximum(pred_x1, tgt_x1)
        inter_y1 = torch.maximum(pred_y1, tgt_y1)
        inter_x2 = torch.minimum(pred_x2, tgt_x2)
        inter_y2 = torch.minimum(pred_y2, tgt_y2)

        overlap_w = (inter_x2 - inter_x1).clamp(min=0)
        overlap_h = (inter_y2 - inter_y1).clamp(min=0)
        intersection = overlap_w * overlap_h

        pred_area = pred_boxes[:, 2] * pred_boxes[:, 3]
        target_area = target_boxes[:, 2] * target_boxes[:, 3]
        union_area = pred_area + target_area - intersection + self.eps

        iou_score = intersection / union_area
        loss = 1.0 - iou_score

        return loss.mean() if self.reduction == "mean" else loss.sum()
