from typing import Tuple, Union

import torch
from torch import Tensor
from torch.nn import functional as F


Style = Tuple[Tensor, Tensor]
EPSILON = 1e-6


def _safe_sqrt(values: Tensor) -> Tensor:
    # 在零点取零梯度，使常量特征也能通过二阶元梯度计算。
    positive = values > 0
    safe_values = torch.where(positive, values, 1.0)
    return torch.where(positive, safe_values.sqrt(), 0.0)


def style_statistics(features: Tensor) -> Style:
    """公式 (1–2)：每个实例、每个通道的空间均值和总体标准差。"""
    means = features.mean(dim=(2, 3), keepdim=True)
    variances = (features - means).square().mean(dim=(2, 3), keepdim=True)
    return means, _safe_sqrt(variances)


def apply_style(features: Tensor, old_style: Style, current_weight: float) -> Tensor:
    """公式 (7–9)、(12–14)：混合当前和历史统计量，再进行 AdaIN。"""
    means, stds = style_statistics(features)
    old_means, old_stds = old_style
    mixed_means = current_weight * means + (1 - current_weight) * old_means
    mixed_stds = current_weight * stds + (1 - current_weight) * old_stds
    normalized = (features - means) / (stds + EPSILON)
    return normalized * mixed_stds + mixed_means


def _normalized_style(style: Style) -> Tensor:
    vector = torch.cat(style, dim=1).flatten(start_dim=1)
    norm = _safe_sqrt(vector.square().sum(dim=1, keepdim=True))
    return vector / norm.clamp_min(EPSILON)


def alignment_loss(
    source_style: Style,
    augmented_style: Style,
    similar: Union[bool, Tensor],
    margin: float = 1.0,
) -> Tensor:
    """公式 (3)：在拼接并归一化的均值和标准差向量上计算对比损失。"""
    delta = _normalized_style(source_style) - _normalized_style(augmented_style)
    squared_distance = delta.square().sum(dim=1)
    distance = _safe_sqrt(squared_distance)
    similarity = torch.as_tensor(similar, dtype=delta.dtype, device=delta.device).reshape(-1)
    similar_loss = similarity * squared_distance
    dissimilar_loss = (1 - similarity) * (margin - distance).relu().square()
    return (similar_loss + dissimilar_loss).mean()


def style_weight(source_style: Style, augmented_style: Style, sensitivity: float = 3.0) -> Tensor:
    """公式 (5–6)：用统计量的平均绝对差计算动态权重。"""
    source_means, source_stds = source_style
    augmented_means, augmented_stds = augmented_style
    mean_gap = (source_means - augmented_means).abs().mean()
    std_gap = (source_stds - augmented_stds).abs().mean()
    style_gap = torch.log1p(sensitivity * mean_gap) + torch.log1p(sensitivity * std_gap)
    return -torch.expm1(-style_gap)


def prediction_consistency(source_probs: Tensor, augmented_probs: Tensor) -> Tensor:
    """公式 (4)：先对每张图的预测差求平方 L2 范数，再在批次内平均。"""
    return (source_probs - augmented_probs).flatten(start_dim=1).square().sum(dim=1).mean()


def segmentation_probabilities(logits: Tensor) -> Tensor:
    if logits.size(1) == 1:
        return logits.sigmoid()
    return logits.softmax(dim=1)


def _foreground_targets(labels: Tensor, channels: int) -> Tensor:
    if channels == 1:
        return labels.unsqueeze(1) == 1
    return F.one_hot(labels, num_classes=channels).permute(0, 3, 1, 2)[:, 1:]


def dice_loss(probs: Tensor, labels: Tensor) -> Tensor:
    """公式 (20) 的分割项，对样本和前景类别的软 Dice 取平均。"""
    channels = probs.size(1)
    targets = _foreground_targets(labels, channels).to(dtype=probs.dtype)
    foreground_probs = probs if channels == 1 else probs[:, 1:]
    intersection = (foreground_probs * targets).sum(dim=(2, 3))
    total = foreground_probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3))
    # 沿用仓库 DiceLoss 的平滑常数。
    return 1 - ((2 * intersection + 1) / (total + 1)).mean()


def validation_dice(probs: Tensor, labels: Tensor) -> Tensor:
    """返回每个样本的前景宏平均 Dice，预测与标注均为空的类别得 1 分。"""
    channels = probs.size(1)
    prediction = (probs[:, 0] > 0.5).long() if channels == 1 else probs.argmax(dim=1)
    predicted_foreground = _foreground_targets(prediction, channels).bool()
    target_foreground = _foreground_targets(labels, channels).bool()
    intersection = (predicted_foreground & target_foreground).sum(dim=(2, 3))
    total = predicted_foreground.sum(dim=(2, 3)) + target_foreground.sum(dim=(2, 3))
    scores = 2 * intersection / total.clamp_min(1)
    return torch.where(total > 0, scores, 1.0).mean(dim=1)


def _edge_weights(segmentation: Tensor, strength: float) -> Tensor:
    # 复用 FGML-DG-TV 中对教师硬预测的水平和垂直前向差分定义。
    horizontal = segmentation[:, :, 1:] != segmentation[:, :, :-1]
    vertical = segmentation[:, 1:, :] != segmentation[:, :-1, :]
    edges = F.pad(horizontal, (0, 1)) | F.pad(vertical, (0, 0, 0, 1))
    return 1.0 + strength * edges.float()


def distillation_loss(
    student_probs: Tensor,
    teacher_probs: Tensor,
    temperature: float = 2.0,
    threshold: float = 0.7,
    edge_strength: float = 0.5,
) -> Tensor:
    """公式 (15–17)：教师到学生的置信度掩码和边界加权 Bernoulli KL。"""
    teacher_probs = teacher_probs.detach()
    if student_probs.dtype in (torch.float16, torch.bfloat16):
        student_probs = student_probs.float()
    if teacher_probs.dtype in (torch.float16, torch.bfloat16):
        teacher_probs = teacher_probs.float()

    if teacher_probs.size(1) == 1:
        confidence = teacher_probs[:, 0]
        segmentation = confidence > 0.5
    else:
        # 多类别扩展：前景和背景分别计算 Bernoulli KL，用最高类别概率筛选像素。
        confidence, segmentation = teacher_probs.max(dim=1)
    mask = confidence >= threshold
    weights = _edge_weights(segmentation, edge_strength)

    student_logits = torch.logit(student_probs, eps=EPSILON) / temperature
    teacher_logits = torch.logit(teacher_probs, eps=EPSILON) / temperature
    # 直接计算温度调整后概率的对数，避免小温度下出现 log(0)。
    positive_kl = teacher_logits.sigmoid() * (F.logsigmoid(teacher_logits) - F.logsigmoid(student_logits))
    negative_kl = (-teacher_logits).sigmoid() * (F.logsigmoid(-teacher_logits) - F.logsigmoid(-student_logits))
    pixel_kl = (positive_kl + negative_kl).mean(dim=1)
    return temperature ** 2 * (pixel_kl * mask * weights).sum() / mask.sum().clamp_min(1)
