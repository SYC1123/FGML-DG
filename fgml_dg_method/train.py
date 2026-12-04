import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.func import functional_call
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from .data import DomainDataset
from .model import UNet
from .objectives import (
    alignment_loss,
    dice_loss,
    distillation_loss,
    prediction_consistency,
    style_weight,
    validation_dice,
)


@dataclass(frozen=True)
class MethodConfig:
    inner_lr: float = 0.01
    meta_lr: float = 0.005
    fdrt_lr: float = 0.01
    recall_alpha: float = 0.5
    weak_zeta: float = 0.75
    strong_zeta: float = 0.25
    margin: float = 1.0
    sensitivity: float = 3.0
    kd_weight: float = 0.3
    auxiliary_weight: float = 0.1
    temperature: float = 2.0
    confidence: float = 0.7
    edge_strength: float = 0.5
    ema_decay: float = 0.99
    lr_decay: float = 0.5
    lr_decay_every: int = 20


class EpisodeDataset(Dataset):
    def __init__(self, domains, support_domain, batch_size, generator):
        self.source = domains[0]
        self.support = domains[support_domain]
        self.query = domains[min(support_domain + 1, len(domains) - 1)]
        self.query_indices = torch.randperm(len(self.query), generator=generator).tolist()
        # 查询样本和源域样本一一配对，支持样本使用错开的排列。
        shift = min(batch_size, len(self.query_indices) // 2)
        self.support_indices = self.query_indices[shift:] + self.query_indices[:shift]

    def __len__(self):
        return len(self.query_indices)

    def __getitem__(self, index):
        paired_index = self.query_indices[index]
        source_image, source_label = self.source[paired_index]
        query_image, query_label = self.query[paired_index]
        if not torch.equal(source_label, query_label):
            case_id = self.source.case_ids[paired_index]
            raise ValueError(f"样本 {case_id} 的源域与查询域掩码不一致")
        return self.support[self.support_indices[index]], (query_image, query_label), source_image


def sample_style(statistics, batch_size, device, generator):
    mean, std = statistics
    indices = torch.randint(mean.size(0), (batch_size,), generator=generator)
    return mean[indices].to(device), std[indices].to(device)


@torch.no_grad()
def update_teacher(teacher, student, decay):
    for teacher_parameter, student_parameter in zip(teacher.parameters(), student.parameters()):
        teacher_parameter.lerp_(student_parameter, 1.0 - decay)
    for teacher_buffer, student_buffer in zip(teacher.buffers(), student.buffers()):
        teacher_buffer.copy_(student_buffer)


def meta_step(model, teacher, optimizer, batch, previous_style, similar, config, generator):
    device = next(model.parameters()).device
    (support, support_labels), (query, query_labels), source = batch
    support, support_labels = support.to(device), support_labels.to(device)
    query, query_labels, source = query.to(device), query_labels.to(device), source.to(device)

    recalled_style = None
    if previous_style is not None:
        recalled_style = sample_style(previous_style, len(support), device, generator)
    statistics, (support_probs,) = model(support, recalled_style, (config.recall_alpha,))
    support_loss = dice_loss(support_probs, support_labels)
    bank_entry = tuple(value.detach().cpu() for value in statistics)

    # 算法 1，内循环更新全部可训练参数，保留二阶梯度。
    parameters = dict(model.named_parameters())
    gradients = torch.autograd.grad(support_loss, tuple(parameters.values()), create_graph=True)
    fast_parameters = {
        name: parameter - config.inner_lr * gradient
        for (name, parameter), gradient in zip(parameters.items(), gradients)
    }
    # 查询前向使用任务内的 BN 缓冲区，避免改写模型的全局状态。
    buffers = {name: buffer.clone() for name, buffer in model.named_buffers()}
    fast_state = (fast_parameters, buffers)

    # 算法 2，首域从当前源域支持集启动风格库。
    sil_bank = bank_entry if previous_style is None else previous_style
    query_style = sample_style(sil_bank, len(query), device, generator)
    views = (config.weak_zeta, config.strong_zeta)
    with torch.no_grad():
        _, (teacher_weak, teacher_strong) = teacher(query, query_style, views)
    query_stats, (query_probs, student_weak, student_strong) = functional_call(
        model, fast_state, (query, query_style, (1.0, *views))
    )
    source_stats, (source_probs,) = functional_call(model, fast_state, (source,))
    kd_args = (config.temperature, config.confidence, config.edge_strength)
    kd = distillation_loss(student_weak, teacher_strong, *kd_args)
    kd = kd + distillation_loss(student_strong, teacher_weak, *kd_args)

    # 式 (3)–(6) 和 (19)–(20)，源域和查询域按切片配对。
    align = alignment_loss(source_stats, query_stats, similar, config.margin)
    consistency = prediction_consistency(source_probs, query_probs)
    weight = style_weight(source_stats, query_stats, config.sensitivity).detach()
    segmentation = dice_loss(query_probs, query_labels)
    auxiliary = (1.0 - weight) * consistency + weight * align + config.kd_weight * kd
    total = config.auxiliary_weight * auxiliary + (1.0 - config.auxiliary_weight) * segmentation

    optimizer.zero_grad(set_to_none=True)
    total.backward()
    optimizer.step()
    update_teacher(teacher, model, config.ema_decay)
    metrics = torch.stack((total, segmentation, align, consistency, kd, weight)).detach()
    return metrics, bank_entry


def meta_epoch(model, teacher, optimizer, domains, batch_size, similar_domains, config, generator):
    model.train()
    previous_style = None
    metrics_sum = torch.zeros(6, device=next(model.parameters()).device)
    sample_count = 0
    for domain_id in range(len(domains)):
        query_domain = min(domain_id + 1, len(domains) - 1)
        episodes = EpisodeDataset(domains, domain_id, batch_size, generator)
        loader = DataLoader(episodes, batch_size=batch_size)
        means, stds = [], []
        for batch in loader:
            metrics, (mean, std) = meta_step(
                model, teacher, optimizer, batch, previous_style,
                query_domain in similar_domains, config, generator,
            )
            # 当前域原始支持统计在查询阶段写回，供下一个域调用。
            means.append(mean)
            stds.append(std)
            metrics_sum += metrics * len(mean)
            sample_count += len(mean)
        previous_style = torch.cat(means), torch.cat(stds)
    return (metrics_sum / sample_count).tolist()


@torch.inference_mode()
def domain_scores(model, domains, batch_size):
    model.eval()
    device = next(model.parameters()).device
    scores = []
    for dataset in domains:
        total = torch.zeros((), device=device)
        for images, labels in DataLoader(dataset, batch_size=batch_size):
            _, (probs,) = model(images.to(device))
            total += validation_dice(probs, labels.to(device)).sum()
        scores.append((total / len(dataset)).item())
    return torch.tensor(scores)


def feedback_rates(scores):
    # 式 (18)，用极限值处理 Dice 恰为 0 的域。
    safe_scores = scores.clamp_min(torch.finfo(scores.dtype).tiny)
    return torch.where(scores == 0, 1.0, -torch.expm1(torch.log10(safe_scores)))


def feedback_epoch(model, teacher, optimizer, domains, rates, batch_size, config, generator):
    # 算法 3，按本域样本数乘以反馈率，无放回采样。
    combined = ConcatDataset(domains)
    indices, counts = [], []
    offset = 0
    for domain, rate in zip(domains, rates.tolist()):
        expected_count = len(domain) * rate
        count = int(expected_count)
        count += int(torch.rand((), generator=generator).item() < expected_count - count)
        indices.extend((torch.randperm(len(domain), generator=generator)[:count] + offset).tolist())
        counts.append(count)
        offset += len(domain)
    if not indices:
        return counts

    model.train()
    device = next(model.parameters()).device
    loader = DataLoader(
        Subset(combined, indices), batch_size=batch_size, shuffle=True, generator=generator,
    )
    for images, labels in loader:
        _, (probs,) = model(images.to(device))
        loss = dice_loss(probs, labels.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        update_teacher(teacher, model, config.ema_decay)
    return counts


def load_domains(path, args):
    datasets = [
        DomainDataset(
            path, domain_id, args.augmented_domains, augment_from_source=args.augment_from_source,
            seed=args.seed, image_size=args.image_size, num_classes=args.num_classes,
        )
        for domain_id in range(args.augmented_domains + 1)
    ]
    if any(dataset.case_ids != datasets[0].case_ids for dataset in datasets[1:]):
        raise ValueError(f"{path} 中各域必须包含相同的样本")
    return datasets


def set_learning_rates(optimizer, rate, epoch, config):
    effective_rate = rate * config.lr_decay ** (epoch // config.lr_decay_every)
    for group in optimizer.param_groups:
        group["lr"] = effective_rate


def main():
    parser = argparse.ArgumentParser(description="按 FGML-DG 论文训练单源域分割模型")
    parser.add_argument("--train-dir", type=Path, required=True, help="源训练集目录")
    parser.add_argument("--val-dir", type=Path, help="同一源域的划分验证集目录，用于 FDRT")
    parser.add_argument("--augment-from-source", action="store_true", help="从单一源域在线生成 Bézier 风格")
    parser.add_argument("--output", type=Path, default=Path("outdir/fgml_dg_method/final_model.pth"))
    parser.add_argument("--meta-epochs", type=int, default=200)
    parser.add_argument("--fdrt-epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-classes", type=int, default=1, help="1 表示二分类；多类时包含背景")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--augmented-domains", type=int, default=5)
    parser.add_argument("--similar-domains", type=int, nargs="*", default=None)
    parser.add_argument("--auxiliary-weight", type=float, default=MethodConfig.auxiliary_weight)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.fdrt_epochs < 0 or args.meta_epochs < 1:
        parser.error("要求 fdrt-epochs 非负，且 meta-epochs 至少为 1")
    if args.fdrt_epochs and args.val_dir is None:
        parser.error("启用 FDRT 时需要 --val-dir")
    if min(args.batch_size, args.num_classes, args.width, args.augmented_domains) < 1:
        parser.error("批大小、类别数、网络宽度和增强域数必须为正整数")
    if args.image_size < 32:
        parser.error("--image-size 至少为 32")
    if args.seed < 0:
        parser.error("--seed 必须为非负整数")
    if not 0.0 <= args.auxiliary_weight <= 1.0:
        parser.error("--auxiliary-weight 必须在 [0,1] 内")
    similar_domains = args.similar_domains
    if similar_domains is None:
        similar_domains = range(1, min(2, args.augmented_domains) + 1)
    if any(domain < 1 or domain > args.augmented_domains for domain in similar_domains):
        parser.error("--similar-domains 必须是有效的增强域编号")

    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    config = MethodConfig(auxiliary_weight=args.auxiliary_weight)
    model = UNet(width=args.width, num_classes=args.num_classes).to(args.device)
    teacher = deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.meta_lr)
    train_domains = load_domains(args.train_dir, args)
    val_domains = load_domains(args.val_dir, args) if args.fdrt_epochs else None

    feedback_steps = 0
    for epoch in range(args.meta_epochs):
        set_learning_rates(optimizer, config.meta_lr, epoch, config)
        total, dice, align, cons, kd, weight = meta_epoch(
            model, teacher, optimizer, train_domains, args.batch_size, similar_domains, config, generator,
        )
        print(f"元学习 {epoch + 1}/{args.meta_epochs}  "
              f"总损失 {total:.4f}  Dice 损失 {dice:.4f}  "
              f"对齐 {align:.4f}  一致性 {cons:.4f}  蒸馏 {kd:.4f}  风格权重 {weight:.4f}",
              flush=True)
        # 默认均匀交替 200 轮元学习和 100 轮反馈重训练。
        while feedback_steps < (epoch + 1) * args.fdrt_epochs // args.meta_epochs:
            scores = domain_scores(model, val_domains, args.batch_size)
            rates = feedback_rates(scores)
            set_learning_rates(optimizer, config.fdrt_lr, feedback_steps, config)
            counts = feedback_epoch(
                model, teacher, optimizer, train_domains, rates, args.batch_size, config, generator,
            )
            feedback_steps += 1
            print(f"FDRT {feedback_steps}/{args.fdrt_epochs}  "
                  f"各域验证 Dice {scores.tolist()}  各域采样量 {counts}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "width": args.width,
        "num_classes": args.num_classes,
        "image_size": args.image_size,
        "input_pre_normalized": not args.augment_from_source,
    }, args.output)
    print(f"模型已保存至 {args.output.resolve()}")


if __name__ == "__main__":
    main()
