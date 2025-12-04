import math
import torch

def MultiStepLR(param):
    milestones = param.get("milestones", [])
    gamma = param.get("gamma", [])

    milestones = sorted(milestones)

    def lr_lambda(epoch):
        count = 0
        for m in milestones:
            if epoch >= m:
                count += 1
        return gamma ** count

    return lr_lambda

def ExponentialLR(param):
    """
    Exponential Decay 스케줄러.
    param:
        - gamma: float
          lr(epoch) = lr0 * gamma^epoch
    예:
        gamma=0.95 이면 epoch마다 0.95배씩 감소
    """
    gamma = param.get("gamma", 0.95)

    def lr_lambda(epoch):
        return gamma ** epoch

    return lr_lambda


def CosineLR(param):
    """
    Cosine Decay 스케줄러 (warmup 없음).
    param:
        - max_epochs: int, 전체 학습 epoch 수
        - min_lr_ratio: float, 마지막에 도달할 최소 lr 비율
          (최소 lr = base_lr * min_lr_ratio)
    lr(epoch) = min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + cos(pi * t))
      where t = epoch / max_epochs ∈ [0, 1]
    """
    max_epochs = param.get("max_epochs", 100)
    min_lr_ratio = param.get("min_lr_ratio", 0.0)

    def lr_lambda(epoch):
        # t: 0 ~ 1
        t = min(max(epoch / max_epochs, 0.0), 1.0)
        cosine_term = 0.5 * (1.0 + math.cos(math.pi * t))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_term

    return lr_lambda


def YourLRScheduler(param):
    """
    추천 스케줄러: Warmup + Cosine Decay

    param:
        - warmup_epochs: int, warmup 기간 (선형 증가)
        - max_epochs: int, 전체 epoch 수
        - min_lr_ratio: float, 마지막에 도달할 최소 lr 비율
          (최소 lr = base_lr * min_lr_ratio)

    동작:
        1) epoch < warmup_epochs:
             lr(epoch) = base_lr * (epoch / warmup_epochs)
        2) 그 이후:
             Cosine decay로 min_lr_ratio까지 감소
    """
    warmup_epochs = param.get("warmup_epochs", 0)
    max_epochs = param.get("max_epochs", 100)
    min_lr_ratio = param.get("min_lr_ratio", 0.0)

    def lr_lambda(epoch):
        # 1) Warmup 구간: 0 ~ warmup_epochs
        if epoch < warmup_epochs and warmup_epochs > 0:
            # epoch=0 -> 0, epoch=warmup_epochs -> 1
            return float(epoch) / float(warmup_epochs)

        # 2) Cosine Decay 구간
        #   t: warmup 이후 진행 비율 0~1
        effective_epochs = max_epochs - warmup_epochs
        if effective_epochs <= 0:
            # max_epochs <= warmup_epochs 인 이상한 설정 방어용
            return 1.0

        t = (epoch - warmup_epochs) / effective_epochs
        t = min(max(t, 0.0), 1.0)  # [0, 1] 클램프

        cosine_term = 0.5 * (1.0 + math.cos(math.pi * t))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_term

    return lr_lambda


scheduler_func_dict = {
    "MultiStepLR": MultiStepLR,
    "ExponentialLR": ExponentialLR,   # 1) exponential decay
    "CosineLR": CosineLR,             # 2) cosine decay
    "YourLRScheduler": YourLRScheduler  # 3) warmup + cosine (추천)
}

def get_scheduler(name, param, optimizer):
    lr_lambda = scheduler_func_dict[name](param)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    return scheduler
