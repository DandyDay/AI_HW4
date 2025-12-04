from model import LeNet5
from util import get_config, plot_result
from train import train_model
exp_dict = {
    # ----------------------------------------------------
    # 1) 기존 baseline 예시 (MultiStepLR)
    # ----------------------------------------------------
    "baseline": {
        "Scheduler": "MultiStepLR",
        "Learning_rate": 0.1,
        "Scheduler_param": {
            "gamma": 0.1,
            "milestones": [15, 25]
        }
    },

    # ----------------------------------------------------
    # 2) Exponential Decay
    #   lr(epoch) = lr0 * gamma^epoch
    # ----------------------------------------------------
    "exp_decay": {
        "Scheduler": "ExponentialLR",
        "Learning_rate": 0.1,
        "Scheduler_param": {
            "gamma": 0.95      # epoch 마다 0.95배씩 감소
        }
    },

    # ----------------------------------------------------
    # 3) Cosine Decay
    #   Cosine schedule only (no warmup)
    # ----------------------------------------------------
    "cosine_decay": {
        "Scheduler": "CosineLR",
        "Learning_rate": 0.1,
        "Scheduler_param": {
            "max_epochs": 50,   # 전체 epoch 수
            "min_lr_ratio": 0.01  # min_lr = 0.1 * 0.01 = 0.001
        }
    },

    # ----------------------------------------------------
    # 4) My Recommended Scheduler (Warmup + Cosine)
    #    - 더 안정적인 학습
    # ----------------------------------------------------
    "warmup_cosine": {
        "Scheduler": "YourLRScheduler",
        "Learning_rate": 0.1,
        "Scheduler_param": {
            "warmup_epochs": 5,
            "max_epochs": 50,
            "min_lr_ratio": 0.05  # min_lr = 0.1 * 0.05 = 0.005
        }
    }
}

def main():
    exp_result_dict = {}
    
    for exp_name, exp_config in exp_dict.items():
        config = get_config(exp_config)
        model = LeNet5()
        
        history = train_model(model, config)
        exp_result_dict[exp_name] = history
    plot_result(exp_result_dict)
    
if __name__ == "__main__":
    main()