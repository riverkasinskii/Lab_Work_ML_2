import os
from stages import (
    stage1_search_architecture,
    stage2_search_scheduler,
    stage3_hyperopt_search,
    stage4_final_training
)
from plotting import plot_history


def main():
        
    arch = stage1_search_architecture()
        
    best_scheduler_name, _ = stage2_search_scheduler(arch)
        
    best_cfg = stage3_hyperopt_search()
        
    best_cfg["scheduler"] = best_scheduler_name
        
    model, history = stage4_final_training(best_cfg)
        
    os.makedirs("saved_models", exist_ok=True)
    model_path = os.path.join("saved_models", "best_fcnn_notmnist.h5")
    model.save(model_path)
    print(f"\nМодель сохранена в {model_path}")
        
    plot_history(history)      

if __name__ == "__main__":
    main()
