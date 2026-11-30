# Lab 6: Training pipelines and project proposal

## 1. Goal
The goal of this lab was to restructure training into a reproducible YAML-driven pipeline, use MLflow and PyTorch profiling to record experiments and identify bottlenecks, analyze worker count, batch size, throughput, memory, optimizer, and scheduler trade-offs, resume interrupted training and prepare a feasible individual project proposal

## 2. Method
* **Configuration**:
  * All scripts read settings from `lab/config.yaml`
* **Training and Experiments**: 
  * **Baseline Training (`train.py`)**: Trains `FashionCNN`, saves checkpoints, logs parameters, summary metrics, and artifacts to MLflow, and creates `lab/results/run_summary.json`.
  * **Stage Profiling (`profile_epoch.py`)**: Profiles one epoch using `torch.profiler` and `record_function` across data_loading, forward_pass, backward_pass, and optimizer_step and plots to `results/`.
  * **Worker Benchmark (`num_workers_benchmark.py`)**: Sweeps `num_workers` across `[0, 1, 2, 4, 8]`, measures median epoch times and stage shares, identifies the primary bottleneck per worker setting, and saves `results/num_workers_sweep.json` and `results/num_workers_bottleneck.png`.
  * **Batch-size study (`batch_size_study.py`)**: Compares batch sizes 32, 64, 128, 256, 512, records throughput, peak memory, final accuracy after 5 epochs and saves `results/batch_size_study.png`
  * **Optimizer and LR Scheduler Study (`learning_rates_study.py`)**: Compares `SGD + Momentum` (`lr=0.01`, `momentum=0.9`) and `Adam` (`lr=0.001`) paired with `StepLR`, `CosineAnnealingLR`, and `ReduceLROnPlateau` over a `10`-epoch budget, recording validation accuracy, learning-rate trajectories, and 5-repeat median epoch times, and saves `lab/results/lr_optimizer_study.png`.
  * **Gradient Accumulation (`grad_accum_study.py`)**: Compares a true batch size of `256` against micro-batch size `64` with `accum_steps = 4` and plots to `lab/results/grad_accum_study.png`.
  * **Checkpoint Resume (`resume_study.py`)**: Compares uninterrupted training against interrupting at epoch `3`, saving model/optimizer/epoch state, resuming through epoch `6`, and plotting to `lab/results/resume_checkpoint_study.png`.

## 3. Results Table and plot

### A. Epoch Profiler
![Epoch Profiler](results/epoch_profile_shares.png)

### B. Worker Bottleneck
![Worker Bottleneck](results/num_workers_bottleneck.png)

### C. Batch-size study
![Batch-size study](results/batch_size_study.png)

### D. Optimizer and LR Scheduler Study
![Optimizer and LR Scheduler Study](results/lr_optimizer_study.png)

### E. Gradient Accumulation
![Gradient Accumulation](results/grad_accum_study.png)

### F. Checkpoint Resume
![Checkpoint Resume](results/resume_checkpoint_study.png)

## 4. Three Conclusions
1. **Balanced num_workers**: As we can see in the plot B, median epoch time was the best durng `num_workers = 2`, which tells us that having too many workers can be as bad as not having enough of them. Although `0` workers will be the worst almost all the time.
2. **Emulating batch sizes works really nice**: We can see on the plot E that emulated batch size 256 gave slightly better test accuracy than a standart 256 one, and it's loss is also quite the same. Basically emulating big batch sizes is not a bad idea at all.
3. **Saving optimizer and model state together keeps resumed training smooth**: As we can see in the plot F, reloading both `model_state` and `optimizer_state` at epoch `3` lets training pick up from epoch `4` without a big jump or reset in the accuracy, although after the fourth epoch accuracy does change a little bit, compared to an uninteruppted one.