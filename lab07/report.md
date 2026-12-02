# Lab 7: Compression: pruning and distillation

## 1. Goal

Evaluate model efficiency across accuracy, parameter count, on-disk size, and median inference latency on Fashion-MNIST using a ~1M-parameter baseline CNN (`OversizedFashionCNN`), magnitude pruning (unstructured global, unstructured per-layer, and structured L2 filter pruning), and knowledge distillation into a ~100k-parameter student CNN (`StudentCNN`), organized around data, model, compute, and energy efficiency.

## 2. Method

* **Baseline Model:** Trained `OversizedFashionCNN` (~1.02M parameters) on normalized `1x28x28` Fashion-MNIST images, recording test accuracy, parameter count, serialized `.pt` file size, and median latency (1 warmup pass followed by 100 single-sample runs and 10 batch runs).
* **Magnitude Pruning:** Ranked weights by magnitude and evaluated unstructured global and per-layer pruning at target sparsities `[0, 0.25, 0.5, 0.75, 0.9, 0.95]`, plus structured L2 filter pruning (`dim=0`) on convolutional layers at `[10%, 25%, 50%]`, fine-tuning for 3 epochs with masks fixed and plotting accuracy against sparsity (`pruning_accuracy_vs_sparsity.png`).
* **Sparsity Size & Latency Benchmark:** Measured median single-sample (`n=100`) and batch (`n=10`) latencies and compared dense `.pt` sizes against PyTorch COO and CSR sparse `.pt` representations.
* **Knowledge Distillation:** Trained `StudentCNN` (~102k parameters) for 5 epochs both standalone and distilled from the baseline teacher using $\mathcal{L} = \alpha \cdot \text{CE}(y_s, y) + (1 - \alpha) T^2 \cdot \text{KL}(\text{softmax}(z_s / T) \,\|\, \text{softmax}(z_t / T))$ with $T = 4$ and $\alpha = 0.5$, comparing accuracy, model size, and median latency.

## 3. Results Table and plot

### A. Baseline CNN performance

[baseline_cnn_metrics.json](results/baseline_cnn_metrics.json) 

### B. Pruning accuracy vs sparsity
![Pruning accuracy vs sparsity](results/pruning_accuracy_vs_sparsity.png)
[pruning_results.json](results/pruning_results.json)

### C. Sparsity latency size

[sparsity_latency_size.json](results/sparsity_latency_size.json)

### D. Distillation

[distillation_comparison.json](results/distillation_comparison.json)

### E. Efficiency Pillars
| Pillar | Role in the lab |
| :--- | :--- |
| **Data** | Soft teacher logits ($T=4, \alpha=0.5$) pass richer class similarity signal per sample than hard labels alone. |
| **Model** | Distillation and structured filter pruning cut parameters and `.pt` size by ~10×; unstructured masks need high sparsity. |
| **Compute** | Compact dense layers and removed filters cut FLOPs directly, whereas zeroed weights on dense CPU kernels still execute full loops. |
| **Energy** | Smaller dense models reduce memory reads and cache misses, saving data-movement energy more reliably than sparse masks. |

## 4. Three Conclusions

1. **Dense vs. Sparse Disk Size & CPU Latency Comparison:**
    * **On-Disk Size:** Dense `.pt` files store raw `float32` values regardless of zeros. Sparse COO stores `int64` coordinates per dimension alongside each nonzero value, making COO files larger than dense files until sparsity exceeds roughly 80–90%. Sparse CSR compresses row pointers so only column indices are stored per nonzero, breaking even with dense storage earlier (around 65–70% sparsity on 2D `Linear` weights).
    * **Why Unstructured Sparsity Rarely Speeds Up Dense CPU Kernels:**
        * Zero-masked weights stay in dense layouts, so standard BLAS/oneDNN kernels still execute `0.0 * activation` multiply-accumulate operations.
        * Scattered zeros break contiguous SIMD vectorization (AVX2/AVX-512) and waste 64-byte CPU cache-line fetches unless full cache lines are zero.
        * Sparse matrix multiplication (SpMM) adds index reads and indirect memory lookups that often outweigh saved FLOPs on CPUs unless sparsity is very high (roughly >85–95%) or weights are removed structurally.
2. **Distilling into a compact student gives the cleanest efficiency win:** Moving from ~1M parameters (~3.88 MB) to ~100k parameters (~0.39 MB) with $T=4, \alpha=0.5$ permanently reduces storage, memory traffic, and inference latency while transferring inter-class knowledge from the teacher that hard labels alone miss.
3. **Efficiency gains must be matched to hardware and data movement:** Both model size and runtime efficiency depend on reducing actual memory transfers and keeping dense compute contiguous, making compact or structurally slimmed models far more practical on standard hardware than masked sparse tensors.