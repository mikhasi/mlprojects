# Lab 7: Quantization and export

## 1. Goal

1. Quantize and reconstruct tensors manually at multiple bit widths and measure error.
2. Apply and evaluate dynamic and static quantization with an appropriate backend.
3. Export a model to ONNX and verify numerical agreement with the original model.
4. Select a deployment variant using accuracy, latency, size, and platform constraints.

---

## 2. Method

1. **Manual Quantization (`quantize_weights.py`):**
   - Extracted a trained `nn.Linear(784, 32)` weight matrix $W$ and applied symmetric quantization ($z = 0$) across 8, 4 and 2 bits.
2. **Dynamic Quantization (`dynamic_quantization.py`):**
   - Trained an FP32 MLP (`784 -> 128 -> 10`) for $5$ epochs with Adam.
   - Converted `nn.Linear` weights to `qint8` using `torch.ao.quantization.quantize_dynamic` using backend `fbgemm`.
3. **Static Quantization (`static_quantization.py`):**
   - Wrapped the MLP with `QuantStub` and `DeQuantStub`, prepared observers with `get_default_qconfig(backend)`, and calibrated activation ranges on **$500$ randomly sampled training images** before calling `convert()`.
4. **ONNX Export (`export_onnx.py`):**
   - Exported the trained FP32 model with `torch.onnx.export` (opset 14, dynamic batch axis) to `fashion_mlp.onnx`.
   - Verified maximum absolute output difference across all 10000 test samples and benchmarked `CPUExecutionProvider`.
5. **Combined Benchmark (`quantinization_benchmark.py`):**
   - Built and evaluated seven variants from a `784 -> 256 -> 10` teacher baseline:
     - `baseline`: Full-precision FP32 teacher (`256` hidden units).
     - `pruned`: 50% global unstructured L1 pruning followed by 2 epochs of fine-tuning.
     - `distilled`: Compact student (`784 -> 64 -> 10`) trained via knowledge distillation (T = 4.0, $\alpha$ = 0.7).
     - `dynamic_quant` & `static_quant`: `int8` quantized versions of `baseline`.
     - `pruned+quant` & `distilled+quant`: Static `int8` quantization applied to the pruned and distilled models.

---

## 3. Results

### A. Quantization By hand

![calculations_1.jpg](results/calculations_1.jpg)
![calculations_2.jpg](results/calculations_2.jpg)
![calculations_3.jpg](results/calculations_3.jpg)

### B. Weight Quantization

| Bits | MSE | Granularity | Quant + Dequant Median (ms) | 1-Sample Infer Median (ms) |
| :--- | :--- | :--- | :--- | :--- |
| **8-bit (`int8`)** | 6.003800e-07 | Per-Tensor | 0.8635 | 0.0137 |
| **8-bit (`int8`)** | 3.305861e-07 | Per-Channel | 0.8294 | 0.0136 |
| **4-bit (`int4`)** | 2.083153e-04 | Per-Tensor | 0.8576 | 0.0136 |
| **4-bit (`int4`)** | 1.095606e-04 | Per-Channel | 0.8327 | 0.0136 |
| **2-bit (`int2`)** | 5.185132e-03 | Per-Tensor | 0.7306 | 0.0138 |
| **2-bit (`int2`)** | 4.091714e-03 | Per-Channel | 0.7448 | 0.0138 |

### C. Dynamic and static Quantization

| Model | Backend | Accuracy | Size (MB) | 1-Sample Infer Median (ms) | Batch 128 Infer Median (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **fp32_baseline** | fbgemm | 0.8634 | 0.3902 | 0.0963 | 0.3286 |
| **dynamic_int8** | fbgemm | 0.8638 | 0.1008 | 0.2433 | 0.5197 |
| **static_int8** | fbgemm | 0.8640 | 0.1043 | 0.1043 | 0.5131 |

### D. Benchmark

![task5_accuracy_tradeoffs](results/task5_accuracy_tradeoffs.png)

---

## 4. Three Conclusions

1. **8-bit quantization preserves accuracy while shrinking models:** Per-channel scaling helps most at lower bit-widths (4-bit and 2-bit) when weight channels have different ranges.
2. **Calibration data matters for static quantization:** Using 500 representative Fashion-MNIST training images keeps activation scales realistic without clipping.
3. **Match compression to hardware limits:** Keep larger or dynamic models on Cloud/Edge when accuracy or batch speed leads, and use compact int8 models (distilled+quant) on Mobile and TinyML where memory and power are tight.