# Qwen3-4B GRPO 中的 BF16 随机舍入

在单张 NVIDIA A800 80GB PCIe 上，用 slime 的 Megatron 后端对 Qwen3-4B-Instruct-2507 做 GSM8K GRPO。实验比较去掉 FP32 主权重带来的显存变化，以及随机舍入对训练结果的影响。

## 实验设置

| 组别 | 权重更新 | FP32 主权重 | FP32 Adam 一阶、二阶动量 |
|---|---|---|---|
| A | Megatron 默认 AdamW | 保留 | 保留 |
| B | Triton AdamW，最近偶数舍入（RTNE） | 无 | 保留 |
| C | 同一 Triton AdamW，Philox 随机舍入（SR） | 无 | 保留 |

B/C 原地更新 Megatron 的 BF16 参数分片，在寄存器内以 FP32 计算 AdamW 更新。C 在写回前向 FP32 位表示的低 16 位加上一个均匀随机整数，再取高 16 位。随机流由种子、rank、优化器分区、step、分片序号及元素偏移确定。

三个正式运行从同一份官方初始权重出发，各跑 100 个 rollout。每个 rollout 采样 4 个 prompt，每题 2 条回答，学习率固定为 `1e-6`，训练种子为 `1234`，rollout 种子为 `42`。回答上限 512 tokens，训练 microbatch 上限 1024 tokens，启用全层激活重计算。训练端使用 unfused attention，SGLang 使用 FlashInfer。优化器 CPU offload 关闭，单卡训练与推理分时驻留。A 使用驱动 580.105.08，B/C 使用 590.48.01。

## 正式结果

| 指标 | A | B | C |
|---|---:|---:|---:|
| FP32 主权重 | 14.99 GiB | 0 | 0 |
| FP32 Adam 动量 | 29.97 GiB | 29.97 GiB | 29.97 GiB |
| 训练步峰值分配显存 | 69.17 GiB | 54.20 GiB | 54.28 GiB |
| AdamW 步耗时中位数 | 153.36 ms | 115.21 ms | 114.70 ms |
| Actor 训练耗时中位数 | 3.24 s | 3.15 s | 2.88 s |
| 端到端步耗时中位数 | 41.81 s | 35.13 s | 33.01 s |
| 正式运行耗时 | 87 分 16 秒 | 75 分 47 秒 | 72 分 10 秒 |
| GSM8K 初始准确率 | 89.99% | 89.99% | 89.92% |
| GSM8K 最终准确率 | 90.37% | 89.76% | 90.90% |
| 最终答对题数（共 1,319 题） | 1,192 | 1,184 | 1,199 |

训练步峰值来自 PyTorch 分配器，耗时中位数排除了前 5 个 rollout。完整结果包含逐步 reward、KL、耗时和显存，以及训练前和第 25、50、75、100 个 rollout 后的五次全量评估。[A 组数据](results/a800-group-a) · [B 组数据](results/a800-group-b) · [C 组数据](results/a800-group-c)

C 比 A 少用 **14.89 GiB** 的训练步峰值显存，最终比同内核的 B 多答对 **15 题**。这是单种子观察。三组的在线采样轨迹可以分叉，A 与 B/C 的驱动也不同。A 组已有 68 个 rollout 的 8 条回答全对，GSM8K 的奖励区分度有限。这些数据可用于比较本次显存开销和训练表现，准确率的稳定差异仍需同环境、多种子和逐题验证。

## 冒烟与数值检查

- **无卡数值验证。** 100 万次将 FP32 的 `1.001` 随机舍入到 BF16，均值为 `1.000996750`。连续 1,000 次累加 `0.0005` 后，SR 平均值为 `1.500309`，RTNE 为 `1.000000`。原型还通过了 Triton CPU 解释器检查和 SM80 离线编译。[验证脚本与日志](results/cpu-verification)
- **A800 验证。** A/B/C 均完成 2 个端到端冒烟 rollout。B/C 的 Triton 内核分别通过 GPU 小更新测试，运行时核对了零 FP32 主权重和 FP32 动量。[A 组冒烟数据](results/a800-smoke-a) · [B 组冒烟数据](results/a800-smoke-b) · [C 组冒烟数据](results/a800-smoke-c)
- **本地测试。** BF16 AdamW 与原有 StatelessAdam 的测试合跑为 11 项通过，2 项 CUDA 用例在无卡 Mac 上跳过。GPU 确认来自上述 A800 检查。

## 复现

使用与 slime 配套的 Megatron 和 CUDA 环境，提供官方 Qwen3-4B-Instruct-2507 权重，以及包含 `messages` 和 `label` 字段的 GSM8K `train.parquet`、`test.parquet`。原实验数据来自 `zhuzilin/gsm8k`。为每个组别和阶段使用独立输出目录。

```bash
export MEGATRON_ROOT=/path/to/Megatron-LM
export MODEL_DIR=/path/to/Qwen3-4B-Instruct-2507
export DATA_DIR=/path/to/gsm8k

# 将 baseline 换成 smoke 可运行 2 个 rollout。
RUN_DIR=/path/to/run-a BF16_ADAM_ROUNDING= bash examples/bf16_sr/run_baseline.sh baseline > a.log 2>&1
RUN_DIR=/path/to/run-b BF16_ADAM_ROUNDING=nearest bash examples/bf16_sr/run_baseline.sh baseline > b.log 2>&1
RUN_DIR=/path/to/run-c BF16_ADAM_ROUNDING=stochastic bash examples/bf16_sr/run_baseline.sh baseline > c.log 2>&1
python examples/bf16_sr/collect_metrics.py c.log /path/to/run-c/metrics --rollouts 100
```
