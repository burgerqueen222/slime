# 64 并发无损投机解码 baseline

## 实验来源

服务器实验目录：`/root/autodl-tmp/slime-work/runs/hardware-aware-gpu-load-full-c64-continuous`。
结果依据已读取的 summary.json、config.json 和 samples.jsonl；代码归档说明见 README.md。

## 评测设置

- 数据集：Spider dev，1034 题；使用 SQL 执行结果判定正确性。
- 目标模型：Qwen3-4B-Instruct-2507。
- 草稿模型：eagle3-sql-20261207-135930/epoch_2_step_10771。
- 该 EAGLE draft 模型权重经过简单蒸馏得到，具体蒸馏数据、损失和训练配置以训练记录为准。
- EAGLE3；64 个最大在途生成请求；80 个轨迹 worker；连续提交。
- 初始 speculative_num_steps=3、topk=1、num_draft_tokens=4；启用 GPU 负载自适应，候选步数 0/1/3/5。
- context_length=4096；max_new_tokens=256；max_turns=4；top_p=1；random_seed=42。
- FlashInfer；关闭 CUDA Graph；mem_fraction_static=0.6。
- 耗时不含模型加载与预热，包含 SQL 工具处理。

## 接受设置

- 使用原无损投机接受方案，temperature=1。
- 无损指投机接受算法保持目标采样分布，不保证每次随机采样输出相同。

## 完整结果

| 指标 | 值 |
|---|---:|
| 完成题数 | 1034/1034 |
| SQL 执行正确数 | 706 |
| SQL 执行正确率 | 68.2785% |
| 输出 token | 83524 |
| 总耗时 | 45.4979 秒 |
| 输出吞吐 | 1835.7757 token/s |
| 题目吞吐 | 22.7263 题/s |
| 在途生成峰值 | 64 |
| 平均在途生成 | 58.6192 |
| 单轮生成平均延迟 | 1.3214 秒 |
| 单轮生成 P95 | 2.6682 秒 |
| 接受草稿 token | 50448 |
| 提议草稿 token | 101781 |
| 验证次数 | 33927 |
| 草稿接受率 | 49.5652% |
| 每次验证平均输出 | 2.4619 token |

## 比较限制

有损 baseline 使用 temperature=0，本实验使用 temperature=1；两者不是仅改变接受规则的受控对照。当前各一次完整运行，不能据此单独归因于有损接受。
