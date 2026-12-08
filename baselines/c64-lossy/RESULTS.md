# 64 并发有损投机解码 baseline

## 实验来源

服务器实验目录：`/root/autodl-tmp/slime-work/runs/hardware-aware-gpu-load-full-c64-continuous-t0-typical-rerun-20261208-125516`。
2026-12-08 从头重跑，1034 个唯一题目索引全部覆盖；日志 DONE，退出码 0。旧的未完成实验不作为本 baseline。
结果依据已读取的 summary.json、config.json、samples.jsonl 和 exit.code；代码归档说明见 README.md。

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

- temperature=0，typical 有损接受。
- EAGLE3_TYPICAL_ACCEPTANCE=1。
- posterior_threshold=0.09，posterior_alpha=0.3。
- 上述阈值来自实验配置记录；已核对安装脚本与运行环境中的 eagle_utils.py；阈值在实现中固定。

## 完整结果

| 指标 | 值 |
|---|---:|
| 完成题数 | 1034/1034 |
| SQL 执行正确数 | 689 |
| SQL 执行正确率 | 66.6344% |
| 输出 token | 82033 |
| 总耗时 | 45.2998 秒 |
| 输出吞吐 | 1810.8898 token/s |
| 题目吞吐 | 22.8257 题/s |
| 在途生成峰值 | 64 |
| 平均在途生成 | 56.1579 |
| 单轮生成平均延迟 | 1.2616 秒 |
| 单轮生成 P50 | 1.1629 秒 |
| 单轮生成 P95 | 2.5106 秒 |
| 单轮生成最大延迟 | 8.0636 秒 |
| 接受草稿 token | 51238 |
| 提议草稿 token | 95637 |
| 验证次数 | 31879 |
| 草稿接受率 | 53.5755% |
| 每次验证平均输出 | 2.5733 token |

## 对照结论与限制

相较原 64 并发无损结果，本次少正确 17 题，准确率低 1.6441 个百分点；输出吞吐低约 1.36%，单轮生成 P95 低约 5.90%。没有复现旧实验约 35 分钟的异常请求。

无损对照 temperature=1，本实验 temperature=0；不是仅改变接受规则的受控对照。不能将差异全部归因于有损接受，各一次运行也不足以判断统计显著性。
