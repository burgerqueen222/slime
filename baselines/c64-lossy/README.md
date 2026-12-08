# 64 并发 lossy baseline

EAGLE draft 权重经过简单蒸馏得到；权重和数据未上传。完整结果见 RESULTS.md，参数见 config.json。

eval_full.py 来自本次完整重跑保留的脚本。typical 接受阈值为 0.09、alpha 为 0.3，要求 greedy 和 topk=1。

sglang-speculative/ 保存当前安装的运行时源代码，包含自适应策略和可选 typical 补丁。无损通过环境变量 EAGLE3_TYPICAL_ACCEPTANCE=0 关闭补丁；有损设为1。运行时快照不代表历史安装目录的逐字节快照。

运行需要原服务器模型、蒸馏草稿权重、数据及 /opt/slime-image 环境。run.sh 和评测器保留原服务器绝对路径，并非通用一键安装脚本。gpu-policy-src/install.py 和 install_typical.py（仅有损版）是历史修改脚本，已安装环境中不要重复运行。spider.py 为 SQL 评测依赖快照。未包含模型权重、数据、凭据、日志或样本输出。

对照限制：无损 temperature=1，有损 temperature=0；单次实验差异不能全部归因于有损接受。
