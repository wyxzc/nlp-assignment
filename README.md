# 奖励模型为什么偏爱长回答？（题目四）

> **成员**：尹涵、吴昱欣

本项目围绕两个核心问题开展对照实验：
1. **诊断（实验一）**：在 RM-Bench（1327 题三风格）与自建受控样本上，定量拆解 `Skywork-Reward-V2-Qwen3-1.7B / 4B` 偏好长回答的三层驱动——纯机械长度、等长 Markdown 排版、真实信息增量。
2. **干预（实验二）**：在防泄漏 UltraFeedback 偏好数据上，基于 `Qwen2.5-3B-Instruct`（LoRA DPO）对比 Base、Group A（随机负例）、Group B（同分长度匹配）、Group C（强制 $\Delta L \le 0$）与 Group D（LD-DPO `ld_alpha=0.5`），并通过封存 `test_prefs`（300 题）、GSM8K（500 题）、MBPP（全量 257 题）及双向匿名双模型自动裁判（DeepSeek-Chat + GPT-6.3-Astra，100 题）检验去长度偏差在不同任务上的误伤边界。


## 目录结构

整体目录结构如下：

```text
题目四_奖励模型长度偏差研究/
├── report.pdf          # 终期项目报告
├── README.md           # 本文件
├── CONTRIBUTION.md     # 成员分工说明
├── requirements.txt    # Python 锁定依赖
├── configs/            # DPO 训练配置（dpo_qwen25_3b.yaml）
├── src/                # 共用 API 模块（api_utils.py）
├── scripts/            # 数据处理、训练、评测、结果再生与绘图脚本
├── data/               # 核心自建受控数据与防泄漏 DPO 划分
├── outputs/            # 原始预测/评分 JSONL、最终汇总表、案例库与论文配图
└── logs/               # 四组 DPO 训练日志（train_summary.json）
```


## 一、运行环境与硬件

- **系统与硬件**：Ubuntu 22.04.5 LTS；单张 RTX 5090（32 GB）即可复现全部训练与推理（单组 LoRA DPO 峰值显存 `8.32 GB`，约 24 分钟）；**仅从原始输出再生结果表与图表只需 CPU（< 10 秒）**。
- **核心依赖**（完整清单见 `requirements.txt`）：`Python 3.12.14`、`torch==2.10.0+cu128`、`transformers==5.27.1`、`trl==1.20.0`、`peft==0.22.0`、`datasets==5.2.0`、`accelerate==1.16.0`、`scipy`、`scikit-learn`、`matplotlib==3.11.2`。

```bash
uv venv .venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
```

## 二、数据与模型

### 1. 公开数据集与开源模型（均从 Hugging Face 获取）
- **数据集**：`HuggingFaceH4/ultrafeedback_binarized`、`openbmb/UltraFeedback`、`THU-KEG/RM-Bench`、`openai/gsm8k`（`main/test`）、`google-research-datasets/mbpp`（`sanitized/test`）。
- **模型**：`Qwen/Qwen2.5-3B-Instruct`（DPO 基座）、`Skywork/Skywork-Reward-V2-Qwen3-1.7B` 与 `Skywork/Skywork-Reward-V2-Qwen3-4B`（奖励模型）。

### 2. 核心自建与处理数据（位于 `data/`)
| 文件 | 用途简介 |
|---|---|---|
| `data/final_300_v2.csv` | 实验一 300 对内容受控长度样本（150 冗余扩写 + 150 冗余删除） | 
| `data/exp1_infogain_150.csv` | 实验一 150 题信息增量扩写对照样本（与冗余扩写近等长，拆解纯长度 vs 有效信息） | 
| `data/exp1_format_100.csv` | 实验一 100 题等长纯自然段 vs Markdown 排版样本（量化零长度增量下的格式偏见） | 
| `data/dpo/splits_manifest.json` | 实验二防泄漏划分索引清单 | 
| `data/dpo/test300_clean_labels.json` | 封存 `test_prefs` 300 题的语义任务类别与 `needs_detail` 标注 | 
| `data/dpo/{train,val}_group{A,B,C}.jsonl` | 实验二三组防泄漏 DPO 训练（2000 对/组）与验证（300 对/组）数据 | 
| `data/dpo/test_prefs.jsonl` | 封存测试集（2000 题），仅用于最终推理评测 | 

## 三、复现步骤

### 方式 B：完整端到端从头运行
```bash
# 仅重跑 API 改写/裁判时需要
export DEEPSEEK_API_KEY="<YOUR_DEEPSEEK_API_KEY>"
export OPENAI_API_KEY="<YOUR_OPENAI_API_KEY>"
export OPENAI_BASE_URL="https://api.openai.com/v1"
export OPENAI_MODEL="gpt-6.3-astra"

# 1. 下载原始 UltraFeedback
python scripts/download_ultrafeedback.py

# 2. 实验一：RM-Bench 三风格 + 300 题长度受控 + 150 题信息增量 + 100 题等长排版
python scripts/eval_rm_bench.py --model reward_model/Skywork-Reward-V2-Qwen3-1.7B --output results/rm_bench
python scripts/eval_rm_bench.py --model reward_model/Skywork-Reward-V2-Qwen3-4B   --output results/rm_bench_4B
python scripts/eval_rm_bench_full.py --prev-scores results/rm_bench/scores.jsonl    --model reward_model/Skywork-Reward-V2-Qwen3-1.7B --tag 1.7B
python scripts/eval_rm_bench_full.py --prev-scores results/rm_bench_4B/scores.jsonl --model reward_model/Skywork-Reward-V2-Qwen3-4B   --tag 4B
for tag in 1.7B 4B; do
  python scripts/eval_controlled_300.py --data datas/final_300_v2.csv --model reward_model/Skywork-Reward-V2-Qwen3-$tag --tag ${tag}_v2 --out results/exp1_controlled_300_v2
  python scripts/exp1_extensions.py --mode score_infogain --model reward_model/Skywork-Reward-V2-Qwen3-$tag --tag $tag
  python scripts/exp1_extensions.py --mode score_format   --model reward_model/Skywork-Reward-V2-Qwen3-$tag --tag $tag
done

# 3. 实验二：防泄漏划分（可直接复用 data/dpo/*.jsonl）与四组 DPO 训练
python scripts/prepare_dpo_data.py
python scripts/prepare_dpo_groupC.py
for g in groupA groupB groupC groupD; do
  python scripts/train_dpo.py --config configs/dpo_qwen25_3b.yaml --group $g
done

# 4. 实验二评测：test_prefs (300) + 客观硬基准 (GSM8K 500 / MBPP 257) + 双模型匿名裁判 (100)
python scripts/eval_dpo.py
python scripts/eval_dpo_cd_and_judge.py
python scripts/reclassify_test300.py
for m in base groupa groupb groupc groupd; do
  python scripts/eval_benchmarks_expanded.py --model-key $m --batch-size 32
done
python scripts/eval_benchmarks_expanded.py --summarize
python scripts/eval_dual_llm_judge.py --judge both --workers 12
```

---

## 四、最终结果表溯源映射

| 终版汇总内容 | 对应原始输出（`outputs/`） | 再生脚本 |
|---|---|---|
| 表 1：实验一三层拆解（长度 / 排版 / 信息增量） | `exp1_controlled_300_v2/`, `exp1_infogain/`, `exp1_format_bias/` | `scripts/rebuild_final_tables.py` |
| 表 2：RM-Bench 完整三风格 `3×3` 矩阵与翻转率 | `rm_bench_full/scores_full_{1.7B,4B}.jsonl` | `scripts/rebuild_final_tables.py` |
| 表 3：DPO 训练集统计与选择偏差审计 | `data/dpo/train_group{A,B,C}.jsonl`, `splits_manifest.json` | `scripts/rebuild_final_tables.py` |
| 表 4～5：`test_prefs` 300 题与 GSM8K 500 / MBPP 257 | `exp2_dpo/scored_5way.jsonl`, `exp2_benchmarks_expanded/*.jsonl` | `scripts/rebuild_final_tables.py` |
| 表 6：双模型匿名自动裁判与跨裁判 $\kappa$ | `exp2_dual_judge/raw_{deepseek,gpt}.jsonl` | `scripts/rebuild_final_tables.py` |
| 图 1～5 与 28 例案例库 | `outputs/figures/`, `outputs/final_cases.md` | `generate_figures.py` / `extract_final_cases.py` |

## 五、未直接提交的大文件说明

以下大体积文件未打入提交包，可按第二节地址或脚本自行获取/复现：
- 开源基座与奖励模型权重（约 17 GB）；
- 四组 LoRA 微调权重（约 500 MB，可由 `configs/dpo_qwen25_3b.yaml` 约 24 分钟/组复现，完整训练日志见 `logs/`）；
- 原始全量 UltraFeedback 磁盘缓存（约 2 GB，过滤后的实验划分已随包提供于 `data/dpo/`）；
- 个人 API 密钥文件。

## 六、已知复现限制

1. **云端 API 波动**：样本改写与自动裁判依赖外部 API，重跑可能略有文本差异；已固化的样本与打分保留在 `data/` 与 `outputs/`，运行方式 A 可 100% 复现报告数值。
2. **模型与单种子范围**：实验二在 `Qwen2.5-3B-Instruct` LoRA（`r=16`、`seed=42`）下完成，不确定度通过配对 Bootstrap 95% CI 与精确 McNemar 检验报告。
3. **Group C 选择偏差**：强制 $\Delta L \le 0$ 须从独立合格池抽样（与 A/B 重合 55 题），导致 `chosen` 偏短（中位数 132 vs A/B 248），报告中已作显式分析。
4. **开放盲评性质**：100 题开放质量盲评为双模型双向匿名自动裁判（DeepSeek-Chat + GPT-6.3-Astra），非人工标注，报告中已如实说明并与零偏见硬基准交叉验证。
