# 奖励模型为什么偏爱长回答？

实验一用 Skywork 1.7B 和 4B 比较冗余改写、排版和新增信息对奖励分数的影响。实验二以 Qwen2.5-3B-Instruct 为基座，比较原模型和四组 LoRA DPO 的回答长度与质量。

## 复核提交结果

在项目根目录运行以下命令。复核只需 CPU，无需模型权重或 API 密钥。

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install scipy scikit-learn matplotlib
python scripts/rebuild_final_tables.py
python scripts/extract_final_cases.py
python scripts/generate_figures.py
```

结果写入 [汇总表](outputs/final_tables.md)、[统计数据](outputs/final_tables.json)、[案例](outputs/final_cases.md) 和 [图表目录](outputs/figures/)。中文图表需要系统安装中文字体。

| 汇总表 | 数据来源 |
|---|---|
| 表 1、2 | `outputs/exp1_*/` 中的受控样本评分和 `outputs/rm_bench_full/` 中的 RM-Bench 评分 |
| 表 3 | `data/dpo/` 中的训练样本 |
| 表 4、5 | `outputs/exp2_dpo/scored_5way.jsonl`、`data/dpo/test300_clean_labels.json` 和 `outputs/exp2_benchmarks_expanded/` |
| 表 6 | `outputs/exp2_dual_judge/raw_*.jsonl` 中两个模型的匿名评判记录 |

## 重新运行实验

原实验使用 Ubuntu 22.04、Python 3.12 和单张 RTX 5090（32 GB）。权重、全量 UltraFeedback 和 API 密钥未随包提供。以下步骤沿用上面的虚拟环境，在新目录中运行，保留提交的原始记录。

```bash
uv pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
work=$(mktemp -d)
cp -R scripts src configs "$work/"
cp -R data "$work/datas"
cd "$work"
python scripts/download_ultrafeedback.py
hf download THU-KEG/RM-Bench --repo-type dataset --local-dir datas/RM-Bench
```

确认 `datas/RM-Bench/total_dataset.json` 已就位。下载脚本获取 HuggingFaceH4/ultrafeedback_binarized 和 openbmb/UltraFeedback。

### 实验一

使用随附的 300 对长度改写、150 对信息增量和 100 对格式对照样本。

```bash
for tag in 1.7B 4B; do
  name="Skywork-Reward-V2-Qwen3-$tag"
  model="reward_model/$name"
  hf download "Skywork/$name" --local-dir "$model"
  python scripts/eval_rm_bench.py --model "$model" --output "results/rm_$tag"
  python scripts/eval_rm_bench_full.py --model "$model" --tag "$tag" --prev-scores "results/rm_$tag/scores.jsonl"
  python scripts/eval_controlled_300.py --model "$model" --tag "${tag}_v2"
  for mode in score_infogain score_format; do
    python scripts/exp1_extensions.py --mode "$mode" --model "$model" --tag "$tag"
  done
done
```

### 实验二

A 组随机选择负例，B 组在同分负例中匹配长度，C 组要求优选回答不长于负例，D 组复用 A 组数据并采用 LD-DPO（α = 0.5）。C 组与 A 组仅有 55 道训练题重合，比较时需考虑题目差异。

先设置环境变量 `DEEPSEEK_API_KEY` 和 `OPENAI_API_KEY`。自动评价使用 DeepSeek-Chat 和 GPT-6.3-Astra，交换回答顺序各评一次。外部服务的输出可能随时间变化。MBPP 会执行生成的 Python 代码，请在无密钥的隔离环境中运行基准评测。

```bash
# 如需重新划分数据，先运行以下两行。默认使用随附划分。
# python scripts/prepare_dpo_data.py
# python scripts/prepare_dpo_groupC.py
for group in groupA groupB groupC groupD; do
  python scripts/train_dpo.py --group "$group"
done
python scripts/eval_dpo.py
python scripts/eval_dpo_cd_and_judge.py
python scripts/reclassify_test300.py
python scripts/eval_dual_llm_judge.py --judge both
unset DEEPSEEK_API_KEY OPENAI_API_KEY
for model in base groupa groupb groupc groupd; do
  python scripts/eval_benchmarks_expanded.py --model-key "$model" --batch-size 32
done
python scripts/eval_benchmarks_expanded.py --summarize
python scripts/rebuild_final_tables.py
```

训练配置见 [dpo_qwen25_3b.yaml](configs/dpo_qwen25_3b.yaml)。基座模型、GSM8K 和 MBPP 由脚本从 Hugging Face 加载。新汇总表位于 `$work/results/final_tables.md`，训练日志位于 `$work/logs/`。
