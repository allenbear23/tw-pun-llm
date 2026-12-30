# tw-pun-llm

繁體中文（台灣）諧音梗偵測與生成 AI 模型全流程架構（SFT → DPO → GRPO/RLVR + 三語發音驗證 + RAG + Best-of-N）。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/allenbear23/tw-pun-llm/blob/main/train_pun_llm.ipynb)

## 專案架構

```text
tw-pun-llm/
├── configs/
│   ├── sft_7b_t4.yaml              # Stage 1: Colab T4 QLoRA (3k-8k 筆, r=16/32)
│   ├── sft_7b_bf16.yaml            # Stage 1: A100/L40S bf16 高秩 LoRA (10k-30k 筆, r=64)
│   ├── sft_14b_32b.yaml            # Stage 1: 14B/32B Teacher 模型 (30k+ 筆)
│   ├── dpo_config.yaml             # Stage 2: DPO 偏好對齊（社群讚數排序）
│   └── grpo_rlvr_config.yaml       # Stage 3: GRPO / RLVR 可驗證語音獎勵強化學習
├── src/
│   ├── schema.py                   # v2 單諧音 / v3 多諧音陣列 / 可控風格生成 / 真人來源元資料
│   ├── phonetics/
│   │   ├── mandarin.py             # 國語無聲調拼音 + 台灣口語模糊音（平翹舌、前後鼻音、f/h、l/n）
│   │   ├── taiwanese.py            # 台語台羅/白話字正規化 + 教育部閩南語辭典載入介面
│   │   ├── english.py              # 中英混用諧音近似音對齊（厚德路≈HOTEL、EMO吉≈emoji）
│   │   └── verifier.py             # 三語統一發音驗證器與生成 CoT 驗收器
│   ├── rag/engine.py               # 滑動視窗偵測、同音詞檢索與兩階段 RAG 提示產生器
│   ├── rewards/rlvr_rewards.py     # TRL GRPOTrainer 可驗證獎勵函數（格式、發音、防破梗、長度）
│   └── inference/pipeline.py       # 統一推論管線（RAG 偵測 + Best-of-N 發音／RM 重排）
├── scripts/
│   ├── ingest_batches.py           # 多路真人批次合庫：跨批去重、智慧分層平衡、排除 golden、更新詞庫
│   ├── build_dpo_pairs.py          # 由真人推文／讚數元資料自動建構 Stage 2 DPO 偏好對
│   ├── train_sft.py                # Stage 1 SFT 雲端 GPU CLI 訓練腳本（含 EarlyStopping）
│   ├── train_dpo.py                # Stage 2 DPO CLI 訓練腳本
│   ├── train_grpo.py               # Stage 3 GRPO / RLVR CLI 訓練腳本
│   ├── run_cloud_pipeline.sh       # 雲端 GPU 一鍵全流程（自動偵測 VRAM、開訓、跑分、轉 GGUF）
│   ├── benchmark_golden.py         # 跨版本分層評測（200 題 unseen golden_test.jsonl）
│   ├── export_gguf.py              # 匯出 GGUF 與 Ollama Modelfile
│   ├── clean_dataset.py            # v2/v3 清洗、去自同音、分層平衡與標準化管線（支援 3 行喜劇 CoT）
│   ├── curate_comedy_generate.py   # 純笑話分流腳本（剔除平淡店名介紹句並存至 DPO 負樣本池）
│   ├── audit_dataset.py            # 資料集品質與洩漏稽核
│   └── eval_predictions.py         # 偵測 F1 / pun_phrase EM 與生成發音通過率評測
├── tests/test_architecture.py      # 全模組單元測試
├── data/
│   ├── pun_dataset.jsonl           # v4 平衡純喜劇總集（17,827 筆：pos 6,909 / neg 6,909 / 純喜劇 gen 4,009）
│   ├── train.jsonl                 # 嚴格分層訓練集（16,044 筆，90%，句長與店名硬負例 1:1 對齊）
│   ├── val.jsonl                   # 嚴格分層驗證集（1,783 筆，10%）
│   ├── comedy_dpo_meta.jsonl       # 純喜劇笑話來源與 DPO 元資料（2,500 筆）
│   ├── dpo_rejected_bland_pool.jsonl # 分流出的平淡招牌描述／碎片池（3,294 筆，供 Stage 2 DPO 對照）
│   ├── golden_test.jsonl           # 永久保留跨版本分層評測集（200 題，不參與訓練）
│   ├── human_metadata.jsonl        # Stage 2 DPO 社群讚數輔助檔（786 筆）
│   ├── grpo_prompts.jsonl          # Stage 3 GRPO / RLVR 題庫（16,044 筆）
│   ├── lexicon_tw.json             # 台灣常用標準詞庫（5,174 詞）
│   └── metadata_schema.example.jsonl
├── pun_detector.py                 # 相容舊版入口（轉接 src.phonetics 與 src.rag）
└── train_pun_llm.ipynb             # Google Colab T4 一鍵執行 Notebook
```

## 快速執行指令

### 1. 安裝與本地驗證

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
python3 scripts/audit_dataset.py
python3 scripts/benchmark_golden.py --self-check
```

### 2. 匯入多路蒐集的新真人批次（含 1:1 智慧分層平衡與排除 golden）

```bash
python3 scripts/ingest_batches.py batch_01.jsonl batch_02.jsonl --max-neg-ratio 1.0 --golden-test data/golden_test.jsonl
```

### 3. 雲端 GPU 一鍵全流程（SFT → 跑分 → 選用 DPO / GRPO / GGUF）

```bash
pip install -r requirements-train.txt
bash scripts/run_cloud_pipeline.sh --export-gguf
# 完整三階段：bash scripts/run_cloud_pipeline.sh --run-dpo --run-grpo --export-gguf
```
