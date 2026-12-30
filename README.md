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
│   ├── ingest_batches.py           # 多路真人批次合庫：跨批去重、清洗、分層切分、更新詞庫與 GRPO 匯出
│   ├── build_dpo_pairs.py          # 由真人推文／讚數元資料自動建構 Stage 2 DPO 偏好對
│   ├── train_sft.py                # Stage 1 SFT 雲端 GPU CLI 訓練腳本
│   ├── train_dpo.py                # Stage 2 DPO CLI 訓練腳本
│   ├── train_grpo.py               # Stage 3 GRPO / RLVR CLI 訓練腳本
│   ├── clean_dataset.py            # v2 清洗與標準化管線
│   ├── audit_dataset.py            # 資料集品質與洩漏稽核
│   └── eval_predictions.py         # 偵測 F1 / pun_phrase EM 與生成發音通過率評測
├── tests/test_architecture.py      # 全模組單元測試
├── data/
│   ├── pun_dataset.jsonl           # v2 清洗後總資料集（3,273 筆）
│   ├── train.jsonl                 # 訓練集（2,946 筆，90%）
│   ├── val.jsonl                   # 驗證集（327 筆，10%）
│   ├── lexicon_tw.json             # 台灣常用標準詞庫（947 詞）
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
```

### 2. 匯入多路蒐集的新真人批次

```bash
python3 scripts/ingest_batches.py batch_01.jsonl batch_02.jsonl --drop-unverified-gen
```

自動完成：與現有資料跨庫去重 → 清洗與格式統一 → 重切嚴格分層 `train.jsonl` / `val.jsonl` → 更新 `data/lexicon_tw.json` → 匯出 `data/grpo_prompts.jsonl`。

### 3. 雲端 GPU 三階段 CLI 訓練

```bash
pip install -r requirements-train.txt

# Stage 1: SFT（依資料量與 GPU 切換 configs/sft_7b_t4.yaml | sft_7b_bf16.yaml | sft_14b_32b.yaml）
python3 scripts/train_sft.py --config configs/sft_7b_bf16.yaml

# Stage 2: DPO（由真人推文／讚數元資料建構偏好對並對齊好笑度）
python3 scripts/build_dpo_pairs.py --metadata data/human_metadata.jsonl
python3 scripts/train_dpo.py --config configs/dpo_config.yaml

# Stage 3: GRPO / RLVR（三語可驗證語音獎勵強化學習）
python3 scripts/train_grpo.py --config configs/grpo_rlvr_config.yaml
```
