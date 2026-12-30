# tw-pun-llm

繁體中文（台灣）諧音梗偵測與生成 AI 模型微調專案（v2 清洗版 + RAG／發音驗收工具）。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/allenbear23/tw-pun-llm/blob/main/train_pun_llm.ipynb)

## 任務範圍

1. **諧音梗偵測**：輸入自然句，輸出結構化 JSON（`is_pun`、`pun_phrase`、`original_phrase`、`phonetic_match`、`explanation`）。
2. **諧音梗生成**：依主題先輸出統一格式讀音拆解與同音／近音替換詞，再生成自然笑話。
3. **語音涵蓋**：國語同音／近音（含台灣口語平翹舌、前後鼻音、f/h 混淆）、台語諧音、中英混用諧音；不含純英文／純日韓諧音。

## 專案結構

```text
tw-pun-llm/
├── data/
│   ├── pun_dataset.jsonl         # v2 清洗後總資料集（3,273 筆）
│   ├── train.jsonl               # 嚴格分層訓練集（2,946 筆，90%）
│   ├── val.jsonl                 # 嚴格分層驗證集（327 筆，10%）
│   ├── pun_dataset_add500.jsonl  # 增量補缺包（500 筆）
│   └── lexicon_tw.json           # 台灣常用成語／標準詞庫（供 pun_detector RAG 使用）
├── scripts/
│   ├── audit_dataset.py          # 資料集體檢與洩漏稽核
│   ├── clean_dataset.py          # v2 清洗、格式統一與分層切分管線
│   └── eval_predictions.py       # 偵測 F1 / pun_phrase EM 與生成發音通過率評測
├── pun_detector.py               # pypinyin 台灣模糊音檢索、滑動視窗偵測、發音驗收與 RAG 提示產生器
├── train_pun_llm.ipynb           # Google Colab T4 GPU Unsloth QLoRA 一鍵微調與評測 Notebook
└── requirements.txt
```

## 資料集概況（v2 清洗版）

已完成前綴捷徑清除（161 筆）、明示破梗改寫（111 筆）、純英／日韓與破損句剔除（116 筆）、`pun_phrase` 原句對齊（34 筆）、`phonetic_match` 音標統一（669 筆）與重複主題去重。

| 類別 | 總集（3,273） | Train（2,946） | Val（327） |
|---|---:|---:|---:|
| `detect_pos` | 1,180（36.1%） | 1,062（36.0%） | 118（36.1%） |
| `detect_neg` | 1,050（32.1%） | 945（32.1%） | 105（32.1%） |
| `generate` | 1,043（31.9%） | 939（31.9%） | 104（31.8%） |

## 快速開始

### 1. Google Colab 一鍵開訓

點擊上方 **Open In Colab** 開啟 `train_pun_llm.ipynb`，切換執行階段為 **T4 GPU** 後執行全部儲存格：

- 基底模型：`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`
- QLoRA 參數：`r=16`, `lora_alpha=16`, `num_train_epochs=3`, `learning_rate=2e-4`
- 內建功能：僅對 Assistant 回覆計算 Loss、驗證集偵測 F1 + `pun_phrase` 命中率評測、生成發音自動驗收、Best-of-N 抽樣篩選、RAG 輔助推論，以及選用第二階段 DPO 範本。

### 2. 本地工具與資料管線

```bash
pip install -r requirements.txt
python3 scripts/audit_dataset.py       # 資料集品質體檢
python3 scripts/eval_predictions.py    # 驗證集基準自檢（或指定 --predictions 評測模型輸出）
python3 pun_detector.py                # 台灣模糊音偵測、檢索與發音驗收測試
```
