# 大型語言模型基本原理演示 - 教學文件

這是一個完整的大型語言模型教學演示程式，已經拆分成多個模組化的 Python 文件，方便學習和教學使用。

## 📁 文件結構

```
TestLLM/
├── 01_環境設置和安裝.py          # 環境設置、套件安裝、模型下載
├── 02_Tokenizer基礎操作.py       # Tokenizer 的使用方法和原理
├── 03_模型基本操作和文本生成.py   # 模型基本操作、文本生成技術
├── 04_Chat_Template和對話系統.py  # 對話系統實現和 Chat Template
├── 05_高級功能和Pipeline.py      # 高級功能和 HuggingFace Pipeline
├── 06_完整演示.py               # 整合所有功能的完整演示
├── config.env                  # 環境配置文件（包含 HuggingFace Token）
├── config.env.example          # 環境配置文件範例
├── .gitignore                  # Git 忽略文件
├── README.md                   # 說明文件（本文件）
└── copy_of_第一講：大型語言模型的基本原理演示_.py  # 原始文件
```

## 🚀 快速開始

### 1. 環境準備

確保你的環境滿足以下要求：
- Python 3.8+
- 足夠的記憶體（建議 8GB+）
- GPU 支援（可選，但建議使用）
- 穩定的網路連接（用於下載模型）

### 2. 配置 HuggingFace Token

1. **複製配置文件**：
   ```bash
   cp config.env.example config.env
   ```

2. **編輯 config.env 文件**：
   - 將 `HUGGINGFACE_TOKEN=your_token_here` 替換為您的實際 Token
   - 可選：修改 `MODEL_ID` 來使用不同的模型

3. **取得 HuggingFace Token**：
   - 前往 [HuggingFace Settings](https://huggingface.co/settings/tokens)
   - 點擊 "Create new token"
   - 選擇 "Read" 權限
   - 複製生成的 Token 到 config.env 文件中

### 3. 執行順序

**建議按照以下順序執行文件：**

1. **01_環境設置和安裝.py** - 必須首先執行
   - 安裝必要套件
   - 設置 HuggingFace Token
   - 下載模型和 Tokenizer

2. **02_Tokenizer基礎操作.py** - 學習 Tokenizer
   - 理解 Token 的概念
   - 學習編碼和解碼
   - 探索詞彙表

3. **03_模型基本操作和文本生成.py** - 學習文本生成
   - 模型基本操作
   - 貪心解碼和採樣方法
   - 使用 model.generate

4. **04_Chat_Template和對話系統.py** - 學習對話系統
   - Chat Template 的使用
   - System Prompt 設置
   - 多輪對話實現

5. **05_高級功能和Pipeline.py** - 學習高級功能
   - HuggingFace Pipeline
   - 批量處理
   - 性能優化

6. **06_完整演示.py** - 完整功能演示
   - 整合所有功能
   - 完整的演示程式

## 📚 學習內容

### 01_環境設置和安裝.py
- 🔧 HuggingFace Transformers 安裝
- 🔑 HuggingFace Token 設置
- 📥 模型和 Tokenizer 下載
- ⚙️ 環境檢查和配置

### 02_Tokenizer基礎操作.py
- 🔤 Token 的基本概念
- 🔄 文字編碼和解碼
- 📊 詞彙表分析
- 🌍 多語言文字處理

### 03_模型基本操作和文本生成.py
- 🧠 模型基本操作原理
- 📈 機率分布分析
- 🎯 貪心解碼 (Greedy Decoding)
- 🎲 Top-k 和 Top-p 採樣
- ⚡ model.generate 使用

### 04_Chat_Template和對話系統.py
- 💬 Chat Template 格式
- 🤖 對話系統實現
- 📝 System Prompt 設計
- 🔄 多輪對話管理
- 📋 對話歷史處理

### 05_高級功能和Pipeline.py
- 🚀 HuggingFace Pipeline 使用
- 📦 批量處理技術
- ⚡ GPU 加速
- 🔧 生成參數調整
- 📊 性能分析

### 06_完整演示.py
- 🎮 完整功能整合
- 🎯 實際應用演示
- 📈 性能比較分析
- 🤖 互動式聊天機器人

## ⚠️ 注意事項

### HuggingFace Token
- 需要在 [HuggingFace](https://huggingface.co/settings/tokens) 創建 Access Token
- 某些模型（如 Llama）需要先申請使用權限
- 將 Token 填入 `config.env` 文件中的 `HUGGINGFACE_TOKEN` 變數
- 使用 `config.env.example` 作為配置範例

### 硬體需求
- **記憶體**: 3B 模型需要約 6-8GB RAM
- **GPU**: 建議使用 A100 或 T4 GPU（Colab 免費版可用 T4）
- **儲存**: 模型下載需要約 6-12GB 空間

### 模型選擇
預設使用 `meta-llama/Llama-3.2-3B-Instruct`，你也可以嘗試：
- `meta-llama/Llama-3.2-1B-Instruct` (較小，適合資源有限的環境)
- `google/gemma-3-4b-it` (Google 的 Gemma 模型)

## 🛠️ 故障排除

### 常見問題

1. **模型下載失敗**
   - 檢查網路連接
   - 確認 HuggingFace Token 正確
   - 確認已申請模型使用權限

2. **記憶體不足**
   - 嘗試使用較小的模型（1B 而非 3B）
   - 關閉其他程式釋放記憶體
   - 使用 CPU 而非 GPU

3. **生成速度慢**
   - 確認使用 GPU
   - 減少 `max_new_tokens` 參數
   - 使用 Pipeline 而非手動生成

4. **Token 相關錯誤**
   - 檢查 HuggingFace Token 是否有效
   - 確認已登入 HuggingFace Hub

## 📖 延伸學習

- [HuggingFace Transformers 文檔](https://huggingface.co/docs/transformers)
- [HuggingFace 課程](https://huggingface.co/learn/llm-course/zh-TW/)
- [文本生成策略](https://huggingface.co/docs/transformers/generation_strategies)
- [OpenAI API 文檔](https://platform.openai.com/docs)
- [LangChain 框架](https://python.langchain.com/)

## 🤝 使用建議

### 教學使用
- 每個文件都可以獨立運行（除了需要先執行環境設置）
- 適合分節課教學，每節課使用一個文件
- 包含豐富的註解和說明，便於理解

### 自學使用
- 按順序執行，循序漸進學習
- 可以修改參數進行實驗
- 嘗試不同的 prompt 和生成策略

### 開發使用
- 可以作為開發大型語言模型應用的起點
- 提供了完整的代碼框架
- 包含錯誤處理和性能優化建議

## 📄 授權

本教學材料僅供教育和學習使用。

---

**祝你學習愉快！🎉**

如果遇到問題，請檢查每個文件中的註解和錯誤處理部分，或參考上述故障排除指南。
