# -*- coding: utf-8 -*-
"""
大型語言模型的基本原理演示 - 02 Tokenizer 基礎操作

本文件包含：
1. Tokenizer 基本概念
2. Token 編碼和解碼
3. 詞彙表探索
4. 文字轉換實例

前置條件：
- 需要先執行 01_環境設置和安裝.py
- 確保已經下載好 tokenizer 和 model
"""

# 如果沒有執行過環境設置，請先執行以下代碼
try:
    tokenizer
    model
    print("Tokenizer 和 Model 已載入")
except NameError:
    print("請先執行 01_環境設置和安裝.py")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import os
    from dotenv import load_dotenv
    
    # 載入環境變數
    load_dotenv('config.env')
    model_id = os.getenv('MODEL_ID', 'meta-llama/Llama-3.2-3B-Instruct')
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)

"""
我們先來看看 `tokenizer` 中包含了哪些資訊。
更多詳細內容請參閱：https://huggingface.co/docs/transformers/main_classes/tokenizer

查看語言模型有多少 Token 可以在接龍的時候進行選擇
`tokenizer.vocab_size` 為 token 的數目
"""

print("=== Tokenizer 基本資訊 ===")
print("語言模型有多少不同的 Token 可以選擇：", tokenizer.vocab_size)

"""
每一個 token 都有一個編號（從 0 號開始）。
我們可以使用 `tokenizer.decode` 這個函數將編號轉回對應的文字，
透過 `tokenizer.encode` 這個函數將文字轉換為對應的編號。
"""

print("\n=== Token 編碼和解碼 ===")

# 使用 tokenizer.decode 這個函式將編號轉回對應的文字
token_id = 100000  # 這裡可以自由放入任何小於 tokenizer.vocab_size 的整數
print("Token 編號", token_id, "是：", repr(tokenizer.decode(token_id)))

## 讓我們來看看編號 0, 1, ... 的 token 分別是甚麼？
print("\n前幾個 Token 的內容：")
print(repr(tokenizer.decode([0, 1, 2, 3, 4, 5])))

# 把所有的 token 都印出來
print("\n=== 探索詞彙表 ===")
print("注意：由於詞彙表很大，我們只顯示前 20 個 token")

for i in range(20):
    token_text = tokenizer.decode(i)
    print(f"Token {i:2d}: {repr(token_text)}")

# 觀察看看有哪些 token，你會發現 token 中什麼怪東西都有，除了有各種語言外，還有各種符號，
# 幾乎所有你想得到的符號都涵蓋其中，難怪語言模型什麼話都能說。

print("\n=== 尋找最長的 Token ===")
# 為了展示 token 中真的甚麼怪東西都有，我們來找出最長的 token
# 這裡我們把 token 依照長度由長排到短

tokens_with_length = []

# 將每個 token 的 ID、對應字串與其長度加入 tokens_with_length
print("正在分析所有 token 的長度...")
for token_id in range(min(10000, tokenizer.vocab_size)):  # 限制範圍以節省時間
    token_str = tokenizer.decode(token_id)
    tokens_with_length.append((token_id, token_str, len(token_str)))

# 根據 token 的長度從長到短排序
tokens_with_length.sort(key=lambda x: x[2], reverse=True)

# 印出前 k 筆排序後的結果
k = 10
print(f"\n前 {k} 個最長的 Token：")
for i in range(k):
    token_id, token_str, length = tokens_with_length[i]
    print(f"Token {token_id}: 長度 {length}, 內容: {repr(token_str)}")

print("\n=== 文字編碼實例 ===")
## 用 tokenizer.encode 把文字變成一串 token 編號

text1 = "Good morning"
text2 = "good morning"
encoded1 = tokenizer.encode(text1)
encoded2 = tokenizer.encode(text2)

print(f"'{text1}' 編碼為：{encoded1}")
print(f"'{text2}' 編碼為：{encoded2}")

# 試試看同一個英文單字大小寫不同，看看編號一不一樣?
print(f"大小寫是否影響編碼：{'是' if encoded1 != encoded2 else '否'}")

# "good morning" 和 "i am good" 中的 good 編號一樣嗎？為什麼不一樣？
text3 = "i am good"
encoded3 = tokenizer.encode(text3)
print(f"'{text3}' 編碼為：{encoded3}")

print("\n=== 編碼解碼循環測試 ===")
# 我們用 tokenizer.encode 把文字變成一串 id，再用 tokenizer.decode 把 id 轉回文字

test_text = "Hello, world! 你好世界！"
print(f"原始文字：{repr(test_text)}")

# 編碼
encoded = tokenizer.encode(test_text)
print(f"編碼結果：{encoded}")

# 解碼
decoded = tokenizer.decode(encoded)
print(f"解碼結果：{repr(decoded)}")

# 檢查是否一致
print(f"編碼解碼是否一致：{'是' if test_text == decoded else '否'}")

print("\n=== Token 分析 ===")
# 分析一段文字被分成了哪些 token
sample_text = "The quick brown fox jumps over the lazy dog."
tokens = tokenizer.encode(sample_text)
print(f"文字：{repr(sample_text)}")
print(f"Token 數量：{len(tokens)}")
print("各個 Token：")
for i, token_id in enumerate(tokens):
    token_text = tokenizer.decode([token_id])
    print(f"  {i+1:2d}. Token {token_id:5d}: {repr(token_text)}")

print("\n=== 中文文字分析 ===")
chinese_text = "大型語言模型是人工智慧的重要突破"
chinese_tokens = tokenizer.encode(chinese_text)
print(f"中文文字：{repr(chinese_text)}")
print(f"Token 數量：{len(chinese_tokens)}")
print("各個 Token：")
for i, token_id in enumerate(chinese_tokens):
    token_text = tokenizer.decode([token_id])
    print(f"  {i+1:2d}. Token {token_id:5d}: {repr(token_text)}")

if __name__ == "__main__":
    print("\nTokenizer 基礎操作學習完成！")
    print("接下來可以執行 03_模型基本操作和文本生成.py")
