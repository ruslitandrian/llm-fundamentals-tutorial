# -*- coding: utf-8 -*-
"""
大型語言模型的基本原理演示 - 03 模型基本操作和文本生成

本文件包含：
1. 模型基本操作
2. 機率分布分析
3. 貪心解碼 (Greedy Decoding)
4. Top-k 採樣
5. 使用 model.generate 進行文本生成

前置條件：
- 需要先執行 01_環境設置和安裝.py
- 確保已經下載好 tokenizer 和 model
"""

import torch
import torch.nn.functional as F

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

print("\n=== 模型基本操作 ===")

# 接下來需要用到 torch 這個套件
# 設定一個簡單的 prompt
prompt = "The capital of Taiwan is"
print(f"Prompt: {repr(prompt)}")

# model 不能直接輸入文字，model 只能輸入以 PyTorch tensor 格式儲存的 token IDs
# 把要輸入 prompt 轉成 model 可以處理的格式
input_ids = tokenizer.encode(prompt, return_tensors="pt")
print(f"Input IDs: {input_ids}")
print(f"Input IDs shape: {input_ids.shape}")

# model 以 input_ids (根據 prompt 產生) 作為輸入，產生 outputs，
with torch.no_grad():
    outputs = model(input_ids)

# outputs 裡面包含了大量的資訊
# 我們在往後的章節還會看到 outputs 中還有甚麼
# 在這裡我們只需要 "根據輸入的 prompt ，下一個 token 的機率分布" (也就是每一個 token 接在 prompt 之後的機率)

# outputs.logits 是模型對輸入每個位置、每個 token 的信心分數（還沒轉成機率）
# outputs.logits shape: (batch_size, sequence_length, vocab_size)
print(f"Logits shape: {outputs.logits.shape}")

# 我們只關心最後一個位置的 logits（下一個 token 的預測）
next_token_logits = outputs.logits[0, -1, :]
print(f"Next token logits shape: {next_token_logits.shape}")

# 將 logits 轉換為機率分布
probabilities = F.softmax(next_token_logits, dim=-1)

print("\n=== 機率分布分析 ===")
# 印出機率最高的前 top_k 名 token
top_k = 10
top_probs, top_indices = torch.topk(probabilities, top_k)

print(f"機率最高的前 {top_k} 個 token：")
for i in range(top_k):
    token_id = top_indices[i].item()
    prob = top_probs[i].item()
    token_text = tokenizer.decode([token_id])
    print(f"{i+1:2d}. Token {token_id:5d}: {prob:.4f} - {repr(token_text)}")

print("\n=== 貪心解碼 (Greedy Decoding) ===")
# 每次都選擇機率最高的 token 進行接龍

def greedy_generate(prompt, max_length=20):
    """使用貪心解碼生成文本"""
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    generated_ids = input_ids.clone()
    
    print(f"開始生成，初始 prompt: {repr(prompt)}")
    
    for step in range(max_length):
        with torch.no_grad():
            outputs = model(generated_ids)
        
        # 取得下一個 token 的機率分布
        next_token_logits = outputs.logits[0, -1, :]
        
        # 選擇機率最高的 token
        next_token_id = torch.argmax(next_token_logits).item()
        next_token_text = tokenizer.decode([next_token_id])
        
        print(f"Step {step+1:2d}: 選擇 token {next_token_id} ({repr(next_token_text)})")
        
        # 將新 token 加入序列
        generated_ids = torch.cat([generated_ids, torch.tensor([[next_token_id]])], dim=1)
        
        # 如果遇到結束符號就停止
        if next_token_id == tokenizer.eos_token_id:
            break
    
    # 解碼完整結果
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return generated_text

result = greedy_generate(prompt, max_length=10)
print(f"\n貪心解碼結果: {repr(result)}")

# 你會發現接龍的結果很容易鬼打牆，反覆出現同樣的句子，因為我們每次都是取機率最高的 token

print("\n=== Top-k 採樣 ===")
# 為了避免重複，我們可以從機率最高的前 k 個 token 中隨機選擇

def top_k_generate(prompt, max_length=20, top_k=5):
    """使用 Top-k 採樣生成文本"""
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    generated_ids = input_ids.clone()
    
    print(f"開始生成，初始 prompt: {repr(prompt)}")
    print(f"使用 Top-{top_k} 採樣")
    
    for step in range(max_length):
        with torch.no_grad():
            outputs = model(generated_ids)
        
        # 取得下一個 token 的機率分布
        next_token_logits = outputs.logits[0, -1, :]
        
        # 取得 top-k 個最可能的 token
        top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
        
        # 將 logits 轉換為機率並進行採樣
        top_k_probs = F.softmax(top_k_logits, dim=-1)
        
        # 從 top-k 中隨機選擇一個 token
        selected_index = torch.multinomial(top_k_probs, 1).item()
        next_token_id = top_k_indices[selected_index].item()
        next_token_text = tokenizer.decode([next_token_id])
        
        print(f"Step {step+1:2d}: 從 top-{top_k} 中選擇 token {next_token_id} ({repr(next_token_text)})")
        
        # 將新 token 加入序列
        generated_ids = torch.cat([generated_ids, torch.tensor([[next_token_id]])], dim=1)
        
        # 如果遇到結束符號就停止
        if next_token_id == tokenizer.eos_token_id:
            break
    
    # 解碼完整結果
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    return generated_text

# 常常遇到的狀況是，一旦不小心選出奇怪的符號，接下來就會亂接
print("\n嘗試不同的 top_k 值：")

for k in [1, 3, 5, 10]:
    print(f"\n--- Top-{k} 採樣 ---")
    result = top_k_generate(prompt, max_length=8, top_k=k)
    print(f"結果: {repr(result)}")
    # 如果 top_k = 1，那就跟每次都選機率最高的一樣了

print("\n=== 使用 model.generate 進行文本生成 ===")
# HuggingFace 提供了更方便的 generate 方法

# 用 model.generate 來進行生成

# 把文字轉成符合格式的 token IDs（模型不能讀文字）
input_ids = tokenizer.encode(prompt, return_tensors="pt")

print(f"使用 model.generate 生成文本")
print(f"Input: {repr(prompt)}")

# 使用不同的生成策略
strategies = [
    {"do_sample": False, "max_new_tokens": 10},  # 貪心解碼
    {"do_sample": True, "top_k": 5, "max_new_tokens": 10},  # Top-k 採樣
    {"do_sample": True, "top_k": 10, "max_new_tokens": 10},  # Top-k 採樣
]

for i, strategy in enumerate(strategies):
    print(f"\n策略 {i+1}: {strategy}")
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            **strategy,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # 除了我們這裡採用的只從 top-k 中選擇的方式以外，還有許多根據機率選取 token 的策略。
    # 更多參考資料：https://huggingface.co/docs/transformers/generation_strategies
    
    # 將產生的 token ids 轉回文字
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"結果: {repr(generated_text)}")

print("\n=== 不同 Prompt 的生成測試 ===")
test_prompts = [
    "Once upon a time",
    "The weather today is",
    "Artificial intelligence will",
    "Python is a programming language that"
]

for prompt in test_prompts:
    print(f"\nPrompt: {repr(prompt)}")
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            do_sample=True,
            top_k=5,
            max_new_tokens=15,
            pad_token_id=tokenizer.eos_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"生成: {repr(generated_text)}")

if __name__ == "__main__":
    print("\n模型基本操作和文本生成學習完成！")
    print("接下來可以執行 04_Chat_Template和對話系統.py")
