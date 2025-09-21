# -*- coding: utf-8 -*-
"""
大型語言模型的基本原理演示 - 05 高級功能和 Pipeline

本文件包含：
1. HuggingFace Pipeline 的使用
2. 不同模型的比較
3. 生成參數調整
4. 批量處理
5. GPU 加速

前置條件：
- 需要先執行 01_環境設置和安裝.py
- 確保已經下載好 tokenizer 和 model
"""

import torch
from transformers import pipeline
import os
from dotenv import load_dotenv

# 如果沒有執行過環境設置，請先執行以下代碼
try:
    tokenizer
    model
    print("Tokenizer 和 Model 已載入")
except NameError:
    print("請先執行 01_環境設置和安裝.py")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    # 載入環境變數
    load_dotenv('config.env')
    model_id = os.getenv('MODEL_ID', 'meta-llama/Llama-3.2-3B-Instruct')
    
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id)

print("\n=== HuggingFace Pipeline 介紹 ===")

# 建立一個 pipeline，設定要使用的模型
# 從環境變數讀取模型 ID
load_dotenv('config.env')
model_id = os.getenv('MODEL_ID', 'meta-llama/Llama-3.2-3B-Instruct')
# 你也可以嘗試其他模型，例如：
# model_id = "google/gemma-3-4b-it"

print(f"建立 Pipeline，使用模型: {model_id}")

# 檢查是否有 GPU 可用
device = 0 if torch.cuda.is_available() else -1
device_name = "GPU" if device == 0 else "CPU"
print(f"使用設備: {device_name}")

# 建立文本生成 pipeline
try:
    pipe = pipeline(
        "text-generation",
        model=model_id,
        tokenizer=tokenizer,
        device=device,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    print("Pipeline 建立成功！")
except Exception as e:
    print(f"Pipeline 建立失敗: {e}")
    print("使用已載入的模型建立 pipeline...")
    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device=device
    )

print("\n=== Pipeline 基本使用 ===")

def test_pipeline_generation(prompt, **kwargs):
    """測試 pipeline 生成"""
    print(f"\nPrompt: {repr(prompt)}")
    print(f"參數: {kwargs}")
    
    try:
        results = pipe(prompt, **kwargs)
        if isinstance(results, list) and len(results) > 0:
            generated_text = results[0]['generated_text']
            # 提取新生成的部分
            new_text = generated_text[len(prompt):].strip()
            print(f"生成結果: {repr(new_text)}")
        else:
            print(f"完整結果: {results}")
    except Exception as e:
        print(f"生成失敗: {e}")

# 基本生成測試
test_prompts = [
    "The future of artificial intelligence is",
    "Python is a programming language that",
    "Climate change is"
]

for prompt in test_prompts:
    test_pipeline_generation(
        prompt,
        max_new_tokens=30,
        do_sample=True,
        top_k=10,
        temperature=0.7
    )

print("\n=== 不同生成策略比較 ===")

test_prompt = "Once upon a time, in a distant galaxy"

strategies = [
    {
        "name": "貪心解碼",
        "params": {
            "max_new_tokens": 40,
            "do_sample": False
        }
    },
    {
        "name": "Top-k 採樣 (k=5)",
        "params": {
            "max_new_tokens": 40,
            "do_sample": True,
            "top_k": 5,
            "temperature": 0.7
        }
    },
    {
        "name": "Top-k 採樣 (k=10)",
        "params": {
            "max_new_tokens": 40,
            "do_sample": True,
            "top_k": 10,
            "temperature": 0.7
        }
    },
    {
        "name": "Top-p 採樣",
        "params": {
            "max_new_tokens": 40,
            "do_sample": True,
            "top_p": 0.9,
            "temperature": 0.7
        }
    }
]

for strategy in strategies:
    print(f"\n--- {strategy['name']} ---")
    test_pipeline_generation(test_prompt, **strategy['params'])

print("\n=== 溫度參數對比 ===")

temperatures = [0.1, 0.5, 1.0, 1.5]
test_prompt = "The most important thing in life is"

for temp in temperatures:
    print(f"\n--- 溫度 = {temp} ---")
    test_pipeline_generation(
        test_prompt,
        max_new_tokens=25,
        do_sample=True,
        top_k=10,
        temperature=temp
    )

print("\n=== 批量處理 ===")

# Pipeline 支援批量處理多個 prompt
batch_prompts = [
    "The capital of France is",
    "Machine learning is",
    "The ocean is"
]

print("批量處理多個 prompt：")
try:
    batch_results = pipe(
        batch_prompts,
        max_new_tokens=20,
        do_sample=True,
        top_k=5,
        batch_size=len(batch_prompts)
    )
    
    for i, (prompt, result) in enumerate(zip(batch_prompts, batch_results)):
        generated_text = result['generated_text']
        new_text = generated_text[len(prompt):].strip()
        print(f"{i+1}. Prompt: {repr(prompt)}")
        print(f"   結果: {repr(new_text)}")
        
except Exception as e:
    print(f"批量處理失敗: {e}")
    print("改用逐個處理...")
    for prompt in batch_prompts:
        test_pipeline_generation(
            prompt,
            max_new_tokens=20,
            do_sample=True,
            top_k=5
        )

print("\n=== 對話格式生成 ===")

def format_chat_for_pipeline(messages):
    """為 pipeline 格式化對話"""
    formatted = ""
    for message in messages:
        role = message["role"]
        content = message["content"]
        
        if role == "system":
            formatted += f"<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>"
        elif role == "user":
            formatted += f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>"
        elif role == "assistant":
            formatted += f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
    
    # 準備助手回應
    formatted += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return formatted

# 測試對話格式
chat_examples = [
    {
        "messages": [
            {"role": "system", "content": "你是一個有用的助手。"},
            {"role": "user", "content": "什麼是機器學習？"}
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "請推薦一本好書"}
        ]
    },
    {
        "messages": [
            {"role": "system", "content": "你是一個程式設計專家。"},
            {"role": "user", "content": "如何學習 Python？"}
        ]
    }
]

print("對話格式生成測試：")
for i, example in enumerate(chat_examples):
    print(f"\n--- 對話 {i+1} ---")
    formatted_prompt = format_chat_for_pipeline(example["messages"])
    
    # 顯示最後一個用戶訊息
    last_user_msg = None
    for msg in example["messages"]:
        if msg["role"] == "user":
            last_user_msg = msg["content"]
    
    print(f"User: {last_user_msg}")
    
    try:
        result = pipe(
            formatted_prompt,
            max_new_tokens=60,
            do_sample=True,
            top_k=10,
            temperature=0.7,
            eos_token_id=tokenizer.encode("<|eot_id|>")[0]
        )
        
        generated_text = result[0]['generated_text']
        ai_response = generated_text[len(formatted_prompt):].split("<|eot_id|>")[0].strip()
        print(f"AI: {ai_response}")
        
    except Exception as e:
        print(f"生成失敗: {e}")

print("\n=== 性能比較 ===")

# 比較不同方法的性能
import time

def measure_generation_time(method_name, generation_func):
    """測量生成時間"""
    prompt = "The future of technology will be"
    
    start_time = time.time()
    try:
        result = generation_func(prompt)
        end_time = time.time()
        
        duration = end_time - start_time
        print(f"{method_name}: {duration:.2f} 秒")
        print(f"結果: {repr(result[:100])}...")  # 只顯示前100個字符
        
    except Exception as e:
        print(f"{method_name}: 失敗 - {e}")

def pipeline_generation(prompt):
    """使用 Pipeline 生成"""
    result = pipe(prompt, max_new_tokens=30, do_sample=True, top_k=5)
    return result[0]['generated_text'][len(prompt):]

def manual_generation(prompt):
    """手動生成"""
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=30,
            do_sample=True,
            top_k=5,
            pad_token_id=tokenizer.eos_token_id
        )
    return tokenizer.decode(outputs[0][len(input_ids[0]):], skip_special_tokens=True)

print("生成方法性能比較：")
measure_generation_time("Pipeline 方法", pipeline_generation)
measure_generation_time("手動方法", manual_generation)

print("\n=== 模型資訊 ===")

# 顯示模型和 tokenizer 的詳細資訊
print(f"模型名稱: {model_id}")
print(f"詞彙量: {tokenizer.vocab_size:,}")
print(f"模型參數量: {model.num_parameters():,}")
print(f"設備: {next(model.parameters()).device}")
print(f"數據類型: {next(model.parameters()).dtype}")

# 顯示特殊 token
special_tokens = {
    "pad_token": tokenizer.pad_token,
    "eos_token": tokenizer.eos_token,
    "bos_token": tokenizer.bos_token,
    "unk_token": tokenizer.unk_token
}

print("\n特殊 Token：")
for name, token in special_tokens.items():
    if token:
        token_id = tokenizer.convert_tokens_to_ids(token)
        print(f"{name}: {repr(token)} (ID: {token_id})")
    else:
        print(f"{name}: None")

if __name__ == "__main__":
    print("\n高級功能和 Pipeline 學習完成！")
    print("接下來可以執行 06_完整演示.py")
