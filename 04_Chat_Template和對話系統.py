# -*- coding: utf-8 -*-
"""
大型語言模型的基本原理演示 - 04 Chat Template 和對話系統

本文件包含：
1. Chat Template 基本概念
2. 簡單對話實現
3. System Prompt 的使用
4. 多輪對話系統
5. 對話歷史管理

前置條件：
- 需要先執行 01_環境設置和安裝.py
- 確保已經下載好 tokenizer 和 model
"""

import torch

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

print("\n=== Chat Template 基本概念 ===")

# 加上 Chat Template，語言模型突然可以對話了，模型一直是同一個，沒有改變喔!
# 不過還是有問題，模型回答完問題後，常常繼續自己提問，這是因為這裡的 Chat Template 是自己亂想的

def simple_chat_template(user_message):
    """簡單的 Chat Template"""
    return f"User: {user_message}\nAI: "

def generate_response(prompt, max_new_tokens=50):
    """生成回應"""
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            do_sample=True,
            top_k=10,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            temperature=0.7
        )
    
    # 將產生的 token ids 轉回文字
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

print("\n=== 簡單對話測試 ===")
user_questions = [
    "你好",
    "你是誰？",
    "今天天氣如何？",
    "請介紹一下台灣"
]

for question in user_questions:
    prompt = simple_chat_template(question)
    print(f"\nPrompt: {repr(prompt)}")
    
    response = generate_response(prompt, max_new_tokens=30)
    print(f"完整回應: {repr(response)}")
    
    # 提取 AI 的回應部分
    ai_response = response[len(prompt):].strip()
    print(f"AI 回應: {repr(ai_response)}")

print("\n=== 使用 Llama 官方 Chat Template ===")

# 以下程式碼跟前一段程式碼相同，但使用了更標準的格式
def llama_chat_template(messages):
    """使用 Llama 官方的 Chat Template 格式"""
    formatted_messages = []
    
    for message in messages:
        role = message["role"]
        content = message["content"]
        
        if role == "system":
            formatted_messages.append(f"<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>")
        elif role == "user":
            formatted_messages.append(f"<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>")
        elif role == "assistant":
            formatted_messages.append(f"<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>")
    
    # 加上開始助手回應的標記
    formatted_messages.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
    
    return "".join(formatted_messages)

print("\n=== 標準格式對話測試 ===")
for question in user_questions[:2]:  # 只測試前兩個問題
    messages = [{"role": "user", "content": question}]
    prompt = llama_chat_template(messages)
    print(f"\nUser: {question}")
    print(f"Formatted prompt: {repr(prompt)}")
    
    response = generate_response(prompt, max_new_tokens=50)
    print(f"完整回應: {repr(response)}")
    
    # 提取 AI 的回應部分
    ai_response = response[len(prompt):].split("<|eot_id|>")[0].strip()
    print(f"AI: {ai_response}")

print("\n=== 可以自己加 System Prompt ===")

def chat_with_system_prompt(user_message, system_message="你是一個有用的助手。"):
    """帶有 System Prompt 的對話"""
    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_message}
    ]
    return llama_chat_template(messages)

# 測試不同的 System Prompt
system_prompts = [
    "你是一個專業的程式設計師，請用技術角度回答問題。",
    "你是一個幽默風趣的朋友，請用輕鬆的語調回答。",
    "你是一個嚴謹的學者，請提供詳細和準確的資訊。"
]

test_question = "什麼是人工智慧？"

for i, sys_prompt in enumerate(system_prompts):
    print(f"\n--- System Prompt {i+1} ---")
    print(f"System: {sys_prompt}")
    
    prompt = chat_with_system_prompt(test_question, sys_prompt)
    response = generate_response(prompt, max_new_tokens=80)
    
    # 提取 AI 的回應部分
    ai_response = response[len(prompt):].split("<|eot_id|>")[0].strip()
    print(f"User: {test_question}")
    print(f"AI: {ai_response}")

print("\n=== 處理模型繼續說話的問題 ===")

def generate_clean_response(prompt, max_new_tokens=50):
    """生成乾淨的回應，避免模型繼續說話"""
    input_ids = tokenizer.encode(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            do_sample=True,
            top_k=10,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.eos_token_id,
            temperature=0.7,
            eos_token_id=tokenizer.encode("<|eot_id|>")[0]  # 設定結束符號
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # 去掉最後一個 token (也就是<|eot_id|>，讓模型覺得自己還沒講完，需要講下去)
    generated_ids = outputs[0][:-1]  # 移除最後一個 token
    clean_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    
    return clean_text

print("\n測試乾淨回應生成：")
test_message = "請簡單介紹一下 Python"
messages = [{"role": "user", "content": test_message}]
prompt = llama_chat_template(messages)

response = generate_clean_response(prompt, max_new_tokens=60)
ai_response = response[len(prompt):].strip()
print(f"User: {test_message}")
print(f"AI: {ai_response}")

print("\n=== 多輪對話系統 ===")

class ChatBot:
    def __init__(self, system_message="你是一個有用的助手。"):
        self.system_message = system_message
        self.conversation_history = []
        
    def add_message(self, role, content):
        """添加訊息到對話歷史"""
        self.conversation_history.append({"role": role, "content": content})
    
    def get_prompt(self):
        """獲取完整的對話 prompt"""
        messages = [{"role": "system", "content": self.system_message}]
        messages.extend(self.conversation_history)
        messages.append({"role": "assistant", "content": ""})  # 準備助手回應
        
        return llama_chat_template(messages[:-1])  # 不包含空的助手訊息
    
    def chat(self, user_message, max_new_tokens=80):
        """進行對話"""
        # 添加用戶訊息
        self.add_message("user", user_message)
        
        # 生成 prompt
        prompt = self.get_prompt()
        
        # 生成回應
        response = generate_clean_response(prompt, max_new_tokens)
        
        # 提取 AI 回應
        ai_response = response[len(prompt):].split("<|eot_id|>")[0].strip()
        
        # 添加 AI 回應到歷史
        self.add_message("assistant", ai_response)
        
        return ai_response
    
    def show_history(self):
        """顯示對話歷史"""
        print("\n=== 對話歷史 ===")
        for i, message in enumerate(self.conversation_history):
            role = message["role"]
            content = message["content"]
            print(f"{i+1}. {role.capitalize()}: {content}")

# 創建聊天機器人
chatbot = ChatBot("你是一個友善的 AI 助手，名字叫 Llama。")

# 進行多輪對話
conversation = [
    "你好，你是誰？",
    "你能做什麼？",
    "請告訴我一個有趣的事實",
    "謝謝你的分享"
]

print("\n=== 多輪對話演示 ===")
for user_input in conversation:
    print(f"\nUser: {user_input}")
    ai_response = chatbot.chat(user_input)
    print(f"AI: {ai_response}")

# 顯示完整對話歷史
chatbot.show_history()

print("\n=== 互動式對話 (模擬) ===")
# 這裡模擬互動式對話，實際使用時可以用 input() 函數

def simulate_interactive_chat():
    """模擬互動式對話"""
    chatbot = ChatBot("你是一個專業的程式設計助手。")
    
    simulated_inputs = [
        "如何學習 Python？",
        "什麼是機器學習？",
        "再見"
    ]
    
    print("開始互動式對話 (模擬)：")
    print("輸入 '再見' 結束對話")
    
    for user_input in simulated_inputs:
        print(f"\n用戶輸入: {user_input}")
        
        if user_input.lower() in ['再見', 'bye', 'exit', 'quit']:
            print("對話結束，再見！")
            break
            
        ai_response = chatbot.chat(user_input)
        print(f"AI: {ai_response}")

simulate_interactive_chat()

if __name__ == "__main__":
    print("\nChat Template 和對話系統學習完成！")
    print("接下來可以執行 05_高級功能和Pipeline.py")
