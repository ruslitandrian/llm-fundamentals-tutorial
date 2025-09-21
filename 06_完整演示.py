# -*- coding: utf-8 -*-
"""
大型語言模型的基本原理演示 - 06 完整演示

本文件整合了所有功能，提供完整的大型語言模型演示。

包含功能：
1. 環境檢查和模型載入
2. Tokenizer 演示
3. 文本生成演示
4. 對話系統演示
5. 互動式聊天機器人

這是一個完整的演示程式，展示了大型語言模型的各種應用場景。
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import time
import os
from dotenv import load_dotenv

class LLMDemo:
    """大型語言模型完整演示類"""
    
    def __init__(self, model_id=None):
        # 載入環境變數
        load_dotenv('config.env')
        
        # 如果沒有指定 model_id，從環境變數讀取
        if model_id is None:
            model_id = os.getenv('MODEL_ID', 'meta-llama/Llama-3.2-3B-Instruct')
        
        self.model_id = model_id
        self.tokenizer = None
        self.model = None
        self.pipe = None
        self.conversation_history = []
        
    def setup(self):
        """設置和載入模型"""
        print("=== 大型語言模型完整演示 ===")
        print(f"正在載入模型: {self.model_id}")
        print("這可能需要幾分鐘時間...")
        
        try:
            # 載入 tokenizer 和 model
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self.model = AutoModelForCausalLM.from_pretrained(self.model_id)
            
            # 建立 pipeline
            device = 0 if torch.cuda.is_available() else -1
            self.pipe = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                device=device
            )
            
            print("✅ 模型載入成功！")
            print(f"📊 詞彙量: {self.tokenizer.vocab_size:,}")
            print(f"🖥️  設備: {'GPU' if device == 0 else 'CPU'}")
            return True
            
        except Exception as e:
            print(f"❌ 模型載入失敗: {e}")
            return False
    
    def demo_tokenizer(self):
        """演示 Tokenizer 功能"""
        print("\n" + "="*50)
        print("🔤 Tokenizer 演示")
        print("="*50)
        
        # 基本資訊
        print(f"詞彙量: {self.tokenizer.vocab_size:,}")
        
        # 編碼解碼演示
        test_texts = [
            "Hello, world!",
            "你好，世界！",
            "The quick brown fox jumps over the lazy dog.",
            "人工智慧正在改變世界"
        ]
        
        for text in test_texts:
            tokens = self.tokenizer.encode(text)
            decoded = self.tokenizer.decode(tokens)
            
            print(f"\n原文: {repr(text)}")
            print(f"Token 數量: {len(tokens)}")
            print(f"Token IDs: {tokens[:10]}{'...' if len(tokens) > 10 else ''}")
            print(f"解碼結果: {repr(decoded)}")
            print(f"一致性: {'✅' if text == decoded else '❌'}")
    
    def demo_text_generation(self):
        """演示文本生成功能"""
        print("\n" + "="*50)
        print("📝 文本生成演示")
        print("="*50)
        
        prompts = [
            "The future of artificial intelligence is",
            "Once upon a time, in a magical forest",
            "Python is a programming language that",
            "Climate change is one of the most important"
        ]
        
        strategies = [
            {"name": "貪心解碼", "params": {"do_sample": False}},
            {"name": "Top-k 採樣", "params": {"do_sample": True, "top_k": 5}},
            {"name": "Top-p 採樣", "params": {"do_sample": True, "top_p": 0.9}}
        ]
        
        for prompt in prompts[:2]:  # 只演示前兩個 prompt
            print(f"\n📝 Prompt: {repr(prompt)}")
            
            for strategy in strategies:
                print(f"\n  🎯 {strategy['name']}:")
                try:
                    result = self.pipe(
                        prompt,
                        max_new_tokens=30,
                        temperature=0.7,
                        **strategy['params']
                    )
                    
                    generated_text = result[0]['generated_text']
                    new_text = generated_text[len(prompt):].strip()
                    print(f"     {repr(new_text)}")
                    
                except Exception as e:
                    print(f"     ❌ 生成失敗: {e}")
    
    def demo_chat_system(self):
        """演示對話系統"""
        print("\n" + "="*50)
        print("💬 對話系統演示")
        print("="*50)
        
        # 創建聊天機器人
        chatbot = ChatBot("你是一個友善且有用的 AI 助手。")
        
        # 模擬對話
        conversations = [
            "你好，你是誰？",
            "你能做什麼？",
            "請告訴我一個關於 AI 的有趣事實",
            "謝謝你的分享！"
        ]
        
        print("🤖 開始對話演示...")
        
        for user_input in conversations:
            print(f"\n👤 用戶: {user_input}")
            
            try:
                ai_response = chatbot.chat(user_input, self.pipe)
                print(f"🤖 AI: {ai_response}")
            except Exception as e:
                print(f"🤖 AI: ❌ 回應生成失敗: {e}")
        
        # 顯示對話歷史
        print(f"\n📋 對話歷史 ({len(chatbot.conversation_history)} 條訊息):")
        for i, msg in enumerate(chatbot.conversation_history[-6:]):  # 只顯示最後6條
            role_emoji = "👤" if msg["role"] == "user" else "🤖"
            print(f"  {i+1}. {role_emoji} {msg['role']}: {msg['content'][:50]}...")
    
    def demo_interactive_chat(self):
        """演示互動式聊天（模擬）"""
        print("\n" + "="*50)
        print("🎮 互動式聊天演示 (模擬)")
        print("="*50)
        
        chatbot = ChatBot("你是一個專業的程式設計助手，擅長解答技術問題。")
        
        # 模擬用戶輸入
        simulated_inputs = [
            "如何開始學習機器學習？",
            "Python 和 R 哪個更適合數據分析？",
            "什麼是深度學習？",
            "再見"
        ]
        
        print("💡 提示: 在實際使用中，可以用 input() 函數獲取用戶輸入")
        print("🔄 模擬互動式對話...")
        
        for user_input in simulated_inputs:
            print(f"\n👤 [模擬輸入]: {user_input}")
            
            if user_input.lower() in ['再見', 'bye', 'exit', 'quit']:
                print("🤖 AI: 再見！感謝使用，祝你學習愉快！")
                break
            
            try:
                ai_response = chatbot.chat(user_input, self.pipe)
                print(f"🤖 AI: {ai_response}")
            except Exception as e:
                print(f"🤖 AI: ❌ 抱歉，我遇到了一些技術問題: {e}")
    
    def demo_performance_analysis(self):
        """演示性能分析"""
        print("\n" + "="*50)
        print("⚡ 性能分析")
        print("="*50)
        
        test_prompt = "Artificial intelligence is"
        
        # 測試不同方法的性能
        methods = [
            ("Pipeline 方法", self._pipeline_generation),
            ("手動生成方法", self._manual_generation)
        ]
        
        for method_name, method_func in methods:
            print(f"\n🔬 測試 {method_name}:")
            
            try:
                start_time = time.time()
                result = method_func(test_prompt)
                end_time = time.time()
                
                duration = end_time - start_time
                print(f"   ⏱️  耗時: {duration:.2f} 秒")
                print(f"   📄 結果: {repr(result[:60])}...")
                
            except Exception as e:
                print(f"   ❌ 測試失敗: {e}")
    
    def _pipeline_generation(self, prompt):
        """使用 Pipeline 生成"""
        result = self.pipe(prompt, max_new_tokens=20, do_sample=True, top_k=5)
        return result[0]['generated_text'][len(prompt):]
    
    def _manual_generation(self, prompt):
        """手動生成"""
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=20,
                do_sample=True,
                top_k=5,
                pad_token_id=self.tokenizer.eos_token_id
            )
        return self.tokenizer.decode(outputs[0][len(input_ids[0]):], skip_special_tokens=True)
    
    def run_full_demo(self):
        """運行完整演示"""
        if not self.setup():
            return
        
        print("\n🚀 開始完整演示...")
        
        try:
            self.demo_tokenizer()
            self.demo_text_generation()
            self.demo_chat_system()
            self.demo_interactive_chat()
            self.demo_performance_analysis()
            
            print("\n" + "="*50)
            print("🎉 演示完成！")
            print("="*50)
            print("📚 你已經學會了:")
            print("  ✅ Tokenizer 的使用")
            print("  ✅ 文本生成技術")
            print("  ✅ 對話系統實現")
            print("  ✅ 性能優化方法")
            print("\n💡 接下來你可以:")
            print("  🔧 調整生成參數")
            print("  🎨 設計自己的 Chat Template")
            print("  🚀 嘗試不同的模型")
            print("  📱 開發實際應用")
            
        except Exception as e:
            print(f"\n❌ 演示過程中出現錯誤: {e}")

class ChatBot:
    """聊天機器人類"""
    
    def __init__(self, system_message="你是一個有用的助手。"):
        self.system_message = system_message
        self.conversation_history = []
    
    def add_message(self, role, content):
        """添加訊息到對話歷史"""
        self.conversation_history.append({"role": role, "content": content})
    
    def format_chat_prompt(self):
        """格式化對話 prompt"""
        formatted = f"<|start_header_id|>system<|end_header_id|>\n\n{self.system_message}<|eot_id|>"
        
        for message in self.conversation_history:
            role = message["role"]
            content = message["content"]
            formatted += f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"
        
        formatted += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return formatted
    
    def chat(self, user_message, pipe):
        """進行對話"""
        # 添加用戶訊息
        self.add_message("user", user_message)
        
        # 生成 prompt
        prompt = self.format_chat_prompt()
        
        # 生成回應
        result = pipe(
            prompt,
            max_new_tokens=80,
            do_sample=True,
            top_k=10,
            temperature=0.7
        )
        
        # 提取 AI 回應
        generated_text = result[0]['generated_text']
        ai_response = generated_text[len(prompt):].split("<|eot_id|>")[0].strip()
        
        # 添加 AI 回應到歷史
        self.add_message("assistant", ai_response)
        
        return ai_response

def main():
    """主函數"""
    print("🎯 大型語言模型基本原理演示")
    print("📖 這個程式將展示語言模型的各種功能")
    print("⚠️  注意: 首次運行需要下載模型，請確保網路連接正常")
    
    # 創建演示實例
    demo = LLMDemo()
    
    # 運行完整演示
    demo.run_full_demo()

if __name__ == "__main__":
    main()
