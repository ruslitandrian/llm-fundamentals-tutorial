# -*- coding: utf-8 -*-
"""
大型語言模型的基本原理演示 - 01 環境設置和安裝

這份程式是為了說明大型語言模型的基本原理所撰寫的示範程式，
目的是透過執行此程式，讓學習者能更清楚理解大型語言模型的基本概念。

本文件包含：
1. 環境設置說明
2. 套件安裝
3. HuggingFace Token 設置
4. 模型和 Tokenizer 下載

執行前注意事項：
- 需要 GPU 支援（建議使用 A100 或 T4 GPU）
- 需要 HuggingFace Token
- 模型下載可能需要數分鐘時間
"""

# 安裝必要套件
# pip install：呼叫 pip 套件管理器來安裝或升級套件
# -U (--upgrade)：若已安裝就升級到最新版，否則就安裝
import subprocess
import sys
import os
from dotenv import load_dotenv
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM

def install_packages():
    """安裝必要的套件"""
    packages = ['transformers', 'python-dotenv']
    
    print("正在安裝必要套件...")
    for package in packages:
        try:
            print(f"正在安裝 {package}...")
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-U', package])
            print(f"✅ {package} 安裝成功")
        except subprocess.CalledProcessError as e:
            print(f"❌ {package} 安裝失敗: {e}")
            print("請手動執行: pip install -U transformers python-dotenv")
    
    print("套件安裝完成！")

# 執行安裝
install_packages()

"""
接下來的幾個步驟稍微繁瑣，是整份程式中最枯燥的部分，請大家耐心完成。
完成後，我們探索大型語言模型運作原理的旅程就可以開始了。

以下程式碼將登入 HuggingFace Hub，以便接下來取得模型。
但在此之前，我們需先取得 Hugging Face 的「Token」（此處的 Token 指的是認證憑證，與生成式 AI 中的 token 無關）。

有關 HuggingFace Token 的取得與使用方式，請參閱助教作業一說明投影片：
https://docs.google.com/presentation/d/1lgTqhmIeG3cXvo5R1xapGo0W8U4Ztr6Ea6FhIlALJ3o/edit?slide=id.g3782c1c496c_0_164#slide=id.g3782c1c496c_0_164
"""

# 載入環境變數
load_dotenv('config.env')

# 從環境變數讀取 HuggingFace Token
huggingface_token = os.getenv('HUGGINGFACE_TOKEN')

if huggingface_token:
    try:
        login(token=huggingface_token)
        print("HuggingFace 登入成功！")
    except Exception as e:
        print(f"HuggingFace 登入失敗: {e}")
        print("請檢查 config.env 文件中的 HUGGINGFACE_TOKEN 是否正確")
else:
    print("請先設置你的 HuggingFace Token")
    print("1. 編輯 config.env 文件")
    print("2. 將 HUGGINGFACE_TOKEN 設置為你的實際 token")
    print("3. 或者前往 https://huggingface.co/settings/tokens 創建新的 Access Token")

"""
你可以在 Hugging Face 上找到各式各樣的開源模型 (https://huggingface.co/models)

在這裡我們使用 Meta 的 Llama-3.2-3B-Instruct 模型 (https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)

如果你之前沒有使用過這個模型，在上述頁面中你可能會看到一行提示：
「You need to agree to share your contact information to access this model」。
這是因為使用 Llama 模型需要先簽署使用者同意書（並不是每個模型都需要簽署同意書）。
請依照該頁面上的指示完成簽署，之後你會收到一封通知信，告知審查是否通過，通過後才能開始使用。
請注意並不是申請以後就馬上可以用，這個審核過程有時可能需要數個小時。

執行以下程式碼後，我們會從 Hugging Face Hub 下載 `tokenizer` 和 `model` 兩個物件。
`tokenizer` 紀錄了模型所使用的 token，而 `model` 則儲存了模型的參數。
下載過程可能需要數分鐘，請耐心等候；如果你選擇下載更大的模型，所需時間也會相對更長。
"""

# 從環境變數讀取模型 ID，如果沒有則使用預設值
model_id = os.getenv('MODEL_ID', 'meta-llama/Llama-3.2-3B-Instruct')

# 只要更換 model ID 就可以換成其他模型了
# 假設 3B 模型太大，你可能會想要換成 1B 的模型 (https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct)
# 你只需要把上面的 "meta-llama/Llama-3.2-3B-Instruct" 換成 "meta-llama/Llama-3.2-1B-Instruct" 即可
# 或是如果你想要用 Google 的 gemma (https://huggingface.co/google/gemma-3-4b-it)
# 你只需要把上面的 "meta-llama/Llama-3.2-3B-Instruct" 換成 "google/gemma-3-4b-it" 即可
# 總之，從今天開始，HuggingFace 上的模型隨便你使用 :)

print(f"正在下載模型：{model_id}")
print("這可能需要幾分鐘時間，請耐心等候...")

# 下載 tokenizer 和 model
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(model_id)

print("模型下載完成！")
print(f"Tokenizer 詞彙量：{tokenizer.vocab_size}")

"""
到這裡為止，你已經準備好 tokenizer 和 model，我們探索大型語言模型運作原理的旅程可以正式開始了。

接下來請執行其他教學文件：
- 02_Tokenizer基礎操作.py：學習 tokenizer 的使用方法
- 03_模型基本操作和文本生成.py：學習模型的基本操作
- 04_Chat_Template和對話系統.py：學習對話系統的實現
- 05_高級功能和Pipeline.py：學習高級功能
- 06_完整演示.py：完整的演示程式
"""

if __name__ == "__main__":
    print("環境設置完成！可以開始學習大型語言模型了！")
