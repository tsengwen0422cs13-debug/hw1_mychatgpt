import os
from flask import Flask, render_template, request, Response
from openai import OpenAI
from dotenv import load_dotenv

# 載入 .env 檔案中的環境變數 (隱藏 API Key)
load_dotenv()

app = Flask(__name__)
# 初始化 OpenAI 客戶端
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    
    # 接收前端傳來的參數 (滿足功能 1, 3, 5)
    model = data.get("model", "gpt-4o-mini")
    temperature = float(data.get("temperature", 0.7))
    top_p = float(data.get("top_p", 1.0))
    messages = data.get("messages", [])

    # 生成串流回應的 Generator 函數 (滿足功能 4: Streaming)
    def generate():
        try:
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                top_p=top_p,
                stream=True # 開啟串流模式
            )
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    # 將每個生成的字串即時 yield 出去
                    yield chunk.choices[0].delta.content
        except Exception as e:
            yield f"\n[發生錯誤]: {str(e)}"

    # 以 event-stream 格式回傳，讓前端能逐字接收
    return Response(generate(), mimetype="text/event-stream")

if __name__ == "__main__":
    app.run(debug=True, port=5000)