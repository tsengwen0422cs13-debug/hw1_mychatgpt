import os
import json
import ast
import operator
from datetime import datetime

from flask import Flask, render_template, request, Response
from openai import OpenAI
from dotenv import load_dotenv

# 載入 .env 檔案中的環境變數，避免 API Key 寫死在程式碼裡
load_dotenv()

app = Flask(__name__)

# 初始化 OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 長期記憶儲存檔案
MEMORY_FILE = "memory_store.json"


# ============================================================
# Long-term Memory 長期記憶
# ============================================================

def load_memory():
    """讀取長期記憶"""
    if not os.path.exists(MEMORY_FILE):
        return []

    with open(MEMORY_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def save_memory(memory):
    """儲存長期記憶"""
    with open(MEMORY_FILE, "w", encoding="utf-8") as file:
        json.dump(memory, file, ensure_ascii=False, indent=2)


def add_memory(content):
    """新增一筆長期記憶"""
    memory = load_memory()

    memory.append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "content": content
    })

    save_memory(memory)


def clear_memory():
    """清除所有長期記憶"""
    save_memory([])


def memory_to_system_prompt():
    """
    把長期記憶轉成 system prompt，
    每次送給模型時，模型就能參考之前記住的資訊。
    """
    memory = load_memory()

    if not memory:
        return ""

    memory_text = ""
    for item in memory:
        memory_text += f"- {item['content']}\n"

    return (
        "以下是使用者的長期記憶，回答時可以自然參考，"
        "但不要每次都刻意說出你正在使用記憶。\n"
        f"{memory_text}"
    )


# ============================================================
# Tool Use 工具使用：安全計算機
# ============================================================

ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_calculate(expression):
    """
    安全版計算機。
    不直接使用 eval，避免使用者輸入奇怪的 Python 指令。
    """

    expression = expression.replace("^", "**")

    def eval_node(node):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("只支援數字計算")

        if isinstance(node, ast.BinOp):
            left = eval_node(node.left)
            right = eval_node(node.right)

            op_type = type(node.op)
            if op_type not in ALLOWED_OPERATORS:
                raise ValueError("不支援這個運算符號")

            return ALLOWED_OPERATORS[op_type](left, right)

        if isinstance(node, ast.UnaryOp):
            operand = eval_node(node.operand)

            op_type = type(node.op)
            if op_type not in ALLOWED_OPERATORS:
                raise ValueError("不支援這個運算符號")

            return ALLOWED_OPERATORS[op_type](operand)

        raise ValueError("算式格式錯誤")

    tree = ast.parse(expression, mode="eval")
    return eval_node(tree.body)


def use_tool_if_needed(user_text):
    """
    判斷使用者是否要呼叫工具。
    如果有工具可以處理，就直接回傳工具結果。
    如果沒有需要工具，就回傳 None，繼續交給 LLM。
    """

    text = user_text.strip()

    # 記住資訊
    if text.startswith("記住：") or text.startswith("記住:"):
        content = text.replace("記住：", "", 1).replace("記住:", "", 1).strip()

        if not content:
            return "請在「記住：」後面輸入要記住的內容。"

        add_memory(content)
        return f"已經幫你記住：{content}"

    if text.lower().startswith("remember:"):
        content = text.replace("remember:", "", 1).strip()

        if not content:
            return "Please enter something after remember:"

        add_memory(content)
        return f"Saved to long-term memory: {content}"

    # 查看長期記憶
    if text in ["我的記憶", "查看記憶", "show memory"]:
        memory = load_memory()

        if not memory:
            return "目前沒有任何長期記憶。"

        result = "目前的長期記憶：\n"
        for index, item in enumerate(memory, start=1):
            result += f"{index}. {item['content']}（{item['time']}）\n"

        return result

    # 清除長期記憶
    if text in ["清除記憶", "清空記憶", "clear memory"]:
        clear_memory()
        return "已經清除所有長期記憶。"

    # 計算機工具
    if text.startswith("calc:") or text.startswith("計算:") or text.startswith("計算："):
        expression = (
            text.replace("calc:", "", 1)
            .replace("計算:", "", 1)
            .replace("計算：", "", 1)
            .strip()
        )

        if not expression:
            return "請輸入要計算的算式，例如：calc: 123 * 456"

        try:
            answer = safe_calculate(expression)
            return f"計算結果：{answer}"
        except Exception as error:
            return f"計算失敗：{str(error)}"

    # 時間工具
    if "現在時間" in text or "current time" in text.lower():
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"目前伺服器時間是：{now}"

    return None


# ============================================================
# Auto Routing 自動模型路由
# ============================================================

def route_model(user_text, has_image, selected_model):
    """
    如果使用者選 auto，系統會自動判斷使用哪個模型。
    如果使用者手動選模型，就尊重使用者選擇。
    """

    if selected_model != "auto":
        return selected_model

    # 有圖片時，用支援圖片理解的模型
    if has_image:
        return "gpt-4o-mini"

    # 複雜任務關鍵字
    hard_keywords = [
        "解釋", "分析", "比較", "程式", "code", "debug",
        "架構", "報告", "推理", "證明", "演算法", "python",
        "c++", "java", "verilog"
    ]

    lower_text = user_text.lower()

    for keyword in hard_keywords:
        if keyword.lower() in lower_text:
            return "gpt-4o-mini"

    # 一般聊天也先使用 gpt-4o-mini
    return "gpt-4o-mini"


# ============================================================
# Multimodal 多模態圖片輸入
# ============================================================

def add_image_to_last_user_message(messages, image_base64, image_mime):
    """
    把圖片加到最後一則 user message 裡。
    OpenAI 的圖片格式是 content list：
    [
        {"type": "text", "text": "..."},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}
    ]
    """

    if not image_base64:
        return messages

    if not messages:
        messages.append({
            "role": "user",
            "content": "請分析這張圖片。"
        })

    # 找最後一則 user 訊息
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            old_content = messages[index].get("content", "")

            if isinstance(old_content, list):
                new_content = old_content
            else:
                new_content = [
                    {
                        "type": "text",
                        "text": old_content if old_content else "請分析這張圖片。"
                    }
                ]

            new_content.append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:{image_mime};base64,{image_base64}"
                }
            })

            messages[index]["content"] = new_content
            return messages

    return messages


# ============================================================
# Flask Routes
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/chat", methods=["POST"])
def chat():
    data = request.json

    selected_model = data.get("model", "auto")
    temperature = float(data.get("temperature", 0.7))
    top_p = float(data.get("top_p", 1.0))
    messages = data.get("messages", [])

    image_base64 = data.get("image_base64", "")
    image_mime = data.get("image_mime", "image/png")
    has_image = bool(image_base64)

    # 取得最後一則 user 訊息
    user_text = ""
    if messages:
        for index in range(len(messages) - 1, -1, -1):
            if messages[index].get("role") == "user":
                content = messages[index].get("content", "")
                if isinstance(content, str):
                    user_text = content
                break

    # 先檢查是否要使用工具
    tool_result = use_tool_if_needed(user_text)

    if tool_result is not None:
        return Response(tool_result, mimetype="text/plain; charset=utf-8")

    # 自動模型路由
    model = route_model(user_text, has_image, selected_model)

    # 把圖片加入 messages
    messages = add_image_to_last_user_message(messages, image_base64, image_mime)

    # 建立最後送給 LLM 的 messages
    final_messages = []

    # 加入長期記憶
    memory_prompt = memory_to_system_prompt()
    if memory_prompt:
        final_messages.append({
            "role": "system",
            "content": memory_prompt
        })

    # 加入原本的短期對話記憶
    final_messages.extend(messages)

    def generate():
        try:
            # 讓 demo 看得出來自動路由選到哪個模型
            yield f"[使用模型：{model}]\n\n"

            stream = client.chat.completions.create(
                model=model,
                messages=final_messages,
                temperature=temperature,
                top_p=top_p,
                stream=True
            )

            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content

        except Exception as error:
            yield f"\n[發生錯誤]: {str(error)}"

    return Response(generate(), mimetype="text/event-stream; charset=utf-8")


if __name__ == "__main__":
    app.run(debug=True, port=5000)