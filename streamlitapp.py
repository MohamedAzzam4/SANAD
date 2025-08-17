import streamlit as st
from langchain_openai import ChatOpenAI
from langchain.agents import initialize_agent, Tool
import os
import re

# -------- إعداد صفحة التطبيق --------
st.set_page_config(page_title="AI Agent Chat", page_icon="🤖")

# -------- إضافة الخطوط و CSS --------
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700&display=swap');

    .chat-text {
        font-family: 'Cairo', sans-serif;
        font-size: 18px;
        line-height: 1.8;
        padding: 8px 12px;
        border-radius: 12px;
        max-width: 90%;
        display: inline-block;
        color: black; /* هنا خلينا الخط أسود */
    }
    .user-msg {
        background-color: #DCF8C6;
        text-align: right;
        float: right;
        clear: both;
    }
    .assistant-msg {
        background-color: #F1F0F0;
        text-align: left;
        float: left;
        clear: both;
    }
    </style>
""", unsafe_allow_html=True)


# -------- تعريف نموذج LLM --------
llm = ChatOpenAI(
    openai_api_key=os.environ.get("REQUESTY_API_KEY"),  # تأكد من وضع API KEY في البيئة
    openai_api_base="https://router.requesty.ai/v1",
    model="openai/gpt-4o-mini"
)

# -------- تعريف الأدوات --------
tools = [
    Tool(
        name="Example Tool",
        func=lambda x: "نتيجة الأداة",
        description="دي أداة تجريبية"
    )
]

# -------- إنشاء Agent --------
agent = initialize_agent(
    tools,
    llm,
    agent="zero-shot-react-description",
    verbose=True,
    handle_parsing_errors=True
)

# -------- تخزين المحادثة --------
if "messages" not in st.session_state:
    st.session_state.messages = []

# -------- دالة تحديد إذا النص عربي --------
def is_arabic(text):
    return re.search(r"[\u0600-\u06FF]", text) is not None

# -------- عرض المحادثة السابقة --------
for msg in st.session_state.messages:
    if msg["role"] == "user":
        align = "rtl" if is_arabic(msg["content"]) else "ltr"
        st.markdown(
            f"<div class='chat-text user-msg' style='direction:{align};'>{msg['content']}</div>",
            unsafe_allow_html=True
        )
    else:
        align = "rtl" if is_arabic(msg["content"]) else "ltr"
        st.markdown(
            f"<div class='chat-text assistant-msg' style='direction:{align};'>{msg['content']}</div>",
            unsafe_allow_html=True
        )

# -------- إدخال المستخدم --------
user_input = st.chat_input("اكتب رسالتك...")

if user_input:
    # إضافة رسالة المستخدم
    st.session_state.messages.append({"role": "user", "content": user_input})

    # الحصول على رد المساعد
    with st.spinner("جاري الرد..."):
        response = agent.run(user_input)

    # إضافة رد المساعد
    st.session_state.messages.append({"role": "assistant", "content": response})

    # إعادة تحميل الصفحة لعرض الرسائل الجديدة
    st.rerun()

