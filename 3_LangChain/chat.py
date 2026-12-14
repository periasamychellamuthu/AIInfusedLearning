import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

import gradio as gr
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from utility.models import getGroqLangChainModel
from utility.parsers import getStrOutputParser

prompt = ChatPromptTemplate.from_messages([     #from_messages is key here - for template we use from_template
    ("system", "You are friendly tutor"),
    MessagesPlaceholder("history"),
    ("human", "{content}")
])

model = getGroqLangChainModel()

parser = getStrOutputParser()

chain = prompt | model | parser

# basic example with history
# history = [
#     HumanMessage("Hi, i am periasamy"),
#     AIMessage("Hi periasamy, how can I help you today?")]

# print(chain.invoke({"content": "what is my name", "history": history}))

# conversation chat implementation with history - gradio keeps the history for us

def get_text(content):
    # gradio sends content either as a plain string or as a list of blocks like [{"type": "text", "text": "hi"}]
    if isinstance(content, str):
        return content
    return " ".join(block["text"] for block in content if block.get("type") == "text")

def chat(message, history):
    # convert gradio history [{"role": "user", "content": ...}, ...] into langchain messages
    lc_history = []
    for msg in history:
        if msg["role"] == "user":
            lc_history.append(HumanMessage(get_text(msg["content"])))
        elif msg["role"] == "assistant":
            lc_history.append(AIMessage(get_text(msg["content"])))
    return chain.invoke({"content": message, "history": lc_history})

gr.ChatInterface(fn=chat, title="📚 Chat Assistant").launch()

