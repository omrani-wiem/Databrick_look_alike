import os
from langchain_groq import ChatGroq

from config import GROQ_MODEL


def make_llm():
    return ChatGroq(model=GROQ_MODEL, temperature=0, max_tokens=800,
                    api_key=os.environ["GROQ_API_KEY"])
