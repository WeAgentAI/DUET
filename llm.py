import csv
import json
import os
import re
import requests
import time
from collections import defaultdict
from typing import Optional

######################### TODO: LLM config ######################### 
LLM_MODEL    = ""
LLM_BASE_URL = ""
LLM_HEADERS  = {}
#################################################################### 

def call_llm(messages: list, max_tokens: int = 256, temperature: float = 0.0) -> dict:
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    resp = requests.post(LLM_BASE_URL, headers=LLM_HEADERS, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()


def call_qwen(messages: list, max_tokens: int = 2048, temperature: float = 0.2) -> dict:
    payload = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "tools": FUNCTION_DEFINITIONS,
        "tool_choice": "auto",
        "chat_template_kwargs": {"enable_thinking": False},
    }
    try:
        response = requests.post(LLM_BASE_URL, headers=LLM_HEADERS, json=payload, timeout=120)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        raise Exception(f"API error: {e}")


# 
def call_llm_with_tool(messages: list,
             max_tokens: int = 1024,
             temperature: float = 0.0,
             tools: Optional[list] = None) -> dict:
    payload: Dict[str, Any] = {
        "model": LLM_MODEL,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    resp = requests.post(LLM_BASE_URL, headers=LLM_HEADERS, json=payload, timeout=120)
    resp.raise_for_status()
    return resp.json()


def call_llm_with_retry(messages: list,
                        max_tokens: int = 1024,
                        temperature: float = 0.0,
                        tools: Optional[list] = None,
                        max_retries: int = 3) -> dict:
    last: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            return call_llm_with_tool(messages, max_tokens=max_tokens,
                            temperature=temperature, tools=tools)
        except Exception as e: 
            last = e
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
    raise last


