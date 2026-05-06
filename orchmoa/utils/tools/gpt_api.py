import os
import base64
import threading
import time
from typing import Optional

from openai import OpenAI

_client = None
_client_lock = threading.Lock()
_throttle_lock = threading.Lock()
_next_request_ts = 0.0

GPT_TOKEN = 'aWVx7Ppd45CiLBoiyLDpmCGv#4845'
GPT_MODEL = 'gpt-4.1-mini'
GPT_BASE_URL = 'http://v2.open.venus.oa.com/llmproxy'

# OrchMAS worker models (same OpenAI-compatible proxy; only `model` changes).
AVAILABLE_WORKER_MODELS = frozenset({
    "gpt-5.4-mini",
    "qwen3.5-397b-a17b",
    "gemma-4-31b-it",
    "gemini-3.1-flash-image",
    "kimi-k2.5",
    "gpt-4.1-mini",
})
DEFAULT_WORKER_MODEL = "gpt-5.4-mini"


def resolve_worker_model(model: Optional[str]) -> str:
    """Return a whitelisted model id; unknown or missing -> DEFAULT_WORKER_MODEL."""
    if model is None or not isinstance(model, str):
        return DEFAULT_WORKER_MODEL
    m = model.strip()
    if m in AVAILABLE_WORKER_MODELS:
        return m
    print(f"[Worker LLM] Unknown model {model!r}, using {DEFAULT_WORKER_MODEL}")
    return DEFAULT_WORKER_MODEL

TURN_PERSPECTIVES = [
    "Now adopt the perspective of a critical analyst who scrutinizes every detail for accuracy.",
    "Now adopt the perspective of a cross-domain expert who connects information from different fields.",
    "Now adopt the perspective of a skeptical fact-checker who verifies claims against evidence.",
    "Now adopt the perspective of a creative problem-solver who approaches the question from unconventional angles.",
    "Now adopt the perspective of a meticulous researcher who digs deeper into primary sources.",
    "Now adopt the perspective of a synthesis specialist who integrates scattered pieces of information into a coherent picture.",
    "Now adopt the perspective of a domain authority who draws on deep specialized knowledge.",
    "Now adopt the perspective of a logical reasoner who builds conclusions step by step from first principles.",
]


def _get_client():
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                os.environ['OPENAI_API_KEY'] = GPT_TOKEN
                _client = OpenAI(base_url=GPT_BASE_URL)
    return _client


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _is_ratelimit_error(err: str) -> bool:
    e = err.lower()
    return ("429" in e) or ("4029" in e) or ("rate limit" in e) or ("限流" in err)


def _is_unexpected_tool_call(err: str) -> bool:
    e = err.lower()
    return ("unexpected_tool_call" in e) or ("code': '4000" in e) or ('code": "4000' in e)


def _coerce_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                txt = item.get("text")
                if isinstance(txt, str):
                    parts.append(txt)
        return "\n".join(parts)
    return str(content)


def _throttle_before_request():
    """
    Global process-level throttle for Venus proxy calls.
    Default min interval is 12s (~5 req/min), configurable via ORCHMAS_MIN_INTERVAL_SEC.
    """
    global _next_request_ts
    min_interval = max(0.0, _env_float("ORCHMAS_MIN_INTERVAL_SEC", 12.0))
    if min_interval <= 0:
        return
    while True:
        with _throttle_lock:
            now = time.time()
            if now >= _next_request_ts:
                _next_request_ts = now + min_interval
                return
            wait_s = _next_request_ts - now
        time.sleep(min(wait_s, 1.0))


def _chat_create_with_retry(client, *, model: str, messages: list, timeout: int):
    max_retries = max(1, _env_int("ORCHMAS_API_RETRIES", 8))
    backoff_base = max(1.0, _env_float("ORCHMAS_BACKOFF_BASE_SEC", 8.0))
    backoff_max = max(5.0, _env_float("ORCHMAS_BACKOFF_MAX_SEC", 180.0))

    last_err = None
    for attempt in range(max_retries):
        try:
            _throttle_before_request()
            return client.chat.completions.create(
                model=model,
                messages=messages,
                timeout=timeout,
            )
        except Exception as e:
            last_err = e
            err = str(e)
            if attempt >= max_retries - 1:
                break

            if _is_ratelimit_error(err):
                sleep_s = min(backoff_max, backoff_base + (attempt * backoff_base))
            elif _is_unexpected_tool_call(err):
                sleep_s = min(backoff_max, 4.0 + 2.0 * attempt)
            else:
                sleep_s = min(backoff_max, 2.0 + 2.0 * attempt)

            print(f"[Worker LLM RETRY {attempt + 1}/{max_retries}] {e}; sleep {sleep_s:.1f}s")
            time.sleep(sleep_s)

    raise RuntimeError(f"chat.completions failed after retries: {last_err}")


def call_worker_llm(agent_role: str, prompt: str, history: str = "",
                    image_bytes: bytes = None, model: Optional[str] = None) -> tuple:
    """
    OrchMAS Worker LLM: the execution model that receives a dynamically
    generated agent_role and prompt from the policy model (coordinator).
    Optional ``model`` selects which backend model id to pass to the proxy
    (must be in ``AVAILABLE_WORKER_MODELS``; otherwise ``DEFAULT_WORKER_MODEL``).
    Returns (response_str, images_list, tool_stat).
    """
    try:
        client = _get_client()
        resolved_model = resolve_worker_model(model)
        system_msg = (
            f"You are {agent_role}. Please read the provided content "
            "(including previous conversations and the current task) "
            "and help the user complete the task or answer the question."
        )
        user_content = ""
        if history:
            user_content += f"Previous conversation context:\n{history}\n\n"
        user_content += f"Current task:\n{prompt}"

        messages = [{"role": "system", "content": system_msg}]

        if image_bytes is not None:
            b64 = base64.b64encode(image_bytes).decode('utf-8')
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": user_content},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            })
        else:
            messages.append({"role": "user", "content": user_content})

        response = _chat_create_with_retry(
            client,
            model=resolved_model,
            messages=messages,
            timeout=60,
        )
        result_text = _coerce_content(response.choices[0].message.content)
        return (result_text, [], {"success": True, "model": resolved_model})
    except Exception as e:
        print(f"[Worker LLM ERROR] {e}")
        return (
            f"[Worker LLM ERROR] API call failed: {str(e)}",
            [],
            {"success": False, "model": resolve_worker_model(model)},
        )


def generate_role(question: str) -> str:
    """
    Call GPT to generate a specialized expert role and task description
    tailored to the given question.
    Returns a string like "You are a [specific role]. Your task is to [task]."
    """
    try:
        client = _get_client()
        response = _chat_create_with_retry(
            client,
            model=GPT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Based on the following question, generate a specific expert role "
                        "and task description for an AI assistant. The output MUST follow "
                        "this exact format: 'You are a [specific expert role]. Your task is "
                        "to [specific task related to the question].' Keep it under 30 words "
                        "total. Only output the role and task sentence, nothing else.\n\n"
                        f"Question: {question}"
                    ),
                }
            ],
            timeout=30,
        )
        role = _coerce_content(response.choices[0].message.content).strip()
        role = role.strip('"').strip("'")
        if not role.lower().startswith("you are"):
            role = "You are a knowledgeable expert. Your task is to analyze the provided information and answer the question accurately."
        if not role.endswith("."):
            role += "."
        return role
    except Exception as e:
        print(f"[GPT Role Generation ERROR] {e}")
        return "You are a helpful assistant. Your task is to answer the given question based on the provided images."


def call_gpt_text_search(query: str) -> tuple:
    """
    Call GPT API for text-based search.
    Returns (result_str, images_list, tool_stat) to match the original search interface.
    """
    try:
        client = _get_client()
        response = _chat_create_with_retry(
            client,
            model=GPT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Please provide detailed and accurate information about "
                        "the following query. Be comprehensive and factual.\n\n"
                        f"Query: {query}"
                    ),
                }
            ],
            timeout=60,
        )
        result_text = _coerce_content(response.choices[0].message.content)
        tool_returned_str = (
            "[Search Results] The result of the search consists of information "
            "related to the images and the user's original question, ranked in "
            "descending order of search relevance, as demonstrated below:\n"
            f"1. Text: {result_text}\n"
        )
        return (tool_returned_str, [], {"success": True, "num_images": 0})
    except Exception as e:
        print(f"[GPT Text Search ERROR] {e}")
        return (
            f"[Search ERROR] Text API call failed: {str(e)}",
            [],
            {"success": False, "num_images": 0},
        )


def call_gpt_image_search(image_bytes: bytes) -> tuple:
    """
    Call GPT API (vision) for image-based search.
    Returns (result_str, images_list, tool_stat) to match the original search interface.
    """
    try:
        client = _get_client()
        b64 = base64.b64encode(image_bytes).decode('utf-8')
        response = _chat_create_with_retry(
            client,
            model=GPT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Please analyze this image in detail. Describe what you see, "
                                "identify any text, objects, landmarks, people, or other notable "
                                "elements. Provide any relevant factual information about the content."
                            ),
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                    ],
                }
            ],
            timeout=60,
        )
        result_text = _coerce_content(response.choices[0].message.content)
        tool_returned_str = (
            "[Search Results] The result of the search consists of information "
            "related to the images and the user's original question, ranked in "
            "descending order of search relevance, as demonstrated below:\n"
            f"1. Text: {result_text}\n"
        )
        return (tool_returned_str, [], {"success": True, "num_images": 0})
    except Exception as e:
        print(f"[GPT Image Search ERROR] {e}")
        return (
            f"[Search ERROR] Image API call failed: {str(e)}",
            [],
            {"success": False, "num_images": 0},
        )
