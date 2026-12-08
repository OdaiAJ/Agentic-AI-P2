from ollama import Client

MODEL = "qwen3.5:9b"
TEMPERATURE = 0.0
TOP_P = 1.0
MAX_TOKENS = 256
TIMEOUT_SECONDS = 120
NUM_CTX = 16384   # fixed context size so 30 schemas are not cut off
THINK = False     # same value for every run
SYSTEM_PROMPT = "You are a helpful assistant. Use a tool when one fits the question."

client = Client(host="http://localhost:11434", timeout=TIMEOUT_SECONDS)


def ask_model(text, tools=None):
    """Send one question to Ollama. tools=None is the baseline request (output capped at 1 token)."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": text}]
    options = {"temperature": TEMPERATURE, "top_p": TOP_P,
               "num_predict": MAX_TOKENS if tools else 1, "num_ctx": NUM_CTX}
    return client.chat(model=MODEL, messages=messages, tools=tools,
                       options=options, think=THINK)
