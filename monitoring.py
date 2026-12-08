"""Token and end-to-end latency measurements; no GPU/energy monitoring."""
import time


def start_timer():
    """Start a monotonic wall-clock timer."""
    return time.perf_counter()


def stop_timer(start_time):
    """Return elapsed seconds."""
    return time.perf_counter() - start_time


def extract_token_usage(response):
    """Read token counts reported by Ollama; do not estimate."""
    inp, out = response.prompt_eval_count, response.eval_count
    if type(inp) is not int or type(out) is not int or inp < 0 or out < 0:
        raise ValueError('Ollama response has no valid token counts.')
    return {'input_tokens': inp, 'output_tokens': out, 'total_tokens': inp + out}


def calculate_schema_overhead(input_tokens, baseline_tokens):
    """Extra reported input tokens, including tool-related prompt formatting."""
    return input_tokens - baseline_tokens