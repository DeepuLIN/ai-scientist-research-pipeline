import json
import os
import re
import warnings

import anthropic
import backoff
import openai
import google.generativeai as genai
from google.generativeai.types import GenerationConfig

MAX_NUM_TOKENS = 4096
CURRENT_LLMS = [
    # Recommended/current provider identifiers.
    "claude-sonnet-5",
    "gpt-5.6-luna",
    "gpt-5.6-terra",
    "gpt-5.6-sol",
    "gpt-5",
    "gpt-4o-mini",
    "gpt-4o-mini-2024-07-18",
    "gpt-4.1",
    "gpt-4.1-2025-04-14",
    "gpt-4.1-mini",
    "gpt-4.1-mini-2025-04-14",
    # Public repository alias for the official OpenRouter identifier
    # meta-llama/llama-3.1-405b-instruct.
    "llama3.1-405b",
    "bedrock/anthropic.claude-sonnet-5",
    "vertex_ai/claude-sonnet-5",
    "deepseek-v4-flash",
    "deepseek-v4-pro",
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
]

# Legacy compatibility aliases retained so existing Sakana commands continue
# to parse. Providers may have retired these identifiers; create_client emits a
# warning but never redirects one to a scientifically different model.
LEGACY_LLMS = [
    "claude-3-5-sonnet-20240620",
    "claude-3-5-sonnet-20241022",
    "gpt-4o",
    "gpt-4o-2024-05-13",
    "gpt-4o-2024-08-06",
    "gpt-4.1-nano",
    "gpt-4.1-nano-2025-04-14",
    "o1",
    "o1-2024-12-17",
    "o1-preview-2024-09-12",
    "o1-mini",
    "o1-mini-2024-09-12",
    "o3-mini",
    "o3-mini-2025-01-31",
    "bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
    "bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0",
    "bedrock/anthropic.claude-3-5-sonnet-20241022-v2:0",
    "bedrock/anthropic.claude-3-haiku-20240307-v1:0",
    "bedrock/anthropic.claude-3-opus-20240229-v1:0",
    "vertex_ai/claude-3-opus@20240229",
    "vertex_ai/claude-3-5-sonnet@20240620",
    "vertex_ai/claude-3-5-sonnet-v2@20241022",
    "vertex_ai/claude-3-sonnet@20240229",
    "vertex_ai/claude-3-haiku@20240307",
    "deepseek-chat",
    "deepseek-coder",
    "deepseek-reasoner",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash-thinking-exp-01-21",
    "gemini-2.5-pro-preview-03-25",
    "gemini-2.5-pro-exp-03-25",
]

AVAILABLE_LLMS = CURRENT_LLMS + LEGACY_LLMS

SUPPORTED_CLAUDE_MODELS = {
    "claude-sonnet-5",
    "anthropic.claude-sonnet-5",
    "claude-3-5-sonnet-20240620",
    "claude-3-5-sonnet-20241022",
    "anthropic.claude-3-sonnet-20240229-v1:0",
    "anthropic.claude-3-5-sonnet-20240620-v1:0",
    "anthropic.claude-3-5-sonnet-20241022-v2:0",
    "anthropic.claude-3-haiku-20240307-v1:0",
    "anthropic.claude-3-opus-20240229-v1:0",
    "claude-3-opus@20240229",
    "claude-3-5-sonnet@20240620",
    "claude-3-5-sonnet-v2@20241022",
    "claude-3-sonnet@20240229",
    "claude-3-haiku@20240307",
}


def get_model_request_capabilities(model):
    """Return the supported Chat Completions parameters for a model."""
    if model.startswith(("gpt-5", "o1", "o3")):
        return {
            "max_tokens_parameter": "max_completion_tokens",
            "temperature": False,
            "seed": False,
            "stop": False,
            "n": False,
            "system_role": "user" if model.startswith(("o1", "o3")) else "system",
        }
    if model.startswith(("gpt-4o", "gpt-4.1")):
        return {
            "max_tokens_parameter": "max_tokens",
            "temperature": True,
            "seed": True,
            "stop": True,
            "n": True,
            "system_role": "system",
        }
    if model == "meta-llama/llama-3.1-405b-instruct":
        return {
            "max_tokens_parameter": "max_tokens",
            "temperature": True,
            "seed": False,
            "stop": True,
            "n": True,
            "system_role": "system",
        }
    if model in {
        "deepseek-chat",
        "deepseek-coder",
        "deepseek-reasoner",
        "deepseek-v4-flash",
        "deepseek-v4-pro",
    }:
        return {
            "max_tokens_parameter": "max_tokens",
            "temperature": model != "deepseek-reasoner",
            "seed": False,
            "stop": model != "deepseek-reasoner",
            "n": False,
            "system_role": "system",
        }
    if model.startswith("gemini-"):
        return {
            "max_tokens_parameter": "max_tokens",
            "temperature": True,
            "seed": False,
            "stop": False,
            "n": False,
            "system_role": "system",
        }
    raise ValueError(f"Model {model!r} has no supported request configuration.")


def build_chat_completion_request(
    model,
    system_message,
    message_history,
    temperature,
    n_responses=1,
):
    capabilities = get_model_request_capabilities(model)
    if n_responses != 1 and not capabilities["n"]:
        raise ValueError(f"Model {model!r} does not support batched n responses.")

    request = {
        "model": model,
        "messages": [
            {"role": capabilities["system_role"], "content": system_message},
            *message_history,
        ],
        capabilities["max_tokens_parameter"]: MAX_NUM_TOKENS,
    }
    if capabilities["temperature"]:
        request["temperature"] = temperature
    if capabilities["seed"]:
        request["seed"] = 0
    if capabilities["stop"]:
        request["stop"] = None
    if capabilities["n"]:
        request["n"] = n_responses
    return request


# Get N responses from a single message, used for ensembling.
@backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APITimeoutError))
def get_batch_responses_from_llm(
        msg,
        client,
        model,
        system_message,
        print_debug=False,
        msg_history=None,
        temperature=0.75,
        n_responses=1,
):
    if msg_history is None:
        msg_history = []

    capabilities = None
    try:
        capabilities = get_model_request_capabilities(model)
    except ValueError:
        pass

    if capabilities is not None and capabilities["n"]:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        request = build_chat_completion_request(
            model,
            system_message,
            new_msg_history,
            temperature,
            n_responses=n_responses,
        )
        response = client.chat.completions.create(**request)
        content = [r.message.content for r in response.choices]
        new_msg_history = [
            new_msg_history + [{"role": "assistant", "content": c}]
            for c in content
        ]
    else:
        if capabilities is None and model not in SUPPORTED_CLAUDE_MODELS:
            raise ValueError(f"Model {model!r} is not supported.")
        content, new_msg_history = [], []
        for _ in range(n_responses):
            c, hist = get_response_from_llm(
                msg,
                client,
                model,
                system_message,
                print_debug=False,
                msg_history=msg_history,
                temperature=temperature,
            )
            content.append(c)
            new_msg_history.append(hist)

    if print_debug:
        print()
        print("*" * 20 + " LLM START " + "*" * 20)
        for j, msg in enumerate(new_msg_history[0]):
            print(f'{j}, {msg["role"]}: {msg["content"]}')
        print(content)
        print("*" * 21 + " LLM END " + "*" * 21)
        print()

    return content, new_msg_history


@backoff.on_exception(backoff.expo, (openai.RateLimitError, openai.APITimeoutError))
def get_response_from_llm(
        msg,
        client,
        model,
        system_message,
        print_debug=False,
        msg_history=None,
        temperature=0.75,
):
    if msg_history is None:
        msg_history = []

    if model in SUPPORTED_CLAUDE_MODELS:
        new_msg_history = msg_history + [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": msg,
                    }
                ],
            }
        ]
        response = client.messages.create(
            model=model,
            max_tokens=MAX_NUM_TOKENS,
            temperature=temperature,
            system=system_message,
            messages=new_msg_history,
        )
        content = response.content[0].text
        new_msg_history = new_msg_history + [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": content,
                    }
                ],
            }
        ]
    else:
        new_msg_history = msg_history + [{"role": "user", "content": msg}]
        request = build_chat_completion_request(
            model,
            system_message,
            new_msg_history,
            temperature,
        )
        response = client.chat.completions.create(**request)
        content = response.choices[0].message.content
        new_msg_history = new_msg_history + [{"role": "assistant", "content": content}]

    if print_debug:
        print()
        print("*" * 20 + " LLM START " + "*" * 20)
        for j, msg in enumerate(new_msg_history):
            print(f'{j}, {msg["role"]}: {msg["content"]}')
        print(content)
        print("*" * 21 + " LLM END " + "*" * 21)
        print()

    return content, new_msg_history


def extract_json_between_markers(llm_output):
    # Regular expression pattern to find JSON content between ```json and ```
    json_pattern = r"```json(.*?)```"
    matches = re.findall(json_pattern, llm_output, re.DOTALL)

    if not matches:
        # Fallback: Try to find any JSON-like content in the output
        json_pattern = r"\{.*?\}"
        matches = re.findall(json_pattern, llm_output, re.DOTALL)

    for json_string in matches:
        json_string = json_string.strip()
        try:
            parsed_json = json.loads(json_string)
            return parsed_json
        except json.JSONDecodeError:
            # Attempt to fix common JSON issues
            try:
                # Remove invalid control characters
                json_string_clean = re.sub(r"[\x00-\x1F\x7F]", "", json_string)
                parsed_json = json.loads(json_string_clean)
                return parsed_json
            except json.JSONDecodeError:
                continue  # Try next match

    return None  # No valid JSON found


def create_client(model):
    if model not in AVAILABLE_LLMS:
        raise ValueError(
            f"Model {model!r} is not supported. Choose one of: "
            f"{', '.join(AVAILABLE_LLMS)}"
        )

    if model in LEGACY_LLMS:
        warnings.warn(
            f"Model {model!r} is a legacy compatibility identifier and may "
            "have been retired by its provider.",
            FutureWarning,
            stacklevel=2,
        )

    if model.startswith("claude-"):
        print(f"Using Anthropic API with model {model}.")
        return anthropic.Anthropic(), model
    elif model.startswith("bedrock") and "claude" in model:
        client_model = model.split("/")[-1]
        print(f"Using Amazon Bedrock with model {client_model}.")
        return anthropic.AnthropicBedrock(), client_model
    elif model.startswith("vertex_ai") and "claude" in model:
        client_model = model.split("/")[-1]
        print(f"Using Vertex AI with model {client_model}.")
        return anthropic.AnthropicVertex(), client_model
    elif model.startswith(("gpt-", "o1", "o3")):
        print(f"Using OpenAI API with model {model}.")
        return openai.OpenAI(), model
    elif model.startswith("deepseek-"):
        print(f"Using OpenAI API with {model}.")
        return openai.OpenAI(
            api_key=os.environ["DEEPSEEK_API_KEY"],
            base_url="https://api.deepseek.com"
        ), model
    elif model == "llama3.1-405b":
        print(f"Using OpenAI API with {model}.")
        return openai.OpenAI(
            api_key=os.environ["OPENROUTER_API_KEY"],
            base_url="https://openrouter.ai/api/v1"
        ), "meta-llama/llama-3.1-405b-instruct"
    elif "gemini" in model:
        print(f"Using OpenAI API with {model}.")
        return openai.OpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
        ), model
    else:
        raise ValueError(f"Model {model} not supported.")
