import time
import logging

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
    datefmt='%m/%d/%Y %H:%M:%S',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


def call_openai_api(client, input_prompt, retries=5, wait_time=20):
    for attempt in range(retries):
        try:
            chat_completion = client.chat.completions.create(
                messages=[{
                    "role": "user",
                    "content": input_prompt,
                }],
                max_tokens=256,
                model='gpt-4o',
                stream=False
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            logger.error(f"[call_openai_api] Failed on attempt {attempt + 1}/{retries}: {e}")
            time.sleep(wait_time)

    return "ERROR"


def call_anthropic_api(client, input_prompt, max_tokens=256, retries=5, wait_time=8):
    for attempt in range(retries):
        try:
            message = client.messages.create(
                 model='claude-3-5-sonnet-20240620',
                 max_tokens=max_tokens,
                 messages=[
                     {
                         "role": "user",
                         "content": input_prompt
                     }],
             )
            if message.content and len(message.content) > 0:
                 if hasattr(message.content[0], 'text'):
                    return message.content[0].text or ""
                 else:
                    logger.error(f"Anthropic API response content block does not have 'text': {message.content[0]}")
                    return "ERROR: Unexpected Anthropic content block structure"
            logger.error(f"Anthropic API response structure unexpected or empty content: {message}")
            return "ERROR: Unexpected Anthropic response structure or empty content"

        except Exception as e:
            logger.error(f"[call_anthropic_api] Failed on attempt {attempt + 1}/{retries}: {e}")
            time.sleep(wait_time)

    return "ERROR: API call failed after multiple retries"


def call_qwen_api(client, input_prompt, retries=5, wait_time=20):
    for attempt in range(retries):
        try:
            chat_completion = client.chat.completions.create(
                messages=[{
                    "role": "user",
                    "content": input_prompt,
                }],
                max_tokens=256,
                model='qwen2-7b-instruct',
                stream=False
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            logger.error(f"[call_openai_api] Failed on attempt {attempt + 1}/{retries}: {e}")
            time.sleep(wait_time)

    return "ERROR"


def call_llama_api(client, input_prompt, retries=5, wait_time=20):
    for attempt in range(retries):
        try:
            chat_completion = client.chat.completions.create(
                messages=[{
                    "role": "user",
                    "content": input_prompt,
                }],
                max_tokens=256,
                model='llama3-8b',
                stream=False
            )
            return chat_completion.choices[0].message.content
        except Exception as e:
            logger.error(f"[call_openai_api] Failed on attempt {attempt + 1}/{retries}: {e}")
            time.sleep(wait_time)

    return "ERROR"
