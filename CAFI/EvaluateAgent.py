
import openai
import json
import logging
import re
from 创新点.client import call_openai_api

logger = logging.getLogger(__name__)


class ReflectionAgent:
    def __init__(self, api_key):
        self.api_key = api_key
        self.client = openai.OpenAI(api_key=api_key, base_url="https://api.gptapi.us/v1")

    def _create_simplified_evaluation_prompt(self, da_decision: str, da_explanation: str) -> str:
        """
        构建简化的评估 Prompt，仅基于 DA 的输出。
        """
        prompt = f"""
        ### Role
        You are an AI Quality Analyst reviewing an irony detection output.
        
        ### Input
        **Decision:** {da_decision}
        **Explanation:** ```{da_explanation}```
        
        ### Instruction
        Analyze the provided Explanation for quality (clarity, soundness, justification) and contradictions (internal or vs. Decision). Then, generate a JSON object based on these rules:
        
        1.  **`needs_reflection` Field:**
            - Set to the string `"true"` if the Explanation quality is low OR if significant contradictions are found.
            - Otherwise, set to the string `"false"`.
        2.  **Feedback Fields (`ca_feedback`, `sa_feedback`, `ra_feedback`):**
            - **If `needs_reflection` is `"true"`**: Provide brief suggestions for upstream prompts (Context, Semantic, Rhetoric) targeting weaknesses seen *only* in the Explanation. Use `""` for agents where no specific feedback applies.
            - **If `needs_reflection` is `"false"`**: All three feedback fields MUST be empty strings (`""`).
        
        ### Output Format (Return ONLY a valid JSON object):
        ```json
        {{
          "needs_reflection": "true" or "false", // String value
          "ca_feedback": "...", // Suggestion or empty string
          "sa_feedback": "...", // Suggestion or empty string
          "ra_feedback": "..."  // Suggestion or empty string
        }}
        ```
        """
        return prompt.strip()

    def evaluate_da_output(self, final_judgment, final_reasoning_step, loop_counter) -> dict:
        """
        Evaluates only the DA's output to determine need for reflection and generate prompt feedback.

        Args:
            da_result: Result dictionary from FinalDecisionAgent.
                       Requires {'decision': 'yes/no/unknown', 'explanation': '...'}.

        Returns:
            A dictionary with keys: needs_reflection (bool), ca_feedback (str|None),
            sa_feedback (str|None), ra_feedback (str|None).
            Returns a default error structure on failure.
        """

        if loop_counter >= 1:
            return self._get_simplified_error_output('None')

        da_decision = final_judgment
        da_explanation = final_reasoning_step

        if not da_decision or not da_explanation:
            logger.error("DA result dictionary missing 'decision' or 'explanation'. Cannot evaluate.")
            return self._get_simplified_error_output("DA result missing required keys.")


        if re.search(r"\bunknow\b", final_judgment, re.IGNORECASE):
            da_decision = 'no'
        else:
            if re.search(r"\byes\b", final_judgment, re.IGNORECASE):
                da_decision = 'yes'
            else:
                da_decision = 'no'

        prompt = self._create_simplified_evaluation_prompt(da_decision, da_explanation)

        try:
            logger.info("Calling LLM for Simplified ReflectionAgent evaluation...")
            # --- LLM 调用 ---
            response_text = call_openai_api(self.client, prompt)
            # --- 结束 LLM 调用 ---

            logger.debug(f"Simplified RAEgent raw response: {response_text}")

            # --- 解析和验证 JSON ---
            match = re.search(r"```json\s*(\{.*?\})\s*```", response_text, re.DOTALL)
            if match:
                json_str = match.group(1)
            else:
                json_str = response_text.strip()
                json_start = json_str.find('{')
                json_end = json_str.rfind('}')
                if json_start != -1 and json_end != -1: json_str = json_str[json_start:json_end + 1]

            evaluation_output = json.loads(json_str)

            required_keys = ["needs_reflection", "ca_feedback", "sa_feedback", "ra_feedback"]
            if not all(key in evaluation_output for key in required_keys):
                raise ValueError("Simplified RAEgent output missing required keys.")

            # 将 null 或空字符串标准化为 None (或者保持为空字符串，看 Coordinator 如何处理)
            for key in ["ca_feedback", "sa_feedback", "ra_feedback"]:
                if evaluation_output[key] is None or evaluation_output[key].strip() == "":
                    evaluation_output[key] = ""  # 或者 ""
            # --- 结束验证 ---

            logger.info(
                f"Simplified RAEgent evaluation completed. Needs reflection: {evaluation_output['needs_reflection']}")
            return evaluation_output

        except json.JSONDecodeError as e:
            logger.error(f"Error decoding Simplified RAEgent JSON: {e}\nRaw response was: {response_text}")
            return self._get_simplified_error_output(f"JSON Decode Error: {e}")
        except Exception as e:
            logger.error(f"An unexpected error occurred during Simplified RAEgent evaluation: {e}")
            return self._get_simplified_error_output(f"Unexpected Error: {e}")

    def _get_simplified_error_output(self, error_message: str) -> dict:
        """返回简化的错误信息字典"""
        return {
            "needs_reflection": 'false',  # 出错时不触发
            "ca_feedback": "",
            "sa_feedback": "",
            "ra_feedback": "",
            "error_message": error_message
        }
