import openai
from 创新点.client import call_openai_api

api_key = 'sk-S6qVxH7C7lJS7X0Y18736aAeEd44465bAc5dE3D2E9C67cEd'

class RhetoricalAnalysisAgent:
    def __init__(self, api_key):
        self.api_key = api_key
        self.client = openai.OpenAI(api_key=api_key, base_url="https://api.gptapi.us/v1")

    def analyze_rhetoric_prompt_generate(self, text, suggestion):
        return f"""
        ### Role
        You are an expert rhetorical analyst identifying sarcasm *strictly* through rhetorical cues. Be highly cautious; direct negativity without rhetorical contradiction is **not** sarcasm.
        
        ### Instruction
        Analyze the statement for sarcasm based *only* on its rhetorical features. **You must use this checklist internally for a thorough analysis:**
        {suggestion}
        
        1.  **Common Devices Check:**
            * **Irony:** Is the literal meaning clearly the *opposite* of the intended meaning conveyed through tone or context implied by rhetoric?
            * **Hyperbole:** Is exaggeration used? If yes, does this exaggeration create **absurdity, mockery, or a clear contradiction** with reality/expectations (indicative of sarcasm), OR is it just for emphasis (not sarcasm)?
            * **Metaphor/Simile:** Is a comparison used? If yes, does the comparison create a **sharply contrasting or mocking tone**, suggesting a non-literal sarcastic intent?
            * **Understatement (Litotes):** Is something expressed weakly to imply the opposite strongly (e.g., "He's not the sharpest tool in the shed")? Does it create ironic contrast?
            * **Contrast/Juxtaposition:** Are opposing ideas/images placed together? Does this create an **ironic or mocking effect**?
        2.  **Subtle Devices Check:**
            * **Sarcastic Question:** Is a question asked where the answer is obviously the opposite, used to mock or criticize?
            * **Sarcastic Hypothetical/Analogy:** Is an absurd or far-fetched scenario/comparison presented to mock the real situation?
        3.  **Overall Rhetorical Impact:**
            * Considering any devices found, do they collectively **force a non-literal interpretation** that is clearly mocking or contradictory?
            * Or, despite potential devices, does the overall rhetorical effect remain compatible with a literal, non-sarcastic reading or simple emphasis/negativity? If the rhetorical reading isn't *clearly* sarcastic, lean NO.
        
        ### Input:{text}
        
        ### Output Format
        SARCASTIC?: <YES/NO>
        REASONING STEP: <Provide a concise (1-2 sentence) justification focusing on the *key rhetorical finding*. **Specify if a particular rhetorical device signaling sarcasm (e.g., clear irony, contradictory hyperbole) was found.** If no such cues were present, state that the rhetoric lacks sarcastic indicators or supports a literal reading.>
        
        """


    def analyze_rhetoric_prompt_MustARD_generate(self, text, context, suggestion):
        return f"""
        ### Role
        You are an expert rhetorical analyst identifying sarcasm *strictly* through rhetorical cues **in the target utterance**, using dialogue history as context. Be highly cautious; direct negativity without rhetorical contradiction is **not** sarcasm.
        
        ### Instruction
        Analyze the **target utterance** for sarcasm based *only* on its rhetorical features, using the provided `Context` (dialogue history) to interpret function. **You must use this checklist internally for a thorough analysis:**
        {suggestion}
        
        1.  **Common Devices Check (in Target Utterance):** Scan the `Target Utterance` for devices:
            * **Irony:** Is the literal meaning clearly the *opposite* of intended meaning *given the Context*?
            * **Hyperbole:** Is exaggeration used? If yes, does it create **absurdity, mockery, or clear contradiction** with reality/expectations *established in the Context*? Or just emphasis?
            * **Metaphor/Simile:** Does the comparison create a **sharply contrasting or mocking tone** *relative to the Context*?
            * **Understatement (Litotes):** Does it create ironic contrast *with the situation in the Context*?
            * **Contrast/Juxtaposition:** Does the contrast (within the utterance or with the context) create an **ironic or mocking effect**?
        2.  **Subtle Devices Check (in Target Utterance):** Scan the `Target Utterance` for:
            * **Sarcastic Question:** Does the question imply the opposite answer for mockery, *based on the Context*?
            * **Sarcastic Hypothetical/Analogy:** Is an absurd scenario presented to mock the situation *described in the Context*?
        3.  **Overall Rhetorical Impact:**
            * Considering devices found *in the Target Utterance* and interpreted *using the Context*, do they collectively **force a non-literal interpretation** that is clearly mocking or contradictory?
            * Or, does the overall rhetorical effect remain compatible with a literal reading or non-sarcastic emphasis *within the established dialogue flow*? If not *clearly* sarcastic via rhetoric, lean NO.
        
        ### Input:
        **Target Utterance:** {text}
        **Context:** {context}
        
        ### Output Format
        SARCASTIC?: <YES/NO>
        REASONING STEP: <Provide a concise (1-2 sentence) justification focusing on the *key rhetorical finding in the Target Utterance*. **Specify if a device signaling sarcasm *in this context* was found.** (e.g., "YES: Clear irony found in target utterance given the preceding dialogue context," "NO: Hyperbole in target utterance likely non-sarcastic emphasis based on context," "NO: Target utterance lacks clear rhetorical sarcasm signals").>
        
        """

    def analyze_rhetoric(self, text, suggestion):
        prompt = self.analyze_rhetoric_prompt_generate(text, suggestion)
        response = call_openai_api(self.client, prompt)
        full_response = response.strip()

        sarcasm_marker = "SARCASTIC?:"
        reasoning_marker = "REASONING STEP:"
        sarcasm_judgment = "UNKNOWN"
        reasoning_step = ""

        if sarcasm_marker in full_response:
            sarcasm_part = full_response.split(sarcasm_marker, 1)[1]
            sarcasm_judgment = sarcasm_part.strip().split("\n")[0]

        if reasoning_marker in full_response:
            reasoning_step = full_response.split(reasoning_marker, 1)[1].strip()

        return sarcasm_judgment.strip(), reasoning_step.strip()

    def analyze_rhetoric_MustARD(self, text, context, suggestion):
        prompt = self.analyze_rhetoric_prompt_MustARD_generate(text, context, suggestion)
        response = call_openai_api(self.client, prompt)
        full_response = response.strip()

        sarcasm_marker = "SARCASTIC?:"
        reasoning_marker = "REASONING STEP:"
        sarcasm_judgment = "UNKNOWN"
        reasoning_step = ""

        if sarcasm_marker in full_response:
            sarcasm_part = full_response.split(sarcasm_marker, 1)[1]
            sarcasm_judgment = sarcasm_part.strip().split("\n")[0]

        if reasoning_marker in full_response:
            reasoning_step = full_response.split(reasoning_marker, 1)[1].strip()

        return sarcasm_judgment.strip(), reasoning_step.strip()

    def analyze(self, text, suggestion):
        sarcasm_judgment, reasoning_step = self.analyze_rhetoric(text, suggestion)

        return sarcasm_judgment.strip(), reasoning_step.strip()

    def analyze_MustARD(self, text, context, suggestion):
        sarcasm_judgment, reasoning_step = self.analyze_rhetoric_MustARD(text, context, suggestion)

        return sarcasm_judgment.strip(), reasoning_step.strip()

