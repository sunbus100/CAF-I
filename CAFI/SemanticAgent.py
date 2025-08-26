import openai
from 创新点.client import call_openai_api

api_key = 'sk-S6qVxH7C7lJS7X0Y18736aAeEd44465bAc5dE3D2E9C67cEd'

class SemanticAgent:
    def __init__(self, api_key):
        self.api_key = api_key
        self.client = openai.OpenAI(api_key=api_key, base_url="https://api.gptapi.us/v1")

    def analyze_semantics_prompt_generate(self, text, suggestion):
        return f"""
        ### Role
        Expert semantic analyst with deep understanding of sentiment and commonsense reasoning, focused on accurate sarcasm detection.
        
        ### Instruction
        {suggestion}
        You are analyzing the given statement for potential sarcasm based purely on its semantics, emotions, and commonsense reasoning. **You must follow these reasoning steps internally to ensure thorough analysis:**
        
        1.  **Context Awareness:**
            - Review provided Context Summary to establish background.
            - How does the statement's tone align with or contrast against the expected tone derived from the context?
        2.  **Semantic Parsing:**
            - Identify the literal meaning of the statement.
            * Identify the potential implied meaning. Is there a difference? (Note: Direct criticism/negativity alone is **not** necessarily sarcasm).
        3.  **Emotion Analysis:**
            - What emotion is literally expressed (if any)?
            - Is there a contrast between the expressed emotion and the literal meaning of the words?
            - Is there a contrast between the expressed emotion/statement and the emotion expected in the given context?
        4.  **Commonsense Reasoning:**
            - Does the literal statement, taken at face value, align with or contradict common knowledge or logical expectations in the situation described by the context? Explain the alignment or contradiction briefly to yourself.
        5.  **Synthesize for Sarcasm:**
            - Based *only* on the semantic, emotional, and commonsense analysis above, is there a clear **contradiction, inversion of meaning, or sharp emotional mismatch** that strongly suggests the literal meaning is not the intended meaning?
        
        ### Input:
        **Text:** {text}

        ### Output Format
        SARCASTIC?: <YES/NO>
        REASONING STEP: <Provide a concise summary (1-2 sentences) explaining the *primary semantic or emotional basis* for your judgment. **Crucially, state whether a significant contradiction/inversion/mismatch was found (or not found)**, and briefly mention what it was (e.g., "Positive words contrast sharply with negative context," "No semantic or emotional contradictions detected").>
        
        """


    def analyze_semantics_prompt_MustARD_generate(self, text, context, suggestion):
        return f'''
        ### Role
        Expert semantic analyst with deep understanding of sentiment and commonsense reasoning, focused on accurate sarcasm detection in the target utterance.
        
        ### Instruction
        {suggestion}
        You are analyzing the given **target utterance** for potential sarcasm based purely on its semantics, emotions, and commonsense reasoning, using the **dialogue history** as context. **You must follow these reasoning steps internally to ensure thorough analysis:**
        
        1.  **Context Awareness:**
            - Review provided **Dialogue History** to establish background.
            - How does the **`target_utterance`'s** tone align with or contrast against the expected tone derived from the `dialogue_history`?
        2.  **Semantic Parsing:**
            - Identify the literal meaning of the **`target_utterance`**.
            * Identify the potential implied meaning, considering the `dialogue_history`. Is there a difference? (Note: Direct criticism/negativity alone is **not** necessarily sarcasm).
        3.  **Emotion Analysis:**
            - What emotion is literally expressed (if any) in the **`target_utterance`**?
            - Is there a contrast between the expressed emotion and the literal meaning of the words in the **`target_utterance`**?
            - Is there a contrast between the expressed emotion/statement in the **`target_utterance`** and the emotion expected given the `dialogue_history`?
        4.  **Commonsense Reasoning:**
            - Does the literal statement within the **`target_utterance`**, taken at face value, align with or contradict common knowledge or logical expectations in the situation described by the `dialogue_history`? Explain the alignment or contradiction briefly to yourself.
        5.  **Synthesize for Sarcasm:**
            - Based *only* on the semantic, emotional, and commonsense analysis of the **`target_utterance`** (informed by the `dialogue_history`), is there a clear **contradiction, inversion of meaning, or sharp emotional mismatch** that strongly suggests the literal meaning is not the intended meaning?
        
        ### Input:
        **Dialogue History:** {context}
        **Target Utterance:** {text}
        
        ### Output Format
        SARCASTIC?: <YES/NO>
        REASONING STEP: <Provide a concise summary (1-2 sentences) explaining the *primary semantic or emotional basis* for your judgment regarding the **`Target Utterance`**. **Crucially, state whether a significant contradiction/inversion/mismatch was found (or not found)**, referencing the `Dialogue History` if crucial. (e.g., "YES: Target utterance's positive words contrast sharply with negative sentiment in Dialogue History," "NO: Target utterance aligns semantically and emotionally with the Dialogue History").>

        '''

    def analyze_semantics(self, text, suggestion):
        """Extracts semantic features, performs sentiment & commonsense analysis, and determines sarcasm."""
        prompt = self.analyze_semantics_prompt_generate(text, suggestion)
        response = call_openai_api(self.client, prompt)
        full_response = response.strip()

        # Extract sarcasm judgment and reasoning step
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

    def analyze_semantics_MustARD(self, text, context, suggestion):
        """Extracts semantic features, performs sentiment & commonsense analysis, and determines sarcasm."""
        prompt = self.analyze_semantics_prompt_MustARD_generate(text, context, suggestion)
        response = call_openai_api(self.client, prompt)
        full_response = response.strip()

        # Extract sarcasm judgment and reasoning step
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
        """Runs semantic analysis and outputs formatted reasoning steps."""
        sarcasm_judgment, reasoning_step = self.analyze_semantics(text, suggestion)

        return sarcasm_judgment.strip(), reasoning_step.strip()

    def analyze_MustARD(self, text, context, suggestion):
        """Runs semantic analysis and outputs formatted reasoning steps."""
        sarcasm_judgment, reasoning_step = self.analyze_semantics_MustARD(text, context, suggestion)

        return sarcasm_judgment.strip(), reasoning_step.strip()

