import openai
import requests
from 创新点.client import call_openai_api
from bs4 import BeautifulSoup


api_key = 'sk-S6qVxH7C7lJS7X0Y18736aAeEd44465bAc5dE3D2E9C67cEd'

class ContextAgent:
    def __init__(self, api_key):
        self.api_key = api_key
        self.client = openai.OpenAI(api_key=api_key, base_url="https://api.gptapi.us/v1")

    def analyze_internal_context_prompt_generate(self, text):
        return f"""
    ### Instruction
    You are an expert language analyst with contextual comprehension capabilities，and able to determine if external information is needed when necessary. 
    You need to analyze the input according to the ouput schema.
    
    ### Input:{text}

    ### Output Schema
    [CORE]
    Intent: Briefly summarize the main intent or message.
    Entities: <top3_entities>

    [RELATION]
    Primary Actor: <role> → <intent>

    [ACTION] (Determine if external knowledge is needed to clarify intent.) 
    Search?: <YES/NO>  
    Search Trigger: <Explicit Reference / Cultural Context / Ambiguous Event / Other>  
    SEARCH PLAN: 'keywords' / No search  
    """

    def analyze_internal_context_MustARD_prompt_generate(self, text, dataset_context):
        return f"""
    ### Instruction
    You are an expert language analyst with contextual comprehension capabilities，and able to determine if external information is needed when necessary. 
    You need to analyze the input according to the ouput schema.
    
    ### Conversation Context:{dataset_context}

    ### Target Utterance (input):{text}
    
    ### Output Schema
    [CORE]
    Context Summary: <Summarize key details from the conversation that influence the target statement>
    Intent: Briefly summarize the main intent or message of the statement.
    Entities: <Top 3 entities mentioned or implied>
    Emotion: <Briefly describe emotional tone>

    [RELATION]
    Primary Actor: <role> → <goal or action>
    Conflict or Tension: <If there's tension among characters, briefly describe>

    [ACTION] (Determine if external knowledge is needed to clarify intent.) 
    Search?: <YES/NO>  
    Search Trigger: <Explicit Reference / Cultural Context / Ambiguous Event / Other>  
    SEARCH PLAN: 'keywords' / No search  

    ### Example Outputs
    **Conversation Context:**
    MODERATOR: The candidate has promised to cut taxes while increasing public spending.
    ANALYST 1: That sounds impossible without increasing national debt.
    **Target Utterance:**
    ANALYST 2: "Oh sure, because that plan makes complete economic sense."

    [CORE]  
    Context Summary: Analysts are debating a politician's contradictory promise. One analyst questions the financial logic.
    Intent: Sarcastic remark questioning the feasibility of an economic policy.
    Entities: Economic plan, national debt, candidate
    Emotion: strongly negative, skeptical

    [RELATION]  
    Primary Actor: Analyst 2 → criticizing unrealistic financial claims
    Conflict or Tension: Economic plan appears contradictory; sarcasm used to highlight implausibility

    [ACTION]  
    Search?: YES
    Search Trigger: Contradiction (policy feasibility)
    SEARCH PLAN: "Economic feasibility of tax cuts with increased spending"
    """

    def analyze_internal_context(self, text):
        prompt = self.analyze_internal_context_prompt_generate(text)
        response = call_openai_api(self.client, prompt)
        full_response = (response.strip())
        search_plan_marker = "SEARCH PLAN:"
        if search_plan_marker in full_response:
            internal_context, search_keywords = full_response.split(search_plan_marker, 1)
            search_keywords = search_keywords.strip()
        else:
            internal_context = full_response
            search_keywords = "No search"
        return internal_context.strip(), search_keywords.strip()


    def analyze_internal_context_MustARD(self, text, context):
        prompt = self.analyze_internal_context_MustARD_prompt_generate(text, context)
        response = call_openai_api(self.client, prompt)
        full_response = (response.strip())
        search_plan_marker = "SEARCH PLAN:"
        if search_plan_marker in full_response:
            internal_context, search_keywords = full_response.split(search_plan_marker, 1)
            search_keywords = search_keywords.strip()
        else:
            internal_context = full_response
            search_keywords = "No search"
        return internal_context.strip(), search_keywords.strip()


    def summarize_external_context_generate_prompt(self, search_result):
        return f"""
        ### Instruction:
         You have retrieved the following background knowledge from an external search:
        {search_result}
        
        Please concisely summarize the main points in 1 sentence while retaining the key information.
        """


    def summarize_external_context(self, search_result):
        prompt = self.summarize_external_context_generate_prompt(search_result)
        response = call_openai_api(self.client, prompt)
        return response.strip()

    def retrieve_external_context(self, search_plan):
        if "no search" in search_plan.lower() or not search_plan.strip():
            return "No background knowledge."
        search_url = f"https://html.duckduckgo.com/html/?q={search_plan.replace(" ", '+')}"

        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            response = requests.get(search_url, headers=headers, timeout=5)
            response.raise_for_status()  # 确保请求成功

            soup = BeautifulSoup(response.text, "html.parser")
            results = soup.find_all("a", class_="result__snippet")  # 解析搜索结果

            if not results:
                return "No relevant search results found."

            snippets = [res.get_text() for res in results[:3]]  # 获取前三个摘要
            summarized_info = self.summarize_external_context(snippets)
            return summarized_info

        except requests.exceptions.RequestException as e:
            return f"External search failed: {str(e)}"

    def analyze_sarcasm_based_on_context(self, text, internal_context, external_context, suggestion):
        prompt = f"""
        ### Task
        You are an expert sarcasm analyst focusing on contextual interpretation. Carefully analyze the given text using its internal context and external background knowledge. Remember: direct negativity isn't sarcasm, and critically insufficient context means "NO".
        {suggestion}
        **Internally, you must evaluate using these points:**
        
        1.  **Intended Meaning (Internal Context):** What meaning does the statement likely intend *within* the flow of the `internal_context` provided?
        2.  **Surface vs. Implied Meaning Comparison:** Explicitly compare the statement's literal surface meaning with the intended meaning derived from internal context and `external_context`. Is there a gap or **inconsistency**?
        3.  **Background Knowledge Impact:** How does the `external_context` (background knowledge) confirm, modify, or contradict the literal interpretation of the statement?
        4.  **Identify Inconsistencies:** Based on the comparisons above, clearly identify any specific **contrasts or inconsistencies** between the statement and the broader context (internal or external).
        5.  **Sufficiency Check:** Is the available context sufficient to confidently determine an implied meaning that contradicts the literal one? If context is critically lacking, lean towards NO.
        
        ### Input
        Text: {text}
        Internal contextual information of text: {internal_context}
        External Background Knowledge: {external_context}
        
        ### Output Format
        SARCASTIC?: <YES/NO>
        REASONING STEP: <Provide a concise justification (1-2 sentences). **Crucially, state whether a significant inconsistency between the statement and its context was identified (or not identified).** If found, briefly describe the nature of the inconsistency (e.g., "Statement contradicts known facts in external context," "Positive statement clashes with negative internal context"). If context was insufficient, state that.>
       
        """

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

    def analyze_sarcasm_based_on_context_MustARD(self, text, internal_context, external_context, suggestion):
        prompt = f"""
        ### Task
        You are an expert sarcasm analyst focusing on contextual interpretation. Carefully analyze the given text using its internal context and external background knowledge. Remember: direct negativity isn't sarcasm, and critically insufficient context means "NO".
        {suggestion}
        **Internally, you must evaluate using these points:**
        
        1.  **Intended Meaning (Internal Context):** What meaning does the statement likely intend *within* the flow of the `internal_context` provided?
        2.  **Surface vs. Implied Meaning Comparison:** Explicitly compare the statement's literal surface meaning with the intended meaning derived from internal context and `external_context`. Is there a gap or **inconsistency**?
        3.  **Background Knowledge Impact:** How does the `external_context` (background knowledge) confirm, modify, or contradict the literal interpretation of the statement?
        4.  **Identify Inconsistencies:** Based on the comparisons above, clearly identify any specific **contrasts or inconsistencies** between the statement and the broader context (internal or external).
        5.  **Sufficiency Check:** Is the available context sufficient to confidently determine an implied meaning that contradicts the literal one? If context is critically lacking, lean towards NO.
        
        ### Input
        Text: {text}
        Internal contextual information of text: {internal_context}
        External Background Knowledge: {external_context}
        
        ### Output Format
        SARCASTIC?: <YES/NO>
        REASONING STEP: <Provide a concise justification (1-2 sentences). **Crucially, state whether a significant inconsistency between the statement and its context was identified (or not identified).** If found, briefly describe the nature of the inconsistency (e.g., "Statement contradicts known facts in external context," "Positive statement clashes with negative internal context"). If context was insufficient, state that.>
       
        """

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
        internal_context, search_keywords = self.analyze_internal_context(text)
        external_context = self.retrieve_external_context(search_keywords)
        internal_context = internal_context.split('[ACTION]', 1)[0]
        sarcasm_judgment, reasoning_step = self.analyze_sarcasm_based_on_context(text, internal_context, external_context, suggestion)

        return sarcasm_judgment.strip(), reasoning_step.strip()

    def analyze_MustARD(self, text, context, suggestion):
        internal_context, search_keywords = self.analyze_internal_context_MustARD(text, context)
        external_context = self.retrieve_external_context(search_keywords)
        internal_context = internal_context.split('[ACTION]', 1)[0]
        sarvasm_judgment, reasoning_step = self.analyze_sarcasm_based_on_context_MustARD(text, internal_context, external_context, suggestion)

        return sarvasm_judgment.strip(), reasoning_step.strip()
