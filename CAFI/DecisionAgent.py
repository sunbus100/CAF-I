from 创新点.client import call_openai_api
import openai


class FinalDecisionAgent:
    def __init__(self, api_key):
        self.api_key = api_key
        self.client = openai.OpenAI(api_key=api_key, base_url="https://api.gptapi.us/v1")

    def generate_final_decision_prompt(self, shared_document):
        return f"""
        ### Role
        Final sarcasm decision-maker, focused on **synthesizing** evidence from multiple expert perspectives and achieving a balanced judgment (minimizing both FP and FN).
        
        ### Instruction
        Analyze the agent inputs to make a final sarcasm judgment. Carefully weigh evidence quality and **look for patterns of agreement or specific conflicts** across the Semantic, Contextual, and Rhetorical analyses.
        
        *Internally apply these decision rules, prioritizing clear and corroborated evidence:*
        
        1.  **Evaluate Evidence Quality (per Agent):**
            - Identify "Credible Evidence": Reasoning that explicitly mentions a key sarcasm indicator (contradiction, irony, etc.) AND **briefly states its nature/basis**. (Simple mention is weaker).
            - Note the *source* (Semantic, Contextual, Rhetoric) of each piece of credible evidence.
        
        2.  **Assess Evidence Synergy and Conflict:**
            - **Corroboration Bonus:** Does **credible evidence** for sarcasm come from **multiple domains** (e.g., Semantic finds contradiction AND Rhetoric finds irony)? Such corroborated evidence significantly **strengthens** the case for YES.
            - **Conflict Analysis:** When agents conflict (e.g., Rhetoric finds irony but Context sees no situational clash):
                - Consider the *specificity* and *credibility* of the conflicting pieces of evidence.
                - Consider the *relevance* of each agent's domain to the specific point of conflict. (e.g., Is the conflict about a rhetorical device itself, or about the overall contextual fit?)
                - A strong piece of evidence from one domain might outweigh a weaker or less relevant conflicting point from another.
        
        3.  **Apply Synthesis-Based Judgment Rule:**
            - **Choose YES IF:**
                - There is **strong, credible evidence from at least one agent** that is **corroborated** by credible evidence (even if slightly weaker) from **another agent's domain**, AND this combined evidence is not convincingly refuted by the third agent with specific, strong counter-evidence.
                - OR, there is **exceptionally clear, specific, and compelling credible evidence from a single agent** that directly addresses the core meaning/intent and is not significantly contradicted by strong evidence from other agents.
            - **Handling Conflicts (Examples):**
                - **2 YES (Credible, Different Domains) / 1 NO:** Strongly lean YES, unless the NO vote specifically and convincingly refutes the *basis* of evidence from *both* YES domains.
                - **1 YES (Credible) / 2 NO:** Lean NO, unless the YES evidence is highly specific, compelling, AND potentially corroborated by weaker signals from another agent, OR if the NO votes offer only weak or generic counter-arguments.
            - **Choose NO IF:**
                - No agent presents credible evidence (meeting the indicator + basis definition).
                - YES evidence exists but lacks corroboration across domains and faces significant, specific counter-evidence or refutation from another domain.
                - YES evidence is present but deemed weak (lacks basis/specificity) or relies purely on emotion.
                - Context is confirmed insufficient.
            - **Tie-Breaking/Ambiguity:** In cases of genuine ambiguity where credible evidence is weak or evenly conflicting without clear corroboration patterns, lean NO to mitigate False Positives, but acknowledge the ambiguity if possible.
        
        ### Input
        {shared_document} (Containing agent judgments and concise reasoning)
        
        ### Output Format
        FINAL SARCASTIC JUDGMENT: <YES/NO>
        FINAL REASONING STEP: <Concisely explain (1-2 sentences) the final decision. **Highlight whether the judgment was based on corroborated evidence across agents, the resolution of a key conflict, or a lack of credible/corroborated evidence.** (e.g., "Chose YES based on corroborated evidence: Semantic contradiction supported by Rhetorical irony." or "Chose NO as Semantic evidence for sarcasm was weak and contradicted by Contextual analysis.")>
        """

    def decide_sarcasm(self, shared_document):
        prompt = self.generate_final_decision_prompt(shared_document)
        response = call_openai_api(self.client, prompt)
        full_response = response.strip()

        # Extract final sarcasm judgment and reasoning step
        judgment_marker = "FINAL SARCASTIC JUDGMENT:"
        reasoning_marker = "FINAL REASONING STEP:"
        final_judgment = "UNKNOWN"
        final_reasoning = ""

        if judgment_marker in full_response:
            judgment_part = full_response.split(judgment_marker, 1)[1]
            final_judgment = judgment_part.strip().split("\n")[0]

        if reasoning_marker in full_response:
            final_reasoning = full_response.split(reasoning_marker, 1)[1].strip()

        return final_judgment.strip(), final_reasoning.strip()
