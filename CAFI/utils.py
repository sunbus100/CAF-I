import json
from sklearn import metrics


def generate_second_round_prompt(agent_type, original_text, initial_judgment, initial_reasoning, shared_document_content):
    """Generates a second-round prompt for a specific agent type based on shared document insights."""
    external_reminder = ('If your initial judgment was NO, and only Rhetorical Agent Of the three agents said YES, '
                         'thoroughly examine Rhetorical Agent’s exact evidence of sarcasm, '
                         'Do not easily change your judgment unless the rhetorical agent gives extremely strong evidence')
    if agent_type == 'Rhetorical Analysis':
        external_reminder = ''
    return f"""
        ### Role
        You are an expert {agent_type} specialized in detecting sarcasm, reviewing your initial judgment.
        {external_reminder}
        
        ### Instruction
        You previously analyzed: {original_text}
        **Your Initial Judgment:** {initial_judgment}
        **Your Initial Reasoning:** {initial_reasoning}
        
        Now, review the shared reasoning from other experts:
        ### Shared Reasoning:
        {shared_document_content}
        
        ### Your Task
        Re-evaluate your initial judgment *strictly from your {agent_type} perspective*.
        * **Internal Check:** Does any shared reasoning present a fundamental contradiction or fill a critical gap *relevant to your {agent_type} analysis* that invalidates your initial reasoning?
        * **Decision:**
            * If YES -> Modify your judgment and pinpoint the *specific* new evidence/contradiction.
            * If NO -> Reaffirm your judgment, stating your initial reasoning remains sound *from your perspective*.
        * **Constraint:** Do NOT change judgment based on majority opinion or peer pressure.
        
        ### Output Format
        UPDATED SARCASTIC JUDGMENT: <YES/NO>
        UPDATED REASONING: <Provide a concise (1-2 sentence) justification:
        - If judgment unchanged: State that your initial {agent_type} reasoning remains valid despite reviewing shared inputs.
        - If judgment changed: Specify the key shared evidence/contradiction that forced the revision according to your {agent_type} expertise.>
    """


def extract_agent_results_from_shared_doc(shared_document_content, agent_name):
    """Extracts the specified agent's judgment and reasoning, and the combined results of the other two agents."""
    agent_sections = shared_document_content.strip().split("\n\n")
    agent_judgment = ""
    agent_reasoning = ""
    other_results = ""

    for section in agent_sections:
        if f"{agent_name} - Sarcasm Judgment:" in section:
            lines = section.strip().split("\n")
            reasoning_start = False  # 标记是否进入 Reasoning Step
            reasoning_buffer = []  # 用于存储 Reasoning Step 的所有行

            for line in lines:
                if "Sarcasm Judgment:" in line:
                    agent_judgment = line.split(":")[1].strip()
                elif "Reasoning Step:" in line:
                    reasoning_start = True
                    reasoning_buffer.append(line.split(":", 1)[1].strip())  # 提取 'Reasoning Step:' 后的文本
                elif reasoning_start:
                    reasoning_buffer.append(line.strip())  # 继续添加后续行

            agent_reasoning = "\n".join(reasoning_buffer)  # 合并所有 Reasoning Step 的行
        else:
            other_results += section.strip() + "\n\n"
    return agent_judgment, agent_reasoning.strip(), other_results.strip()


def format_shared_document(context_result, semantic_result, rhetorical_result):
    """Formats and structures the shared document from three agent results."""
    return f"""
    Context Analysis - Sarcasm Judgment: {context_result[0]}
    Reasoning Step: {context_result[1]}

    Semantic Analysis - Sarcasm Judgment: {semantic_result[0]}
    Reasoning Step: {semantic_result[1]}

    Rhetorical Analysis - Sarcasm Judgment: {rhetorical_result[0]}
    Reasoning Step: {rhetorical_result[1]}
    """


def eval_performance(y_true, y_pred, metric_path=None):
    # Precision
    metric_dict = {}
    precision = metrics.precision_score(y_true, y_pred, labels=[0, 1], average='binary', zero_division=0)
    print("Precision:\n\t", precision)
    metric_dict['Precision'] = precision

    # Recall
    recall = metrics.recall_score(y_true, y_pred, labels=[0, 1], average='binary', zero_division=0)
    print("Recall:\n\t", recall)
    metric_dict['Recall'] = recall

    # Accuracy
    accuracy = metrics.accuracy_score(y_true, y_pred)
    print("Accuracy:\n\t", accuracy)
    metric_dict['Accuracy'] = accuracy

    print("-------------------F1, Micro-F1, Macro-F1, Weighted-F1..-------------------------")

    # F1 Score
    f1 = metrics.f1_score(y_true, y_pred, labels=[0, 1], average='binary', zero_division=0)
    print("F1 Score:\n\t", f1)
    metric_dict['F1'] = f1

    # Micro-F1 Score
    micro_f1 = metrics.f1_score(y_true, y_pred, average='micro', zero_division=0)
    print("Micro-F1 Score:\n\t", micro_f1)
    metric_dict['Micro-F1'] = micro_f1

    # Macro-F1 Score
    macro_f1 = metrics.f1_score(y_true, y_pred, average='macro', zero_division=0)
    print("Macro-F1 Score:\n\t", macro_f1)
    metric_dict['Macro-F1'] = macro_f1

    # Weighted-F1 Score
    weighted_f1 = metrics.f1_score(y_true, y_pred, average='weighted', zero_division=0)
    print("Weighted-F1 Score:\n\t", weighted_f1)
    metric_dict['Weighted-F1'] = weighted_f1

    print("-------------------**********************************-------------------------")

    try:
        roc_auc = metrics.roc_auc_score(y_true, y_pred)
        print("ROC AUC:\n\t", roc_auc)
        metric_dict['ROC-AUC'] = roc_auc
    except:
        print('Only one class present in y_true. ROC AUC score is not defined.')
        metric_dict['ROC-AUC'] = 0

    # Confusion matrix
    print("Confusion Matrix:\n\t", metrics.confusion_matrix(y_true, y_pred))

    if metric_path is not None:
        with open(metric_path, 'w', encoding='utf-8') as f:
            json.dump(metric_dict, f, indent=4)

    return metric_dict

