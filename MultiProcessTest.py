import pandas as pd
import time
import re
import argparse
from tqdm import tqdm
import numpy as np
import logging
import concurrent.futures
from CAFI.utils import (generate_second_round_prompt, extract_agent_results_from_shared_doc,
                          format_shared_document, eval_performance)
from CAFI.ContextAgent import ContextAgent
from CAFI.SemanticAgent import SemanticAgent
from CAFI.RhetoricalAgent import RhetoricalAnalysisAgent
from CAFI.DecisionAgent import FinalDecisionAgent
from CAFI.EvaluateAgent import ReflectionAgent
from CAFI.client import call_openai_api
import openai

logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(name)s -   %(message)s',
    datefmt='%m/%d/%Y %H:%M:%S',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


# input the base url of client here
baseurl = ''


def process_chunk(chunk_df, api_key, chunk_index, task_name):
    logger.info(f"Processing chunk {chunk_index} using API key {api_key}")
    Context_Agent = ContextAgent(api_key=api_key)
    Semantic_Agent = SemanticAgent(api_key=api_key)
    RhetoricalAnalysis_Agent = RhetoricalAnalysisAgent(api_key=api_key)
    FinalDecision_Agent = FinalDecisionAgent(api_key=api_key)
    Reflection_Agent = ReflectionAgent(api_key=api_key)

    client = openai.OpenAI(api_key=api_key, base_url=baseurl)

    labels = []

    for row_id, row in tqdm(chunk_df.iterrows(), total=len(chunk_df), desc=f"Chunk {chunk_index}"):
        loop_counter = 0
        justify_suggestion_ca = ''
        justify_suggestion_sa = ''
        justify_suggestion_ra = ''
        for i in range(2):
            # first round
            if task_name == 'mustard':
                context_result = Context_Agent.analyze_MustARD(row['Text'], row['Context'], justify_suggestion_ca)
                semantic_result = Semantic_Agent.analyze_MustARD(row['Text'], row['Context'], justify_suggestion_sa)
                rhetorical_result = RhetoricalAnalysis_Agent.analyze_MustARD(row['Text'], row['Context'], justify_suggestion_ra)
            else:
                context_result = Context_Agent.analyze(row['Text'], justify_suggestion_ca)
                print(f'round{i+1}_stage1:' + '\n' + f'{context_result}')
                semantic_result = Semantic_Agent.analyze(row['Text'], justify_suggestion_sa)
                print(f'round{i+1}_stage1:' + '\n' + f'{semantic_result}')
                rhetorical_result = RhetoricalAnalysis_Agent.analyze(row['Text'], justify_suggestion_ra)
                print(f'round{i+1}_stage1:' + '\n' + f'{rhetorical_result}')

            shared_document = format_shared_document(context_result, semantic_result, rhetorical_result)

            # second round
            update_result = []
            for agent_name, agent in zip(['Context Analysis', 'Semantic Analysis', 'Rhetorical Analysis'],
                                         [Context_Agent, Semantic_Agent, RhetoricalAnalysis_Agent]):
                agent_judgment, agent_reasoning, other_result = extract_agent_results_from_shared_doc(shared_document,
                                                                                                      agent_name)
                update_prompt = generate_second_round_prompt(agent_name, row['Text'], agent_judgment, agent_reasoning,
                                                             other_result)
                result = call_openai_api(client, update_prompt)

                print(f"round{i+1}_stage2:" + f'{agent_name}' + '\n' + f'{result}')

                sarcasm_marker = "UPDATED SARCASTIC JUDGMENT:"
                reasoning_marker = "UPDATED REASONING:"
                sarcasm_judgment = "UNKNOWN"
                reasoning_step = " "

                if sarcasm_marker in result:
                    sarcasm_part = result.split(sarcasm_marker, 1)[1]
                    sarcasm_judgment = sarcasm_part.strip().split("\n")[0]
                if reasoning_marker in result:
                    reasoning_step = result.split(reasoning_marker, 1)[1].strip()

                update_result.append([sarcasm_judgment, reasoning_step])

            update_shared_document = format_shared_document(*update_result)
            final_judgment, final_reasoning_step = FinalDecision_Agent.decide_sarcasm(update_shared_document)
            final_judgment = final_judgment.lower().strip()

            print("final_agent:" + '\n' + f"{final_reasoning_step}")


            evaluate = Reflection_Agent.evaluate_da_output(final_judgment, final_reasoning_step, loop_counter)
            print(evaluate)
            evaluate_needs_reflection = str(evaluate['needs_reflection']).strip()
            evaluate_ca_feedback = evaluate['ca_feedback'].strip()
            evaluate_sa_feedback = evaluate['sa_feedback'].strip()
            evaluate_ra_feedback = evaluate['ra_feedback'].strip()

            if re.search(r"\btrue\b", evaluate_needs_reflection, re.IGNORECASE):
                loop_counter = loop_counter + 1
                justify_suggestion_ca = "**Feedback for this specific run:** Please pay special attention to the following based on a previous review:" + evaluate_ca_feedback
                justify_suggestion_sa = "**Feedback for this specific run:** Please pay special attention to the following based on a previous review:" + evaluate_sa_feedback
                justify_suggestion_ra = "**Feedback for this specific run:** Please pay special attention to the following based on a previous review:" + evaluate_ra_feedback
                continue
            elif re.search(r"\bfalse\b", evaluate_needs_reflection, re.IGNORECASE):
                break
            else:
                break


        if re.search(r"\bunknow\b", final_judgment, re.IGNORECASE):
            labels.append(-1)
        else:
            if re.search(r"\byes\b", final_judgment, re.IGNORECASE):
                labels.append(1)
            else:
                labels.append(0)

        print(final_reasoning_step)

    chunk_df['labels'] = labels

    return chunk_df

# input you own api key right here, seperate with comma
api_key = ''

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Running multi_agent strategy for sarcasm detection.')
    parser.add_argument('--dataset_path', metavar='F', type=str, help='dataset path', default='datasets/sarcasm')
    parser.add_argument('--output_path', metavar='O', type=str, help='predictions path',
                        default='gpt_multi_agent_output')
    parser.add_argument('--metric_path', metavar='M', type=str, help='metrics path', default='gpt_multi_agent_output')
    parser.add_argument('--task_name', metavar='T', type=str, help='dataset name', default='iacv1')
    parser.add_argument('--chunks', metavar='C', type=int, help='number of chunks', default=40)
    parser.add_argument('--api_keys', metavar='A', type=str, default=api_key)
    args = parser.parse_args()

    task_name = args.task_name
    time_now = time.time()
    dataset_path = f'{args.dataset_path}/test_{task_name}.csv'
    output_path = f'{args.output_path}/output_{task_name}11_{time_now}.csv'
    metric_path = f'{args.metric_path}/metric_{task_name}11_{time_now}.json'
    chunks = args.chunks
    api_keys = [key.strip() for key in args.api_keys.split(',') if key.strip()]

    # read and clean the dataset
    df = pd.read_csv(dataset_path, encoding_errors='ignore')
    df.dropna(inplace=True)

    '''random picked dataset for testing'''
    #df1 = df.iloc[:160, :].sample(n=20, random_state=22)
    #df2 = df.iloc[160:320, :].sample(n=20, random_state=44)
    #df = pd.concat([df1, df2], axis=0)



    chunk_size = int(np.ceil(len(df) / chunks))
    df_chunks = [df.iloc[i * chunk_size: min(len(df), (i + 1) * chunk_size)].copy() for i in range(chunks)]

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(api_keys)) as executor:
        future_to_index = {}
        for i, chunk_df in enumerate(df_chunks):
            api_key = api_keys[i % len(api_keys)]
            future = executor.submit(process_chunk, chunk_df, api_key, i, task_name)
            future_to_index[future] = i

        for future in concurrent.futures.as_completed(future_to_index):
            chunk_index = future_to_index[future]
            try:
                result_chunk = future.result()
                results.append(result_chunk)
            except Exception as e:
                logger.error(f"Chunk {chunk_index} generated an exception: {e}")

    df_final = pd.concat(results).reset_index(drop=True)
    df_final.to_csv(output_path, index=False)

    df_eval = df_final[df_final['labels'] != -1].copy()
    if len(df_eval) == 0:
        logger.warning("All predictions are -1 (ERROR). No valid prediction to evaluate.")
    else:
        y_true = df_eval['Label'].values
        y_pred = df_eval['labels'].values
        eval_performance(y_true, y_pred, metric_path=metric_path)

    logger.info(f"All done. Final results saved to: {output_path}")
    logger.info(f"Metrics saved to: {metric_path}")
