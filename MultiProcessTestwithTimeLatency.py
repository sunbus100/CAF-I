# This file is to calculate the overall latency time of entire multi-agent framework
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

#input the url of client here
baseurl = ''

def process_chunk(chunk_df, api_key, chunk_index, task_name):
    logger.info(f"Processing chunk {chunk_index} using API key {api_key}")
    Context_Agent = ContextAgent(api_key=api_key)
    Semantic_Agent = SemanticAgent(api_key=api_key)
    RhetoricalAnalysis_Agent = RhetoricalAnalysisAgent(api_key=api_key)
    FinalDecision_Agent = FinalDecisionAgent(api_key=api_key)
    Reflection_Agent = ReflectionAgent(api_key=api_key)


    try:
        client = openai.OpenAI(api_key=api_key, base_url=baseurl)
    except Exception as e:
        logger.error(f"Failed to initialize OpenAI client in chunk {chunk_index} with key {api_key}: {e}")
        pass

    labels = []
    latency_times = []

    for row_id, row in tqdm(chunk_df.iterrows(), total=len(chunk_df), desc=f"Chunk {chunk_index}"):

        start_time_for_row = time.time()

        loop_counter = 0
        justify_suggestion_ca = ''
        justify_suggestion_sa = ''
        justify_suggestion_ra = ''
        final_judgment = "UNKNOWN"
        final_reasoning_step = ""

        for i in range(2):
            if task_name == 'mustard':
                context_result = Context_Agent.analyze_MustARD(row['Text'], row['Context'], justify_suggestion_ca)
                semantic_result = Semantic_Agent.analyze_MustARD(row['Text'], row['Context'], justify_suggestion_sa)
                rhetorical_result = RhetoricalAnalysis_Agent.analyze_MustARD(row['Text'], row['Context'],
                                                                             justify_suggestion_ra)
            else:
                context_result = Context_Agent.analyze(row['Text'], justify_suggestion_ca)
                semantic_result = Semantic_Agent.analyze(row['Text'], justify_suggestion_sa)
                rhetorical_result = RhetoricalAnalysis_Agent.analyze(row['Text'], justify_suggestion_ra)

            shared_document = format_shared_document(context_result, semantic_result, rhetorical_result)

            # second round
            update_result = []
            for agent_name, agent_instance in zip(['Context Analysis', 'Semantic Analysis', 'Rhetorical Analysis'],
                                                  [Context_Agent, Semantic_Agent, RhetoricalAnalysis_Agent]):
                agent_judgment, agent_reasoning, other_result = extract_agent_results_from_shared_doc(shared_document,
                                                                                                      agent_name)
                update_prompt = generate_second_round_prompt(agent_name, row['Text'], agent_judgment, agent_reasoning,
                                                             other_result)
                try:
                    result_api_call = call_openai_api(client, update_prompt)
                except Exception as e_api:
                    logger.error(f"API call failed for {agent_name} in round {i + 1} for row_id {row_id}: {e_api}")
                    result_api_call = "ERROR_API_CALL"


                sarcasm_marker = "UPDATED SARCASTIC JUDGMENT:"
                reasoning_marker = "UPDATED REASONING:"
                current_sarcasm_judgment = "UNKNOWN"
                current_reasoning_step = " "

                if isinstance(result_api_call, str):
                    if sarcasm_marker in result_api_call:
                        sarcasm_part = result_api_call.split(sarcasm_marker, 1)[1]
                        current_sarcasm_judgment = sarcasm_part.strip().split("\n")[0]
                    if reasoning_marker in result_api_call:
                        current_reasoning_step = result_api_call.split(reasoning_marker, 1)[1].strip()

                update_result.append([current_sarcasm_judgment, current_reasoning_step])

            update_shared_document = format_shared_document(*update_result)
            final_judgment, final_reasoning_step = FinalDecision_Agent.decide_sarcasm(update_shared_document)
            final_judgment_processed = final_judgment.lower().strip()


            evaluate = Reflection_Agent.evaluate_da_output(final_judgment_processed, final_reasoning_step, loop_counter)
            evaluate_needs_reflection = str(
                evaluate.get('needs_reflection', 'false')).strip()
            evaluate_ca_feedback = str(evaluate.get('ca_feedback', '')).strip()
            evaluate_sa_feedback = str(evaluate.get('sa_feedback', '')).strip()
            evaluate_ra_feedback = str(evaluate.get('ra_feedback', '')).strip()

            if re.search(r"\btrue\b", evaluate_needs_reflection, re.IGNORECASE):
                loop_counter = loop_counter + 1
                justify_suggestion_ca = "**Feedback for this specific run:** Please pay special attention to the following based on a previous review:" + evaluate_ca_feedback
                justify_suggestion_sa = "**Feedback for this specific run:** Please pay special attention to the following based on a previous review:" + evaluate_sa_feedback
                justify_suggestion_ra = "**Feedback for this specific run:** Please pay special attention to the following based on a previous review:" + evaluate_ra_feedback
            elif re.search(r"\bfalse\b", evaluate_needs_reflection, re.IGNORECASE):
                break
            else:
                logger.warning(
                    f"Reflection agent returned unexpected 'needs_reflection' value for row_id {row_id}: {evaluate_needs_reflection}. Breaking reflection loop.")
                break

        end_time_for_row = time.time()
        latency = end_time_for_row - start_time_for_row
        latency_times.append(latency)

        if re.search(r"\bunknow\b", final_judgment_processed, re.IGNORECASE):
            labels.append(-1)
        else:
            if re.search(r"\byes\b", final_judgment_processed, re.IGNORECASE):
                labels.append(1)
            else:
                labels.append(0)


    chunk_df['labels'] = labels
    chunk_df['latency_s'] = latency_times

    return chunk_df

# input your own api keys here
api_key = ''

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Running multi_agent strategy for sarcasm detection.')
    parser.add_argument('--dataset_path', metavar='F', type=str, help='dataset path', default='datasets/sarcasm')
    parser.add_argument('--output_path', metavar='O', type=str, help='predictions path',
                        default='gpt_multi_agent_output')
    parser.add_argument('--metric_path', metavar='M', type=str, help='metrics path', default='gpt_multi_agent_output')
    parser.add_argument('--task_name', metavar='T', type=str, help='dataset name', default='mustard')
    parser.add_argument('--chunks', metavar='C', type=int, help='number of chunks',
                        default=20)
    parser.add_argument('--api_keys', metavar='A', type=str, default=api_key)
    args = parser.parse_args()

    task_name = args.task_name
    time_now = time.time()
    dataset_path = f'{args.dataset_path}/test_{task_name}.csv'
    output_filename_base = f'output_{task_name}_latency_test_{time_now}'
    output_path = f'{args.output_path}/{output_filename_base}.csv'
    metric_path = f'{args.metric_path}/metric_{task_name}_latency_test_{time_now}.json'

    chunks = args.chunks
    api_keys_str = args.api_keys
    if not api_keys_str:
        logger.error("No API keys provided. Exiting.")
        exit()
    api_keys = [key.strip() for key in api_keys_str.split(',') if key.strip()]
    if not api_keys:
        logger.error("No valid API keys found after stripping and splitting. Exiting.")
        exit()

    # read and clean data
    df = pd.read_csv(dataset_path, encoding_errors='ignore')
    df.dropna(inplace=True)
    logger.info(f"Loaded dataset: {dataset_path} with {len(df)} rows after dropping NAs.")

    df = df.sample(n=20, random_state=66)
    logger.info(f"Subsampled to {len(df)} rows for latency testing.")
    # ------------------------------------------

    if chunks <= 0:
        chunks = 1
    chunk_size = int(np.ceil(len(df) / chunks))
    if chunk_size == 0 and len(df) > 0:
        chunk_size = len(df)
    elif len(df) == 0:
        logger.warning("Dataset is empty. No chunks to process.")
        df_chunks = []
    else:
        df_chunks = [df.iloc[i * chunk_size: min(len(df), (i + 1) * chunk_size)].copy() for i in range(chunks)]

    results = []
    num_workers = min(chunks, len(api_keys)) if chunks > 0 and api_keys else 1
    logger.info(f"Using {num_workers} workers for ThreadPoolExecutor.")
    # -----------------------------------------

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_index = {}
        if not df_chunks:
            logger.warning("No data chunks to process.")
        else:
            for i, chunk_df_item in enumerate(df_chunks):
                if chunk_df_item.empty:
                    logger.info(f"Skipping empty chunk {i}.")
                    continue
                api_key_to_use = api_keys[i % len(api_keys)]
                logger.info(
                    f"Submitting chunk {i} with {len(chunk_df_item)} rows using API key ending with ...{api_key_to_use[-4:]}")
                future = executor.submit(process_chunk, chunk_df_item, api_key_to_use, i, task_name)
                future_to_index[future] = i

            for future in concurrent.futures.as_completed(future_to_index):
                chunk_index = future_to_index[future]
                try:
                    result_chunk = future.result()
                    if result_chunk is not None and not result_chunk.empty:
                        results.append(result_chunk)
                    else:
                        logger.warning(f"Chunk {chunk_index} returned None or empty result.")
                except Exception as e:
                    logger.error(f"Chunk {chunk_index} generated an exception: {e}",
                                 exc_info=True)

    if not results:
        logger.error("No results were processed successfully. Exiting.")
        exit()

    df_final = pd.concat(results).reset_index(drop=True)
    df_final.to_csv(output_path, index=False)

    df_eval = df_final[df_final['labels'] != -1].copy()
    if len(df_eval) == 0:
        logger.warning("All predictions are -1 (ERROR) or no valid labels. No valid prediction to evaluate.")
    else:
        if 'Label' not in df_eval.columns:
            logger.error("'Label' column not found in evaluation data. Cannot evaluate performance.")
        else:
            y_true = df_eval['Label'].values
            y_pred = df_eval['labels'].values
            eval_performance(y_true, y_pred, metric_path=metric_path)

    if 'latency_s' in df_final.columns and not df_final['latency_s'].empty:
        average_latency = df_final['latency_s'].mean()
        median_latency = df_final['latency_s'].median()
        std_latency = df_final['latency_s'].std()
        min_latency = df_final['latency_s'].min()
        max_latency = df_final['latency_s'].max()

        logger.info(f"--- Latency Statistics (seconds per sample) ---")
        logger.info(f"Average: {average_latency:.4f}")
        logger.info(f"Median:  {median_latency:.4f}")
        logger.info(f"Std Dev: {std_latency:.4f}")
        logger.info(f"Min:     {min_latency:.4f}")
        logger.info(f"Max:     {max_latency:.4f}")
        logger.info(f"Total samples processed: {len(df_final['latency_s'])}")

        try:
            with open(metric_path, 'r+') as f:
                import json

                try:
                    metrics_data = json.load(f)
                except json.JSONDecodeError:
                    metrics_data = {}

                metrics_data['latency_stats_seconds_per_sample'] = {
                    'average': average_latency,
                    'median': median_latency,
                    'std_dev': std_latency,
                    'min': min_latency,
                    'max': max_latency,
                    'total_samples': len(df_final['latency_s'])
                }
                f.seek(0)
                json.dump(metrics_data, f, indent=4)
                f.truncate()
            logger.info(f"Latency statistics appended to: {metric_path}")
        except FileNotFoundError:
            logger.warning(
                f"Metrics file {metric_path} not found by eval_performance. Saving latency stats to a new file or a separate one.")
            latency_metric_path = f'{args.metric_path}/latency_{task_name}_stats_{time_now}.json'
            with open(latency_metric_path, 'w') as f_lat:
                import json

                latency_stats = {
                    'average': average_latency,
                    'median': median_latency,
                    'std_dev': std_latency,
                    'min': min_latency,
                    'max': max_latency,
                    'total_samples': len(df_final['latency_s'])
                }
                json.dump({'latency_stats_seconds_per_sample': latency_stats}, f_lat, indent=4)
            logger.info(f"Latency statistics saved separately to: {latency_metric_path}")
        except Exception as e_metric:
            logger.error(f"Error saving latency stats to metrics file: {e_metric}")

    else:
        logger.warning("'latency_s' column not found or empty in final results. Cannot calculate latency statistics.")

    logger.info(f"All done. Final results saved to: {output_path}")
    if 'Label' in df_eval.columns:
        logger.info(f"Performance metrics saved to: {metric_path}")