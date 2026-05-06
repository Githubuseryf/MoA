"""
The vllm_rollout that can be applied in different backend
When working with FSDP:
- Use DTensor weight loader (recommended) or HF weight loader
- Utilize state_dict from the FSDP to synchronize the weights among tp ranks in vLLM
When working with Megatron:
- Use Megatron weight loader
- During training, only the current pp stage holds the parameters
- Before inference, broadcast the parameters of the current pp rank to all other pp ranks (all pp ranks holds all the parameters)
- Bind the parameters to the inference engine
- Do inference in tp. pp is treated as additional dp
- After inference, all the parameters that doesn't belong to this pp rank is freed.
"""
from io import BytesIO
import ast
from PIL import Image
import copy
import pickle
import re
import threading
from concurrent.futures import (  # parallelize search call
    ThreadPoolExecutor,
    as_completed,
)
from copy import deepcopy
from typing import Any, List, Union

import numpy as np
import torch
from omegaconf import DictConfig
from tensordict import TensorDict
from tqdm import tqdm
from verl import DataProto
from verl.third_party.vllm import vllm_version
from verl.utils import hf_processor
from verl.utils.torch_functional import pad_sequence_to_length
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import (
    _repeat_interleave,
    vLLMRollout,
)

from orchmoa.utils.tools.gpt_api import call_gpt_text_search, call_gpt_image_search, TURN_PERSPECTIVES
from orchmoa.utils.torch_functional import get_final_eos_mask


def process_image(image: str, max_pixels: int = 672 * 672 * 2, min_pixels: int = 512 * 512):
    import math
    from io import BytesIO

    from PIL import Image

    if isinstance(image, str):
        image = Image.open(BytesIO(ast.literal_eval(image)))

    if (image.width * image.height) > max_pixels:
        resize_factor = math.sqrt(max_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height), resample=Image.Resampling.NEAREST)

    if (image.width * image.height) < min_pixels:
        resize_factor = math.sqrt(min_pixels / (image.width * image.height))
        width, height = int(image.width * resize_factor), int(image.height * resize_factor)
        image = image.resize((width, height), resample=Image.Resampling.NEAREST)

    if image.mode != 'RGB':
        image = image.convert('RGB')
        
    # ---------- 4. 🔥关键：对齐 Image.fromarray 的格式 ----------
    # 重新走一遍 ndarray -> Image
    image_np = np.asarray(image, dtype=np.uint8)          # (H, W, 3), uint8, contiguous
    image = Image.fromarray(image_np, mode="RGB")

    return image

# TODO
# 1. support pp in vllm
# 2. passing tokenizer is not necessary? no encoding/decoding is happending here
# 3. simplify init logics

def pad_to_max_stack(tensor_list: List[torch.Tensor], pad_token_id: int, dim: int) -> torch.Tensor:
    assert all([t.ndim == 1 for t in tensor_list])
    max_len = max([t.size(0) for t in tensor_list])
    padded_tensor_list = []
    for t in tensor_list:
        padded_tensor_list.append(
            torch.cat([t, torch.tensor([pad_token_id] * (max_len - t.size(0)), device=t.device, dtype=t.dtype)], dim=0)
        )
    return torch.stack(padded_tensor_list, dim=dim)


class vLLMRollout_MultiTurn_MMGraph_R1(vLLMRollout):

    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):

        super().__init__(model_path, config, tokenizer, model_hf_config, **kwargs)

        # add tokenizer
        self.tokenizer = tokenizer
        # add processor
        self.processor = hf_processor(model_path)


        self.user_prompt_after_image_search = None
        self.user_prompt_after_text_search = None
        try:
            with open(config.search.user_prompt_after_image_search, 'rb') as file:
                self.user_prompt_after_image_search = pickle.load(file)
        except Exception as e:
            print(f"Error: {e} | user_prompt_after_image_search default to None")
        try:
            with open(config.search.user_prompt_after_text_search, 'rb') as file:
                self.user_prompt_after_text_search = pickle.load(file)
        except Exception as e:
            print(f"Error: {e} | user_prompt_after_text_search default to None")
        self.user_prompt_after_image_search = "Based on imformation above, you need to determine whether one more Google image or text search is needed to retrieve additional information to answer the question or to answer the question directly. You must first conduct reasoning inside <reason>...</reason>. You have three choices: image search, text search, or answer. If you need to use image search, you can append the string <search><img></search> behind reasoning. Format: <reason>...generate your reasoning here...</reason> <search><img></search>. If you need to use text search, you can set a concise and specific query, and output it in the format <text_search>your query here</text_search> behind reasoning. Format: <reason>...generate your reasoning here...</reason> <text_search>...generate your query here...</text_search>. If you have the final answer, you can output the answer inside <answer>...</answer> behind reasoning. Format: <reason>...generate your reasoning here...</reason> <answer>...generate your answer here...</answer>. Please generate in English."
        print(f"[Prompt Set] user_prompt_after_image_search: {self.user_prompt_after_image_search}")

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        # breakpoint()
        print(f">>> vllm_rollout_spmd Rollout Starts ...")

        # rebuild vllm cache engine
        if vllm_version in ('0.3.1', '0.4.2', '0.5.4', '0.6.3') and self.config.free_cache_engine:
            self.inference_engine.init_cache_engine()

        # All for 1st USER prompt
        idx = prompts.batch['input_ids']  # (B'*R, max_prompt_length), left padding with |end_of_text|
        batch_size = idx.size(0)  # B'
        # for logit_log_prob & loss computation
        attention_mask = prompts.batch['attention_mask']  # (B'*R, max_prompt_length), left padding 0
        position_ids = prompts.batch['position_ids']  # (B'*R, max_prompt_length), left padding 0
        # used to construct attention_mask
        eos_token_id = prompts.meta_info['eos_token_id']  # [151645, 151643] -> ｜im_end｜, |end_of_text|
        input_prompt_generation_mask = torch.zeros_like(
            idx, dtype=attention_mask.dtype, device=attention_mask.device
        )  # (B'*R, max_prompt_length), all 0

        non_tensor_batch = prompts.non_tensor_batch
        if 'raw_prompt_ids' not in non_tensor_batch:
            non_tensor_batch['raw_prompt_ids'] = np.array(
                [_pre_process_inputs(self.pad_token_id, idx[i]) for i in range(batch_size)], dtype=object
            )

        if batch_size != len(non_tensor_batch['raw_prompt_ids']):
            raise RuntimeError('vllm sharding manager is not work properly.')

        do_sample = prompts.meta_info.get('do_sample', True)
        if not do_sample:
            kwargs = {
                'best_of': 1,
                'top_p': 1.0,
                'top_k': -1,
                'min_p': 0.0,
                'temperature': 0,
                'n': 1,  # if greedy, only 1 response
            }

        n = 1 if prompts.meta_info.get('validate', False) else self.config.n  # TODO: for validate, do_sample=False

        # All for 1st USER prompt
        if self.config.n > 1 and do_sample:
            if 'multi_modal_data' in non_tensor_batch.keys():
                repeated = []
                for item in non_tensor_batch["images"]:
                    for _ in range(self.config.n):
                        new_item = copy.deepcopy(item)
                        repeated.append(new_item)
                non_tensor_batch["images"] = np.array(repeated, dtype=object)
                repeated = []
                for item in non_tensor_batch["data_source"]:
                    for _ in range(self.config.n):
                        new_item = copy.deepcopy(item)
                        repeated.append(new_item)
                non_tensor_batch["data_source"] = np.array(repeated, dtype=object)
                
        non_tensor_batch_images = list(copy.deepcopy(non_tensor_batch["images"]))
        ##### Initialization #####
        vllm_inputs = (
            []
        )  # B*R, list of dict, into -> vllm.engine, each dict with keys: 'prompt_token_ids', 'multi_modal_data', the values are 'raw_prompt_ids' and [PIL.Image]
        multi_turn_response_mask = []  # B*R, list of list of Tensor, for distinguish 'USER tokens' & 'ASSISTANT tokens'
        prefix_prompt_lengths = []  # B*R, list of int, record first round prompt of all trajs
        search_tool_return_images = []

        # We manually repeart trajs for rollout, since some trajs need multi-round self.inference_engine.generate() with `sampling_n=1`
        if 'multi_modal_data' in non_tensor_batch:
            _multi_modal_data_list = non_tensor_batch['multi_modal_data']
            for raw_prompt_ids, multi_modal_data in zip(non_tensor_batch.pop('raw_prompt_ids'), _multi_modal_data_list):
                prefix_length = len(raw_prompt_ids)
                for _ in range(n):
                    # NOTE: use deepcopy to seperate variables
                    vllm_inputs.append(
                        {
                            'prompt_token_ids': deepcopy(raw_prompt_ids),
                            'multi_modal_data': deepcopy(multi_modal_data),
                        }  # raw_prompt_ids: list
                    )
                    multi_turn_response_mask.append(
                        [
                            torch.zeros(prefix_length, dtype=attention_mask.dtype, device=attention_mask.device)
                        ]  # USER, Mark as 0
                    )  # [torch.Tensor(prefix_length,)]
                    prefix_prompt_lengths.append(prefix_length)
                    search_tool_return_images.append([])  # init as empty lists
        # We need 'image_urls' for search, the shape should be aligned with B*R
        if 'image_urls' in non_tensor_batch.keys() and not prompts.meta_info.get('validate', False):
            non_tensor_batch['image_urls'] = _repeat_interleave(non_tensor_batch['image_urls'], self.config.n)

        ##### Loop Setting #####
        to_generate = list(range(batch_size * n))  # B*R, all trajs' index
        worker_trajs_count = len(to_generate)
        id_image_gen_cnt = [0] * (batch_size * n)
        max_image_gen_round = self.config.search.image_search_limit # Image Search Constraint
        id_text_gen_cnt = [0] * (batch_size * n)
        text_search = [[] for _ in range(batch_size * n)]
        text_search_flag = [True] * (batch_size * n)
        max_text_gen_round = self.config.search.text_search_limit # Text Search Constraint
        # Add pbar for better monitoring
        with tqdm(total=worker_trajs_count, desc="Worker Rollout Progress", unit="task") as pbar:
            current_iteration = 0
            max_iterations = self.config.max_gen_round
            while current_iteration < max_iterations and len(to_generate) > 0:
                # Prepare prompts to generation
                idx_to_gen = []  # list of vllm_inputs, at first the length is B'*R
                for i in to_generate:
                    idx_to_gen.append(vllm_inputs[i])

                print(
                    f"[Round #{current_iteration} Rollout START] For THIS round, We hava {len(idx_to_gen)} trajs to complete ..."
                )

                # users can customize different sampling_params at different run
                with self.update_sampling_params(n=1):  # TODO: for validate, do_sample=False
                    outputs = self.inference_engine.generate(
                        prompts=idx_to_gen, sampling_params=self.sampling_params, use_tqdm=False  # list of dict
                    )

                response = []  # list of tuple, B'*R, valid(no-pad) response_ids with unequal length
                for output in outputs:
                    for sample_id in range(len(output.outputs)):
                        # HACK: filter > (voc_size+specidal_token_num) token_ids, 151664 for qwen model
                        _token_ids = output.outputs[sample_id].token_ids
                        filtered_token_ids = [token_id for token_id in _token_ids if token_id <= 151664]
                        if 151645 not in filtered_token_ids:
                            # replace the last token with <|im_end|> if no <|im_end|> in response,
                            # this is to ensure successful execution of get_final_eos_mask in multi-turn scenario
                            filtered_token_ids[-1] = 151645

                        response.append(filtered_token_ids)

                # attach model responses to vllm_inputs
                assert len(to_generate) == len(response)

                idx_to_remove = []
                id_search_query_mapping = {}
                for i_gen, response_ in zip(to_generate, response):
                    # update conversation
                    response_ = list(response_)
                    vllm_inputs[i_gen]['prompt_token_ids'] += response_
                    multi_turn_response_mask[i_gen].append(
                        torch.ones(len(response_), dtype=attention_mask.dtype, device=attention_mask.device)
                    )  # ASSISTANT, Mark as 1

                    # [SEARCH TRIGGER] We check model's last turn response, if not any <xxx_search>, then remove this traj from to_generate
                    decoded_resp_ = self.tokenizer.decode(response_, skip_special_tokens=True)
                    if len(vllm_inputs[i_gen]['prompt_token_ids']) >= 5000:
                        # remove this traj from to_generate
                        idx_to_remove.append(i_gen)
                        print(
                            f"[Round #{current_iteration} Rollout WARNING] Traj {i_gen} reaches max length 5000, stop generating further!"
                        )
                        continue
                    # Need to call image search
                    if re.search(r'<search><img></search>$', decoded_resp_):
                        assert str(i_gen) not in id_search_query_mapping.keys()
                        if (
                            id_image_gen_cnt[i_gen] >= 2
                        ):  # Text Search Constraint
                            idx_to_remove.append(i_gen)
                            print(f"{i_gen} has reached max_image_gen_round {max_image_gen_round}")
                            continue
                        img_to_search = "" #non_tensor_batch["image_urls"][i_gen]
                        id_search_query_mapping[str(i_gen)] = {"type": "image", "content": img_to_search}
                        id_image_gen_cnt[i_gen] += 1  # Text Gen Constraint
                    # Need to call text search
                    elif re.search(r'<text_search>.*</text_search>$', decoded_resp_):
                        assert str(i_gen) not in id_search_query_mapping.keys()
                        # if (
                        #     id_text_gen_cnt[i_gen] >= max_text_gen_round or current_iteration == max_iterations - 1
                        # ):  # Text Search Constraint
                        #     idx_to_remove.append(i_gen)
                        #     print(f"{i_gen} has reached max_text_gen_round {max_text_gen_round}")
                        #     continue
                        # find last
                        text_to_search = None
                        for match in re.finditer(r'<text_search>(.*?)</text_search>', decoded_resp_):
                            text_to_search = match.group(1)
                        if (
                            f'<text_search>{text_to_search}</text_search>' in text_search[i_gen]
                        ):  # Text Search Constraint
                            text_search_flag[i_gen] = False
                            print(f"{i_gen} has repeated text search query {text_to_search}, stop further text search!")
                            if text_search[i_gen].count(f'<text_search>{text_to_search}</text_search>') >= 2:
                                idx_to_remove.append(i_gen)
                                print(f"{i_gen} has reached repeated text search twice for query {text_to_search}")
                                continue
                        if text_to_search:
                            id_search_query_mapping[str(i_gen)] = {"type": "text", "content": text_to_search}
                            id_text_gen_cnt[i_gen] += 1  # Text Gen Constraint
                            text_search[i_gen].append(text_to_search)
                        else:
                            print(
                                "[Round #{current_iteration} Rollout ERROR] No text search query found!!! traj {i_gen} will be removed!!!"
                            )
                            idx_to_remove.append(i_gen)
                    # Direct Answer
                    else:
                        # remove this traj from to_generate
                        idx_to_remove.append(i_gen)
                        # NOTE: to_generate.remove(i_gen) # DO NOT .remove() in for loop

                print(
                    f"[Round #{current_iteration} Rollout Search Trigger] For THIS round, we need to conduct search for: {id_search_query_mapping} ..."
                )

                # update 'to_generate'
                for x in idx_to_remove:
                    to_generate.remove(x)

                print(
                    f"[Round #{current_iteration} Rollout END] For THIS round, We hava completed {len(idx_to_remove)} trajs ..."
                )
                print(
                    f"[Round #{current_iteration} Rollout END] For NEXT round, We hava {len(to_generate)} trajs to complete ..."
                )

                # [Call Search Tool] Conduct Search as-needed
                search_result = []
                #### Previous Start ####
                # if not self.config.search.parallel_tool_call:
                #     ########################################## sequential implementation #############################################
                #     for i_todo in tqdm(to_generate, desc=f"[Round #{current_iteration} Searching Progress]"):
                #         tool_returned_images = []
                #         assert str(i_todo) in id_search_query_mapping.keys()
                #         _type = id_search_query_mapping[str(i_todo)]["type"]
                #         _content = id_search_query_mapping[str(i_todo)]["content"]
                #         # print(f"[Round #{current_iteration} Search START] Call search tool | Type: {_type} | Content: {_content} ...")
                #         if _type == "text":
                #             tool_returned_str, tool_stat = call_text_search(
                #                 text_query=_content,
                #             )
                #         elif _type == "image":
                #             tool_returned_str, tool_returned_images, tool_stat = call_image_search(
                #                 image_url=_content,
                #             )
                #         else:
                #             raise ValueError(f"[Round #{current_iteration} Search ERROR] Unknown Search Type: {_type}")
                #         # print(f"[Round #{current_iteration} Search END] Search tool return:\n {tool_returned_str} ...")
                #         search_result.append((tool_returned_str, tool_returned_images, tool_stat))
                #     ########################################## sequential implementation #############################################
                # else:
                #     ############################################## parallel implementation #############################################
                #     def tool_helper(i_todo):
                #         tool_returned_images = []
                #         assert str(i_todo) in id_search_query_mapping.keys()
                #         _type = id_search_query_mapping[str(i_todo)]["type"]
                #         _content = id_search_query_mapping[str(i_todo)]["content"]
                #         thread_id = threading.current_thread().ident
                #         print(
                #             f"[Round #{current_iteration} Search START][Thread{thread_id}] Call search tool | Type: {_type} | Content: {_content} ..."
                #         )
                #         if _type == "text":
                #             tool_returned_str, tool_stat = call_text_search(
                #                 text_query=_content,
                #             )
                #         elif _type == "image":
                #             tool_returned_str, tool_returned_images, tool_stat = call_image_search(
                #                 image_url=_content,
                #             )
                #         else:
                #             raise ValueError(
                #                 f"[Round #{current_iteration} Search ERROR][Thread{thread_id}] Unknown Search Type: {_type}"
                #             )
                #         print(
                #             f"[Round #{current_iteration} Search END][Thread{thread_id}] Search tool return:\n {tool_returned_str} ..."
                #         )
                #         return (tool_returned_str, tool_returned_images, tool_stat)

                #     search_call_futures = []
                #     with ThreadPoolExecutor(self.config.search.parallel_tool_call_threads) as pool:
                #         for i_todo in to_generate:
                #             assert str(i_todo) in id_search_query_mapping.keys()
                #             search_call_futures.append(pool.submit(tool_helper, i_todo))
                #         for _ in tqdm(
                #             as_completed(search_call_futures),
                #             desc=f"[MT][Round #{current_iteration} Searching Progress]",
                #         ):
                #             pass
                #     search_result = [f.result() for f in search_call_futures]
                #     ############################################## parallel implementation #############################################
                #### Previous End ####
                #### GPT API Search Start ####
                gpt_tasks = {}
                error_list = []
                error_text_list = []
                for i_todo in to_generate:
                    assert str(i_todo) in id_search_query_mapping.keys()
                    _type = id_search_query_mapping[str(i_todo)]["type"]
                    _content = id_search_query_mapping[str(i_todo)]["content"]
                    print(
                        f"[Round #{current_iteration} GPT Call] Type: {_type} | Content: {str(_content)[:100]} ..."
                    )
                    if _type == "text":
                        if text_search_flag[i_todo]:
                            gpt_tasks[i_todo] = ("text", _content)
                        else:
                            error_text_list.append(i_todo)
                            text_search_flag[i_todo] = True
                    elif _type == "image":
                        if len(non_tensor_batch_images[i_todo]) > 0:
                            image_bytes_data = non_tensor_batch_images[i_todo][0]['bytes']
                            gpt_tasks[i_todo] = ("image", image_bytes_data)
                            non_tensor_batch_images[i_todo] = non_tensor_batch_images[i_todo][1:]
                        else:
                            error_list.append(i_todo)
                    else:
                        raise ValueError(
                            f"[Round #{current_iteration} GPT Call ERROR] Unknown type: {_type}"
                        )

                gpt_results = {}
                if gpt_tasks:
                    def _gpt_worker(i_todo, task_type, content):
                        if task_type == "text":
                            return i_todo, call_gpt_text_search(content)
                        else:
                            return i_todo, call_gpt_image_search(content)

                    with ThreadPoolExecutor(max_workers=min(8, len(gpt_tasks))) as pool:
                        futures = [
                            pool.submit(_gpt_worker, i_todo, t, c)
                            for i_todo, (t, c) in gpt_tasks.items()
                        ]
                        for future in as_completed(futures):
                            i_todo_done, result = future.result()
                            gpt_results[i_todo_done] = result
                    print(
                        f"[Round #{current_iteration} GPT Call END] Completed {len(gpt_results)} GPT API calls"
                    )

                for i_todo in to_generate:
                    if i_todo in error_list:
                        search_result.append((
                            "[Search ERROR] There is no image remain to search.",
                            [],
                            {"success": False, "num_images": 0},
                        ))
                    elif i_todo in error_text_list:
                        search_result.append((
                            "[Search ERROR] The text search generates a query identical to the one used in the previous text search.",
                            [],
                            {"success": False, "num_images": 0},
                        ))
                    elif i_todo in gpt_results:
                        search_result.append(gpt_results[i_todo])
                    else:
                        search_result.append((
                            "[Search ERROR] Unknown error occurred.",
                            [],
                            {"success": False, "num_images": 0},
                        ))
                #### GPT API Search End ####
                # [Process Search Results]
                to_generate_ = to_generate.copy()  # make a copy since we will be modifying to_generate
                search_result_copy = copy.deepcopy(search_result)
                assert len(to_generate_) == len(
                    search_result
                ), f"Current Itr: {current_iteration} | len(to_generate_): {len(to_generate_)} | len(search_result): {len(search_result)}"
                
                if len(to_generate_) != 0:
                    
                    for i_gen_, search_result_ in zip(to_generate_, search_result):
                        search_result_txt, search_result_img, tool_stat = search_result_
                        search_result_message = search_result_txt

                        # if (
                        #     "[Search Results]" in search_result_txt
                        #     and "[Search Results] There is no image remain to search." not in search_result_txt
                        # ):
                        # Image Search Performed and No error encountered
                        if self.user_prompt_after_image_search is not None:
                            all_context = self.tokenizer.decode(
                                vllm_inputs[i_gen_]['prompt_token_ids'], skip_special_tokens=True
                            )
                            org_query = (
                                all_context.split("Here is the image and the question:\n ")[1]
                                .split("assistant")[0]
                                .strip()
                            )
                            search_result_message = (
                                "Searched results: <information>"
                                + search_result_txt
                                + "</information>\n"
                                + f"Original user's question: {org_query}\n"
                                + "Please provide an approximately at least 300-word summary of the current information related to current query in English."
                            )

                        search_result_message = (
                            "<|im_start|>user\n" + search_result_message + "<|im_end|>\n<|im_start|>assistant\n"
                        )
                        next_turn_prompt_ids = self.tokenizer.encode(search_result_message)
                        
                        vllm_inputs_copy = copy.deepcopy(vllm_inputs)

                        # update conversation
                        vllm_inputs_copy[i_gen_][
                            'prompt_token_ids'
                        ] = next_turn_prompt_ids  # this might go over response length, but we will cut it later by 'max_response_length_total'
                        if search_result_img:
                            vllm_inputs_copy[i_gen_]['multi_modal_data']['image'] = search_result_img
                        else:
                            vllm_inputs_copy[i_gen_]['multi_modal_data']['image'] = []
                            # search_tool_return_images[
                            #     i_gen_
                            # ] += search_result_img  # save images that returned by search tool
                        
                    # Prepare prompts to generation
                    idx_to_gen = []  # list of vllm_inputs_copy, at first the length is B'*R
                    for i in to_generate_:
                        idx_to_gen.append(vllm_inputs_copy[i])

                    # users can customize different sampling_params at different run
                    with self.update_sampling_params(n=1):  # TODO: for validate, do_sample=False
                        outputs = self.inference_engine.generate(
                            prompts=idx_to_gen, sampling_params=self.sampling_params, use_tqdm=False  # list of dict
                        )

                    response = []  # list of tuple, B'*R, valid(no-pad) response_ids with unequal length
                    for output in outputs:
                        for sample_id in range(len(output.outputs)):
                            # HACK: filter > (voc_size+specidal_token_num) token_ids, 151664 for qwen model
                            _token_ids = output.outputs[sample_id].token_ids
                            filtered_token_ids = [token_id for token_id in _token_ids if token_id <= 151664]
                            if 151645 not in filtered_token_ids:
                                # replace the last token with <|im_end|> if no <|im_end|> in response,
                                # this is to ensure successful execution of get_final_eos_mask in multi-turn scenario
                                filtered_token_ids[-1] = 151645

                            response.append(filtered_token_ids)

                    # attach model responses to vllm_inputs_copy
                    assert len(to_generate_) == len(response)

                    search_result = []
                    for i_gen, response_, search_result_ in zip(to_generate_, response, search_result_copy):
                        # update conversation
                        response_ = list(response_)
                        decoded_resp_ = self.tokenizer.decode(response_, skip_special_tokens=True)
                        if search_result_[2]['success'] == False:
                            search_result.append( search_result_ )
                        elif len(decoded_resp_.split()) < 100:
                            search_result.append( (' '.join(search_result_[0].split()[:300]).replace("<|vision_start|><|image_pad|><|vision_end|>", ""), [], {"success": True,"num_images": 0}) )
                        else:
                            search_result.append( (("[Search Results] "+ decoded_resp_), [], {"success": True,"num_images": 0}) )
                
                for i_gen_, search_result_ in zip(to_generate_, search_result):

                    search_result_txt, search_result_img, tool_stat = search_result_

                    # init search_result_message
                    search_result_message = search_result_txt

                    if self.user_prompt_after_image_search is not None:
                        all_context = self.tokenizer.decode(
                            vllm_inputs[i_gen_]['prompt_token_ids'], skip_special_tokens=True
                        )
                        org_query = (
                            all_context.split("Here is the image and the question:\n ")[1]
                            .split("assistant")[0]
                            .strip()
                        )
                        turn_perspective = TURN_PERSPECTIVES[current_iteration % len(TURN_PERSPECTIVES)]
                        search_result_message = (
                            turn_perspective + "\n"
                            + "Searched results: <information>"
                            + search_result_txt.replace("<reason>", "").replace("</reason>", "").replace("<answer>", "").replace("</answer>", "").replace("<text_search>", "").replace("</text_search>", "").replace("<search><img></search>", "")
                            + "</information>\n"
                            + f"Original user's question: {org_query}\n"
                            + (self.user_prompt_after_image_search if len(non_tensor_batch_images[i_gen_])>0 else "Based on imformation above, you need to determine whether one more Google text search is needed to retrieve additional information to answer the question or to answer the question directly. You must first conduct reasoning inside <reason>...</reason>. You have two choices: text search, or answer. If you need to use text search, you can set a concise and specific query, and output it in the format <text_search>your query here</text_search> behind reasoning. Format: <reason>...generate your reasoning here...</reason> <text_search>...generate your query here...</text_search>. If you have the final answer, you can output the answer inside <answer>...</answer> behind reasoning. Format: <reason>...generate your reasoning here...</reason> <answer>...generate your answer here...</answer>. Please generate in English.")
                        )

                    search_result_message = (
                        "<|im_start|>user\n" + search_result_message + "<|im_end|>\n<|im_start|>assistant\n"
                    )
                    next_turn_prompt_ids = self.tokenizer.encode(search_result_message)

                    # update conversation
                    vllm_inputs[i_gen_][
                        'prompt_token_ids'
                    ] += next_turn_prompt_ids  # this might go over response length, but we will cut it later by 'max_response_length_total'
                    # if search_result_img:
                    #     vllm_inputs[i_gen_]['multi_modal_data']['image'] += search_result_img
                    #     search_tool_return_images[
                    #         i_gen_
                    #     ] += search_result_img  # save images that returned by search tool
                    multi_turn_response_mask[i_gen_].append(
                        torch.zeros(len(next_turn_prompt_ids), dtype=attention_mask.dtype, device=attention_mask.device)
                    )  # USER, Mark as 0

                # update pbar
                pbar.update(worker_trajs_count - len(to_generate))

                # update iteration count
                current_iteration += 1

        # re-build response
        response = []  # B'*R, torch.Tensors with unequal lengths
        response_generation_mask = []  # B'*R, torch.Tensors with unequal lengths but align with 'response'
        # process search tool returned images
        for i_ in range(batch_size * n):  # 0~15, 4*4
            # for each traj, we skip first-round prompt_ids/attention_mask
            all_response_masks = torch.cat(multi_turn_response_mask[i_][1:], dim=0)
            resp_mask_device = all_response_masks.device

            first_round_prompt_length = prefix_prompt_lengths[i_]
            response_after_prompt = vllm_inputs[i_]['prompt_token_ids'][first_round_prompt_length:]

            # NOTE: [For Multi-Image] Update response_after_prompt(list of token_ids) and all_response_masks if search tool returned images
            if search_tool_return_images[i_]:
                # process PIL.Images to get 'pixel_values' and 'image_grid_thw'
                searched_image_inputs = self.processor.image_processor(
                    search_tool_return_images[i_], return_tensors='pt'
                )  # dict_keys(['pixel_values', 'image_grid_thw'])
                searched_image_grid_thw = searched_image_inputs['image_grid_thw']
                # print(f"searched_image_grid_thw shape: {searched_image_grid_thw.shape}")
                # print(f"searched_image_grid_thw: {searched_image_grid_thw}")
                if searched_image_grid_thw is not None:
                    merge_length = self.processor.image_processor.merge_size**2
                    index, image_pad_token, magic_num = 0, 151655, 654321
                    all_response_masks = all_response_masks.tolist()  # for convenient modification
                    while image_pad_token in response_after_prompt:
                        # find pos of <|image_pad|>
                        pos = response_after_prompt.index(image_pad_token)
                        replicate_count = searched_image_grid_thw[index].prod() // merge_length
                        # update response_after_prompt
                        response_after_prompt[pos : pos + 1] = [magic_num] * replicate_count
                        # update all_response_masks
                        all_response_masks[pos : pos + 1] = [0] * replicate_count
                        index += 1
                    response_after_prompt = [image_pad_token if x == magic_num else x for x in response_after_prompt]
                    all_response_masks = torch.tensor(all_response_masks, dtype=torch.int64, device=resp_mask_device)

            response_generation_mask.append(all_response_masks)  # at least we have single-turn conversation
            all_response = torch.tensor(response_after_prompt, device=idx.device, dtype=idx.dtype)
            response.append(all_response)
            assert (
                response[i_].shape[0] == response_generation_mask[i_].shape[0]
            ), f"shape mismatched | response[i_]: {response[i_].shape[0]} | response_generation_mask[i_]: {response_generation_mask[i_].shape[0]}"
        assert len(response) == len(
            response_generation_mask
        ), "length mismatched between response and response_generation_mask!"

        # attention_mask:       prompt           response
        #                 [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        response = pad_to_max_stack(
            response, self.pad_token_id, dim=0
        )  # Tensor, (B'*R, padded_length), padded_length is the max length of samples in list
        response_generation_mask = pad_to_max_stack(response_generation_mask, 0, dim=0)  # Tensor, (B'*R, padded_length)
        assert all([response.size(dim) == response_generation_mask.size(dim) for dim in range(response.ndim)])

        # cut or pad to max length
        # all should be (B*R, self.config.response_length)
        if response.shape[1] > self.config.response_length_total:
            response = response[:, : self.config.response_length_total]
            response_generation_mask = response_generation_mask[:, : self.config.response_length_total]
        elif response.shape[1] < self.config.response_length_total:
            response = pad_sequence_to_length(response, self.config.response_length_total, self.pad_token_id)
            response_generation_mask = pad_sequence_to_length(
                response_generation_mask, self.config.response_length_total, 0
            )

        # All for 1st USER prompt
        if self.config.n > 1 and do_sample:
            idx = _repeat_interleave(idx, self.config.n)  # (B, max_prompt_length) -> (B*R, max_prompt_length)
            attention_mask = _repeat_interleave(attention_mask, self.config.n)
            position_ids = _repeat_interleave(position_ids, self.config.n)
            batch_size = batch_size * self.config.n
            # NOTE: We repeat 'multi_modal_data'
            if 'multi_modal_data' in non_tensor_batch.keys():
                repeated = []
                _index_br = 0
                for item in non_tensor_batch['multi_modal_data']:
                    for _ in range(self.config.n):
                        new_item = copy.deepcopy(item)
                        if search_tool_return_images[_index_br]:
                            new_item['image'] += search_tool_return_images[_index_br]
                        repeated.append(new_item)
                        _index_br += 1
                non_tensor_batch['multi_modal_data'] = np.array(repeated)
            # we also need to repeat 'input_prompt_generation_mask'
            input_prompt_generation_mask = _repeat_interleave(
                input_prompt_generation_mask, self.config.n
            )  # (B, max_prompt_length) -> (B*R, max_prompt_length), all 0

        seq = torch.cat([idx, response], dim=-1)  # (B*R, max_prompt_length+max_response_length_total)

        response_length = response.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).expand(batch_size, -1)
        if position_ids.dim() == 3:  # qwen2vl mrope
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, 3, -1)

        # TODO(sgm): fix position_ids on right_pad
        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1, | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3, | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[:, -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        response_attention_mask = get_final_eos_mask(
            response_id=response, eos_token=[151645], dtype=attention_mask.dtype
        )  # HACK: for qwen, |im_end| is 151645
        # attention_mask: (...,0,0,0,1,1,1), response_attention_mask: (1,1,1,0,0,0,...)
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        multi_turn_response_mask = torch.cat([input_prompt_generation_mask, response_generation_mask], dim=-1)

        # all the tp ranks should contain the same data here. data in all ranks are valid
        # NOTE: .contiguous() for broadcast
        batch = TensorDict(
            {
                'prompts': idx.contiguous(),
                'responses': response.contiguous(),
                'input_ids': seq.contiguous(),  # here input_ids become the whole sentences
                # 'old_log_probs': log_probs, # we will recompute old log prob with actor
                'attention_mask': attention_mask.contiguous(),
                'position_ids': position_ids.contiguous(),
                'multi_turn_response_mask': multi_turn_response_mask.contiguous(),
            },
            batch_size=batch_size,
        )

        # free vllm cache engine
        if vllm_version in ('0.3.1', '0.4.2', '0.5.4', '0.6.3') and self.config.free_cache_engine:
            self.inference_engine.free_cache_engine()
        non_tensor_batch.pop("images")
        print(f">>> vllm_rollout_spmd Rollout Ends ...")
        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)
