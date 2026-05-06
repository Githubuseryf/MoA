"""
OrchMAS Rollout: Two-tier orchestration rollout for multi-turn agent interaction.

Architecture:
  Policy Model (Coordinator) ──<interaction_prompt>──> Worker LLM (Execution Model)
                              <──<interaction_response>──
  ... repeat up to N turns ...
  Policy Model outputs <answer>...</answer> when ready.

The policy model generates structured JSON inside <interaction_prompt> tags:
  {"name": "prompt_dynamic", "arguments": {"prompt": "...", "agent_role": "..."}}

The worker LLM receives (agent_role, prompt, history) and returns a response.
"""
from io import BytesIO
import ast
import json
import os
from PIL import Image
import copy
import pickle
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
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

from orchmoa.utils.tools.gpt_api import call_worker_llm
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

    image_np = np.asarray(image, dtype=np.uint8)
    image = Image.fromarray(image_np, mode="RGB")
    return image


def pad_to_max_stack(tensor_list: List[torch.Tensor], pad_token_id: int, dim: int) -> torch.Tensor:
    assert all([t.ndim == 1 for t in tensor_list])
    max_len = max([t.size(0) for t in tensor_list])
    padded_tensor_list = []
    for t in tensor_list:
        padded_tensor_list.append(
            torch.cat([t, torch.tensor([pad_token_id] * (max_len - t.size(0)), device=t.device, dtype=t.dtype)], dim=0)
        )
    return torch.stack(padded_tensor_list, dim=dim)


def _pre_process_inputs(pad_token_id, idx):
    non_pad_mask = idx != pad_token_id
    return idx[non_pad_mask].tolist()


def parse_interaction_prompt(decoded_resp: str):
    """
    Parse <interaction_prompt>JSON</interaction_prompt> from the policy model's response.
    Returns (agent_role, prompt, model) or (None, None, None) if not found.
    ``model`` may be None if omitted (worker API will apply its default).
    """
    pattern = r'<interaction_prompt>(.*?)</interaction_prompt>'
    matches = list(re.finditer(pattern, decoded_resp, re.DOTALL))
    if not matches:
        return None, None, None
    raw = matches[-1].group(1).strip()

    def _extract_from_dict(d):
        if not isinstance(d, dict):
            return None, None, None
        args = d.get("arguments", d)
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, TypeError):
                pass
        if isinstance(args, dict):
            return (
                args.get("agent_role", "a helpful assistant"),
                args.get("prompt", ""),
                args.get("model"),
            )
        return None, None, None

    try:
        parsed = json.loads(raw)
        while isinstance(parsed, str):
            parsed = json.loads(parsed)
        role, prompt, model = _extract_from_dict(parsed)
        if prompt:
            return role, prompt, model
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    role_match = re.search(r'"agent_role"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    prompt_match = re.search(r'"prompt"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    model_match = re.search(r'"model"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
    agent_role = role_match.group(1) if role_match else "a helpful assistant"
    prompt = prompt_match.group(1) if prompt_match else raw
    worker_model = model_match.group(1) if model_match else None
    return agent_role, prompt, worker_model


class vLLMRollout_MultiTurn_OrchMAS(vLLMRollout):
    """
    OrchMAS multi-turn rollout: the policy model (coordinator) generates
    <interaction_prompt> with agent_role, prompt, and model, which is dispatched to
    a Worker LLM. The worker's response is fed back as <interaction_response>.

    Supports both text-only (e.g. Qwen3-4B) and multimodal (e.g. Qwen2.5-VL) models.
    """

    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):
        from transformers import AutoConfig
        from vllm import LLM, SamplingParams
        from verl.workers.rollout.base import BaseRollout
        from copy import deepcopy
        from omegaconf import OmegaConf

        # Detect if the model is multimodal by checking its architecture
        try:
            _hf_cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
            _arch = getattr(_hf_cfg, "architectures", []) or []
            self._is_multimodal = any(
                kw in a.lower() for a in _arch for kw in ("vision", "vl", "visual", "image", "multimodal")
            )
        except Exception:
            self._is_multimodal = False

        if self._is_multimodal:
            super().__init__(model_path, config, tokenizer, model_hf_config, **kwargs)
        else:
            # Text-only init: skip disable_mm_preprocessor_cache & limit_mm_per_prompt
            BaseRollout.__init__(self)
            self.config = config
            assert not (not config.enforce_eager and config.free_cache_engine), \
                "disable CUDA graph (enforce_eager = False) if free cache engine"

            tensor_parallel_size = config.get("tensor_model_parallel_size", 1)
            max_num_batched_tokens = config.get("max_num_batched_tokens", 8192)

            if kwargs.get("train_tp") is not None:
                import os
                os.environ["CUDA_TIMER_STREAM_KAFKA_ENABLE"] = "0"
                os.environ["MEGATRON_IMPORT_TIMERS"] = "0"
                from vllm.distributed import parallel_state as vllm_ps
                vllm_ps.initialize_model_parallel(tensor_model_parallel_size=tensor_parallel_size)

            rope_scaling_config = getattr(model_hf_config, "rope_scaling", None)
            if not rope_scaling_config:
                max_position_embeddings = getattr(model_hf_config, "max_position_embeddings", None)
                if max_position_embeddings is None and hasattr(model_hf_config, "text_config"):
                    max_position_embeddings = getattr(model_hf_config.text_config, "max_position_embeddings", None)
                if max_position_embeddings is not None:
                    assert max_position_embeddings >= config.prompt_length + config.response_length

            max_model_len = int(config.max_model_len or config.prompt_length + config.response_length)
            trust_remote_code = kwargs.get("trust_remote_code", False)
            load_format = "dummy" if config.load_format.startswith("dummy") else config.load_format
            lora_kwargs = kwargs.pop("lora_kwargs", {})
            self.lora_kwargs = lora_kwargs

            engine_kwargs = {}
            if "engine_kwargs" in config and "vllm" in config.engine_kwargs:
                engine_kwargs = OmegaConf.to_container(deepcopy(config.engine_kwargs.vllm))
                engine_kwargs = {k: v for k, v in engine_kwargs.items() if v is not None}
            engine_kwargs.pop("limit_mm_per_prompt", None)

            self.inference_engine = LLM(
                model=model_path,
                enable_sleep_mode=True,
                tensor_parallel_size=tensor_parallel_size,
                distributed_executor_backend="external_launcher",
                dtype=config.dtype,
                enforce_eager=config.enforce_eager,
                gpu_memory_utilization=config.gpu_memory_utilization,
                disable_custom_all_reduce=True,
                skip_tokenizer_init=False,
                max_model_len=max_model_len,
                load_format=load_format,
                disable_log_stats=config.disable_log_stats,
                max_num_batched_tokens=max_num_batched_tokens,
                enable_chunked_prefill=config.enable_chunked_prefill,
                enable_prefix_caching=True,
                trust_remote_code=trust_remote_code,
                seed=config.get("seed", 0),
                **lora_kwargs,
                **engine_kwargs,
            )
            self.inference_engine.sleep(level=1)

            sp_kwargs = dict(
                n=1,
                logprobs=0,
                max_tokens=config.response_length,
            )
            if vllm_version != "0.3.1":
                sp_kwargs["detokenize"] = False
            for k in config.keys():
                if hasattr(SamplingParams(), str(k)):
                    sp_kwargs[k] = config.get(k)
            self.sampling_params = SamplingParams(**sp_kwargs)
            self.pad_token_id = tokenizer.pad_token_id

        self.tokenizer = tokenizer
        try:
            self.processor = hf_processor(model_path)
        except Exception:
            self.processor = None

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        print(f">>> OrchMAS Rollout Starts ...")

        if vllm_version in ('0.3.1', '0.4.2', '0.5.4', '0.6.3') and self.config.free_cache_engine:
            self.inference_engine.init_cache_engine()

        idx = prompts.batch['input_ids']
        batch_size = idx.size(0)
        attention_mask = prompts.batch['attention_mask']
        position_ids = prompts.batch['position_ids']
        eos_token_id = prompts.meta_info['eos_token_id']
        input_prompt_generation_mask = torch.zeros_like(
            idx, dtype=attention_mask.dtype, device=attention_mask.device
        )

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
                'best_of': 1, 'top_p': 1.0, 'top_k': -1,
                'min_p': 0.0, 'temperature': 0, 'n': 1,
            }

        n = 1 if prompts.meta_info.get('validate', False) else self.config.n

        has_multimodal = 'multi_modal_data' in non_tensor_batch
        if self.config.n > 1 and do_sample:
            if has_multimodal:
                repeated = []
                for item in non_tensor_batch["images"]:
                    for _ in range(self.config.n):
                        repeated.append(copy.deepcopy(item))
                non_tensor_batch["images"] = np.array(repeated, dtype=object)
            if "data_source" in non_tensor_batch:
                repeated = []
                for item in non_tensor_batch["data_source"]:
                    for _ in range(self.config.n):
                        repeated.append(copy.deepcopy(item))
                non_tensor_batch["data_source"] = np.array(repeated, dtype=object)

        non_tensor_batch_images = (
            list(copy.deepcopy(non_tensor_batch["images"]))
            if "images" in non_tensor_batch else [[] for _ in range(batch_size * n)]
        )

        # ── Initialization ──
        vllm_inputs = []
        multi_turn_response_mask = []
        prefix_prompt_lengths = []
        search_tool_return_images = []
        interaction_histories = []

        if has_multimodal:
            _multi_modal_data_list = non_tensor_batch['multi_modal_data']
            for raw_prompt_ids, multi_modal_data in zip(
                non_tensor_batch.pop('raw_prompt_ids'), _multi_modal_data_list
            ):
                prefix_length = len(raw_prompt_ids)
                for _ in range(n):
                    vllm_inputs.append({
                        'prompt_token_ids': deepcopy(raw_prompt_ids),
                        'multi_modal_data': deepcopy(multi_modal_data),
                    })
                    multi_turn_response_mask.append([
                        torch.zeros(prefix_length, dtype=attention_mask.dtype, device=attention_mask.device)
                    ])
                    prefix_prompt_lengths.append(prefix_length)
                    search_tool_return_images.append([])
                    interaction_histories.append([])
        else:
            for raw_prompt_ids in non_tensor_batch.pop('raw_prompt_ids'):
                prefix_length = len(raw_prompt_ids)
                for _ in range(n):
                    vllm_inputs.append({
                        'prompt_token_ids': deepcopy(raw_prompt_ids),
                    })
                    multi_turn_response_mask.append([
                        torch.zeros(prefix_length, dtype=attention_mask.dtype, device=attention_mask.device)
                    ])
                    prefix_prompt_lengths.append(prefix_length)
                    search_tool_return_images.append([])
                    interaction_histories.append([])

        # ── Main Multi-Turn Loop ──
        to_generate = list(range(batch_size * n))
        worker_trajs_count = len(to_generate)

        with tqdm(total=worker_trajs_count, desc="OrchMAS Rollout Progress", unit="task") as pbar:
            current_iteration = 0
            max_iterations = self.config.max_gen_round

            while current_iteration < max_iterations and len(to_generate) > 0:
                idx_to_gen = [vllm_inputs[i] for i in to_generate]

                print(f"[OrchMAS Round #{current_iteration}] {len(idx_to_gen)} trajectories to generate ...")

                with self.update_sampling_params(n=1):
                    outputs = self.inference_engine.generate(
                        prompts=idx_to_gen, sampling_params=self.sampling_params, use_tqdm=False
                    )

                response = []
                for output in outputs:
                    for sample_id in range(len(output.outputs)):
                        _token_ids = output.outputs[sample_id].token_ids
                        filtered_token_ids = [tid for tid in _token_ids if tid <= 151664]
                        if 151645 not in filtered_token_ids:
                            filtered_token_ids[-1] = 151645
                        response.append(filtered_token_ids)

                assert len(to_generate) == len(response)

                idx_to_remove = []
                id_worker_tasks = {}

                for i_gen, response_ in zip(to_generate, response):
                    response_ = list(response_)
                    vllm_inputs[i_gen]['prompt_token_ids'] += response_
                    multi_turn_response_mask[i_gen].append(
                        torch.ones(len(response_), dtype=attention_mask.dtype, device=attention_mask.device)
                    )

                    decoded_resp_ = self.tokenizer.decode(response_, skip_special_tokens=True)

                    if len(vllm_inputs[i_gen]['prompt_token_ids']) >= 5000:
                        idx_to_remove.append(i_gen)
                        print(f"[OrchMAS Round #{current_iteration}] Traj {i_gen} max length reached, stopping.")
                        continue

                    # Parse: does the policy model want to call the Worker LLM?
                    if re.search(r'<interaction_prompt>.*</interaction_prompt>', decoded_resp_, re.DOTALL):
                        agent_role, worker_prompt, worker_model = parse_interaction_prompt(decoded_resp_)
                        if worker_prompt:
                            id_worker_tasks[i_gen] = {
                                "agent_role": agent_role,
                                "prompt": worker_prompt,
                                "model": worker_model,
                            }
                        else:
                            idx_to_remove.append(i_gen)
                    # Policy model gave a final answer
                    elif re.search(r'<answer>.*</answer>', decoded_resp_, re.DOTALL):
                        idx_to_remove.append(i_gen)
                    else:
                        idx_to_remove.append(i_gen)

                for x in idx_to_remove:
                    to_generate.remove(x)

                print(f"[OrchMAS Round #{current_iteration}] "
                      f"Completed: {len(idx_to_remove)}, "
                      f"Worker calls: {len(id_worker_tasks)}, "
                      f"Remaining: {len(to_generate)}")

                # ── Call Worker LLM in parallel ──
                worker_results = {}
                if id_worker_tasks:
                    def _worker_fn(i_todo, task):
                        history_str = "\n".join(interaction_histories[i_todo][-6:])
                        img_bytes = None
                        imgs = non_tensor_batch_images[i_todo]
                        try:
                            has_imgs = imgs is not None and len(imgs) > 0
                        except (TypeError, ValueError):
                            has_imgs = False
                        if has_imgs:
                            item = imgs[0]
                            if isinstance(item, dict):
                                img_bytes = item.get('bytes')
                        return i_todo, call_worker_llm(
                            agent_role=task["agent_role"],
                            prompt=task["prompt"],
                            history=history_str,
                            image_bytes=img_bytes,
                            model=task.get("model"),
                        )

                    worker_parallel = max(1, int(os.environ.get("ORCHMAS_WORKER_PARALLEL", "1")))
                    with ThreadPoolExecutor(max_workers=min(worker_parallel, len(id_worker_tasks))) as pool:
                        futures = [
                            pool.submit(_worker_fn, i_todo, task)
                            for i_todo, task in id_worker_tasks.items()
                        ]
                        for future in as_completed(futures):
                            i_done, result = future.result()
                            worker_results[i_done] = result

                    print(f"[OrchMAS Round #{current_iteration}] Worker LLM completed {len(worker_results)} calls")

                # ── Feed Worker responses back to the policy model ──
                for i_gen_ in to_generate:
                    if i_gen_ in worker_results:
                        worker_resp_str, _, tool_stat = worker_results[i_gen_]
                        task_info = id_worker_tasks[i_gen_]

                        _m = task_info.get("model") or "(default)"
                        interaction_histories[i_gen_].append(
                            f"[Role: {task_info['agent_role']}] [Model: {_m}] "
                            f"Prompt: {task_info['prompt']}\n"
                            f"Response: {worker_resp_str}"
                        )

                        if not tool_stat.get("success", False):
                            worker_resp_str = "[Worker LLM returned an error] " + worker_resp_str

                        all_context = self.tokenizer.decode(
                            vllm_inputs[i_gen_]['prompt_token_ids'], skip_special_tokens=True
                        )
                        org_query_parts = all_context.split("Here is the question:\n")
                        org_query = org_query_parts[1].split("assistant")[0].strip() if len(org_query_parts) > 1 else ""

                        feedback_message = (
                            f"<interaction_response>{worker_resp_str}</interaction_response>\n"
                            f"Original user's question: {org_query}\n"
                            "Based on the worker LLM's response above, continue your reasoning. "
                            "You can either:\n"
                            "1. Call another worker LLM with a new role and prompt: "
                            '<reason>your reasoning</reason> '
                            '<interaction_prompt>{"name": "prompt_dynamic", "arguments": '
                            '{"prompt": "...", "agent_role": "..."}}</interaction_prompt>\n'
                            "2. Provide the final answer: "
                            "<reason>your reasoning</reason> "
                            "<answer>your answer</answer>\n"
                            "Please generate in English."
                        )

                        feedback_message = (
                            "<|im_start|>user\n" + feedback_message + "<|im_end|>\n<|im_start|>assistant\n"
                        )
                        next_turn_prompt_ids = self.tokenizer.encode(feedback_message)

                        vllm_inputs[i_gen_]['prompt_token_ids'] += next_turn_prompt_ids
                        multi_turn_response_mask[i_gen_].append(
                            torch.zeros(len(next_turn_prompt_ids), dtype=attention_mask.dtype, device=attention_mask.device)
                        )
                    else:
                        idx_to_remove.append(i_gen_)

                # Remove any trajectories that failed to get worker results
                for x in idx_to_remove:
                    if x in to_generate:
                        to_generate.remove(x)

                pbar.update(worker_trajs_count - len(to_generate))
                current_iteration += 1

        # ── Re-build response tensors ──
        response_list = []
        response_generation_mask = []

        for i_ in range(batch_size * n):
            all_response_masks = torch.cat(multi_turn_response_mask[i_][1:], dim=0)
            first_round_prompt_length = prefix_prompt_lengths[i_]
            response_after_prompt = vllm_inputs[i_]['prompt_token_ids'][first_round_prompt_length:]

            response_generation_mask.append(all_response_masks)
            all_response = torch.tensor(response_after_prompt, device=idx.device, dtype=idx.dtype)
            response_list.append(all_response)
            assert response_list[i_].shape[0] == response_generation_mask[i_].shape[0], \
                f"shape mismatch | response: {response_list[i_].shape[0]} | mask: {response_generation_mask[i_].shape[0]}"

        response_tensor = pad_to_max_stack(response_list, self.pad_token_id, dim=0)
        response_generation_mask = pad_to_max_stack(response_generation_mask, 0, dim=0)

        if response_tensor.shape[1] > self.config.response_length_total:
            response_tensor = response_tensor[:, :self.config.response_length_total]
            response_generation_mask = response_generation_mask[:, :self.config.response_length_total]
        elif response_tensor.shape[1] < self.config.response_length_total:
            response_tensor = pad_sequence_to_length(response_tensor, self.config.response_length_total, self.pad_token_id)
            response_generation_mask = pad_sequence_to_length(response_generation_mask, self.config.response_length_total, 0)

        if self.config.n > 1 and do_sample:
            idx = _repeat_interleave(idx, self.config.n)
            attention_mask = _repeat_interleave(attention_mask, self.config.n)
            position_ids = _repeat_interleave(position_ids, self.config.n)
            batch_size = batch_size * self.config.n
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
            input_prompt_generation_mask = _repeat_interleave(input_prompt_generation_mask, self.config.n)

        seq = torch.cat([idx, response_tensor], dim=-1)
        response_length = response_tensor.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.unsqueeze(0).expand(batch_size, -1)
        if position_ids.dim() == 3:
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, 3, -1)

        response_position_ids = position_ids[:, -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

        response_attention_mask = get_final_eos_mask(
            response_id=response_tensor, eos_token=[151645], dtype=attention_mask.dtype
        )
        attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)
        multi_turn_response_mask_tensor = torch.cat(
            [input_prompt_generation_mask, response_generation_mask], dim=-1
        )

        batch = TensorDict(
            {
                'prompts': idx.contiguous(),
                'responses': response_tensor.contiguous(),
                'input_ids': seq.contiguous(),
                'attention_mask': attention_mask.contiguous(),
                'position_ids': position_ids.contiguous(),
                'multi_turn_response_mask': multi_turn_response_mask_tensor.contiguous(),
            },
            batch_size=batch_size,
        )

        if vllm_version in ('0.3.1', '0.4.2', '0.5.4', '0.6.3') and self.config.free_cache_engine:
            self.inference_engine.free_cache_engine()
        non_tensor_batch.pop("images", None)
        print(f">>> OrchMAS Rollout Ends ...")
        return DataProto(batch=batch, non_tensor_batch=non_tensor_batch)
