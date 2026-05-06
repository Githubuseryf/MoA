import copy
import os
import pickle
from collections import defaultdict
from typing import List, Optional, Union

import numpy as np
import pandas as pd
import torch
import verl.utils.torch_functional as verl_F
from omegaconf import ListConfig
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer, ProcessorMixin
from verl.utils.model import compute_position_id_with_mask


def collate_fn(data_list: list[dict]) -> dict:
    tensors = defaultdict(list)
    non_tensors = defaultdict(list)

    for data in data_list:
        for key, val in data.items():
            if isinstance(val, torch.Tensor):
                tensors[key].append(val)
            else:
                non_tensors[key].append(val)

    for key, val in tensors.items():
        tensors[key] = torch.stack(val, dim=0)

    for key, val in non_tensors.items():
        non_tensors[key] = np.array(val, dtype=object)

    return {**tensors, **non_tensors}


def process_image(image: dict, max_pixels: int = 672 * 672 * 2, min_pixels: int = 512 * 512):
    import math
    from io import BytesIO

    from PIL import Image

    if isinstance(image, dict):
        image = Image.open(BytesIO(image['bytes']))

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

    return image


class RLHFDataset(Dataset):
    """
    We assume the dataset contains a column that contains prompts and other information
    """

    def __init__(
        self,
        parquet_files: Union[str, List[str]],
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin] = None,
        prompt_key='question',
        image_key='images',
        max_prompt_length=1024,
        filter_prompts=True,
        cache_dir='~/.cache/verl/rlhf',
        chat_template_func=None,
        return_raw_chat=False,
        truncation='error',
        user_prompt_round_1=None,
    ):
        if not isinstance(parquet_files, (List, ListConfig)):
            parquet_files = [parquet_files]

        self.parquet_files = copy.deepcopy(parquet_files)
        self.original_parquet_files = copy.deepcopy(parquet_files)  # use for resume
        self.cache_dir = os.path.expanduser(cache_dir)
        self.tokenizer = tokenizer
        self.processor = processor

        self.prompt_key = prompt_key
        self.image_key = image_key
        self.max_prompt_length = max_prompt_length
        self.filter_prompts = filter_prompts

        self.return_raw_chat = return_raw_chat
        self.chat_template_func = chat_template_func
        self.truncation = truncation

        self.user_prompt_round_1 = user_prompt_round_1

        # whether to store the dataset in state_dict()
        # default not store
        self.serialize_dataset = False
        self._download()
        self._read_files_and_tokenize()

    def _download(self, use_origin_parquet=False):
        from verl.utils.fs import copy_to_local

        parquet_files = self.parquet_files if not use_origin_parquet else self.original_parquet_files
        for i, parquet_file in enumerate(parquet_files):
            self.parquet_files[i] = copy_to_local(src=parquet_file, cache_dir=self.cache_dir)

    def _read_files_and_tokenize(self):
        dataframes = []
        for parquet_file in self.parquet_files:
            # read parquet files and cache
            dataframe = pd.read_parquet(parquet_file)
            dataframes.append(dataframe)
        self.dataframe = pd.concat(dataframes)

        print(f'original dataset len: {len(self.dataframe)}')

        # filter out too long prompts
        tokenizer = self.tokenizer
        prompt_key = self.prompt_key
        image_key = self.image_key

        # HACK: update prompt (hard rule for qwen-vl model)
        if self.user_prompt_round_1 is not None:

            orchmas_instructions = (
                "You are an orchestration agent. Your goal is to answer the user's question "
                "by interacting with a worker large language model (LLM) step by step.\n\n"
                "You must first conduct reasoning inside <reason>...</reason>. "
                "Then you have two choices:\n\n"
                "1. Call the worker LLM with a specific role, prompt, and worker model id:\n"
                '   <reason>...your reasoning...</reason> '
                '<interaction_prompt>{"name": "prompt_dynamic", "arguments": '
                '{"prompt": "your task description for the worker", '
                '"agent_role": "a specific expert role", '
                '"model": "gpt-5.4-mini"}}</interaction_prompt>\n\n'
                "   You MUST include the \"model\" field. Choose one id from this pool "
                "(same API; pick by task fit):\n"
                "   - gpt-5.4-mini — strong general reasoning (default-style).\n"
                "   - qwen3.5-397b-a17b — very large MoE; deep analysis / long context.\n"
                "   - gemma-4-31b-it — Google Gemma; balanced coding and instruction following.\n"
                "   - gemini-3.1-flash-image — multimodal / vision-heavy subtasks.\n"
                "   - kimi-k2.5 — long-form synthesis and dialogue-style reasoning.\n"
                "   - gpt-4.1-mini — fast, cost-efficient general helper.\n\n"
                "2. Provide the final answer directly:\n"
                "   <reason>...your final reasoning...</reason> "
                "<answer>...your answer...</answer>\n\n"
                "Rules:\n"
                "- In the first step, briefly explain the question and delegate to the worker LLM.\n"
                "- After receiving a response, reason about it and decide whether to:\n"
                "  (a) Call the worker LLM again with a different role/prompt/model, or\n"
                "  (b) Give the final answer.\n"
                "- Each interaction must build on previous ones. Do not repeat the same content.\n"
                "- The agent_role should be a specific expert (e.g., 'a medical researcher', "
                "'a math solver', 'a fact-checker', 'a domain expert in finance').\n"
                "- Please generate in English."
            )

            self.dataframe = self.dataframe.reset_index(drop=True)

            def process_images_field(images):
                if images is not None:
                    if len(images) == 0:
                        from PIL import Image
                        from io import BytesIO
                        img = Image.new("RGB", (224, 224), (200, 200, 200))
                        pic = BytesIO()
                        img.save(pic, format="JPEG")
                        pic = pic.getvalue()
                        return np.array([{'bytes': pic, 'path': None}])
                    else:
                        if len(images) > 2:
                            images = images[:2]
                        return images
                else:
                    from PIL import Image
                    from io import BytesIO
                    img = Image.new("RGB", (224, 224), (200, 200, 200))
                    pic = BytesIO()
                    img.save(pic, format="JPEG")
                    pic = pic.getvalue()
                    return np.array([{'bytes': pic, 'path': "Blank_Image_Placeholder"}])

            self.dataframe[image_key] = self.dataframe.apply(lambda row: process_images_field(row[image_key]), axis=1)

            def process_prompt_field(prompt, images):
                user_prompt_round_1 = orchmas_instructions + "\nHere is the question:\n<image> "
                if images is not None and len(images) > 0:
                    real_user_prompt_round_1 = user_prompt_round_1.replace("<image>", "<image>" * len(images))
                else:
                    real_user_prompt_round_1 = user_prompt_round_1.replace("<image>", "")
                real_prompt = real_user_prompt_round_1 + prompt.replace("<image>", "")
                return np.array([{'content': real_prompt, 'role': 'user'}])

            self.dataframe[prompt_key] = self.dataframe.apply(
                lambda row: process_prompt_field(row[prompt_key], row[image_key]), axis=1
            )

        self.dataframe = self.dataframe[
            self.dataframe.apply(
                lambda doc: len(tokenizer.apply_chat_template(doc[prompt_key], add_generation_prompt=True))
                <= self.max_prompt_length,
                axis=1,
            )
        ]

        print(f'filter dataset len: {len(self.dataframe)}')

    def resume_dataset_state(self):
        self.serialize_dataset = False if hasattr(self, 'original_parquet_files') else True
        # resume dataframe if not it's serialized in data.pt
        if not self.serialize_dataset:
            self._download(use_origin_parquet=True)  # download and resume from original parquet files
            self._read_files_and_tokenize()
        else:
            print(r'old dataloader ckpt file is used, please train from scratch for better ckpt performance')

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, item):
        """
        Note that we also return the raw_input_ids so that it can be combined with other chat template
        """
        row_dict: dict = self.dataframe.iloc[item].to_dict()

        chat = row_dict.pop(self.prompt_key)

        prompt_with_chat_template = self.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)

        # is_multi_modal = self.image_key in row_dict
        is_multi_modal = (row_dict[self.image_key] is not None)
        # is_multi_modal = (len(row_dict[self.image_key]) != 0)
        if is_multi_modal:  # expand image token
            raw_prompt = prompt_with_chat_template.replace('<image>', '<|vision_start|><|image_pad|><|vision_end|>')
            row_dict['multi_modal_data'] = {'image': [process_image(image) for image in row_dict[self.image_key]]}
            if len(row_dict[self.image_key]) == 1 and row_dict[self.image_key][0]['path'] == "Blank_Image_Placeholder":
                row_dict[self.image_key] = np.array([])
            image_inputs = self.processor.image_processor(row_dict['multi_modal_data']['image'], return_tensors='pt')
            image_grid_thw = image_inputs['image_grid_thw']
            # NOTE: We don't need to store image_inputs in row_dict for memory saving
            # row_dict['multi_modal_inputs'] = {key: val for key, val in image_inputs.items()}

            if image_grid_thw is not None:
                merge_length = self.processor.image_processor.merge_size**2
                index = 0
                while '<image>' in prompt_with_chat_template:
                    prompt_with_chat_template = prompt_with_chat_template.replace(
                        '<image>',
                        '<|vision_start|>'
                        + '<|placeholder|>' * (image_grid_thw[index].prod() // merge_length)
                        + '<|vision_end|>',
                        1,
                    )
                    index += 1

                prompt_with_chat_template = prompt_with_chat_template.replace(
                    '<|placeholder|>', self.processor.image_token
                )
        else:
            row_dict['multi_modal_data'] = {'image': []} 
            raw_prompt = prompt_with_chat_template

        input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
            prompt=prompt_with_chat_template,
            tokenizer=self.tokenizer,
            max_length=self.max_prompt_length,
            pad_token_id=self.tokenizer.pad_token_id,
            left_pad=True,
            truncation=self.truncation,
        )

        if is_multi_modal:
            from verl.models.transformers.qwen2_vl import get_rope_index

            position_ids = get_rope_index(
                self.processor,
                input_ids=input_ids[0],
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask[0],
            )  # (3, seq_len)
        else:
            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict['input_ids'] = input_ids[0]
        row_dict['attention_mask'] = attention_mask[0]
        row_dict['position_ids'] = position_ids[0]
        row_dict['raw_prompt_ids'] = self.tokenizer.encode(raw_prompt, add_special_tokens=False)

        # encode prompts without chat template
        if self.return_raw_chat:
            row_dict['raw_prompt'] = chat.tolist()

        # add index for each prompt
        index = row_dict.get("extra_info", {}).get("index", 0)
        row_dict["index"] = index

        return row_dict

    def __getstate__(self):
        if not self.serialize_dataset:
            state = self.__dict__.copy()

            if 'dataframe' in state:
                del state['dataframe']
            return state
        return self.__dict__.copy()
