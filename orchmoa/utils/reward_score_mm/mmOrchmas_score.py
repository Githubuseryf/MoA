# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import string
import copy
from eval import cal_f1, cal_em
import math
# adapted from search-r1
def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction, golden_answers):
    '''
    prediction: string
    golden_answers: list or string, support multi candidate answers
    '''
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    exactly_match = False
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer == normalized_prediction:
            exactly_match = True
            break
    return exactly_match


def subem_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer in normalized_prediction:
            score = 1
            break
    return score


def extract_solution(prediction):
    """Extract the equation from the solution string."""

    answer_pattern = r'<answer>(.*?)</answer>'
    match = re.finditer(answer_pattern, prediction, re.DOTALL)
    matches = list(match)

    if not matches:
        return None
    else:
        return matches[-1].group(1).strip()


def is_valid_direct_answer(response, direct_answer_format) -> bool:
    """
    Check Direct Answer: <reason>...</reason><answer>...</answer>
      1) Structure Matching
      2) Pattern Count: <reason>...</reason>, <answer>...</answer>
      3) No any search/interaction actions included
    """
    pattern = direct_answer_format
    if not re.match(pattern, response, re.DOTALL):
        return False
    if response.count('<reason>') != 1 or response.count('</reason>') != 1:
        return False
    if response.count('<answer>') != 1 or response.count('</answer>') != 1:
        return False
    if '<search><img></search>' in response:
        return False
    if '<text_search>' in response or '</text_search>' in response:
        return False
    if '<interaction_prompt>' in response or '</interaction_prompt>' in response:
        return False
    return True


def is_valid_image_search(response, call_image_search_format) -> bool:
    """
    Check Image Search: <reason>...</reason>...<search><img></search>
    """
    pattern = call_image_search_format
    if not re.match(pattern, response, re.DOTALL):
        return False
    if response.count('<reason>') != 1 or response.count('</reason>') != 1:
        return False
    if response.count('<search><img></search>') != 1:
        return False
    if '<answer>' in response or '</answer>' in response:
        return False
    if '<text_search>' in response or '</text_search>' in response:
        return False
    return True


def is_valid_text_search(response, call_text_search_format) -> bool:
    """
    Check Text Search: <reason>...</reason>...<text_search>...</text_search>
    """
    pattern = call_text_search_format
    if not re.match(pattern, response, re.DOTALL):
        return False
    if response.count('<reason>') != 1 or response.count('</reason>') != 1:
        return False
    if response.count('<text_search>') != 1 or response.count('</text_search>') != 1:
        return False
    if '<answer>' in response or '</answer>' in response:
        return False
    if '<search><img></search>' in response:
        return False
    return True


def is_valid_interaction_prompt(response, interaction_prompt_format) -> bool:
    """
    Check OrchMAS Interaction: <reason>...</reason>...<interaction_prompt>...</interaction_prompt>
      1) Structure Matching
      2) Pattern Count: exactly one <reason> and one <interaction_prompt>
      3) No <answer> tags allowed
      4) JSON inside <interaction_prompt> must contain agent_role, prompt, and model
    """
    pattern = interaction_prompt_format
    if not re.match(pattern, response, re.DOTALL):
        return False
    if response.count('<reason>') != 1 or response.count('</reason>') != 1:
        return False
    if response.count('<interaction_prompt>') != 1 or response.count('</interaction_prompt>') != 1:
        return False
    if '<answer>' in response or '</answer>' in response:
        return False
    ip_match = re.search(r'<interaction_prompt>(.*?)</interaction_prompt>', response, re.DOTALL)
    if ip_match:
        raw = ip_match.group(1).strip()
        if '"agent_role"' in raw and '"prompt"' in raw and '"model"' in raw:
            return True
        return False
    return False


def format_reward(input_string: list):
    """
    Check if the model's response follows the required formats and return a reward.
    Supports both legacy (search-based) and OrchMAS (interaction_prompt-based) formats.

    [OrchMAS Format]:
      - N-1 rounds of <reason>...</reason><interaction_prompt>...</interaction_prompt>
      - Final round: <reason>...</reason><answer>...</answer>
    [Legacy Format]:
      - N-1 rounds of image/text search
      - Final round: <reason>...</reason><answer>...</answer>
    """
    conv_rounds = len(input_string)
    format_score, search_count = 0, 0

    direct_answer_format = r'^<reason>.*</reason>.*<answer>.*</answer>$'
    call_image_search_format = r'^<reason>.*</reason>.*<search><img></search>$'
    call_text_search_format = r'^<reason>.*</reason>.*<text_search>.*</text_search>$'
    interaction_prompt_format = r'^<reason>.*</reason>.*<interaction_prompt>.*</interaction_prompt>$'

    responses = [resp.strip() for resp in input_string]

    if conv_rounds > 1:
        for i in range(conv_rounds - 1):
            if is_valid_interaction_prompt(responses[i], interaction_prompt_format):
                search_count += 1
            elif is_valid_image_search(responses[i], call_image_search_format):
                search_count += 1
            elif is_valid_text_search(responses[i], call_text_search_format):
                search_count += 1
        if search_count == conv_rounds - 1 and is_valid_direct_answer(responses[-1], direct_answer_format):
            format_score = 1
    elif conv_rounds == 1:
        if is_valid_direct_answer(responses[0], direct_answer_format):
            format_score = 1
    else:
        raise ValueError(f"[Error Occured] Number of responses is {conv_rounds}, which is not supported currently!")

    return format_score, search_count


def compute_response_diversity(responses: list) -> float:
    """
    Measure reasoning diversity across turns using word-level Jaccard distance.
    Higher value = more diverse responses across turns.
    Returns a value in [0, 1].
    """
    if len(responses) <= 1:
        return 0.0
    stripped = [r.strip() for r in responses if r.strip()]
    if len(stripped) <= 1:
        return 0.0

    word_sets = []
    for r in stripped:
        cleaned = re.sub(r'<[^>]+>', '', r)
        words = set(cleaned.lower().split())
        if words:
            word_sets.append(words)
    if len(word_sets) <= 1:
        return 0.0

    distances = []
    for i in range(len(word_sets) - 1):
        union = word_sets[i] | word_sets[i + 1]
        if not union:
            continue
        intersection = word_sets[i] & word_sets[i + 1]
        distances.append(1.0 - len(intersection) / len(union))
    return sum(distances) / len(distances) if distances else 0.0


DIVERSITY_REWARD_WEIGHT = 0.1


def compute_score(prediction: list, ground_truth: list, raw_response_str: str):

    # Extract Answer
    assert len(prediction) > 0, "[Error Occured] Model Responses are empty!"
    answer = extract_solution(prediction=prediction[-1])

    score = 0
    # Correctness Check: EM/SubEM
    if answer is not None:
        score = cal_f1([ground_truth], [answer])

    # Format Check
    format_score, search_count = format_reward(prediction)

    if format_score == 1 and search_count >= 1:
        overall_score = copy.deepcopy(score) * (1 - 2 / (search_count + 2))
    elif format_score == 0 and search_count >= 1:
        overall_score = -0.5 + copy.deepcopy(score) * (1 - 2 / (search_count + 2))
    else:
        overall_score = -0.5

    # Diversity Reward: encourage different reasoning across turns
    diversity = compute_response_diversity(prediction)
    overall_score += DIVERSITY_REWARD_WEIGHT * diversity

    search_cnt = search_count if format_score == 1 else 0

    return overall_score, score, search_cnt
