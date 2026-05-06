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
# from . import gsm8k, math, prime_math, prime_code


def _default_compute_score(data_source, solution_str, ground_truth, raw_response_str):
    from . import mmOrchmas_score

    res, score, search_count = mmOrchmas_score.compute_score(solution_str, ground_truth, raw_response_str)

    if isinstance(res, (int, float, bool)):
        return float(res), float(score), float(search_count)
    else:
        return float(res[0]), float(score), float(search_count)