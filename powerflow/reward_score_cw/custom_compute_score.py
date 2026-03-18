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

"""
Custom compute_score function that extends verl's default_compute_score
to support joke evaluation using LLM-as-Judge.
"""

from typing import Any, Dict, Optional

# Import verl's default compute_score
from verl.utils.reward_score import default_compute_score as verl_default_compute_score

# Import joke reward function
from powerflow.reward_score_cw.joke_reward import compute_score as joke_compute_score


def custom_compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: Optional[str] = None,
    extra_info: Optional[Dict[str, Any]] = None,
    sandbox_fusion_url: Optional[str] = None,
    concurrent_semaphore: Optional[Any] = None,
    memory_limit_mb: Optional[int] = None,
    **kwargs,
) -> float | Dict[str, float]:
    """
    Custom compute_score function that handles joke data source with LLM-as-Judge,
    and delegates other data sources to verl's default_compute_score.
    
    Args:
        data_source: The source dataset identifier
        solution_str: The solution string to be evaluated (for joke, this is the generated joke)
        ground_truth: The ground truth answer (optional for joke)
        extra_info: Additional information that may contain the prompt
                   Note: In verl's reward manager, prompt is decoded separately and may not be in extra_info.
                   For joke evaluation, we'll try to extract prompt from extra_info, or use a default.
        sandbox_fusion_url: URL for sandbox fusion (for code tasks)
        concurrent_semaphore: Semaphore for concurrent access
        memory_limit_mb: Memory limit in MB
        **kwargs: Additional keyword arguments that may include 'prompt' if passed by reward manager
    
    Returns:
        float or dict: Score value or dictionary with detailed scores
    """
    # Handle joke data source with LLM-as-Judge
    if data_source in ["joke", "story", "poem", "creative_writing"]:
        # For creative writing tasks, we use joke evaluation
        # Extract prompt from various possible sources
        prompt = None
        
        # Try to get prompt from kwargs first (if reward manager passes it)
        prompt = kwargs.get("prompt")
        
        # Then try extra_info
        if prompt is None and extra_info is not None:
            prompt = (
                extra_info.get("prompt") 
                or extra_info.get("input") 
                or extra_info.get("prompt_text")
                or extra_info.get("prompt_str")
            )
        
        # If still no prompt, use a default (this will result in Relevance=5 in the judge)
        if prompt is None:
            prompt = "Tell me a joke"
            print(f"Warning: No prompt found for joke evaluation, using default: '{prompt}'")
        
        # Call joke compute_score
        result = joke_compute_score(
            solution_str=solution_str,
            ground_truth=ground_truth,
            prompt=prompt,
            extra_info=extra_info,
            **kwargs
        )
        
        # Return the result (dict with score and sub-scores)
        return result
    else:
        # Delegate to verl's default_compute_score for other data sources
        return verl_default_compute_score(
            data_source=data_source,
            solution_str=solution_str,
            ground_truth=ground_truth,
            extra_info=extra_info,
            sandbox_fusion_url=sandbox_fusion_url,
            concurrent_semaphore=concurrent_semaphore,
            memory_limit_mb=memory_limit_mb,
            **kwargs
        )

