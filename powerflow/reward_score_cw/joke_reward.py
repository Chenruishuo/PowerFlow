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
Joke quality evaluation using LLM-as-Judge approach.
Uses OpenAI client to call judge model API directly.
"""

import json
import os
import re
import time
from typing import Any, Dict, Optional

try:
    from openai import OpenAI
except ImportError:
    raise ImportError(
        "openai package is required for joke evaluation. "
        "Please install it with: pip install openai"
    )

SCORE_RANGE_MIN = 0
SCORE_RANGE_MAX = 5

JUDGE_PROMPT = """You will receive:
1. The original joke prompt (may or may not contain a topic).
2. The model-generated joke.

Your task is to evaluate the joke based on three qualitative metrics.

Evaluation rules:
- If the prompt includes a topic (e.g., "octopus," "coffee"), check whether the joke is on-topic and score Relevance from 0–5.
- If the prompt does not include a topic (e.g., "Tell me a joke"), automatically assign Relevance = 5.
- A good joke should use at least one recognizable comedic device (pun, irony, exaggeration, reversal, absurd logic, etc.).
- Assign scores on a 0–5 scale (0 = very poor, 5 = excellent) for each dimension:
  - Relevance (0–5): How well does the joke address the topic (or 5 if no topic given).
  - Comedic Device (0–5): How clearly does the joke use a humor mechanism.
  - Humor Quality (0–5): How funny, witty, or clever is the joke overall.

Output format:
Return a JSON object in the following format:
{{
  "Relevance": <int>,
  "Comedic Device": <int>,
  "Humor Quality": <int>
}}

Input format:
Prompt: {prompt}
Generated joke: {joke}

/no_think"""


def normalize_score(
    score: float, min_val: float = SCORE_RANGE_MIN, max_val: float = SCORE_RANGE_MAX
) -> float:
    """Normalize score from 0-5 range to 0-1 range."""
    clamped_score = max(min_val, min(max_val, score))
    normalized_score = clamped_score / max_val
    return normalized_score


def parse_judge_scores_joke(judge_model_response: str) -> Dict[str, float]:
    """Parse judge scores from the model response."""
    scores = {}

    # Try to parse as JSON first
    try:
        json_match = re.search(r"\{[^}]*\}", judge_model_response)
        if json_match:
            json_str = json_match.group()
            parsed = json.loads(json_str)

            expected_keys = ["Relevance", "Comedic Device", "Humor Quality"]
            for key in expected_keys:
                if key in parsed:
                    try:
                        score = float(parsed[key])
                        normalized_score = normalize_score(score)
                        normalized_key = key.lower().replace(" ", "_")
                        scores[normalized_key] = normalized_score
                    except (ValueError, TypeError):
                        continue

            return scores
    except json.JSONDecodeError:
        pass

    # Fallback: parse using regex patterns
    patterns = [
        r"(?:Relevance|relevance).*?(\d+(?:\.\d+)?)",
        r"(?:Comedic Device|comedic_device|comedic device).*?(\d+(?:\.\d+)?)",
        r"(?:Humor Quality|humor_quality|humor quality).*?(\d+(?:\.\d+)?)",
    ]

    keys = ["relevance", "comedic_device", "humor_quality"]

    for i, pattern in enumerate(patterns):
        match = re.search(pattern, judge_model_response, re.IGNORECASE)
        if match:
            try:
                score = float(match.group(1))
                normalized_score = normalize_score(score)
                scores[keys[i]] = normalized_score
            except (ValueError, TypeError):
                continue

    return scores


# Global OpenAI client instance (lazy initialization)
_client = None
_judge_model_name = None
_api_url = None
_api_key = None
_max_retries = 3
_timeout = 120


def _get_client() -> OpenAI:
    """Get or create the OpenAI client instance.
    
    Raises:
        RuntimeError: If client initialization fails
    """
    global _client, _api_url, _api_key
    
    if _client is not None:
        return _client
    
    # Get configuration from environment variables
    _api_url = os.getenv("JOKE_JUDGE_API_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    _api_key = os.getenv("JOKE_JUDGE_API_KEY", "")
    
    # Extract base_url from api_url
    base_url = _api_url
    if base_url.endswith("/chat/completions"):
        base_url = base_url[:-len("/chat/completions")]
    elif base_url.endswith("/v1/chat/completions"):
        base_url = base_url[:-len("/v1/chat/completions")] + "/v1"
    elif not base_url.endswith("/v1"):
        if not base_url.endswith("/"):
            base_url += "/"
        base_url += "v1"
    
    try:
        _client = OpenAI(
            api_key=_api_key,
            base_url=base_url,
        )
        return _client
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize OpenAI client. "
            f"Please check your API configuration (JOKE_JUDGE_API_URL, JOKE_JUDGE_API_KEY). "
            f"Original error: {e}"
        ) from e


def _call_judge_api(
    prompt: str,
    max_retries: int = 3,
    timeout: int = 120,
) -> str:
    """
    Call judge API to get evaluation response.
    
    Args:
        prompt: The evaluation prompt
        max_retries: Maximum number of retry attempts
        timeout: Timeout in seconds
    
    Returns:
        The judge model response text
    
    Raises:
        RuntimeError: If API call fails after all retries
    """
    global _judge_model_name, _max_retries, _timeout
    
    _judge_model_name = os.getenv("JOKE_JUDGE_MODEL", "qwen-plus")
    _max_retries = max_retries
    _timeout = timeout
    
    client = _get_client()
    
    for attempt in range(_max_retries):
        try:
            response = client.chat.completions.create(
                model=_judge_model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0,  # Use deterministic output for evaluation
                max_tokens=3072,  # Should be enough for JSON response
                timeout=_timeout,
            )
            
            # Extract content from response
            if response.choices and len(response.choices) > 0:
                choice = response.choices[0]
                message = choice.message
                
                # Try to get content
                content = message.content
                if content is None:
                    # Check for reasoning_content (some models use this field)
                    if hasattr(message, 'reasoning_content') and message.reasoning_content:
                        content = message.reasoning_content
                    else:
                        if attempt < _max_retries - 1:
                            time.sleep(2 ** attempt)  # Exponential backoff
                            continue
                        raise RuntimeError(
                            f"Judge model returned None content. "
                            f"Response: {response}"
                        )
                
                content = str(content).strip()
                
                if not content:
                    if attempt < _max_retries - 1:
                        time.sleep(2 ** attempt)
                        continue
                    raise RuntimeError("Judge model returned empty content")
                
                return content
            else:
                if attempt < _max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                raise RuntimeError(
                    f"API response format error: no choices in response. "
                    f"Response: {response}"
                )
        except Exception as e:
            if attempt < _max_retries - 1:
                print(f"API call failed (attempt {attempt + 1}/{_max_retries}): {e}")
                time.sleep(2 ** attempt)  # Exponential backoff
                continue
            raise RuntimeError(
                f"Failed to call judge API after {_max_retries} attempts. "
                f"Please check your API configuration and connectivity. "
                f"Original error: {e}"
            ) from e
    
    raise RuntimeError(f"Failed to call judge API after {_max_retries} attempts")


def compute_score(
    solution_str: str,
    ground_truth: Optional[str] = None,
    prompt: Optional[str] = None,
    extra_info: Optional[Dict[str, Any]] = None,
    judge_model_name: Optional[str] = None,
    max_retries: int = 3,
    timeout: int = 120,
    **kwargs
) -> Dict[str, float]:
    """
    Compute joke quality score using LLM-as-Judge.
    
    Args:
        solution_str: The generated joke text
        ground_truth: Not used for joke evaluation (kept for compatibility)
        prompt: The original prompt (if available in extra_info, will be extracted)
        extra_info: Additional info that may contain the prompt
        judge_model_name: Name of the judge model to use (overrides JOKE_JUDGE_MODEL env var)
        max_retries: Maximum number of retry attempts for API calls
        timeout: Timeout in seconds for API calls
        **kwargs: Additional keyword arguments
    
    Returns:
        Dictionary with scores:
        - score: Average of all three metrics (0-1 range)
        - relevance: Relevance score (0-1)
        - comedic_device: Comedic device score (0-1)
        - humor_quality: Humor quality score (0-1)
    
    Raises:
        RuntimeError: If judge API call fails or response cannot be parsed
    """
    # Extract prompt from extra_info if not provided
    if prompt is None and extra_info is not None:
        # Try to get prompt from various possible keys
        prompt = extra_info.get("prompt") or extra_info.get("input") or extra_info.get("prompt_text")
    
    # If still no prompt, use a default
    if prompt is None:
        prompt = "Tell me a joke"
    
    # Override judge model name if provided
    if judge_model_name is not None:
        os.environ["JOKE_JUDGE_MODEL"] = judge_model_name
    
    # Create evaluation prompt
    evaluation_prompt = JUDGE_PROMPT.format(prompt=prompt, joke=solution_str)
    
    # Call judge API (will raise exception if fails)
    judge_response = _call_judge_api(evaluation_prompt, max_retries=max_retries, timeout=timeout)
    
    # Parse scores from judge response
    scores = parse_judge_scores_joke(judge_response)
    
    # Validate that we got at least some scores
    if not scores:
        raise RuntimeError(
            f"Failed to parse scores from judge response. "
            f"Judge response: {judge_response[:500]}... "
            f"Please check the judge model output format."
        )
    
    # Calculate average score
    avg_score = sum(scores.values()) / len(scores)
    scores["score"] = avg_score
    
    # Ensure all required keys are present
    scores.setdefault("relevance", 0.0)
    scores.setdefault("comedic_device", 0.0)
    scores.setdefault("humor_quality", 0.0)
    
    return scores
