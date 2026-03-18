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
Diversity metrics computation for validation.
Computes semantic diversity (1 - average pairwise cosine similarity) and 
vocabulary diversity (ROUGE-L, lower is better).
"""

import os
from typing import List, Dict, Any, Optional
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

try:
    from openai import OpenAI
except ImportError:
    raise ImportError(
        "openai package is required for diversity metrics. "
        "Please install it with: pip install openai"
    )


def _longest_common_subsequence(text1: str, text2: str) -> int:
    """Compute the length of the longest common subsequence between two texts."""
    words1 = text1.split()
    words2 = text2.split()
    
    m, n = len(words1), len(words2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if words1[i - 1] == words2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    
    return dp[m][n]


def compute_rouge_l(candidate: str, reference: str) -> float:
    """
    Compute ROUGE-L score between candidate and reference texts.
    
    Args:
        candidate: Candidate text
        reference: Reference text
    
    Returns:
        ROUGE-L F1 score (0-1 range)
    """
    lcs_length = _longest_common_subsequence(candidate, reference)
    candidate_length = len(candidate.split())
    reference_length = len(reference.split())
    
    if candidate_length == 0 or reference_length == 0:
        return 0.0
    
    precision = lcs_length / candidate_length
    recall = lcs_length / reference_length
    
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def get_embedding(text: str, client: OpenAI, model_name: str = "text-embedding-3-small") -> List[float]:
    """
    Get embedding for a text using OpenAI API.
    
    Args:
        text: Input text
        client: OpenAI client instance
        model_name: Embedding model name
    
    Returns:
        Embedding vector as a list of floats
    
    Raises:
        RuntimeError: If embedding computation fails
    """
    try:
        response = client.embeddings.create(model=model_name, input=text)
        return response.data[0].embedding
    except Exception as e:
        raise RuntimeError(
            f"Failed to compute embedding for text. "
            f"Please check your API configuration. "
            f"Original error: {e}"
        ) from e


def compute_semantic_diversity(
    responses: List[str],
    client: OpenAI,
    embed_model: str = "text-embedding-3-small"
) -> float:
    """
    Compute semantic diversity as 1 - average pairwise cosine similarity.
    
    Args:
        responses: List of response texts
        client: OpenAI client instance
        embed_model: Embedding model name
    
    Returns:
        Semantic diversity score (0-1 range, higher is better)
    
    Raises:
        RuntimeError: If embedding computation fails
    """
    if len(responses) < 2:
        return 0.0
    
    # Compute embeddings for all responses
    embeddings = []
    for response in responses:
        embedding = get_embedding(response, client, embed_model)
        embeddings.append(embedding)
    
    # Convert to numpy array and normalize
    embeddings_array = np.array(embeddings)
    embeddings_normalized = normalize(embeddings_array, norm="l2", axis=1)
    
    # Compute pairwise cosine similarity
    similarity_matrix = cosine_similarity(embeddings_normalized)
    
    # Clip similarities to valid range [-1, 1]
    similarity_matrix = np.clip(similarity_matrix, -1.0, 1.0)
    
    # Calculate average pairwise similarity (excluding diagonal)
    similarities = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            similarities.append(float(similarity_matrix[i, j]))
    
    if not similarities:
        return 0.0
    
    avg_similarity = np.mean(similarities)
    
    # Convert to diversity: diversity = 1 - similarity (clipped to [0, 1])
    diversity = 1 - np.clip(avg_similarity, 0.0, 1.0)
    
    return float(diversity)


def compute_vocabulary_diversity(responses: List[str]) -> float:
    """
    Compute vocabulary diversity as average pairwise ROUGE-L score.
    Lower ROUGE-L means higher diversity.
    
    Args:
        responses: List of response texts
    
    Returns:
        Average pairwise ROUGE-L score (0-1 range, lower is better for diversity)
    """
    if len(responses) < 2:
        return 0.0
    
    rouge_l_scores = []
    for i in range(len(responses)):
        for j in range(i + 1, len(responses)):
            score = compute_rouge_l(responses[i], responses[j])
            rouge_l_scores.append(score)
    
    if not rouge_l_scores:
        return 0.0
    
    return float(np.mean(rouge_l_scores))


def compute_diversity_metrics_for_prompt_group(
    responses: List[str],
    client: Optional[OpenAI] = None,
    embed_model: str = "text-embedding-3-small"
) -> Dict[str, float]:
    """
    Compute both semantic and vocabulary diversity metrics for a group of responses.
    
    Args:
        responses: List of response texts for the same prompt
        client: OpenAI client instance (if None, will create one)
        embed_model: Embedding model name
    
    Returns:
        Dictionary with diversity metrics:
        - semantic_diversity: 1 - average pairwise cosine similarity (0-1, higher is better)
        - vocabulary_diversity_rouge_l: Average pairwise ROUGE-L (0-1, lower is better)
    """
    if client is None:
        # Get API configuration from environment
        api_url = os.getenv("JOKE_JUDGE_API_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        api_key = os.getenv("JOKE_JUDGE_API_KEY", "")
        
        # Extract base_url
        base_url = api_url
        if base_url.endswith("/chat/completions"):
            base_url = base_url[:-len("/chat/completions")]
        elif base_url.endswith("/v1/chat/completions"):
            base_url = base_url[:-len("/v1/chat/completions")] + "/v1"
        elif not base_url.endswith("/v1"):
            if not base_url.endswith("/"):
                base_url += "/"
            base_url += "v1"
        
        client = OpenAI(api_key=api_key, base_url=base_url)
    
    semantic_diversity = compute_semantic_diversity(responses, client, embed_model)
    vocabulary_diversity_rouge_l = compute_vocabulary_diversity(responses)
    
    return {
        "semantic_diversity": semantic_diversity,
        "vocabulary_diversity_rouge_l": vocabulary_diversity_rouge_l,
    }

