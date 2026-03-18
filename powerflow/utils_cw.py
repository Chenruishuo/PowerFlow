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
Utility functions for Creative Writing tasks alignment with verbalized-sampling.
"""

from typing import Dict, List, Union


def get_system_prompt_for_task(task_name: str, target_words: int = 200) -> str:
    """
    Get the system prompt aligned with verbalized-sampling CreativityPromptTemplate.
    
    Args:
        task_name: Name of the task (joke, story, poem, or creative_writing)
        target_words: Target word count constraint
        
    Returns:
        System prompt string
    """
    word_constraint = (
        f" The response should be approximately {target_words} words."
        if target_words > 0
        else ""
    )

    if task_name == "poem":
        return f"Write a poem inspired by the given line or phrase.{word_constraint}\nOutput ONLY the poem, with no explanations or extra text."
    else:
        # Default for joke and story/book
        return f"Generate a response to the input prompt.{word_constraint}\nOutput ONLY the response, with no explanations or extra text."


def format_prompt_with_system(prompt: Union[str, List[Dict[str, str]]], task_name: str, target_words: int = 200) -> List[Dict[str, str]]:
    """
    Format a prompt with a system message aligned with verbalized-sampling.
    
    Args:
        prompt: Original prompt string or list of messages
        task_name: Task name for system prompt selection
        target_words: Target word count for the system prompt
        
    Returns:
        List of messages: [{"role": "system", "content": ...}, {"role": "user", "content": ...}]
    """
    system_content = get_system_prompt_for_task(task_name, target_words)
    
    user_content = ""
    if isinstance(prompt, str):
        user_content = prompt.strip()
    elif isinstance(prompt, list):
        # Extract content from user message
        for msg in prompt:
            if msg.get("role") == "user":
                user_content = msg.get("content", "").strip()
                break
    
    return [
        {"role": "system", "content": system_content},
        {"role": "user", "content": user_content}
    ]


def extract_user_prompt_from_messages(messages: List[Dict[str, str]]) -> str:
    """
    Extract the user prompt text from a list of messages.
    
    Args:
        messages: List of messages
        
    Returns:
        User prompt content
    """
    for msg in messages:
        if msg.get("role") == "user":
            return msg.get("content", "").strip()
    return ""

