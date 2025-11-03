"""Alternative implementations and reference functions for local LLM execution.

This module contains functions for running models locally with quantization
and alternative prompting strategies. These are kept for reference but not
used in the main production path.
"""

from typing import Any, List, Tuple
import torch
import pandas as pd

from transformers import pipeline, AutoModelForCausalLM, BitsAndBytesConfig
from langchain_experimental.agents import create_pandas_dataframe_agent
from langchain.prompts import ChatPromptTemplate


def prep_local_llm_chain(
    model_name: str, 
    prompt: Any, 
    tokenizer: Any, 
    data: pd.DataFrame
) -> Any:
    """Add the prompt to a locally-hosted LLM via a chain for RAG use cases.
    
    Args:
        model_name: HuggingFace model identifier
        prompt: Prompt template or string
        tokenizer: Pre-loaded tokenizer instance
        data: Pandas DataFrame for the agent to query
        
    Returns:
        LangChain agent executor configured for DataFrame queries
        
    Note:
        Uses 4-bit quantization (NF4) to reduce memory footprint.
        This is an alternative to the HuggingFace Hub approach in llm.py.
    """
    # Configure 4-bit quantization for memory efficiency
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name, quantization_config=bnb_config
    )

    reader_llm = pipeline(
        model=model,
        tokenizer=tokenizer,
        task="text-generation",
        do_sample=True,
        temperature=0.2,
        repetition_penalty=1.1,
        return_full_text=False,
        max_new_tokens=500,
    )

    agent_executor = create_pandas_dataframe_agent(
        reader_llm, data, agent_type="tool-calling", verbose=True
    )

    return agent_executor


def prep_prompt(user_input: str = "What are the columns in the data?") -> List[Any]:
    """Build a standard chat prompt with RAG structure.
    
    Args:
        user_input: The user's question to inject into the prompt
        
    Returns:
        List of formatted chat messages
        
    Note:
        This implementation did not perform well in initial testing;
        kept for reference. The Mistral-style prompt in llm.py is preferred.
    """
    messages = [
        ("system", "Answer the query using the context provided. Be succinct. Your name is The Data Master"),
        ("human", "Hello! I come to you for understanding the data."),
        ("ai", "Hey! All good. Just ask me the exact questions and I will be glad to help."),
        ("human", "{user_input}")
    ]
    chat_template = ChatPromptTemplate.from_messages(messages)
    formatted_messages = chat_template.format_messages(user_input=user_input)
    return formatted_messages
