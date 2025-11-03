"""Prepares the RAG LLM for a chat with the user"""

from typing import Optional, Any
from pathlib import Path

from langchain_community.llms import HuggingFaceHub
from langchain.document_loaders.csv_loader import CSVLoader
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceInstructEmbeddings
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

import json
import os


def prep_llm_chain(repo_id: str, prompt: PromptTemplate, retriever: Any) -> Any:
    """Prepare the LLM Agent which answers based on the data given and follows the provided prompt
    
    Args:
        repo_id: HuggingFace model repository identifier
        prompt: LangChain prompt template for RAG
        retriever: Vector store retriever for context injection
        
    Returns:
        Configured LangChain runnable chain
        
    Raises:
        KeyError: If HUGGINGFACEHUB_API_TOKEN is not set in environment
    """
    if "HUGGINGFACEHUB_API_TOKEN" not in os.environ:
        raise KeyError(
            "HUGGINGFACEHUB_API_TOKEN must be set in environment or properties.json"
        )
    
    llm = HuggingFaceHub(
        repo_id=repo_id, 
        huggingfacehub_api_token=os.environ["HUGGINGFACEHUB_API_TOKEN"],
        model_kwargs={"temperature": 0.5, "max_length": 1024}
    )

    agent_executor = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    return agent_executor


def chat(llm: Any) -> None:
    """Initiates an interactive chat with the LLM via the command line.
    
    Args:
        llm: Configured LangChain runnable chain
        
    Note:
        Type 'quit' to exit the chat loop
    """
    print("> Chat with Sheet Simplify. Enter your queries below. Type 'quit' to exit.")
    while True:
        user_input = input("> ")
        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break
        if not user_input.strip():
            continue
            
        try:
            response = llm.invoke(user_input)
            # Extract assistant response, handling potential format variations
            if "assistant" in response:
                cleaned = response.split("assistant")[1]
            else:
                cleaned = response
            print("Sheet Simplify:", cleaned.strip())
        except Exception as e:
            print(f"Error: {e}")


def prep_rag_prompt() -> PromptTemplate:
    """Prepare the prompt to make the LLM a RAG-based model that answers queries like a chatbot.
    
    Returns:
        LangChain PromptTemplate configured for RAG with chat-format tokens
        
    Note:
        Mistral-style models require special chat formatting (im_start/im_end tokens).
        See: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1/discussions/41
    """
    sys_prompt = """Using the information contained in the context,
    give a comprehensive answer to the question.
    Respond only to the question asked, response should be concise and relevant to the question.
    Provide the number of the source document when relevant.
    If the answer cannot be deduced from the context, do not give an answer."""

    prompt = """Context:
    {context}
    ---
    Now here is the question you need to answer.

    Question: {question}"""

    # Mistral chat-format tokens
    prefix = "<|im_start|>"
    suffix = "<|im_end|>\n"
    sys_format = prefix + "system\n" + sys_prompt + suffix
    user_format = prefix + "user\n" + prompt + suffix
    assistant_format = prefix + "assistant\n"
    input_text = sys_format + user_format + assistant_format

    return PromptTemplate.from_template(input_text)


def prep_vectorstore_csv(filepath: str, embedding_model_name: str) -> Any:
    """Takes the CSV data and loads it into the FAISS vector store using HuggingFace embeddings.
    
    Args:
        filepath: Path to the CSV file to ingest
        embedding_model_name: HuggingFace model identifier for embeddings
        
    Returns:
        FAISS vector store retriever configured for similarity search
        
    Raises:
        FileNotFoundError: If the CSV file doesn't exist
        ValueError: If the CSV is empty or malformed
    """
    csv_path = Path(filepath)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {filepath}")
    
    loader = CSVLoader(
        file_path=filepath, 
        encoding="utf-8", 
        csv_args={'delimiter': ','}
    )
    data = loader.load()
    
    if not data:
        raise ValueError(f"No data loaded from CSV: {filepath}")
    
    embeddings = HuggingFaceInstructEmbeddings(
        model_name=embedding_model_name,
        model_kwargs={"device": "cuda"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.from_documents(
        data, embeddings, distance_strategy=DistanceStrategy.COSINE
    )
    return vectorstore.as_retriever()


def setup(environment_name: str, user_api_key: Optional[str] = None) -> Any:
    """Setup the LLM Chain for further usage from API or Streamlit app.
    
    Args:
        environment_name: Environment identifier (e.g., "dev", "prod")
        user_api_key: Optional HuggingFace API key; if None, loaded from properties.json
        
    Returns:
        Configured LangChain runnable ready for inference
        
    Raises:
        FileNotFoundError: If properties.json doesn't exist for the environment
        KeyError: If required keys are missing from properties.json
        ValueError: If data files are missing or invalid
    """
    properties_path = Path(f"model/{environment_name}/properties.json")
    if not properties_path.exists():
        raise FileNotFoundError(
            f"Properties file not found: {properties_path}"
        )
    
    with open(properties_path) as f:
        env_data = json.load(f)

    # Validate required configuration keys
    required_keys = ["huggingface_model_name", "embedding_model_name"]
    if user_api_key is None:
        required_keys.append("api_key")
    
    missing_keys = [key for key in required_keys if key not in env_data]
    if missing_keys:
        raise KeyError(
            f"Missing required keys in properties.json: {missing_keys}"
        )

    # Set API key from user input or config
    if user_api_key is None:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = env_data["api_key"]
    else:
        os.environ["HUGGINGFACEHUB_API_TOKEN"] = user_api_key
    
    model_name = env_data["huggingface_model_name"]
    embedding_model_name = env_data["embedding_model_name"]

    # Prep the CSV data with validation
    retriever = prep_vectorstore_csv("data/Train.csv", embedding_model_name)

    # Prepare the prompt for the LLM and chain it to the model
    prompt_template = prep_rag_prompt()

    # Prep the LLM Agent
    llm_chain = prep_llm_chain(model_name, prompt_template, retriever)

    return llm_chain


def format_llm_response(raw_response):
    """TODO: Implement robust parsing and sanitization of model outputs

    Expected behavior:
    - Strip model-specific tokens (e.g., "assistant", "<|im_end|>") and surrounding artifacts
    - Handle both chat-style and plain text-generation outputs
    - Preserve code blocks and JSON payloads; avoid truncating fenced sections
    - Optionally, in future, return structured data (text, code, citations)

    This will centralize output cleaning for API and Streamlit consumers.
    """
    raise NotImplementedError("TODO: Implement response formatting and sanitization")


def main(
    environment_name: str, 
    user_api_key: Optional[str] = None, 
    API_CALL: bool = False, 
    APP_INVOKE: bool = False
) -> None:
    """Main entry point for CLI chat interface.
    
    Args:
        environment_name: Environment identifier for configuration
        user_api_key: Optional HuggingFace API key override
        API_CALL: Reserved for future API-specific behavior
        APP_INVOKE: Reserved for future app-specific behavior
    """
    llm_chain = setup(environment_name, user_api_key)
    chat(llm_chain)


if __name__ == "__main__":
    main("dev")
