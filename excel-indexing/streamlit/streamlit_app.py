import streamlit as st
from model import llm

st.title("📊 Sheet Simplify")
st.markdown("*Natural Language Querying for Excel Data using RAG*")

# Sidebar configuration
with st.sidebar:
    st.header("Configuration")
    user_api_key = st.text_input(
        'HuggingFace API Key', 
        type='password',
        help="Enter your HuggingFace API token"
    )
    st.markdown("---")
    st.markdown("### About")
    st.markdown(
        "Sheet Simplify uses RAG (Retrieval Augmented Generation) "
        "to answer questions about your data in natural language."
    )


def invoke_llm(user_api_key: str, text: str) -> None:
    """Invoke the LLM with the given query and display results.
    
    Args:
        user_api_key: HuggingFace API token
        text: User query text
    """
    try:
        with st.spinner("Processing your query..."):
            llm_chain = llm.setup("dev", user_api_key)
            raw_response = llm_chain.invoke(text)
            
            # Clean up response tokens
            cleaned = raw_response
            if "assistant" in cleaned:
                cleaned = cleaned.split("assistant")[1]
            if "<|im_end|>" in cleaned:
                cleaned = cleaned.split("<|im_end|>")[0]
            
            st.success("Response generated successfully!")
            st.info(cleaned.strip())
    except FileNotFoundError as e:
        st.error(f"❌ Data file not found: {e}")
    except KeyError as e:
        st.error(f"❌ Configuration error: {e}")
    except Exception as e:
        st.error(f"❌ Error: {e}")


# Main query form
with st.form("query_form"):
    text = st.text_area(
        "Enter your question:", 
        "Give a summary of the data provided",
        height=100,
        help="Ask questions about your data in natural language"
    )
    submitted = st.form_submit_button("🔍 Submit Query")
    
    if submitted:
        if not user_api_key or user_api_key.strip() == "":
            st.warning("⚠️ Please enter your HuggingFace API key in the sidebar", icon="⚠")
        elif not text.strip():
            st.warning("⚠️ Please enter a question", icon="⚠")
        else:
            invoke_llm(user_api_key, text)
