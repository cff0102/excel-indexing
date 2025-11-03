"""Flask web server exposing endpoints to LLM chats."""
import os
import logging

from flask import Flask, request, jsonify
from model import llm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # Do not use GPU

app = Flask(__name__)


@app.route("/")
def index():
    """Provide simple health check route."""
    return jsonify({
        "service": "Sheet Simplify",
        "status": "running",
        "version": "0.1"
    })


@app.route("/v1/summary", methods=["GET", "POST"])
def summary():
    """Provide a summary of the data provided. Responds to both GET and POST requests.
    
    Returns:
        JSON response with summary or error message
    """
    try:
        summary_question = "Give me a summary of the data provided"
        logger.info("Initializing LLM chain for summary request")
        llm_chain = llm.setup("dev")
        
        logger.info("Invoking LLM with summary query")
        raw_response = llm_chain.invoke(summary_question)
        
        # Extract assistant response
        if "assistant" in raw_response:
            cleaned_response = raw_response.split("assistant")[1].strip()
        else:
            cleaned_response = raw_response.strip()
        
        return jsonify({
            "summary": cleaned_response,
            "status": "success"
        })
    except FileNotFoundError as e:
        logger.error(f"File not found: {e}")
        return jsonify({
            "error": "Data file or configuration not found",
            "details": str(e),
            "status": "error"
        }), 404
    except Exception as e:
        logger.error(f"Error generating summary: {e}")
        return jsonify({
            "error": "Failed to generate summary",
            "details": str(e),
            "status": "error"
        }), 500


def main():
    """Run the app."""
    app.run(host="0.0.0.0", port=8000, debug=False)


if __name__ == "__main__":
    main()
