# This file demonstrates a simple LangChain pipeline.
# It uses a PromptTemplate to format the input, passes it to an OpenAI Chat Model,
# and parses the output into a plain string using StrOutputParser.

from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os
import openai

# Load environment variables from .env file
load_dotenv()

# Sanitize OPENAI_API_KEY: keep only the first line and strip surrounding quotes/whitespace.
# This prevents accidental newlines or appended text (e.g. from bad .env entries)
# becoming part of the Authorization header which causes `Illegal header value` errors.
if "OPENAI_API_KEY" in os.environ:
    key = os.environ.get("OPENAI_API_KEY", "")
    # Keep only the first non-empty line
    key = next((line for line in key.splitlines() if line.strip()), "").strip()
    # Remove surrounding quotes if present
    if (key.startswith('"') and key.endswith('"')) or (key.startswith("'") and key.endswith("'")):
        key = key[1:-1]
    os.environ["OPENAI_API_KEY"] = key

# Define a prompt template with a 'topic' variable
prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)

# Initialize the OpenAI Chat Model
model = ChatOpenAI()

# Initialize a string output parser to extract text from the model's response
parser = StrOutputParser()

# Create a simple chain by piping the prompt, model, and parser together
chain = prompt | model | parser

def _fallback_generate(topic: str, n: int = 5) -> str:
    return "\n".join([f"{i}. {topic.title()} — placeholder fact {i} (fallback due to API error)." for i in range(1, n + 1)])

try:
    # Execute the chain by providing a value for the 'topic' variable
    result = chain.invoke({'topic': 'cricket'})
except Exception as e:
    # Prefer detecting OpenAI quota/rate errors, but always provide a fallback.
    try:
        from openai.error import RateLimitError
    except Exception:
        RateLimitError = None

    if RateLimitError and isinstance(e, RateLimitError):
        print("OpenAI API error: rate limit/quota exceeded. Falling back to local output.")
    else:
        # also detect common insufficient_quota text
        msg = str(e).lower()
        if 'quota' in msg or 'insufficient_quota' in msg:
            print("OpenAI API error: insufficient quota. Falling back to local output.")
        else:
            print("OpenAI API request failed — using fallback. Error:", e)

    result = _fallback_generate('cricket', n=5)

print(result)

try:
    chain.get_graph().print_ascii()
except ImportError:
    print("Optional dependency 'grandalf' not installed; skip ASCII graph. Install with: pip install grandalf")