# This file demonstrates conditional routing in LangChain using RunnableBranch.
# It first classifies the sentiment of an input feedback using PydanticOutputParser,
# and then routes the execution to different prompts based on whether the sentiment
# is positive or negative.

from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.schema.runnable import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal

# Load environment variables from .env file
load_dotenv()

model = ChatOpenAI()

parser = StrOutputParser()

# Define a Pydantic schema for structured output parsing (sentiment classification)
class Feedback(BaseModel):
    sentiment: Literal['positive', 'negative'] = Field(description='Give the sentiment of the feedback')

# Initialize the Pydantic parser with the schema
parser2 = PydanticOutputParser(pydantic_object=Feedback)

# Prompt to classify the sentiment, injecting format instructions from the parser
prompt1 = PromptTemplate(
    template='Classify the sentiment of the following feedback text into postive or negative \n {feedback} \n {format_instruction}',
    input_variables=['feedback'],
    partial_variables={'format_instruction':parser2.get_format_instructions()}
)

# Chain to classify feedback into 'positive' or 'negative'
classifier_chain = prompt1 | model | parser2

# Prompt to generate a response for positive feedback
prompt2 = PromptTemplate(
    template='Write an appropriate response to this positive feedback \n {feedback}',
    input_variables=['feedback']
)

# Prompt to generate a response for negative feedback
prompt3 = PromptTemplate(
    template='Write an appropriate response to this negative feedback \n {feedback}',
    input_variables=['feedback']
)

# Branching logic: routes to different chains based on the sentiment output of the classifier
branch_chain = RunnableBranch(
    (lambda x:x.sentiment == 'positive', prompt2 | model | parser),
    (lambda x:x.sentiment == 'negative', prompt3 | model | parser),
    RunnableLambda(lambda x: "could not find sentiment") # Default fallback
)

# Final chain: run classifier first, then route based on its result
chain = classifier_chain | branch_chain

# Execute the chain with sample feedback and print the result
print(chain.invoke({'feedback': 'This is a beautiful phone'}))

# Attempt to print a visual ASCII graph of the chain's execution flow
chain.get_graph().print_ascii()