import streamlit as st
from openai import OpenAI

from langchain_core.output_parsers.string import StrOutputParser
from langchain_core.messages import SystemMessage
from langchain_core.prompts import (HumanMessagePromptTemplate, ChatPromptTemplate)
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import (ChatOpenAI, OpenAIEmbeddings)
from langchain_chroma.vectorstores import Chroma 
from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters.markdown import MarkdownHeaderTextSplitter

chat = ChatOpenAI(model = "gpt-4o", temperature = 0, api_key=st.secrets["OPEN_AI_KEY"])

embedding = OpenAIEmbeddings(model = "text-embedding-3-small", api_key=st.secrets["OPEN_AI_KEY"])

str_output_parser = StrOutputParser()

vectorestore = Chroma(embedding_function=embedding, persist_directory=".asthma_nhs_final")

retriever = vectorestore.as_retriever(search_type = "mmr", search_kwargs = {"k":1, "lambda_mult": 0.7})

PROMPT_S = '''You will receive questions from people about asthma.
Answer only using the retrieved NHS asthma text.
Do not add external medical information.
If the retrieved context does not contain the answer, say the NHS page does not cover it.
Keep your tone clear, calm, and factual.'''

PROMPT_TEMPLATE_H = '''This is the question:
{question}
This is the context:
{context}''' 

prompt_s = SystemMessage(content = PROMPT_S)
prompt_template_h = HumanMessagePromptTemplate.from_template(PROMPT_TEMPLATE_H)

chat_prompt_template = ChatPromptTemplate([prompt_s, prompt_template_h])

chain = ({"context": retriever, "question": RunnablePassthrough()} 
         | chat_prompt_template
         | chat 
         | str_output_parser)

st.header("NHS Asthma Information Assistant", divider = True)

question = st.text_input(
    "Ask a question about asthma:",
    help="Type your question and press Enter"
)

if question:
    response_placeholder = st.empty()
    response_text = ""

    result = chain.stream(question)

    for chunk in result:
        response_text += chunk
        response_placeholder.markdown(response_text)
else:
    st.warning("Please enter a question about asthma.", icon = "⚠️")

