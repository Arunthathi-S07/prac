import streamlit as st
from PyPDF2 import PdfReader
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_classic.chains.question_answering import load_qa_chain
from langchain_community.chat_models import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate

OPEN_AI_KEY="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"

st.header("CREATING CHATBOT USING RAG THAT ANSWER BASED ON MY NOTES")
with st.sidebar: #st.sidebar or from streamlit import sidebar
    st.title("CHATBOT ANSWER")
    file=st.file_uploader("Upload a PDF and Staring Asking Questions",type="pdf")
if file is not None:
    my_pdf=PdfReader(file)
    text=""
    for page in my_pdf.pages:
        text+=page.extract_text()
       # st.write(text)

    text_splitter=RecursiveCharacterTextSplitter(separators=["\n"],chunk_size=250,length_function=len)
    chunks=text_splitter.split_text(text)
    #st.write(chunks)
   # creating object of OpenAI Embedding class that connect to OpenAiMOdels
    embeddings=OpenAIEmbeddings(api_key=OPEN_AI_KEY)
    vectors=FAISS.from_texts(chunks,embeddings)
    #st.write(vectors)
    #User Query
    user_query=st.text_input("Type the query here")
    if user_query:
        matching_chunks=vectors.similarity_search(user_query) #covert into embeddings that is done by similarity search internally
        # define a LLM
        Llm=ChatOpenAI(
            api_key=OPEN_AI_KEY,
            max_tokens=20,
            temperature=0, #deterministic if i ask same question  it have to give same answer,if i need to add randomness temperature=1,and temperature>1 is possible but not reliable
            model="gpt-3.5-turbo"
        )
        #generate Response
        #chain=load_qa_chain(Llm,chain_type="stuff") #concate user query and relevant chunks (by similarity search) pass to llm
        #chain.run(user_query,documents=matching_chunks)
        #st.write(chain)
        # Approach 2 : Generate Response create_stuff_documents_chain()
        customized_prompt=ChatPromptTemplate.from_template( """ You are my assistant tutor. Answer the question based on the following context and if you did not get the context simply say "I don't know Jenny" : {context} Question: {input} """ )
        chain=create_stuff_documents_chain(Llm,customized_prompt)
        output=chain.invoke({"input":user_query,"input_documents":matching_chunks})
        st.write(output)








