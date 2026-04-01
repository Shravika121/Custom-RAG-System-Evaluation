from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import HuggingFaceHub
from langchain.chains import RetrievalQA
import os

docs = []
for file in os.listdir("data/docs"):
    loader = TextLoader(f"data/docs/{file}")
    docs.extend(loader.load())

splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=50)
texts = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(texts, embeddings)

retriever = db.as_retriever()

llm = HuggingFaceHub(repo_id="google/flan-t5-base")

qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

def ask_question(query):
    return qa.run(query)
