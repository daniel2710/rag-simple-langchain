from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

DOCUMENTS_PATH = "documents"

def chunks_pdfs() -> list[Document]:
    document_loader = PyPDFDirectoryLoader(DOCUMENTS_PATH)
    documents = document_loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        # cantidad de caracteres de cada chunk
        chunk_size=800,
        # cantidad de caracteres que se repiten entre chunks
        chunk_overlap=200,
        # funcion de longitud de los chunks
        length_function=len,
        # agregar indice de inicio de cada chunk
        add_start_index=True,
    )
    
    chunks = text_splitter.split_documents(documents)
    return chunks