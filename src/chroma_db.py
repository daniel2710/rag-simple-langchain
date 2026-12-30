import os
import shutil
from langchain_core.documents import Document
from langchain_chroma import Chroma

CHROMA_PATH = "chroma"

def save_to_chroma_db(chunks: list[Document], embedding_model) -> Chroma:
    if os.path.exists(CHROMA_PATH):
        try:
            shutil.rmtree(CHROMA_PATH)
        except Exception as e:
            print(f"Error al eliminar la base de datos: {e}")
            return
    
    db = Chroma.from_documents(
        chunks,
        persist_directory=CHROMA_PATH,
        embedding=embedding_model,
    )

    print(f"Guardados {len(chunks)} chunks en {CHROMA_PATH}")

    return db
    