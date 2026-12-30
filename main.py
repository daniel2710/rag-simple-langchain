from langchain_core.prompt_values import ChatPromptValue
from langchain_openai.chat_models import ChatOpenAI
from src.text_processor import chunks_pdfs
from src.chroma_db import save_to_chroma_db
from langchain_openai import OpenAIEmbeddings
from langchain.prompts import ChatPromptTemplate
import os

os.environ["OPENAI_API_KEY"] = ""

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY not found in environment variables")

# importamos la funcion que toma los pdfs y los procesa (divide en chunks)
processed_documents = chunks_pdfs()

# modelo de embedding, tranforma los textos en vectores
embedding_model = OpenAIEmbeddings(
    model="text-embedding-3-large"
)

# guardamos en chroma
db = save_to_chroma_db(processed_documents, embedding_model)

query = "¿Qué ofrece Roma?"

# buscamos en la base de datos
docs = db.similarity_search_with_score(query, k=3)

context = "\n\n---\n\n".join([doc.page_content for doc, _score in docs])

PROMPT_TEMPLATE = """
Eres un asistente especializado en proporcionar información precisa sobre los servicios de una empresa de viajes.
Tu tarea es responder a las preguntas del usuario utilizando la información proporcionada en el contexto.
Si la información no está disponible en el contexto, responde con "No tengo información suficiente para responder a esa pregunta."

Contexto:
{context}

Pregunta del usuario:
{question}

Respuesta:
"""

prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

prompt = prompt_template.format(context=context, question=query)

# importar openIA
model = ChatOpenAI(model="gpt-4o-mini")

response = model.predict(prompt)

print(response)
