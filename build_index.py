import os
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    setattr(torch, "float8_e8m0fnu", torch.float32)
import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.core.node_parser import SentenceSplitter

# 1. Setup dell'Embedding Locale
print("Caricamento del modello BGE-M3 in locale...")
# Usa bge-m3 che è formidabile per l'italiano
# Autodetect: usa CUDA se disponibile, altrimenti CPU
import torch
_device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"   Device selezionato: {_device}")
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device=_device)

# 2. Inizializzazione del Database Persistente
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("engine_knowledge_base")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

# 3. Funzioni di Lettura con Metadati
def load_and_tag_documents(directory_path, tag_value):
    if not os.path.exists(directory_path):
        return []
    
    # Usiamo PyMuPDFReader per l'estrazione PDF sicura
    from llama_index.readers.file import PyMuPDFReader
    
    # SimpleDirectoryReader gestisce in automatico PDF, JSON, CSV
    reader = SimpleDirectoryReader(
        input_dir=directory_path, 
        recursive=True,
        file_extractor={".pdf": PyMuPDFReader()}
    )
    docs = reader.load_data()
    
    # Applica i metadati per il filtraggio futuro
    for doc in docs:
        doc.metadata["categoria"] = tag_value
    return docs

print("Lettura e tagging dei documenti in corso...")
docs_normative = load_and_tag_documents("./data/normative", "normativa")
docs_listini = load_and_tag_documents("./data/listini", "commerciale")

all_docs = docs_normative + docs_listini

if not all_docs:
    print("Nessun documento trovato. Controlla le cartelle in /data/")
    exit()

# 4. Chunking Avanzato
# 512 token mantengono intatto il senso di un articolo di legge
text_parser = SentenceSplitter(chunk_size=512, chunk_overlap=100)

# 5. Creazione dell'Indice (Questo passo farà sudare la GPU)
print(f"Indicizzazione di {len(all_docs)} documenti. Potrebbe volerci qualche minuto...")
index = VectorStoreIndex.from_documents(
    all_docs,
    storage_context=storage_context,
    embed_model=embed_model,
    transformations=[text_parser],
    show_progress=True
)

print("Indicizzazione completata! Il database è stato salvato in /chroma_db/")