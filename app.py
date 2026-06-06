import streamlit as st
import os
import torch
if not hasattr(torch, "float8_e8m0fnu"):
    setattr(torch, "float8_e8m0fnu", torch.float32)
import chromadb
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.core.vector_stores import ExactMatchFilter, MetadataFilters
from llama_index.retrievers.bm25 import BM25Retriever
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.core.query_engine import RetrieverQueryEngine
from dotenv import load_dotenv

load_dotenv()

# --- CONFIGURAZIONE UI (Tema Blu) ---
st.set_page_config(page_title="Engine Sales Assistant", layout="wide")
st.markdown("""
    <style>
    .stButton>button { background-color: #0056b3; color: white; border-radius: 5px; border: none; }
    .stButton>button:hover { background-color: #004494; color: white; }
    h1, h2, h3 { color: #0056b3; }
    </style>
""", unsafe_allow_html=True)

# --- INIZIALIZZAZIONE MOTORE RAG (Cache per evitare ricaricamenti) ---
@st.cache_resource
def load_rag_engine():
    # 1. LLM dirottato su OpenRouter (Nvidia Nemotron 120B)
    Settings.llm = OpenAILike(
        model="nvidia/nemotron-3-super-120b-a12b:free",
        api_key=os.getenv("OPENROUTER_API_KEY"),
        api_base="https://openrouter.ai/api/v1",
        is_chat_model=True,
        temperature=0.1,
        # Aggiungiamo un limite di token nel caso il modello sia prolisso
        max_tokens=1024 
    )
    
    # 2. Stesso modello di embedding locale usato per l'ingestion
    import torch
    _device = "cuda" if torch.cuda.is_available() else "cpu"
    Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device=_device)
    
    # 3. Connessione al DB locale
    db = chromadb.PersistentClient(path="./chroma_db")
    chroma_collection = db.get_collection("engine_knowledge_base")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)
    
    # L'HACK GENIALE: Recuperiamo i testi direttamente da ChromaDB in 0.1 secondi
    db_data = chroma_collection.get()
    all_nodes = []
    if db_data and db_data.get('ids') and db_data.get('documents'):
        for i in range(len(db_data['ids'])):
            node = TextNode(
                id_=db_data['ids'][i],
                text=db_data['documents'][i],
                metadata=db_data['metadatas'][i] if db_data.get('metadatas') else {}
            )
            all_nodes.append(node)
            
    return index, all_nodes

index, all_nodes = load_rag_engine()

# --- GESTIONE STATO DELLA CHAT ---
if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "assistant", "content": "Ciao! Sono il tuo assistente tecnico-normativo. Dimmi pure."}]
if "last_context" not in st.session_state:
    st.session_state.last_context = ""
if "last_response" not in st.session_state:
    st.session_state.last_response = ""

# --- SIDEBAR (Filtri e Automazioni) ---
with st.sidebar:
    st.header("⚙️ Impostazioni Ricerca")
    st.info("Seleziona il dominio per evitare allucinazioni sui dati.")
    search_domain = st.radio("Cerca in:", ["Tutto", "Normative e Leggi", "Listini e Prodotti"])
    
    st.divider()
    st.header("⚡ Automazioni (Risparmia 20 min)")
    # Il pulsante si attiva solo se c'è un'ultima risposta salvata
    if st.button("Genera Email Ufficiale", disabled=(st.session_state.last_response == "")):
        with st.spinner("Generazione email in corso..."):
            email_prompt = f"Scrivi un'email formale a un cliente di una Pubblica Amministrazione basata su questa risposta. Tono professionale, cita le leggi. Risposta: {st.session_state.last_response}"
            email_output = Settings.llm.complete(email_prompt)
            st.session_state.messages.append({"role": "assistant", "content": f"**📧 Bozza Email Generata:**\n\n{email_output.text}"})
            st.rerun()

# --- RENDERIZZAZIONE MESSAGGI STORICI ---
st.title("🛡️ Engine AI - Sales & Compliance Assistant")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# --- LOGICA DI RISPOSTA ---
prompt = st.chat_input("Es. Quali sono i limiti di tolleranza per un autovelox su strada urbana?")

if prompt:
    # Mostra domanda utente
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # 1. Filtriamo i nodi di testo per il BM25 in base alla scelta nella UI
    if search_domain == "Normative e Leggi":
        filters = MetadataFilters(filters=[ExactMatchFilter(key="categoria", value="normativa")])
        filtered_nodes = [n for n in all_nodes if n.metadata.get("categoria") == "normativa"]
    elif search_domain == "Listini e Prodotti":
        filters = MetadataFilters(filters=[ExactMatchFilter(key="categoria", value="commerciale")])
        filtered_nodes = [n for n in all_nodes if n.metadata.get("categoria") == "commerciale"]
    else:
        filters = None
        filtered_nodes = all_nodes

    # 2. Inizializziamo i DUE Retrievers (Vettoriale + Lessicale)
    vector_retriever = index.as_retriever(similarity_top_k=10, filters=filters)
    bm25_retriever = BM25Retriever.from_defaults(nodes=filtered_nodes, similarity_top_k=10)

    # 3. FONDIMO I RISULTATI (Hybrid Search reale)
    retriever = QueryFusionRetriever(
        [vector_retriever, bm25_retriever],
        similarity_top_k=5,
        num_queries=1,
        mode="reciprocal_rerank",
        use_async=False,
    )

    # 4. Assembliamo il Query Engine SENZA Reranker (per evitare crash)
    query_engine = RetrieverQueryEngine.from_args(
        retriever=retriever,
        system_prompt="Sei un assistente legale/commerciale di Engine. Rispondi in modo conciso e OBIETTIVO usando ESCLUSIVAMENTE il contesto. Devi SEMPRE citare il nome del file da cui hai preso l'informazione alla fine della risposta."
    )

    with st.chat_message("assistant"):
        with st.spinner("Analisi dei documenti in corso..."):
            response = query_engine.query(prompt)
            
            # Formattazione della risposta e delle fonti
            final_text = str(response)
            source_docs = set([node.metadata.get('file_name', 'Sconosciuto') for node in response.source_nodes])
            sources_str = "\n\n**Fonti Utilizzate:** " + ", ".join(source_docs)
            
            full_response = final_text + sources_str
            st.markdown(full_response)
            
            # Espandi per vedere il testo grezzo (Trasparenza)
            with st.expander("Mostra i paragrafi esatti estratti dal database"):
                for idx, node in enumerate(response.source_nodes):
                    st.write(f"**Chunk {idx+1} (dal file {node.metadata.get('file_name')}):** {node.text}")

    # Salva stato
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    st.session_state.last_response = final_text