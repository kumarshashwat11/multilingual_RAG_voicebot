from langchain_core.runnables import RunnableMap, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain.memory import ConversationBufferMemory
from langchain.retrievers import EnsembleRetriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain.retrievers.document_compressors import CrossEncoderReranker
from langchain.retrievers import ContextualCompressionRetriever
from langchain.prompts import PromptTemplate
from langchain_community.llms import HuggingFaceHub
from langchain.schema import format_document
from vectorstore import get_vectorstore
from translation import translate, generate_in_vernacular
from config import SIMILARITY_THRESHOLD, MEMORY_TURNS, TOP_K, RERANKER_MODEL, REASONING_LLM, HF_TOKEN


# # ----- Memory Wrapper -----
# class MemoryWrapper:
#     def __init__(self, memory):
#         self.memory = memory


#     def save(self, inputs, outputs):
#         self.memory.save_context({"query": inputs["query"]}, {"answer": outputs})
#         return outputs


#     def load(self, inputs):
#         return {"chat_history": self.memory.load_memory_variables({}).get("chat_history", [])}
    
def get_rag_chain():
    vectorstore = get_vectorstore()
    
    # Retrievers
    semantic_retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": TOP_K})
    hybrid_retriever = vectorstore.as_retriever(search_type="mmr", search_kwargs={"k": TOP_K, "fetch_k": 20,"lambda_mult": 0.5})
    ensemble_retriever = EnsembleRetriever(retrievers=[semantic_retriever,hybrid_retriever], weights=[0.5, 0.5])
    
    # Reranker
    reranker = HuggingFaceCrossEncoder(model_name=RERANKER_MODEL)
    compressor = CrossEncoderReranker(model=reranker, top_n=3)
    compression_retriever = ContextualCompressionRetriever(base_compressor=compressor, base_retriever=ensemble_retriever)
    
    # LLM
    llm = HuggingFaceHub(repo_id=REASONING_LLM, 
                         huggingfacehub_api_token=HF_TOKEN,
                         task = "text-generation", 
                         model_kwargs={"temperature": 0.1, "max_new_tokens": 500, "top_p": 0.9})
    
    # Memory
    memory = ConversationBufferMemory(memory_key="chat_history", max_len=MEMORY_TURNS, return_messages=True)
    # memory_wrapper = MemoryWrapper(memory)

    def format_history(history):
        return "\n".join([f"User: {h.content}" if h.type == "human" else f"Assistant: {h.content}" 
                      for h in history])
    # Prompt
    prompt = PromptTemplate.from_template(
        template="""Use the following context to answer the query. If unsure, say "Mujhe is vishay mein jaankari nahi hai."
        Context: {context}
        History: {chat_history}
        Query: {query},
        Answer:""",
        
    )
    # Document formatting
    document_prompt = PromptTemplate.from_template("{page_content}")
    def combine_documents(docs):
        return "\n\n".join(format_document(doc, document_prompt) for doc in docs)
    # Chain
    
    rag_chain = (
        {
            "query": RunnablePassthrough(),  # raw Indic query comes in
            "chat_history": RunnableLambda(lambda x: memory.load_memory_variables({})["chat_history"]),
        }
        | RunnableLambda(lambda x: {
            **x,
            "query_en": translate(x["query"], src_lang="auto", tgt_lang="en"),  
        })
        | {
            "context": lambda x: combine_documents(compression_retriever.invoke(x["query_en"])),
            "chat_history": lambda x: format_history(x["chat_history"]),
            "query": lambda x: x["query_en"],
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return rag_chain, compression_retriever, memory

rag_chain, compression_retriever, memory = get_rag_chain()

# Save memory after generation
def rag_chain_with_memory(query: str) -> str:
    result = rag_chain.invoke(query)
    
    # Save to memory
    memory.save_context({"input": query}, {"output": result})
    
    return result

def run_rag(raw_query: str) -> str:
    if not raw_query.strip():
        return "क्षमा करें, मैं समझ नहीं पाया।"

    try:
        # 1. Get English answer
        english_answer = rag_chain_with_memory(raw_query)

        # Save memory
        memory.save_context({"input": raw_query}, {"output": english_answer})

        # 2. Get top retrieved docs for confidence
        docs = compression_retriever.invoke(translate(raw_query, src_lang="auto", tgt_lang="en"))
        scores = [doc.metadata.get("score", 0.0) for doc in docs]
        confidence = max(scores) if scores else 0.0

        if confidence < SIMILARITY_THRESHOLD:
            return generate_in_vernacular("मुझे इस विषय में जानकारी नहीं है।", lang="hi")

        # 3. Detect user language
        from langdetect import detect
        try:
            lang = detect(raw_query)
            lang = "en" if lang.startswith("en") else lang[:2]
            if lang not in ["hi","pa","bn","ta","te","mr","gu","kn","ml"]:
                lang = "hi"
        except:
            lang = "hi"

        # 4. Return in user's language
        return generate_in_vernacular(english_answer, lang=lang)

    except Exception as e:
        return generate_in_vernacular("क्षमा करें, कुछ त्रुटि हुई। कृपया दोबारा कोशिश करें।", lang="hi")