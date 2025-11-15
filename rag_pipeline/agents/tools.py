from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.chat_models import ChatOpenAI
from langchain.agents import Tool
from rag_pipeline.embedding.index_faiss import load_faiss
from rag_pipeline.embedding.embedder import get_embedder
from config import EMBED_MODELS, model_index_dirs

# Load base FAISS retriever (use mpnet or default)
model_key = "mpnet"
model_name = EMBED_MODELS[model_key]
paths = model_index_dirs(model_key)
vs = load_faiss(paths["g0512"], get_embedder(model_name))
llm = ChatOpenAI(model="gpt-4-turbo", temperature=0.4)

def retrieve_context(query, k=3):
    docs = vs.similarity_search(query, k=k)
    return "\n".join(d.page_content for d in docs)

# ---------------- Quiz Generator ----------------
quiz_prompt = PromptTemplate(
    input_variables=["topic", "context"],
    template=(
        "You are a medical instructor. Based on the context, "
        "generate 5 multiple-choice questions with 4 options each. "
        "Mark the correct option and ensure clinical accuracy.\n\n"
        "Topic: {topic}\n\nContext:\n{context}"
    )
)
quiz_chain = LLMChain(llm=llm, prompt=quiz_prompt)

def generate_quiz(topic: str):
    context = retrieve_context(topic)
    return quiz_chain.run(topic=topic, context=context)

# ---------------- Curriculum Generator ----------------
curriculum_prompt = PromptTemplate(
    input_variables=["topic", "context"],
    template=(
        "Design a 5-day learning curriculum for {topic}.\n"
        "Include daily objectives, key concepts, and practical examples.\n\nContext:\n{context}"
    )
)
curriculum_chain = LLMChain(llm=llm, prompt=curriculum_prompt)

def generate_curriculum(topic: str):
    context = retrieve_context(topic)
    return curriculum_chain.run(topic=topic, context=context)

# ---------------- Adaptive Explanation ----------------
explain_prompt = PromptTemplate(
    input_variables=["topic", "context"],
    template=(
        "Explain {topic} step-by-step as if teaching an undergraduate student. "
        "Begin simple, then go deeper.\n\nContext:\n{context}"
    )
)
explain_chain = LLMChain(llm=llm, prompt=explain_prompt)

def explain_concept(topic: str):
    context = retrieve_context(topic)
    return explain_chain.run(topic=topic, context=context)

# Register Tools
tools = [
    Tool(name="GenerateQuiz", func=generate_quiz, description="Create quiz questions for a topic"),
    Tool(name="GenerateCurriculum", func=generate_curriculum, description="Design structured study plans"),
    Tool(name="ExplainConcept", func=explain_concept, description="Explain concepts clearly step-by-step"),
]