from pydantic import BaseModel, Field
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from app.config import settings
import json

# Define structural outputs using Pydantic
class GradeDocuments(BaseModel):
    """Binary score for document relevance check."""
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )
    explanation: str = Field(
        description="Brief explanation justifying the score"
    )

class GradeHallucination(BaseModel):
    """Binary score for checking if generation is grounded in document context."""
    binary_score: str = Field(
        description="Answer is grounded in / supported by the documents, 'yes' or 'no'"
    )
    explanation: str = Field(
        description="Brief explanation of why the answer is or isn't grounded"
    )
    critique: str = Field(
        default="",
        description="If not grounded (binary_score='no'), provide a detailed critique explaining what specific parts are hallucinated or unsupported, and how they should be corrected or removed. Leave blank if grounded."
    )

class GradeAnswer(BaseModel):
    """Binary score for checking if answer actually addresses the user's question."""
    binary_score: str = Field(
        description="Answer addresses the user's question, 'yes' or 'no'"
    )
    explanation: str = Field(
        description="Brief explanation of why the answer is or isn't useful"
    )
    critique: str = Field(
        default="",
        description="If not useful (binary_score='no'), list exactly what part of the user's question was not answered, what details are missing, or what search queries should be used to find the missing data. Leave blank if useful."
    )

# Initialize ChatGroq LLM
def get_llm():
    return ChatGroq(
        temperature=0.0,
        model_name=settings.GROQ_MODEL,
        groq_api_key=settings.GROQ_API_KEY
    )

def grade_document_relevance(question: str, doc_content: str) -> GradeDocuments:
    """Grades if a document chunk is relevant to the question."""
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a grading assistant evaluating the relevance of a retrieved document to a user question.\n"
                   "Evaluate if the document contains facts, concepts, or information that could help answer the question.\n"
                   "Provide a binary score: 'yes' or 'no'. Do not make things up. Give a clear explanation."),
        ("human", "User Question: {question}\n\nRetrieved Document Chunks:\n{doc_content}")
    ])
    
    try:
        structured_llm = llm.with_structured_output(GradeDocuments)
        chain = prompt | structured_llm
        return chain.invoke({"question": question, "doc_content": doc_content})
    except Exception as e:
        # Fallback to manual JSON prompting
        fallback_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a grading assistant. Evaluate the relevance of a retrieved document to a user question.\n"
                       "Return ONLY a JSON object with keys: 'binary_score' ('yes' or 'no') and 'explanation' (string text)."),
            ("human", "User Question: {question}\n\nRetrieved Document:\n{doc_content}")
        ])
        chain = fallback_prompt | llm
        res = chain.invoke({"question": question, "doc_content": doc_content})
        try:
            data = json.loads(res.content)
            return GradeDocuments(binary_score=data["binary_score"], explanation=data["explanation"])
        except:
            return GradeDocuments(binary_score="yes", explanation=f"Fallback grading due to parsing error: {str(e)}")

def grade_hallucination(documents: str, generation: str) -> GradeHallucination:
    """Grades if the generated answer is grounded in the retrieved document context."""
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a critic agent checking if an LLM generation is grounded in a set of retrieved documents.\n"
                   "Is the generation completely supported by, and derived from, the facts in the retrieved documents?\n"
                   "Provide a binary score: 'yes' (grounded, no hallucination) or 'no' (not grounded, contains hallucination).\n"
                   "Provide a clear, honest explanation and details on exactly what is wrong if binary_score is 'no' in the critique field."),
        ("human", "Retrieved Documents:\n{documents}\n\nGenerated LLM Answer:\n{generation}")
    ])
    
    try:
        structured_llm = llm.with_structured_output(GradeHallucination)
        chain = prompt | structured_llm
        return chain.invoke({"documents": documents, "generation": generation})
    except Exception as e:
        # Fallback
        fallback_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a critic checking if an LLM generation is grounded in retrieved documents.\n"
                       "Return ONLY a JSON object with keys: 'binary_score' ('yes' or 'no'), 'explanation' (string text), and 'critique' (string text)."),
            ("human", "Retrieved Documents:\n{documents}\n\nGenerated Answer:\n{generation}")
        ])
        chain = fallback_prompt | llm
        res = chain.invoke({"documents": documents, "generation": generation})
        try:
            data = json.loads(res.content)
            return GradeHallucination(
                binary_score=data["binary_score"],
                explanation=data["explanation"],
                critique=data.get("critique", "")
            )
        except:
            return GradeHallucination(binary_score="no", explanation=f"Fallback grading due to parsing error: {str(e)}", critique="Grader error fallback.")

def grade_answer_relevance(question: str, generation: str) -> GradeAnswer:
    """Grades if the generated answer actually answers the user's question."""
    llm = get_llm()
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a grading assistant evaluating if a generated answer actually addresses the user's question.\n"
                   "Does the answer resolve the query, or is it helpful and direct?\n"
                   "Provide a binary score: 'yes' (it answers the query) or 'no' (it does not answer the query, or is a generic cop-out).\n"
                   "If binary_score is 'no', provide a detailed critique explaining what is missing in the critique field."),
        ("human", "User Question: {question}\n\nGenerated LLM Answer:\n{generation}")
    ])
    
    try:
        structured_llm = llm.with_structured_output(GradeAnswer)
        chain = prompt | structured_llm
        return chain.invoke({"question": question, "generation": generation})
    except Exception as e:
        # Fallback
        fallback_prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a grading assistant. Evaluate if the answer addresses the question.\n"
                       "Return ONLY a JSON object with keys: 'binary_score' ('yes' or 'no'), 'explanation' (string text), and 'critique' (string text)."),
            ("human", "User Question: {question}\n\nGenerated Answer:\n{generation}")
        ])
        chain = fallback_prompt | llm
        res = chain.invoke({"question": question, "generation": generation})
        try:
            data = json.loads(res.content)
            return GradeAnswer(
                binary_score=data["binary_score"],
                explanation=data["explanation"],
                critique=data.get("critique", "")
            )
        except:
            return GradeAnswer(binary_score="yes", explanation=f"Fallback grading due to parsing error: {str(e)}", critique="Grader error fallback.")

