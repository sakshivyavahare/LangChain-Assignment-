import argparse
import json
from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from typing import List
from dotenv import load_dotenv

load_dotenv()

# Define the Desired Data Structure 
class Relation(BaseModel):
    name: str = Field(description="Name of the related character")
    relation: str = Field(description="Relationship type (e.g., Father, Sister)")

class CharacterProfile(BaseModel):
    name: str = Field(description="Name of the character")
    storyTitle: str = Field(description="Title of the story")
    summary: str = Field(description="Brief summary of the character's story")
    relations: List[Relation] = Field(description="List of relationships with other characters")
    characterType: str = Field(description="Role (e.g., Protagonist, Villain)")

def get_character_info(character_name):
    # 1. Load the Vector DB
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 2. Setup LLM and Parser
    # FIX: Switched to 'open-mistral-7b' which is the standard free-tier model
    llm = ChatMistralAI(model="open-mistral-7b", temperature=0)
    
    parser = JsonOutputParser(pydantic_object=CharacterProfile)

    # 3. Define Prompt
    template = """
    You are a literary assistant. Using the context provided below, extract detailed information about the character "{character}".
    
    Context:
    {context}

    Requirements:
    - If the character is not found in the context, return a JSON with empty fields but do not crash.
    - Format the output strictly as JSON.
    
    {format_instructions}
    """

    prompt = ChatPromptTemplate.from_template(template)

    # 4. Create Chain
    chain = prompt | llm | parser

    # 5. Execute Retrieval and Generation
    # Note: The embedding step happens here (retriever.invoke)
    relevant_docs = retriever.invoke(character_name)
    context_text = "\n\n".join([doc.page_content for doc in relevant_docs])
    
    try:
        result = chain.invoke({
            "character": character_name,
            "context": context_text,
            "format_instructions": parser.get_format_instructions()
        })
        print(json.dumps(result, indent=4))
        
    except Exception as e:
        print(json.dumps({"error": "Could not process character", "details": str(e)}))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CLI Command 2: get-character-info")
    parser.add_argument("name", help="Input: A character name")
    args = parser.parse_args()
    
    get_character_info(args.name)