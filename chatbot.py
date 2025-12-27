import ollama
import os
import chromadb

def get_embedding(text):
    """Generate embeddings using Ollama's embeddinggemma model"""
    response = ollama.embeddings(model='mxbai-embed-large', prompt=text)
    return response['embedding']

def query_knowledge_base(chroma_client, collection_name, query_text, n_results=3):
    """Query the vector database for relevant context"""
    try:
        collection = chroma_client.get_collection(name=collection_name)
        query_embedding = get_embedding(query_text)

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results
        )

        if results['documents'] and results['documents'][0]:
            return results['documents'][0]
        return []
    except Exception as e:
        print(f"Error querying knowledge base: {e}")
        return []

def add_to_knowledge_base(chroma_client, collection_name, text, metadata=None):
    """Add text to the vector database"""
    try:
        collection = chroma_client.get_or_create_collection(name=collection_name)
        embedding = get_embedding(text)

        import time
        doc_id = f"doc_{int(time.time() * 1000)}"

        if metadata:
            collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[text],
                metadatas=[metadata]
            )
        else:
            collection.add(
                ids=[doc_id],
                embeddings=[embedding],
                documents=[text]
            )
        print(f"Added to knowledge base: {text[:50]}...")
    except Exception as e:
        print(f"Error adding to knowledge base: {e}")

def main():
    print("Chatbot started! Type 'quit' to exit.")
    print("To include an image, type: image:/path/to/image.jpg your message here")
    print("To add knowledge: add: your knowledge text here")
    print("To query with RAG: (just ask normally, RAG is automatic)\n")

    # Connect to ChromaDB
    try:
        import chromadb.config
        print("Connecting to ChromaDB...")
        chroma_client = chromadb.HttpClient(
            host='localhost',
            port=8000,
        )
        print("Connected to ChromaDB")
        collection_name = "chatbot_knowledge"
        chroma_client.get_or_create_collection(name=collection_name)
        print(f"Connected to ChromaDB collection: {collection_name}\n")
    except Exception as e:
        print(f"Warning: Could not connect to ChromaDB: {e}")
        print("Continuing without RAG functionality...\n")
        chroma_client = None

    conversation_history = []

    while True:
        user_input = input("You: ")

        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Goodbye!")
            break

        # Check if user wants to add knowledge
        if user_input.startswith('add:'):
            if chroma_client:
                knowledge_text = user_input.replace('add:', '').strip()
                add_to_knowledge_base(chroma_client, collection_name, knowledge_text)
            else:
                print("ChromaDB not connected. Cannot add knowledge.\n")
            print()
            continue

        # Check if user wants to include an image
        image_path = None
        message_content = user_input

        conversation_history.append({
            'role': 'system',
            'content': "You are a helpful medical assistant that can answer questions and help with tasks. You are also able to use the knowledge base to answer questions."
        })

        if user_input.startswith('image:'):
            parts = user_input.split(' ', 1)
            image_path = parts[0].replace('image:', '')
            print(f"Image path: {image_path}")
            message_content = parts[1] if len(parts) > 1 else "What's in this image?"

            if not os.path.exists(image_path):
                print(f"Error: Image file not found at {image_path}\n")
                continue

        # Query knowledge base for relevant context
        if chroma_client:
            relevant_docs = query_knowledge_base(chroma_client, collection_name, message_content)
        else:
            relevant_docs = []

        # Build the prompt with RAG context
        if relevant_docs:
            context = "\n".join(relevant_docs)
            augmented_message = f"Context from knowledge base:\n{context}\n\nUser question: {message_content}"
        else:
            augmented_message = message_content

        # Build the message
        if image_path:
            conversation_history.append({
                'role': 'user',
                'content': augmented_message,
                'images': [image_path]
            })
        else:
            conversation_history.append({
                'role': 'user',
                'content': augmented_message
            })

        response = ollama.chat(
            model='hf.co/unsloth/medgemma-4b-it-GGUF:Q4_K_XL',
            messages=conversation_history
        )

        assistant_message = response['message']['content']

        conversation_history.append({
            'role': 'assistant',
            'content': assistant_message
        })

        print(f"Bot: {assistant_message}\n")

if __name__ == "__main__":
    main()
