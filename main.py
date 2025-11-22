from app.service.llm_service import get_rag_response
from dotenv import load_dotenv
import os
import time
load_dotenv()

if __name__ == "__main__":
    while True:
        
        query = input("User: ")
        if query.lower() == "exit":
            break
        start_time = time.time()
        response = get_rag_response(query)
        end_time = time.time()
        print(f"AI: {response}\n")
        print(f"Time taken: {end_time - start_time:.2f} seconds")
