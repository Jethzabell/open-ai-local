import consts

import os
import sys
from langchain.document_loaders import DirectoryLoader
from langchain.indexes import VectorstoreIndexCreator
from langchain.chat_models import ChatOpenAI
import consts

def set_environment_variables():
    # Setting Environment Variable
    os.environ["OPENAI_API_KEY"] = consts.APIKEY

def retrieve_command_line_argument():
    # Retrieving Command-Line Argument
    if len(sys.argv) > 1:
        query = sys.argv[1]
        return query
    else:
        print("Please provide a query as a command-line argument.")
        sys.exit(1)

def initialize_document_loader():
    # Initializing Document Loader; loads documents from a directory
    loader = DirectoryLoader(".", glob="*.txt")
    return loader

def create_vectorstore_index(loader):
    # Creating Vectorstore Index; creates an index based on those documents
    index = VectorstoreIndexCreator().from_loaders([loader])
    return index

def query_index(index, query):
    # Querying the Index; passing the query to OPENAI to generate a response
    response = index.query(query, llm=ChatOpenAI())
    return response

if __name__ == "__main__":
    # Step 1: Set Environment Variables
    set_environment_variables()

    # Step 2: Retrieve Command-Line Argument
    query = retrieve_command_line_argument()

    # Step 3: Print the Query
    print("Query:", query)

    # Step 4: Initialize Document Loader
    loader = initialize_document_loader()

    # Step 5: Create Vectorstore Index
    index = create_vectorstore_index(loader)

    # Step 6: Query the Index
    response = query_index(index, query)

    # Step 7: Print the Response
    print("Response:", response)
