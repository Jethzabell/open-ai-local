import os
import sys
import consts

from langchain.document_loaders import TextLoader
from langchain.indexes import VectorstoreIndexCreator

# Constants
DATA_FILE = "data.txt"

def main():
    # Set the OpenAI API key
    os.environ["OPENAI_API_KEY"] = consts.APIKEY

    # Get the query from command-line arguments
    if len(sys.argv) < 2:
        print("Please provide a query as a command-line argument.")
        return
    query = sys.argv[1]
    print("Query:", query)

    # Load data from a text file
    loader = TextLoader(DATA_FILE)

    # Create the index
    index = VectorstoreIndexCreator().from_loaders([loader])

    # Perform the query and print the results
    results = index.query(query)
    print("Results:", results)

if __name__ == "__main__":
    main()
