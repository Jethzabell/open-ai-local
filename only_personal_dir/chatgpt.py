import os
import sys
import consts
from langchain.document_loaders import DirectoryLoader
from langchain.indexes import VectorstoreIndexCreator

# 2. Setting Environment Variable
os.environ["OPENAI_API_KEY"]=consts.APIKEY

# 3. Retrieving Command-Line Argument
query=sys.argv[1]

# 4. Printing the Query
print(query)

# 5. Initializing Document Loader; loads documents from a directory
loader=DirectoryLoader(".",glob="*.txt")

# 6. Creating Vectorstore Index; creates an index based on those documents
index = VectorstoreIndexCreator().from_loaders([loader])

# 7. Querying the Inde; performs a query on the index with the provided query string
print(index.query(query))