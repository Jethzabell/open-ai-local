# Open AI Local

Search your own UTF-8 text files and get answers with source references. The current CLI uses Python 3.12+ and has no third-party Python dependencies.

## Quick start

Try it without installing a model or making any network requests:

    python local_qa.py examples/desk.md "How wide is the walnut desk?" --excerpts-only

For generated answers, start Ollama locally, download a local model and pass its name from ollama list:

    python local_qa.py examples/desk.md "How wide is the walnut desk?" --model YOUR_LOCAL_MODEL

Pass a file or folder containing TXT, Markdown, RST, LOG or CSV files. The CLI finds passages by keyword overlap and prints the source file and line for each one. It doesn't search PDFs or build a persistent index. If the keywords don't match, try the wording used in the documents.

The CLI contacts Ollama only on 127.0.0.1, skips proxies and redirects, and doesn't send anything to the OpenAI API. Download the model before using it offline and choose a downloaded local model. For private documents, disable Ollama's cloud features in its settings as well. Check the cited excerpts before relying on a generated answer.

## Development

    python -m unittest -v

The original LangChain / OpenAI examples are kept in their existing directories for reference. They are not the supported entry point and may require their original dependencies and local configuration.
