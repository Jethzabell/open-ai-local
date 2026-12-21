# Open AI Local

Search your own UTF-8 text files and get answers with source references. The current CLI uses Python 3.12+ and has no third-party Python dependencies.

## Quick start

Try it without installing a model or making any network requests:

    python local_qa.py examples/desk.md "How wide is the walnut desk?" --excerpts-only

For generated answers, start Ollama locally, download a local model and pass its name from ollama list:

    python local_qa.py examples/desk.md "How wide is the walnut desk?" --model YOUR_LOCAL_MODEL

Pass a file or folder containing TXT, Markdown, RST, LOG or CSV files. The CLI ranks passages by how many distinct query words they match, ignoring accent marks for matching, and prints their true starting file and line. It doesn't search PDFs or build a persistent index. If the keywords don't match, try the wording used in the documents.

The CLI contacts Ollama only on 127.0.0.1, skips proxies and redirects, and doesn't send anything to the OpenAI API. Download the model before using it offline and choose a downloaded local model. For private documents, disable Ollama's cloud features in its settings as well. Check the cited excerpts before relying on a generated answer.

## Scripting

    python local_qa.py examples/desk.md "How wide is the walnut desk?" --excerpts-only --json

JSON reports contain an `answer` (null in excerpts-only mode or when nothing matches) and a `sources` array with one-based IDs, relative file paths, line numbers, and original text. No matches produce an empty array. Input or local server errors go to stderr with a nonzero exit code. If your local Ollama service listens on another port, pass `--port 11435` (the host is always 127.0.0.1).

## Development

    python -m unittest -v

## Legacy examples

The four original LangChain / OpenAI examples are historical references, not supported CLI entry points. They use older LangChain imports and a local configuration module that is not provided. Their dependencies are not pinned in this repository; installing today's LangChain packages alone does not make the original scripts compatible. Use the standard-library local CLI above for supported workflows. For a separate modernization of the examples, start with the [LangChain migration guide](https://docs.langchain.com/oss/python/migrate/langchain-v1).
