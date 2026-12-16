# Gen AI learning

> **This is just the beginning!** More updates are on the way, including a **full-fledged hybrid chatbot**.

Small Python examples for learning LangChain, from sending a single prompt to building a chatbot that answers questions about PDFs. The examples run independently in a terminal or through Streamlit.

## Run your first chatbot

From the repository root, create a virtual environment and install the dependencies. These commands use Python 3.13 on macOS or Linux.

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create a local `.env` file in the repository root. For the chatbot, only `GOOGLE_API_KEY` is needed. Add the other keys when you try the corresponding examples.

```dotenv
GOOGLE_API_KEY=
OPENAI_API_KEY=
MISTRAL_API_KEY=
```

Fill in the values locally and keep the file private. Hosted API calls may incur charges. If a provider rejects a model name, check the model ID in the script against the models available to your account.

```sh
python -m streamlit run chatmodels/streamlit_chatbot.py
```

Open the local URL printed by Streamlit and ask a question. For terminal chat, run `python chatmodels/chatbot.py` and type `exit` to finish.

## Try LangChain runnables

Runnables are steps you can connect with the `|` operator. Each step passes its output to the next. These examples use `GOOGLE_API_KEY` and print their results in the terminal.

| Pattern | Command | What happens |
| --- | --- | --- |
| Sequence | `python runnables/runnable_sequesce.py` | A prompt asks Gemini to translate “Hello, how are you?” into Spanish. A parser extracts the translated text. |
| Parallel | `python runnables/parallel_runnables.py` | Two independent calls receive the same request to sum even numbers. One generates Python code and the other explains the task. |
| Passthrough | `python runnables/runnable_passthrough.py` | Gemini generates code first. One branch keeps that code unchanged while the other asks Gemini to explain it. |

Compare the last two scripts to see what the explanation step receives. In the parallel example it receives the original request. In the passthrough example it receives the generated code.

## Ask questions about a PDF

The retrieval-augmented generation (RAG) examples use OpenAI for embeddings and Google Gemini for answers. Set both API keys and install the PDF reader separately because it is missing from `requirements.txt`.

```sh
python -m pip install pypdf
python -m streamlit run rag_project/ui_main.py
```

1. Upload a PDF with selectable text in the sidebar.
2. Click **Process Document**. The app splits the text into overlapping chunks and stores them with their embeddings in `chroma_db/`.
3. Ask a question. The app retrieves up to three passages and sends them with your question to Gemini.

**Document privacy** — OpenAI receives text for embedding. The local index persists across restarts, and searches can include previously indexed PDFs. **Clear Chat** clears the conversation and leaves the index intact.

### Terminal workflow

Set `data_path` in [vectore_store/db.py](vectore_store/db.py) to a PDF on your machine. The current path points to a local cricket handbook. Run both commands from the repository root so they use the same database directory.

```sh
python vectore_store/db.py
python rag_project/main.py
```

The first script indexes whole pages and can finish silently. The second starts a cricket Q&A session. Type `exit` or `quit` to finish.

## More examples

| Example | Command | Provider |
| --- | --- | --- |
| Single prompt | `python chatmodels/chat_gemini.py` | Google |
| Laptop recommendation | `python chatmodels/chat_gpt.py` | OpenAI |
| Mistral chat | `python chatmodels/chat_mistral.py` | Mistral |
| Structured movie summary with Pydantic | `python chat_prompt_template.py/prompttemplate_summary.py` | Google |
| Movie summary in the browser | `python -m streamlit run chat_prompt_template.py/ui_prompttemplate_summary.py` | Google |

### Local Hugging Face models

These examples need additional packages and download model weights on first use. TinyLlama generates a response, and MiniLM converts sample sentences into numeric vectors.

```sh
python -m pip install langchain-huggingface transformers torch sentence-transformers
python chatmodels/chat_huggingface.py
python embeddingmodels/huggingface_embeddings.py
```
