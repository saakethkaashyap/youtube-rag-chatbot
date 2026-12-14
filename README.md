# YouTube RAG Chatbot

Ask questions about a YouTube video from the terminal. The chatbot uses the video's English captions, so it can't answer questions about things that are only visible on screen.

## How it works

1. The YouTube Transcript API fetches English captions. Python joins them into one string.
2. LangChain splits the text into chunks of up to 1,000 characters with a target overlap of 200 characters.
3. OpenAI's `text-embedding-3-small` converts the chunks into vectors. FAISS stores them in memory.
4. For each question, the retriever finds up to four similar chunks. A LangChain Expression Language (LCEL) chain puts them and the question into a prompt for `gpt-4o-mini`. The prompt asks it to say it doesn't know if the context is insufficient.

The index lasts until you exit. Each question is independent. OpenAI receives the transcript chunks and questions, and API usage may incur charges.

## Setup

I used Python 3.11. From the project folder in PowerShell, run these commands once.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace `your_openai_api_key_here` with your OpenAI API key. Keep this file private.

## Run

```powershell
.\.venv\Scripts\python.exe main.py
```

Paste a video link or its 11-character ID. For example, you could enter the following inputs for an interview video.

```text
YouTube URL or video ID: https://www.youtube.com/watch?v=Gfr50f6ZBvo
Question (type exit to quit): What does the speaker say about DeepMind?
Question (type exit to quit): How does the speaker describe the role of AI in science?
Question (type exit to quit): exit
```

## Reference

Adapted from the Jupyter notebook `rag_using_langchain.ipynb`. I kept its RAG settings and prompt, updated the transcript and splitter APIs, and added terminal input.
