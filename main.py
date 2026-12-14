import os
import re
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda, RunnableParallel, RunnablePassthrough
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAIError
from requests import RequestException
from youtube_transcript_api import CouldNotRetrieveTranscript, YouTubeTranscriptApi


def get_video_id(value):
    value = value.strip()
    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", value):
        return value

    if "://" not in value:
        value = "https://" + value
    try:
        url = urlparse(value)
    except ValueError:
        return None

    if url.scheme not in ("http", "https"):
        return None

    path = url.path.strip("/")
    video_id = ""
    if url.hostname in ("youtu.be", "www.youtu.be"):
        video_id = path
    elif url.hostname in ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"):
        if path == "watch":
            video_id = parse_qs(url.query).get("v", [""])[0]
        elif path.startswith(("shorts/", "embed/", "live/")):
            video_id = path.split("/", 1)[1]

    if re.fullmatch(r"[a-zA-Z0-9_-]{11}", video_id):
        return video_id
    return None


def get_transcript(video_id):
    captions = YouTubeTranscriptApi().fetch(video_id, languages=["en"])
    return " ".join(caption.text for caption in captions).strip()


def format_docs(retrieved_docs):
    return "\n\n".join(doc.page_content for doc in retrieved_docs)


def build_chain(transcript):
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.create_documents([transcript])

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vector_store = FAISS.from_documents(chunks, embeddings)
    retriever = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    prompt = PromptTemplate(
        template="""
      You are a helpful assistant.
      Answer ONLY from the provided transcript context.
      If the context is insufficient, just say you don't know.

      {context}
      Question: {question}
    """,
        input_variables=["context", "question"],
    )

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(format_docs),
        "question": RunnablePassthrough(),
    })
    return parallel_chain | prompt | llm | StrOutputParser()


def main():
    load_dotenv()
    video_id = get_video_id(input("YouTube URL or video ID: "))
    if not video_id:
        print("Please enter a valid YouTube URL or video ID.")
        return

    try:
        transcript = get_transcript(video_id)
    except (CouldNotRetrieveTranscript, RequestException):
        print("Could not fetch English captions. Check the video and your connection.")
        return

    if not transcript:
        print("No English captions were found for this video.")
        return

    if os.getenv("OPENAI_API_KEY", "").strip() in ("", "your_openai_api_key_here"):
        print("Set OPENAI_API_KEY in your .env file and run the program again.")
        return

    try:
        print("Indexing transcript...")
        chain = build_chain(transcript)
        while True:
            question = input("\nQuestion (type exit to quit): ").strip()
            if question.lower() == "exit":
                break
            if question:
                print("Answer:", chain.invoke(question))
    except OpenAIError:
        print("OpenAI request failed. Check your API key, quota and connection.")


if __name__ == "__main__":
    main()
