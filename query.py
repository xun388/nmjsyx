from pathlib import Path

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


CHROMA_DB_PATH = Path(__file__).with_name("chroma_db")
COLLECTION_NAME = "rag_collection"
RESULT_COUNT = 3


def main() -> None:
    client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )

    question = input("请输入你的问题：").strip()
    if not question:
        print("问题不能为空。")
        return

    results = collection.query(
        query_texts=[question],
        n_results=RESULT_COUNT,
    )

    documents = results["documents"][0]
    print(f"\n最相关的 {len(documents)} 条文本：")
    for index, document in enumerate(documents, start=1):
        print(f"\n--- 结果 {index} ---")
        print(document)


if __name__ == "__main__":
    main()
