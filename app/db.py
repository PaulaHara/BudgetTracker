import os
import chromadb
import mysql.connector

CHROMA_PATH = os.getenv("CHROMA_PATH", "chroma_db")
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
tx_collection = chroma_client.get_or_create_collection(name="transactions")

def get_connection():
    return mysql.connector.connect(
        host=os.getenv("MYSQL_HOST", "localhost"),
        port=int(os.getenv("MYSQL_PORT", "3306")),
        user=os.getenv("MYSQL_USER", "root"),
        password=os.getenv("MYSQL_PASSWORD", "root"),
        database=os.getenv("MYSQL_DATABASE", "budget_tracker"),
    )