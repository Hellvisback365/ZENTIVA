import sys
import traceback

def test():
    try:
        import transformers
        print("transformers OK")
        sys.stdout.flush()
        from llama_index.embeddings.huggingface import HuggingFaceEmbedding
        print("HuggingFaceEmbedding imported")
        sys.stdout.flush()
        embed = HuggingFaceEmbedding(model_name="BAAI/bge-m3", device="cuda")
        print("Embed OK")
        sys.stdout.flush()
    except Exception as e:
        traceback.print_exc()

if __name__ == "__main__":
    test()
