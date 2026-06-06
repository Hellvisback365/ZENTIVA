import sys
print("starting trace")
sys.stdout.flush()

try:
    import sentence_transformers
    print("imported sentence_transformers")
    sys.stdout.flush()
except Exception as e:
    import traceback
    traceback.print_exc()

print("done")
