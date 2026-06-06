import sys
import trace
print("Tracing sentence_transformers import...")

# Trace solo l'importazione di sentence_transformers
tracer = trace.Trace(count=False, trace=True, ignoredirs=[sys.prefix, sys.exec_prefix])
tracer.run('import sentence_transformers')
