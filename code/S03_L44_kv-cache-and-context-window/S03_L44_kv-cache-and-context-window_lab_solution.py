"""
ML, Deep Learning & LLMs: Zero to Practice
Lecture 44: KV cache & context window | Lab SOLUTION

Reference solutions. Try the starter file first!
Run:  python S03_L44_kv-cache-and-context-window_lab_solution.py
Needs: Python 3.10+ (standard library only)
"""

# ======================================================================
# Exercise 1: Work with and without cache
# For 400 generated tokens, count the token passes without a cache, one
# plus two up to 400, and with a cache, one per token. Print both and
# the speedup with one decimal place.
# Expected output:
#   without cache: 80200
#   with cache   : 400
#   speedup ~200.5x
# ======================================================================
print("--- Exercise 1 ---")
ex1_n = 400
ex1_no_cache = sum(range(1, ex1_n + 1))
ex1_with_cache = ex1_n
print("without cache:", ex1_no_cache)
print("with cache   :", ex1_with_cache)
print(f"speedup ~{ex1_no_cache / ex1_with_cache:.1f}x")


# ======================================================================
# Exercise 2: KV cache for a small model
# Write a function kv_cache_bytes for layers, heads, head size, tokens
# and bytes per number. For 24 layers, 16 heads, head size 64, fp16 and
# 4096 tokens, print the cache in megabytes and one token's cost in
# kilobytes.
# Expected output:
#   cache: 402.7 MB
#   per token: 98.3 KB
# ======================================================================
print("--- Exercise 2 ---")
def kv_cache_bytes(layers, heads, head_dim, tokens, nbytes):
    return 2 * layers * heads * head_dim * tokens * nbytes

ex2_total = kv_cache_bytes(24, 16, 64, 4096, 2)
ex2_one = kv_cache_bytes(24, 16, 64, 1, 2)
print(f"cache: {ex2_total / 1e6:.1f} MB")
print(f"per token: {ex2_one / 1e3:.1f} KB")


# ======================================================================
# Exercise 3: How long a context fits?
# Use the lesson's model: 32 layers, 32 heads, head size 128. With
# kv_cache_bytes for one token, work out how many whole tokens fit in 8
# and in 24 gigabytes of fp16 cache, and in 8 gigabytes of 1-byte cache.
# Expected output:
#   bytes per token: 524288
#   8 GB, fp16 : 15258 tokens
#   24 GB, fp16: 45776 tokens
#   8 GB, 1 byte: 30517 tokens
# ======================================================================
print("--- Exercise 3 ---")
ex3_fp16 = kv_cache_bytes(32, 32, 128, 1, 2)
ex3_int8 = kv_cache_bytes(32, 32, 128, 1, 1)
print("bytes per token:", ex3_fp16)
print("8 GB, fp16 :", int(8e9 // ex3_fp16), "tokens")
print("24 GB, fp16:", int(24e9 // ex3_fp16), "tokens")
print("8 GB, 1 byte:", int(8e9 // ex3_int8), "tokens")
