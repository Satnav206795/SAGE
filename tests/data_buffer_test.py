from ..training.data_buffer import TokenBuffer

buffer = TokenBuffer(max_size=500)
tokens = list(range(1800))
chunks = buffer.append(tokens)

test_1 = (
    len(chunks) == 3
    and all(len(chunk) == 500 for chunk in chunks)
    and chunks[0] == list(range(0, 500))
    and chunks[1] == list(range(500, 1000))
    and chunks[2] == list(range(1000, 1500))
    and buffer.buffer == list(range(1500, 1800))
)

# Add another 400 tokens
new_chunks = buffer.append(list(range(1800, 2200)))

test_2 = (
    len(new_chunks) == 1
    and new_chunks[0] == list(range(1500, 2000))
    and buffer.buffer == list(range(2000, 2200))
)

print(test_1 and test_2)