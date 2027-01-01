

class TokenBuffer:
    def __init__(self, max_size: int):
        self.max_size = max_size

        self.buffer = []


    def append(self, token_list: list[int]) -> list[list[int]]:
        completed_chunks = []

        while token_list:
            space = self.max_size - len(self.buffer)

            self.buffer.extend(token_list[:space])
            token_list = token_list[space:]

            if len(self.buffer) == self.max_size:
                completed_chunks.append(self.buffer)
                self.buffer = []

        return completed_chunks