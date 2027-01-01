from datasets import load_dataset
from transformers import AutoTokenizer

dataset = load_dataset(
    "HuggingFaceFW/fineweb-edu",
    name="sample-10BT",
    split="train",
    streaming=True
)

tokenizer = AutoTokenizer.from_pretrained("gpt2", model_max_length=2048)

for i, example in enumerate(dataset.take(3)):
    print(f"\nDocument {i + 1}")
    print(example["text"][:500])

    tokens = tokenizer(
        example["text"],
        add_special_tokens=False
    )["input_ids"]

    print("Token count:", len(tokens))
    print("First 20 tokens:", tokens[:20])