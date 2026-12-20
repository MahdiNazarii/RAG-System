import json
from pathlib import Path
from datasets import load_dataset


NUM_EXAMPLES = 1000
OUTPUT_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / f"wikipedia_en_{NUM_EXAMPLES}.jsonl"
)

def downloading_dataset(dataset, output_path, num_examples):

    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = 0
    rows = iter(dataset.take(num_examples))
    with output_path.open("w", encoding="utf-8") as output:
        for row in rows:
            document = {
                "title": row["title"],
                "url": row["url"],
                "text": row["text"]
            }
            output.write(json.dumps(document, ensure_ascii=False) + "\n")
            written += 1
   

    if written != num_examples:
        raise RuntimeError(f"Expected {num_examples} documents, got {written}")
    print(f"Saved {written} documents to {output_path}")


def main():
    DATASET = load_dataset(
        "wikimedia/wikipedia",
        "20231101.en",
        split="train",
        streaming=True
    )
    downloading_dataset(DATASET, OUTPUT_PATH, NUM_EXAMPLES)
   


if __name__ == "__main__":
    main()