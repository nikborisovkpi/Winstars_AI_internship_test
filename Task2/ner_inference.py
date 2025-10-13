import argparse
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline


def extract_animals(model_dir, text):
    # Load model and tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForTokenClassification.from_pretrained(model_dir)
    # Create ner pipeline
    nlp = pipeline(
        "ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple"  # create word from B/I tokens
    )

    # Get predictions
    results = nlp(text)
    # Take animal labels
    animals = [r["word"].strip(',.!?') for r in results if "ANIMAL" in r["entity_group"]]
    return animals, results


def main(args):
    animals, _ = extract_animals(args.model_dir, args.text)
    print(animals[0] if animals else "Animnals not found!")


if __name__ == "__main__":
    # Argument parsing
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True, help="Path to the trained model directory")
    parser.add_argument("--text", type=str, required=True, help="Input text to process")
    args = parser.parse_args()
    main(args)
