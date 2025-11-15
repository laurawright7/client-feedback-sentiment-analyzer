import argparse
from transformers import pipeline


def load_model():
    """Load the pre-trained sentiment analysis pipeline."""
    return pipeline("sentiment-analysis")


def analyze_text(nlp, text: str):
    """Run sentiment analysis on a single piece of text."""
    result = nlp(text)[0]
    label = result["label"]
    score = float(result["score"])
    return label, score


def analyze_file(nlp, file_path: str):
    """Run sentiment analysis on each line in a text file."""
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f.readlines() if line.strip()]
    except FileNotFoundError:
        print(f"Error: file not found -> {file_path}")
        return

    if not lines:
        print("No non-empty lines found in the file.")
        return

    for idx, line in enumerate(lines, start=1):
        label, score = analyze_text(nlp, line)
        print(f"Line {idx}: {label} ({score:.4f})  -> {line}")


def main():
    parser = argparse.ArgumentParser(
        description="Sentiment Analyzer for client feedback."
    )
    parser.add_argument(
        "--text",
        type=str,
        help="Analyze a single piece of text.",
    )
    parser.add_argument(
        "--file",
        type=str,
        help="Analyze each line of a text file.",
    )

    args = parser.parse_args()

    if not args.text and not args.file:
        parser.error("You must provide either --text or --file.")

    print("Loading sentiment analysis model (this may take a moment the first time)...")
    nlp = load_model()

    if args.text:
        label, score = analyze_text(nlp, args.text)
        print(f"Sentiment: {label}")
        print(f"Confidence: {score:.4f}")
    else:
        analyze_file(nlp, args.file)


if __name__ == "__main__":
    main()