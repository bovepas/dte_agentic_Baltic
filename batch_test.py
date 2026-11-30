
from datetime import datetime
from pathlib import Path

from app import load_csv_context, query_ollama


QUESTIONS = [
    "What is the mean value of the environmental variable related to bottom oxygen concentration in the Baltic Sea dataset, and what does this value tell us about the dataset?",

    "Which environmental variable has the highest standard deviation in the dataset? Report its standard deviation and explain what this indicates about its spatial distribution.",

    "What is the Pearson correlation between commercial species risk and Baltic cod risk? Interpret the strength and direction of this correlation, without implying causation.",

    "Which environmental variable is most strongly correlated with the species richness risk assessment target? Report the Pearson correlation coefficient and explain its meaning.",

    "Based on the descriptive statistics and Pearson correlation matrix available in your internal Knowledge Base, describe the characteristics and relationships of the variables associated with bottom oxygen conditions. Distinguish descriptive patterns and statistical associations from causal conclusions."
]


def main():

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = Path(__file__).parent / f"batch_results_{timestamp}.txt"

    print("=" * 70)
    print("BALTIC SEA AGENT - BATCH TEST")
    print("=" * 70)

    data_context, files = load_csv_context()

    with output_file.open("w", encoding="utf-8") as f:

        f.write("BALTIC SEA AGENT - BATCH TEST\n")
        f.write(f"Date: {datetime.now()}\n\n")

        f.write("RESOURCES LOADED:\n")
        for file in files:
            f.write(f"- {file}\n")

        f.write("\n" + "=" * 70 + "\n")

        print("\nResources loaded:")
        for file in files:
            print(f" - {file}")

        for i, question in enumerate(QUESTIONS, start=1):

            print("\n" + "=" * 70)
            print(f"QUESTION {i}/{len(QUESTIONS)}")
            print("=" * 70)
            print(question)

            f.write(f"\nQUESTION {i}\n")
            f.write(question)
            f.write("\n\nANSWER\n")

            f.flush()

            try:
                answer = query_ollama(question, data_context)

            except Exception as e:
                answer = f"ERROR: {str(e)}"

            print("\nANSWER:")
            print(answer)

            f.write(answer)
            f.write("\n\n" + "=" * 70 + "\n")
            f.flush()

    print("\n" + "=" * 70)
    print("BATCH TEST COMPLETED")
    print(f"Results saved in:\n{output_file}")
    print("=" * 70)


if __name__ == "__main__":
    main()
