import csv

input_path = "unique_sentences.txt"
output_path = "unique_sentences.csv"

with (
    open(input_path, "r", encoding="utf-8") as infile,
    open(output_path, "w", encoding="utf-8", newline="") as outfile,
):
    writer = csv.writer(outfile)
    writer.writerow(["sentence", "label"])
    for line in infile:
        sentence = line.strip()
        if sentence:
            writer.writerow([sentence, ""])
