INPUT_FILE = "blur_results.txt"
OUTPUT_FILE = "blur_marked_lt_350.txt"

THRESHOLD = 350


def mark_blurred_images():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        lines = f.readlines()

    header = lines[0].strip()
    data_lines = lines[1:]

    marked_results = []
    marked_results.append(header + "\tflag_lt_350")

    for line in data_lines:
        if not line.strip():
            continue

        parts = line.strip().split("\t")
        filename, result, blur_score = parts

        blur_score = float(blur_score)

        flag = "YES" if blur_score < THRESHOLD else "NO"
        marked_results.append(f"{filename}\t{result}\t{blur_score}\t{flag}")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(marked_results))


if __name__ == "__main__":
    mark_blurred_images()
    print(f"Done. Results saved to {OUTPUT_FILE}")
