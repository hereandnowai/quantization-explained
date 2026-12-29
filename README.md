# Quantization explained: shrink a small AI model and see what breaks

Code and results for the HERE AND NOW AI video **"Quantization Explained"**.

An AI model is billions of numbers. Quantization stores each number with fewer bits, so the file gets smaller. This small script does it to a real open-weight model, [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct), in two ways, and measures how often the shrunk model still picks the same next word as the original.

- `round`: every number is rounded on its own
- `trellis`: 256 numbers are coded together as one path, and the best whole path is searched (our own mini trellis)

**This is teaching code. It is not the FITQ tool, and it doesn't make a file you can use in an app.** It only shows the idea behind trellis formats such as [FITQ](https://github.com/Morrowmake/fitq) and EXL3.

## Our results

| Method | Bits | Same next word as the original | "Emma has 3 apples and buys 2 more. How many apples does she have?" |
|---|---|---|---|
| original | 16 | 100 % | 5 |
| round | 8 | 97.3 % | 5 |
| round | 4 | 72.6 % | 5 |
| round | 3 | 50.3 % | "She has two apples." |
| trellis | 3 | 57.9 % | "Emma now has 4 apples." |
| round | 2 | 9.1 % | broken text |
| trellis | 2 | 10.4 % | broken text |

Full output: [`results/`](results).

### Limits of this test
- One small model and one English text (16 pieces of 1,023 words or word parts from a public-domain book).
- Both methods use the same simple setup: the numbers are mixed first (Hadamard), and each row gets one scale. Real formats such as GGUF are smarter, and bigger models usually lose less.
- We didn't test the FITQ tool or a FITQ model here.

## Run it

You need Python 3.11 or newer and [uv](https://docs.astral.sh/uv/getting-started/installation/). No GPU needed, but it's slower without one. The model (about 1 GB) is downloaded the first time.

```sh
git clone https://github.com/hereandnowai/quantization-explained
cd quantization-explained
uv run --with torch --with transformers shrink.py --method none
uv run --with torch --with transformers shrink.py --method round --bits 4
uv run --with torch --with transformers shrink.py --method trellis --bits 3
```

Try 8, 4, 3 and 2 bits, and compare the answers. Each run writes its result to `results/`.

## Licenses
- Code: MIT (see `LICENSE`)
- `sherlock.txt`: The Adventures of Sherlock Holmes by Arthur Conan Doyle, from [Project Gutenberg](https://www.gutenberg.org/ebooks/1661), under the Project Gutenberg License included in the file
- The model has its own license on its model page

Made by [HERE AND NOW AI](https://hereandnowai.com). We help enterprises take AI to production: info@hereandnowai.com
