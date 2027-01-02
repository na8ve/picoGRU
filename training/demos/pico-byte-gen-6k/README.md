# Demo Training Dataset — `pico-byte-gen-6k` (Byte-by-Byte English Sentence Generator)

This demo dataset trains **`pico-byte-gen-6k.mgru`** — an autoregressive byte-level `picoGRU` generator (`V=256`, `L=2`, `d=16`, tied embedding/output table, `5,120` matrix weights, `6,464 B` `.mgru`, `64 B` recurrent state, `0 B` logit RAM) that composes full English sentences one byte at a time directly on a `16 KB` Flash / `1 KB` SRAM microcontroller with **zero canned reply dictionary and zero Huffman table**.

## Corpus Format (`board_sentences_corpus.txt`)

One prompt-to-sentence line per entry (`Q:<topic>><English sentence>\n`):

```text
Q:hello>Hello! I am MSPM0C1104.
Q:ram>I run in 1024 bytes of RAM.
Q:flash>I have 16 KB of flash.
Q:clock>My CPU runs at 24 MHz.
Q:temp>Board temp is 25 C.
Q:led>The red LED is on.
```

## Train via `na8ve Studio` or `na8ve-SDK`

```bash
# Native Rust QAT trainer (recommended — ~1 second on CPU)
na8ve-sdk train --task byte-lm --model-id pico-byte-gen-6k \
  --d-h 16 --layers 2 --precision int8 --target mspm0c1104 \
  --data training/demos/pico-byte-gen-6k/board_sentences_corpus.txt \
  --steps 1200 --qat-steps 250 --out models/

# Or through na8ve Studio binary
na8ve-studio train --task byte-lm --id pico-byte-gen-6k \
  --d 16 --layers 2 --precision int8 --target mspm0c1104 \
  --corpus training/demos/pico-byte-gen-6k/board_sentences_corpus.txt \
  --steps 1200 --qat-steps 250 --out models/
```

## Run & Verify on Host C99 or Physical Silicon

```bash
na8ve-studio run pico-byte-gen-6k "Q:hello>" --max-bytes 48
na8ve-studio run pico-byte-gen-6k "Q:ram>" --max-bytes 48
na8ve-studio link pico-byte-gen-6k --target mspm0c1104
na8ve-studio flash pico-byte-gen-6k --port COM15
```
