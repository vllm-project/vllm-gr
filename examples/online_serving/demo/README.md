# Recommendation demo

A web page for trying a generative recommendation model on vLLM-GR. A shelf holds what a
shopper bought, and the list below it shows ten recommendations. Change the shelf and watch the
list move. MiniOneRec is the first model, and [a video game model](#run-it-with-a-second-model)
by another author is the second. [Your own model](#add-your-model) takes one Python file.

| On the page | Question it answers |
| --- | --- |
| Pick another shopper, or fill the shelf yourself | What does the model recommend? |
| Tap a purchase to leave it out, or open a recommendation | What changes without this purchase? |
| Bought products are hidden, and any product can be marked as out of stock | What is left under the store's rules? |
| Switch off "Only products in the store" | What does the Constraint Table do? |
| "What did they really buy next?" | Was the model right for this shopper? |
| "For engineers", at the bottom | What exactly was sent and answered, and how long did it take? |

"What is this?" at the top of the page explains it to a first-time visitor.

## Run it with MiniOneRec

You need the `grpc` extra, a CUDA GPU, and a work folder from the
[MiniOneRec recipe](../../../benchmarks/minionerec/README.md#prepare). Write the settings and
start vLLM-GR as in [Run over gRPC](../../../benchmarks/minionerec/README.md#run-over-grpc):

```bash
WORK=/path/to/work/Office_Products
python -m benchmarks.minionerec.run --work "$WORK" --out-dir out/table --batch-size 1 \
  --write-server-config
vllm serve --gr --grpc --host 127.0.0.1 --port 50051 --config out/table/server.yaml
```

The page sends one shopping list per request, and a server accepts only the batch sizes in its
settings, so `--batch-size 1` is needed.

Then start the page in a second terminal, from the repository root, and open
<http://127.0.0.1:8800>:

```bash
python -m examples.online_serving.demo.server --work "$WORK" \
  --minionerec-dir /path/to/MiniOneRec --url grpc://127.0.0.1:50051
```

For the switch "Only products in the store", start another vLLM-GR server with
`--constraint-mode none` in its settings and pass it as `--unconstrained-url`. The constraint is
an engine setting, so one server cannot do both. On one GPU, give each
`--gpu-memory-utilization 0.4`.

One server fits in 8 GB of GPU memory. With `--gpu-memory-utilization 0.33`, an L4 (24 GB) used
at most 7,054 MiB and gave the same answers on 200 test rows. A real 8 GB card is untested.

The page has no login. Keep `--host` at `127.0.0.1`, and use an SSH tunnel to reach it from
another computer.

## Run it with a second model

[semantic_id_games.py](semantic_id_games.py) shows Eugene Yan's
[Semantic ID Qwen3 8B](https://huggingface.co/eugeneyan/semantic-id-qwen3-8b-video-games), which
recommends from 66,097 video game products. The model and its item table have an Apache-2.0
license. It needs a GPU with 24 GB of memory. Download three things into a work folder, write the
settings, and start vLLM-GR:

```bash
WORK=/path/to/work/video_games
DATA=https://huggingface.co/datasets
hf download eugeneyan/semantic-id-qwen3-8b-video-games --local-dir "$WORK/model"
curl -L -o "$WORK/items.parquet" \
  "$DATA/eugeneyan/video-games-semantic-ids-mapping/resolve/main/data/train-00000-of-00001.parquet"
curl -L -o "$WORK/purchases.csv" \
  "$DATA/McAuley-Lab/Amazon-Reviews-2023/resolve/main/benchmark/5core/timestamp_w_his/Video_Games.train.csv"
python -m examples.online_serving.demo.semantic_id_games --work "$WORK"
vllm serve --gr --grpc --host 127.0.0.1 --port 50051 --config "$WORK/server.yaml"
```

Then start the page:

```bash
python -m examples.online_serving.demo.server --model semantic_id_games --work "$WORK" \
  --url grpc://127.0.0.1:50051
```

This model's codes have four tokens, and a Constraint Table holds three. The search stops after
the third, so products that differ only in the fourth token are one answer. That concerns about
one product in six. Open a recommendation to see the others behind it.

Purchases are shortened in the same way: the prompt gives each one its first three tokens and
the most common fourth token, `<|sid_768|>`. Two products that differ only in the fourth token
therefore give the same list. In a test on 3,000 shoppers with Transformers, the next purchase
was in the top 10 for 112 of them with this prompt and for 110 with the real fourth tokens. The
lists do change: for shoppers with a purchase whose real fourth token is another one, the two
top 10s shared eight products on average.

## Add your model

1. Write a file with a class named `Model` that extends `Recommender` in
   [recommender.py](recommender.py). It holds the items with their semantic IDs, the
   tokenizer and the Beam settings, and turns a list of purchases into a prompt.
2. Start vLLM-GR with your model and its Constraint Table.
3. Start the page with `--model your_module`: a file in this folder, or any importable
   module by its dotted name. Options that your class adds appear in `--help`.

```python
class Model(Recommender):
    name, store = "My model", "My shop"
    params = BeamSearchParams(beam_width=50, max_tokens=3, temperature=0.0, ignore_eos=True)

    def __init__(self, args):
        self.tokenizer = AutoTokenizer.from_pretrained("/path/to/my/model")
        self.items = [{"title": "Blue pen", "code": "<a_1><b_2><c_3>"}, ...]

    def prompt(self, codes):
        text = "Bought: " + ", ".join(codes) + "\nNext: "
        return text, self.tokenizer.encode(text)
```

That is all the page needs. `examples` adds real shoppers, `shelf` picks the products offered
before a search, and `read` can be replaced when a beam holds more than the code.
[minionerec.py](minionerec.py) is a complete example, and
[semantic_id_games.py](semantic_id_games.py) also writes the server settings.
[toy.py](../../../tests/examples/online_serving/demo/toy.py), the made-up model of the tests,
has codes of two tokens. To call something other than gRPC, replace `Backend` in
[server.py](server.py). For drawings that fit your products, see
[pictures.js](page/pictures.js).

The model must know your products: their semantic IDs have to come from the tokenizer it was
trained with.

## Show it without a GPU

`record.py` takes the options of `server.py`, asks for a fixed set of shopping lists and
saves the answers to `page/recorded/`:

```bash
python -m examples.online_serving.demo.record --gpu "one L4" --work "$WORK" \
  --minionerec-dir /path/to/MiniOneRec --url grpc://127.0.0.1:50051
python -m http.server 8800 --directory examples/online_serving/demo/page
```

The page then says that it is a recording, with the date and the GPU. It offers only steps
with a saved answer, and greys out the rest. A recording contains product titles, so check that
you may publish them. To publish the page, copy the `page` folder to any web host. An entry with
a `url` in `recorded/index.json` adds a link below the list:

```json
{"name": "Watch the video", "url": "video.mp4"}
```

## Limits

- The number is a product's place in the list, not a probability.
- "Without" gives a product's place when the model is asked again without one purchase. It does
  not explain why the model chose the product.
- The page hides products after the search. The model returns a fixed number of answers (50
  for MiniOneRec), so hiding many of them can leave fewer than ten. The page then says how many
  are left.
- Products that share a semantic ID are one answer to the model. The page shows the first and
  names the others when you open it.
- The engine runs one Beam request at a time, so several users wait for each other.

## Test it

The tests need no weights and no GPU. The page tests run in a browser, and are skipped unless
Playwright is installed:

```bash
pip install playwright && playwright install chromium
pytest tests/examples/online_serving/demo
```
