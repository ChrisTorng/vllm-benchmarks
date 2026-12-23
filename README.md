# vllm-benchmarks

Load testing and charting for vLLM and OpenAI-compatible HTTP APIs on Linux / WSL. [benchmarks/](benchmarks) contains upstream [vLLM benchmarks](https://github.com/vllm-project/vllm/tree/main/benchmarks).

```sh
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
vllm serve google/gemma-3-1b-it --disable-log-requests
./run-llm-loadtest.sh --backend vllm --model google/gemma-3-1b-it --prompts-list 1,5,10 --output-dir ./results
python3 generate-all.py ./results
```

Use `--config llm-loadtest.json` for JSONC options (e.g. `max_concurrency`, token display), or `--benchmark-script my-benchmark.py` for a custom HTTP benchmark. The runner warms up, executes concurrency tests and generates results/charts. Exclude unwanted runs by setting `Keep=0` in results before regeneration.

See [dataset documentation](benchmarks/README.md). [Apache-2.0 License](LICENSE).
