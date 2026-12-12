"""Compare raw Télos batched and serial token IDs on recorded HTTP workloads."""

import argparse
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
import json
from pathlib import Path

from telos.inference import TextGenerator
from telos.inference.metal_batch import MetalBatch


async def compare(generator, waves, limit, arrival_spacing):
    with ThreadPoolExecutor(max_workers=1) as worker:
        async def invoke(fn, *args):
            return await asyncio.get_running_loop().run_in_executor(worker, fn, *args)
        batch = MetalBatch.create(generator, 8, invoke)
        if batch is None:
            raise ValueError("Checkpoint cannot run in the Metal batch engine")

        def serial(prompt):
            ids = generator.tokenizer.encode(prompt, add_special_tokens=True).ids
            output = []
            for token in generator._mlx_tokens(ids, limit, 0.0, 0, 1.0, None, "dynamic"):
                output.append(token)
                if token in generator.stop_ids:
                    break
            return output

        async def decode(prompt, delay):
            await asyncio.sleep(delay)
            stream = generator.stream_with_stats(prompt, max_new_tokens=limit, raw_completion=True)
            tokens = []
            consume = stream.decode_batch_token

            def record(token, ready):
                tokens.append(token)
                return consume(token, ready)
            stream.decode_batch_token = record
            async with aclosing(batch.stream(stream)) as chunks:
                async for _ in chunks:
                    pass
            return tokens

        result = {}
        try:
            for load, group in waves.items():
                cases = []
                for trial in group["waves"]:
                    prompts = [row["prompt"] for row in trial["requests"]]
                    reference = [await invoke(serial, prompt) for prompt in prompts]
                    actual = await asyncio.gather(*(decode(prompt, index * arrival_spacing) for index, prompt in enumerate(prompts)))
                    cases.extend({"prompt": prompt, "serial": a, "batch": b}
                                 for prompt, a, b in zip(prompts, reference, actual, strict=True))
                result[load] = {"matches": sum(row["serial"] == row["batch"] for row in cases), "cases": cases}
        finally:
            await batch.close()
        return result

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serving_report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.serving_report.read_text())
    if not report["telos_metal_batching"]:
        parser.error("Use results from a run with --metal-batching")
    generator = TextGenerator.from_checkpoint(report["checkpoint"], device="mlx")
    results = asyncio.run(compare(
        generator, report["engines"]["telos"], report["max_tokens"], report["arrival_spacing_seconds"],
    ))
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    for load, summary in results.items():
        print(f"Load {load}: {summary['matches']}/{len(summary['cases'])} exact token sequences")


if __name__ == "__main__":
    main()
