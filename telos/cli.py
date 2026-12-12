"""
Master CLI Dispatcher for Télos.
Routes subcommands:
  telos dataprep ...  -> High-efficiency data preparation
  telos pretrain ...  -> Pretrain models with supported objectives/backends
  telos train ...     -> Compatibility alias for pretrain
  telos posttrain ... -> Supervised, preference and reinforcement learning post-training
  telos generate ... -> Generate text with a native causal checkpoint
  telos download ... -> Download a Hugging Face Safetensors checkpoint
  telos eval ...      -> 100 contextual probes and model evaluation
  telos bench ...     -> 5-minute hardware throughput benchmark
  telos afm ...       -> Apple on-device Foundation Models (status, generate)
  telos test ...      -> Unified test suite & model verification
"""

import sys


def print_banner():
    banner = """
  ╔═══════════════════════════════════════════════════════════════╗
  ║   TÉLOS (τέλος) — Discrete Diffusion & Autoregressive LLM    ║
  ╚═══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def main():
    if len(sys.argv) >= 2 and sys.argv[1] in ["-V", "--version"]:
        from telos import __version__
        print(f"telos {__version__}")
        sys.exit(0)

    if len(sys.argv) < 2 or sys.argv[1] in ["-h", "--help"]:
        from telos import __version__
        print_banner()
        print(f"telos {__version__}\n")
        print("Usage: telos <command> [options]\n")
        print("Available Commands:")
        print("  dataprep   Prepare raw text, code directories, JSONL, or HF datasets into binary token stream (.bin)")
        print("  pretrain   Unified model pretraining (AR, MDLM, UNDLM, COROSred, custom)")
        print("  pretrain routing  Experimental prompt-fixed and token-level expert training")
        print("  train      Alias for pretrain")
        print("  posttrain  Post-train a causal Telos checkpoint (SFT, DPO or GRPO)")
        print("  generate   Generate text with a native causal Telos checkpoint")
        print("  download   Download a Hugging Face Safetensors checkpoint")
        print("  serve      Serve a native causal checkpoint over an OpenAI-compatible HTTP/SSE API")
        print("  account    Sign up or sign in to Telos hosting")
        print("  keys       Create, rotate, or revoke persistent inference API keys")
        print("  tunnel     Reserve endpoints and manage shared hosting")
        print("  eval       High-end evaluation suite (100 contextual probes, code sampling, perplexity)")
        print("  eval documents  Export/replay the packaged 512-task document suite")
        print("  eval report  Turn saved evaluation JSON into a portable cream report (--output report.html)")
        print("  bench      Hardware throughput & step latency benchmark (strictly capped at 5 minutes)")
        print("  afm        Apple on-device Foundation Models (availability status, generation)")
        print("  run        Execute a budgeted local workflow from a JSON plan")
        print("  blueprint  Build and inspect ML architecture blueprints")
        print("  desktop    Open the native Architecture Studio")
        print("  workflow   Validate or compile a workflow preset")
        print("  tui        Open a lightweight interactive command menu")
        print("  test       Run unified verification suite across model contracts, causality, and samplers")
        print("\nRun 'telos <command> --help' for detailed options on any command.\n")
        sys.exit(0)

    cmd = sys.argv[1].lower()
    # Strip the subcommand from argv so the sub-parser parses subsequent flags cleanly
    sys.argv.pop(1)

    if cmd in ["pretrain", "train"]:
        from telos.train.cli import main as train_main
        train_main()
    elif cmd == "posttrain":
        from telos.posttrain.cli import main as posttrain_main
        posttrain_main()
    elif cmd == "generate":
        from telos.inference.cli import main as generate_main
        generate_main()
    elif cmd == "download":
        from telos.models.download import main as download_main
        download_main()
    elif cmd in {"account", "keys", "tunnel"}:
        from telos.inference.hosting import main as hosting_main
        hosting_main(cmd)
    elif cmd == "serve":
        from telos.inference.serve_cli import main as serve_main
        serve_main()
    elif cmd in ["dataprep", "prep"]:
        from telos.dataprep.prepare import main as prep_main
        prep_main()
    elif cmd in ["eval", "evaluate"]:
        from telos.eval.runner import main as eval_main
        eval_main()
    elif cmd in ["bench", "benchmark"]:
        from telos.bench.runner import main as bench_main
        bench_main()
    elif cmd == "afm":
        from telos.afm.cli import main as afm_main
        afm_main()
    elif cmd == "run":
        from telos.run import main as run_main
        run_main()
    elif cmd == "blueprint":
        from telos.blueprints import main as blueprint_main
        blueprint_main()
    elif cmd == "workflow":
        from telos.workflow_presets import main as workflow_main
        workflow_main()
    elif cmd == "desktop":
        from telos.desktop import main as desktop_main
        desktop_main()
    elif cmd == "tui":
        from telos.tui import main as tui_main
        tui_main()
    elif cmd in ["test", "verify"]:
        from telos.testing.suite import main as test_main
        test_main()
    else:
        print(f"Error: Unknown command '{cmd}'. Available: dataprep, pretrain, posttrain, generate, download, serve, eval, bench, afm, test.")
        sys.exit(1)


if __name__ == "__main__":
    main()
