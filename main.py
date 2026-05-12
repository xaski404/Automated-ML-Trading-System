"""CLI entry point for the trading system.

Thin wrapper around ``train_and_evaluate.run_pipeline()`` providing
a convenient command-line interface.

Usage::

    python main.py
    python main.py --config custom_config.yaml
"""

from train_and_evaluate import main

if __name__ == "__main__":
    main()
