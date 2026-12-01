"""
Entry point for running the Claude phishing-detection pipeline
(MMLLM_Claude: phase1 brand identification -> phase2 phishing classification).

Usage:
    export ANTHROPIC_API_KEY="your-key-here"   # Mac/Linux
    $env:AQ.Ab8RN6KW50wcPAAXHoOFK56CfGi_6rtf2Eoj-uONbwK5gmJRNw"     # Windows PowerShell

    python main.py --dataset benign --phase 1
    python main.py --dataset phishing --phase 2
    python main.py --dataset benign --phase both
"""

import argparse
import os
import sys

from MMLLM_Common import InputDataset

PROVIDER_ENV_VARS = {
    "claude": "ANTHROPIC_API_KEY",
    "gemini": "AQ.Ab8RN6KW50wcPAAXHoOFK56CfGi_6rtf2Eoj-uONbwK5gmJRNw",
}


def get_api_key(provider: str) -> str:
    env_var = PROVIDER_ENV_VARS[provider]
    api_key = os.environ.get(env_var)
    if not api_key:
        sys.exit(
            f"ERROR: {env_var} environment variable is not set.\n"
            "Set it before running, e.g.:\n"
            f"  export {env_var}=your-key-here   (Mac/Linux)\n"
            f"  $env:{env_var}='your-key-here'   (Windows PowerShell)"
        )
    return api_key


def get_client(provider: str, api_key: str):
    if provider == "claude":
        from MMLLM_Claude import MMLLM_Claude
        return MMLLM_Claude(api_key)
    else:
        from MMLLM_Gemini import MMLLM_Gemini
        return MMLLM_Gemini(api_key)


def resolve_dataset(name: str) -> InputDataset:
    """
    Map a CLI string to the InputDataset enum defined in MMLLM_Common.py:
    MMLLM_Benign, MMLLM_Phishing, APW_Wild, Pert_BG, Pert_Foot, Pert_Text, Pert_Typo.
    Matching is case-insensitive and tolerant of '-' vs '_'.
    """
    def normalize(s: str) -> str:
        return s.replace("-", "_").lower()

    target = normalize(name)
    for member in InputDataset:
        if normalize(member.name) == target or normalize(member.value) == target:
            return member

    valid = ", ".join(m.name for m in InputDataset)
    sys.exit(f"ERROR: unknown dataset '{name}'. Valid options: {valid}")


def main():
    parser = argparse.ArgumentParser(description="Run the MMLLM phishing-detection pipeline.")
    parser.add_argument(
        "--provider",
        choices=["claude", "gemini"],
        default="gemini",
        help="Which model provider to use (default: gemini, since it has a free tier).",
    )
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset to process, matching a member of InputDataset in MMLLM_Common.py "
             "(e.g. MMLLM_Benign, MMLLM_Phishing, APW_Wild, Pert_BG, Pert_Text, Pert_Typo).",
    )
    parser.add_argument(
        "--phase",
        choices=["1", "2", "both"],
        default="both",
        help="Which phase to run: 1 (brand identification), 2 (phishing classification), or both.",
    )
    args = parser.parse_args()

    api_key = get_api_key(args.provider)
    dataset = resolve_dataset(args.dataset)
    client = get_client(args.provider, api_key)

    if args.phase in ("1", "both"):
        print(f"[main] Running Phase 1 (brand identification) on dataset: {dataset} using {args.provider}")
        client.phase1_brand_identification(dataset)

    if args.phase in ("2", "both"):
        print(f"[main] Running Phase 2 (phishing classification) on dataset: {dataset} using {args.provider}")
        client.phase2_phishing_classification(dataset)

    print("[main] Done.")


if __name__ == "__main__":
    main()