from argparse import ArgumentParser

from evaluation import (
    create_split_manifest,
    list_eval_samples,
    save_split_manifest,
)


def main():
    parser = ArgumentParser(description="Create leakage-free 12/4/4 category and 70/15/15 instance splits")
    parser.add_argument("--eval_dir", required=True)
    parser.add_argument("--data_dir", default=None,
                        help="Optional RGB-D root used to restrict samples to available inputs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--categories", nargs="*", default=None,
                        help="Exactly 20 category names; defaults to the 20 most frequent categories")
    args = parser.parse_args()

    samples = list_eval_samples(args.eval_dir, args.data_dir)
    manifest = create_split_manifest(samples, args.seed, args.categories)
    save_split_manifest(manifest, args.output)
    print("Saved %s" % args.output)
    for name, split_samples in manifest["splits"].items():
        print("%s: %d scenes" % (name, len(split_samples)))


if __name__ == "__main__":
    main()
