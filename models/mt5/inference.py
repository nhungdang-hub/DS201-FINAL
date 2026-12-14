"""Generate headlines from a trusted local mT5 checkpoint."""
import argparse
import json
from pathlib import Path
import time

import torch

from .model import load_model, verify
from .tokenizer import Collator, load_tokenizer
from .utils import BEAM_COUNTS, autocast, device_for, load_config, precision_for


class HeadlineGenerator:
    inference_profile = None

    def __init__(self, checkpoint, device="auto", precision="auto", *, offline_input=None,
                 config_path=None):
        if config_path is not None:
            from .offline import digest

            profile = load_config(config_path)
            if not {"checkpoint_sha256", "training_evaluation_generation", "best_epoch"} <= profile.keys():
                raise ValueError("Expected a checkpoint-bound inference profile")
            if digest(checkpoint) != profile["checkpoint_sha256"]:
                raise ValueError("Checkpoint SHA256 differs from the inference profile")
            self.inference_profile = profile

        if offline_input:
            from .offline import deployment

            bundle, identity = deployment(offline_input)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
        self.config = ck["config"]
        if self.inference_profile is not None:
            expected = {key: profile[key] for key in ("data", "model", "seed", "training")}
            expected["generation"] = profile["training_evaluation_generation"]
            if (ck.get("format") != 2 or ck.get("kind") != "best"
                    or ck.get("state", {}).get("epoch") != profile["best_epoch"]
                    or self.config != expected):
                raise ValueError("Checkpoint provenance differs from the inference profile")

        self.checkpoint_metadata = {
            key: ck.get(key) for key in ("format", "kind", "run_id", "identity")
        }
        model_config = self.config["model"]
        data_config = self.config["data"]
        model_path = model_config["id"]
        if offline_input:
            if ck.get("format") == 2:
                for key, value in identity.items():
                    if ck["identity"].get(key) != value:
                        raise ValueError(f"Checkpoint Input identity differs: {key}")
            elif (model_config["id"], model_config["revision"]) != (
                    identity["model"]["id"], identity["model"]["revision"]):
                raise ValueError("Legacy checkpoint uses another model revision")
            model_path = bundle / "model"

        revision = model_config["revision"]
        self.tok = load_tokenizer(model_path, revision, local_files_only=bool(offline_input))
        self.model = load_model(model_path, revision, local_files_only=bool(offline_input))
        verify(self.model, self.tok)
        self.model.load_state_dict(ck["model"])
        del ck
        self.device = device_for(device)
        self.mode = precision_for(precision, self.device)
        self.model.to(self.device).eval()
        self.collator = Collator(self.tok, data_config["max_source_length"],
                                 data_config["max_target_length"])
        self.warmed = set()

    def decoding(self, num_beams=None):
        settings = dict((self.inference_profile or self.config)["generation"])
        if num_beams is not None:
            settings["num_beams"] = num_beams
        if settings["num_beams"] not in BEAM_COUNTS:
            raise ValueError("Beams must be 1, 3, 4, or 5")
        return settings

    @torch.inference_mode()
    def generate(self, texts, num_beams=None):
        from .train import generation_kwargs

        if not texts:
            raise ValueError("Empty input")
        settings = self.decoding(num_beams)
        inputs = {key: value.to(self.device) for key, value in self.collator.sources(texts).items()}

        def sync():
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)

        def run():
            with autocast(self.mode, self.device):
                return self.model.generate(**inputs, **generation_kwargs(settings))

        beams = settings["num_beams"]
        if beams not in self.warmed:
            run()
            sync()
            self.warmed.add(beams)
        sync()
        start = time.perf_counter()
        ids = run()
        sync()
        ms = (time.perf_counter() - start) * 1000 / len(texts)
        return self.tok.batch_decode(ids.cpu(), skip_special_tokens=True), ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", type=Path, help="Checkpoint-bound inference profile")
    parser.add_argument("--input", required=True, help="JSONL with id and text")
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-beams", type=int, choices=BEAM_COUNTS,
                        help="Override decoding (default: profile, or 1 without a profile)")
    parser.add_argument("--offline-input", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16", "fp16"), default="auto")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("positive batch size required")

    generator = HeadlineGenerator(args.checkpoint, args.device, args.precision,
                                  offline_input=args.offline_input, config_path=args.config)
    beams = 1 if args.config is None and args.num_beams is None else args.num_beams
    rows = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            predictions, ms = generator.generate([row["text"] for row in batch], beams)
            for row, prediction in zip(batch, predictions, strict=True):
                record = dict(id=row["id"], reference=row.get("summary"), prediction=prediction,
                              source=row.get("source"), inference_time_ms=ms)
                file.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
