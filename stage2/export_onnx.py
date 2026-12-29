import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from sentence_transformers import SentenceTransformer
from transformers import AutoModel

from eval.tasks.geometry import CONTRASTIVE_PAIRS, SAMPLE_SWEDISH_SENTENCES
from stage2 import MODEL_DIR, RESULTS_DIR

INPUTS = ["input_ids", "attention_mask", "token_type_ids"]
# (max allowed mean delta, max allowed worst-case delta), delta = 1 - cosine
LIMITS = {"model.onnx": (1e-4, 1e-4), "model_quantized.onnx": (0.02, 0.05)}


class HiddenStates(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        ).last_hidden_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Export to ONNX and check parity.")
    parser.add_argument("--model", type=Path, default=MODEL_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()

    reference = SentenceTransformer(str(args.model), device="cpu")
    tokenizer = reference.tokenizer
    onnx_dir = args.model / "onnx"
    onnx_dir.mkdir(exist_ok=True)

    model = AutoModel.from_pretrained(args.model, attn_implementation="eager").eval()
    example = tokenizer(
        ["Hej världen.", "En något längre svensk mening."],
        padding=True,
        return_tensors="pt",
    )
    batch, sequence = torch.export.Dim("batch"), torch.export.Dim("sequence", max=512)
    torch.onnx.export(
        HiddenStates(model),
        tuple(example[name] for name in INPUTS),
        onnx_dir / "model.onnx",
        input_names=INPUTS,
        output_names=["last_hidden_state"],
        dynamic_shapes={name: {0: batch, 1: sequence} for name in INPUTS},
        external_data=False,
        dynamo=True,
    )
    quantize_dynamic(
        onnx_dir / "model.onnx",
        onnx_dir / "model_quantized.onnx",
        weight_type=QuantType.QInt8,
    )

    sentences = (
        SAMPLE_SWEDISH_SENTENCES
        + [sentence for pair in CONTRASTIVE_PAIRS for sentence in pair]
        + [
            "Ja.",
            "Åke åt ärtsoppa på ön i Örebro.",
            "Hur ansöker jag om föräldrapenning hos Försäkringskassan?",
            " ".join(SAMPLE_SWEDISH_SENTENCES * 3),
        ]
    )
    expected = reference.encode(sentences, batch_size=4, normalize_embeddings=True)

    report = {}
    for name, (mean_limit, max_limit) in LIMITS.items():
        session = ort.InferenceSession(
            onnx_dir / name, providers=["CPUExecutionProvider"]
        )
        outputs = []
        for start in range(0, len(sentences), 4):
            encoded = tokenizer(
                sentences[start : start + 4],
                padding=True,
                truncation=True,
                max_length=reference.max_seq_length,
                return_tensors="np",
            )
            hidden = session.run(None, {key: encoded[key] for key in INPUTS})[0]
            mask = encoded["attention_mask"][..., None]
            pooled = (hidden * mask).sum(1) / mask.sum(1)
            outputs.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
        delta = 1 - (np.vstack(outputs) * expected).sum(1)
        report[name] = {
            "sentences": len(sentences),
            "max_delta": float(delta.max()),
            "mean_delta": float(delta.mean()),
            "size_mb": round((onnx_dir / name).stat().st_size / 1e6, 1),
            "passed": bool(delta.mean() < mean_limit and delta.max() < max_limit),
        }

    print("PARITY " + json.dumps(report, indent=2))
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "onnx_parity.json").write_text(json.dumps(report, indent=2))
    if not all(result["passed"] for result in report.values()):
        raise SystemExit("PARITY GATE FAILED")


if __name__ == "__main__":
    main()
