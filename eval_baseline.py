from pathlib import Path
import tomllib

import torch
from sentence_transformers import SentenceTransformer, models, util
from datasets import load_dataset


def evaluate(raw_student, klab_sbert, *, report_prefix="evaluation"):
    raw_student.eval()
    klab_sbert.eval()
    with torch.no_grad():
        dataset = load_dataset("sprakbanken-se/superlim-2", "sweparaphrase", split="dev")

        report_lines = ["SweParaphrase development evaluation", "=" * 40]

        zero_label_examples = [example for example in dataset if example['label'] == 0][:10]
        five_label_examples = [example for example in dataset if example['label'] == 5][:10]
        random_examples = [example for example in dataset if example['label'] not in [0, 5]][:10]

        for example_type, examples in (
            ("Opposite", zero_label_examples),
            ("Paraphrase", five_label_examples),
            ("Random", random_examples),
        ):
            report_lines.extend(["", example_type, "-" * len(example_type)])
            for index, example in enumerate(examples, start=1):
                sent1 = example['sentence_1']
                sent2 = example['sentence_2']
                student_sim = util.pytorch_cos_sim(raw_student.encode(sent1), raw_student.encode(sent2)).item()
                klab_sim = util.pytorch_cos_sim(klab_sbert.encode(sent1), klab_sbert.encode(sent2)).item()
                report_lines.extend([
                    f"{index}. Label: {example['label']}",
                    f"   Sentence 1: {sent1}",
                    f"   Sentence 2: {sent2}",
                    f"   Student similarity: {student_sim:.4f} | KBLab similarity: {klab_sim:.4f}",
                    "",
                ])

        report = "\n".join(report_lines).rstrip() + "\n"
        project_dir = Path(__file__).resolve().parent
        with (project_dir / "pyproject.toml").open("rb") as project_file:
            version = tomllib.load(project_file)["project"]["version"]
        artifact_dir = project_dir / "artifacts"
        artifact_dir.mkdir(exist_ok=True)
        report_path = artifact_dir / f"{report_prefix}-{version}.txt"
        report_path.write_text(report, encoding="utf-8")
        print(report, end="")
        print(f"Saved evaluation report to {report_path}")

def main():
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

    word_emb = models.Transformer('KB/bert-base-swedish-cased', max_seq_length=128)
    pooling = models.Pooling(word_emb.get_word_embedding_dimension(), pooling_mode="mean")
    raw_student = SentenceTransformer(modules=[word_emb, pooling], device=device)

    klab_sbert = SentenceTransformer('KBLab/sentence-bert-swedish-cased', device=device)

    evaluate(raw_student, klab_sbert, report_prefix="evaluation-baseline")

if __name__ == "__main__":
    main()