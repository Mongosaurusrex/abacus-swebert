import tomllib
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from sentence_transformers import SentenceTransformer, models

from eval.eval_suite import evaluate_suite

device = (
    torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
)

word_emb = models.Transformer("KB/bert-base-swedish-cased", max_seq_length=384)
pooling = models.Pooling(word_emb.get_word_embedding_dimension(), pooling_mode="mean")
raw_student = SentenceTransformer(modules=[word_emb, pooling], device=device)

teacher_model = SentenceTransformer(
    "sentence-transformers/all-mpnet-base-v2", device=device
)

teacher_model.eval()

dataset = load_dataset("sprakbanken-se/superlim-2", "sweparaphrase", split="train")
sentences = list(
    dict.fromkeys(
        [item["sentence_1"] for item in dataset]
        + [item["sentence_2"] for item in dataset]
    )
)
print(f"Number of unique sentences: {len(sentences)}")

batch_size = 32
total_batches_per_epoch = (len(sentences) + batch_size - 1) // batch_size

teacher_batches = []
for step, start in enumerate(range(0, len(sentences), batch_size), start=1):
    batch_sentences = sentences[start : start + batch_size]
    batch_features = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in teacher_model.preprocess(batch_sentences).items()
    }
    with torch.no_grad():
        teacher_out = teacher_model.forward(batch_features)
    teacher_batches.append(teacher_out["sentence_embedding"])
    if step % 50 == 0 or step == total_batches_per_epoch:
        print(
            f"Processed batch for teacher embeddings {step} / {total_batches_per_epoch}"
        )

teacher_embeddings = torch.cat(teacher_batches, dim=0)

num_epochs = 5
raw_student.train()
criterion = torch.nn.MSELoss()
optimizer = torch.optim.AdamW(raw_student.parameters(), lr=3e-5)
losses = []
print("=" * 50)
print(
    f"Starting training for {num_epochs} epochs with {total_batches_per_epoch} batches per epoch."
)

for epoch in range(num_epochs):
    perm = torch.randperm(len(sentences))
    for step, start in enumerate(range(0, len(sentences), batch_size), start=1):
        batch_idx = perm[start : start + batch_size].tolist()
        batch_sentences = [sentences[idx] for idx in batch_idx]
        batch_features = {
            k: v.to(device) if isinstance(v, torch.Tensor) else v
            for k, v in raw_student.preprocess(batch_sentences).items()
        }
        batch_targets = teacher_embeddings[perm[start : start + batch_size]].to(device)

        optimizer.zero_grad()
        student_out = raw_student.forward(batch_features)
        loss = criterion(student_out["sentence_embedding"], batch_targets)
        loss_value = loss.item()
        losses.append(loss_value)

        loss.backward()
        optimizer.step()

        if step % 50 == 0 or step == total_batches_per_epoch:
            print(
                f"Epoch {epoch + 1}/{num_epochs} | "
                f"Batch {step}/{total_batches_per_epoch} | "
                f"Loss: {loss_value:.6f}"
            )

print("Training completed.")

raw_student.eval()
project_dir = Path(__file__).resolve().parent
with (project_dir / "pyproject.toml").open("rb") as project_file:
    version = tomllib.load(project_file)["project"]["version"]

artifact_dir = project_dir / "artifacts"
artifact_dir.mkdir(exist_ok=True)
model_path = artifact_dir / f"abacus-swebert-{version}"
raw_student.save(str(model_path))

plot_path = artifact_dir / f"training-loss-{version}.png"
figure, axes = plt.subplots()
axes.plot(range(1, len(losses) + 1), losses)
for epoch_idx in range(1, num_epochs):
    axes.axvline(
        epoch_idx * total_batches_per_epoch, color="gray", linestyle="--", linewidth=0.8
    )
axes.set_xlabel("Training step")
axes.set_ylabel("MSE loss")
axes.set_title(f"Training loss ({num_epochs} epochs)")
figure.tight_layout()
figure.savefig(plot_path)
plt.close(figure)
print(f"Saved model to {model_path}")
print(f"Saved loss plot to {plot_path}")

evaluate_suite(raw_student, model_name=str(model_path), label=version)
