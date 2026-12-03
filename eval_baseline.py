import torch
from sentence_transformers import SentenceTransformer, models, util
from datasets import load_dataset

device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

word_emb = models.Transformer('KB/bert-base-swedish-cased', max_seq_length=128)
pooling = models.Pooling(word_emb.get_word_embedding_dimension(), pooling_mode="mean")
raw_student = SentenceTransformer(modules=[word_emb, pooling], device=device)

klab_sbert = SentenceTransformer('KBLab/sentence-bert-swedish-cased', device=device)

dataset = load_dataset("sprakbanken-se/superlim-2", "sweparaphrase", split="dev") 

print(f"Type | Sentence 1 | Sentence 2 | Student Sim | KBLab Sim | Label")
print("-" * 80)

# Find in the dataset examples with 0 label and print their similarities according to the student and KBLab models
zero_label_examples = [example for example in dataset if example['label'] == 0][:10]
# Find in the dataset examples with 5 label and print their similarities according to the student and KBLab models
five_label_examples = [example for example in dataset if example['label'] == 5][:10]
# Find in the dataset examples with random labels and print their similarities according to the student and KBLab models
random_examples = [example for example in dataset if example['label'] not in [0, 5]][:10]


for example in zero_label_examples:
    sent1 = example['sentence_1']
    sent2 = example['sentence_2']
    student_sim = util.pytorch_cos_sim(raw_student.encode(sent1), raw_student.encode(sent2)).item()
    klab_sim = util.pytorch_cos_sim(klab_sbert.encode(sent1), klab_sbert.encode(sent2)).item()
    print(f"Opposite | {sent1} | {sent2} | {student_sim} | {klab_sim} | {example['label']}")

for example in five_label_examples:
    sent1 = example['sentence_1']
    sent2 = example['sentence_2']
    student_sim = util.pytorch_cos_sim(raw_student.encode(sent1), raw_student.encode(sent2)).item()
    klab_sim = util.pytorch_cos_sim(klab_sbert.encode(sent1), klab_sbert.encode(sent2)).item()
    print(f"Paraphrase | {sent1} | {sent2} | {student_sim} | {klab_sim} | {example['label']}")

for example in random_examples:
    sent1 = example['sentence_1']
    sent2 = example['sentence_2']
    student_sim = util.pytorch_cos_sim(raw_student.encode(sent1), raw_student.encode(sent2)).item()
    klab_sim = util.pytorch_cos_sim(klab_sbert.encode(sent1), klab_sbert.encode(sent2)).item()
    print(f"Random | {sent1} | {sent2} | {student_sim} | {klab_sim} | {example['label']}")