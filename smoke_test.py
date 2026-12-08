import torch
from sentence_transformers import SentenceTransformer

print(torch.__version__)

if not torch.backends.mps.is_available():
    if not torch.backends.mps.is_built():
        print("MPS backend is not available.")
    else:
        print(
            "MPS not available because the current macOS version is not 15.0+ "
            "and/or you do not have an MPS-enabled device on this machine."
        )
else:
    print("MPS backend is available.")

    mps_device = torch.device("mps")

    model = SentenceTransformer(
        "KBLab/sentence-bert-swedish-cased",
        device=mps_device,
    )
    print("Model loaded successfully on MPS device.")

    embedding = model.encode("This is a test sentence.")
    print("Embedding generated successfully on MPS device.")

    print("Embedding shape:", embedding.shape)
    print("Embedding device:", embedding.device)
    print("Embedding dtype:", embedding.dtype)
    print("Embedding:", embedding)
