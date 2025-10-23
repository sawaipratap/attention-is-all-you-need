# Transformer Architecture (Attention Is All You Need) — PyTorch Implementation

This repository contains a complete implementation of the Transformer architecture as introduced in the paper:

**Attention Is All You Need**  
_Vaswani et al., 2017_  
[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

The implementation is written entirely in PyTorch without relying on high-level APIs. It includes the encoder-decoder structure, multi-head attention mechanism, positional encodings, and masking functions necessary for sequence-to-sequence learning tasks.

---

## Repository Structure

```
sawaipratap/attention-is-all-you-need/
│
├── main.py          # Core Transformer model implementation
└── README.md        # Project documentation
```

---

## Features

- Complete Transformer architecture from scratch  
- Multi-head self-attention mechanism  
- Positional and word embeddings  
- Residual connections and layer normalization  
- Source and target masks for padding and causal attention  
- Modular Encoder and Decoder design  
- Configurable hyperparameters for easy experimentation

---

## Model Components

### 1. SelfAttention
Implements scaled dot-product attention across multiple heads. Each head attends to different parts of the input sequence, allowing the model to capture diverse contextual relationships.

### 2. TransformerBlock
Encapsulates one multi-head attention layer, followed by a feed-forward network and normalization. Residual connections are applied after each sublayer.

### 3. Encoder
The encoder stacks multiple TransformerBlocks. It embeds input tokens and adds positional embeddings to provide order information before feeding them into the attention mechanism.

### 4. DecoderBlock
A building block of the decoder, containing masked self-attention (to prevent future information leakage) and encoder-decoder attention layers. It combines information from both the target and encoded source sequences.

### 5. Decoder
The decoder stacks multiple DecoderBlocks and projects the final representation to the target vocabulary space through a linear layer.

### 6. Transformer
Combines the Encoder and Decoder. Handles mask generation for both source and target sequences and defines the complete forward pass.

---

## Architecture Overview

```
            ┌──────────────────────┐
            │        Input X       │
            └───────────┬──────────┘
                        │
             [Embedding + Position]
                        │
               ┌────────▼─────────┐
               │     Encoder      │
               │ (Self-Attn + FFN)│
               └────────┬─────────┘
                        │
              Encoded Representation
                        │
            ┌───────────▼────────────┐
            │        Decoder         │
            │ (Masked Attn + Enc-Dec)│
            └───────────┬────────────┘
                        │
                [Linear + Softmax]
                        │
                    Output (Ŷ)
```

---

## Hyperparameters

| Parameter | Description | Default |
|------------|-------------|----------|
| `embed_size` | Dimension of token embeddings | 256 |
| `num_layers` | Number of layers in Encoder/Decoder | 6 |
| `heads` | Number of attention heads | 8 |
| `forward_expansion` | Expansion factor in FFN | 4 |
| `dropout` | Dropout rate | 0 |
| `max_length` | Maximum sequence length | 100 |
| `device` | Training device (CPU / CUDA) | "cuda" |

---

## Example Run

Run the following command in your terminal:

```bash
python3 main.py
```

### Example Output
```
torch.Size([2, 7, 10])
```

Interpretation:
- 2 → batch size  
- 7 → target sequence length (excluding last token for teacher forcing)  
- 10 → target vocabulary size

---

## Code Usage

### Input Example

```python
x = torch.tensor([
    [1, 5, 6, 4, 3, 9, 5, 2, 0],
    [1, 8, 7, 3, 4, 5, 6, 7, 2]
]).to(device)

trg = torch.tensor([
    [1, 7, 4, 3, 5, 9, 2, 0],
    [1, 5, 6, 2, 4, 7, 6, 2]
]).to(device)
```

### Model Initialization

```python
model = Transformer(
    src_vocab_size=10,
    trg_vocab_size=10,
    src_pad_idx=0,
    trg_pad_idx=0
).to(device)
```

### Forward Pass

```python
out = model(x, trg[:, :-1])
print(out.shape)  # torch.Size([2, 7, 10])
```

---

## Dependencies

Install the required package:

```bash
pip install torch
```

Check CUDA availability:

```python
import torch
print(torch.cuda.is_available())
```

---

## Differences from Original Paper

| Aspect | Original Paper | This Implementation |
|--------|----------------|---------------------|
| Position Encoding | Sinusoidal | Learned via Embedding |
| Normalization | After sublayer | Before residual |
| Dropout | Tunable | Default = 0 |
| Masking | Manual implementation | Yes (src + trg masks) |

---

## Extending the Model

This implementation can be adapted for various sequence tasks such as:
- Machine Translation  
- Text Summarization  
- Dialogue Generation  
- Language Modeling  
- Time Series Forecasting (with modification)

To train it on your dataset:
1. Replace dummy inputs with your dataset tensors.
2. Define vocabulary sizes according to your tokenizer.
3. Use a loss function and optimizer as shown below.

### Example Training Loop (Simplified)

```python
import torch.optim as optim

criterion = nn.CrossEntropyLoss(ignore_index=trg_pad_idx)
optimizer = optim.Adam(model.parameters(), lr=3e-4)

for epoch in range(num_epochs):
    out = model(src, trg[:, :-1])
    loss = criterion(out.reshape(-1, out.shape[2]), trg[:, 1:].reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

---

## References

1. Vaswani, A. et al. (2017). *Attention Is All You Need.* [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)  
2. PyTorch Documentation – [torch.nn](https://pytorch.org/docs/stable/nn.html)  
3. Harvard NLP Annotated Transformer: [https://github.com/harvardnlp/annotated-transformer](https://github.com/harvardnlp/annotated-transformer)

---

## Author

**Sawai Pratap Khatri**  
Engineering Undergrad | AI/ML Developer | Cybersecurity Specialist \
Interested in deep learning architectures and low-level implementations of core NLP models.

---

## License

This project is released under the MIT License. You are free to use, modify, and distribute it for educational or research purposes.
