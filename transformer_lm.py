import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, width: int, heads: int, block_size: int, dropout: float):
        super().__init__()
        if width % heads:
            raise ValueError("model width must be divisible by the number of heads")
        self.heads = heads
        self.head_width = width // heads
        self.qkv = nn.Linear(width, 3 * width)
        self.projection = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer(
            "causal_mask", torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.head_width)
        query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = query @ key.transpose(-2, -1) / math.sqrt(self.head_width)
        scores = scores.masked_fill(~self.causal_mask[:length, :length], float("-inf"))
        weights = self.dropout(F.softmax(scores, dim=-1))
        attended = weights @ value
        attended = attended.transpose(1, 2).contiguous().view(batch, length, width)
        return self.dropout(self.projection(attended))


class TransformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, block_size: int, dropout: float):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = CausalSelfAttention(width, heads, block_size, dropout)
        self.feed_forward_norm = nn.LayerNorm(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width),
            nn.GELU(),
            nn.Linear(4 * width, width),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.feed_forward_norm(x))


class CharacterTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        width: int,
        heads: int,
        layers: int,
        block_size: int,
        dropout: float,
    ):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, width)
        self.position_embedding = nn.Embedding(block_size, width)
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(width, heads, block_size, dropout)
                for _ in range(layers)
            ]
        )
        self.final_norm = nn.LayerNorm(width)
        self.language_model_head = nn.Linear(width, vocab_size)

    def forward(
        self, tokens: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, length = tokens.shape
        if length > self.block_size:
            raise ValueError(f"input length {length} exceeds block size {self.block_size}")
        positions = torch.arange(length, device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(positions)
        logits = self.language_model_head(self.final_norm(self.blocks(x)))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self, tokens: torch.Tensor, count: int, temperature: float, top_k: int
    ) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be greater than zero")
        self.eval()
        for _ in range(count):
            context = tokens[:, -self.block_size :]
            logits, _ = self(context)
            next_logits = logits[:, -1, :] / temperature
            if top_k > 0:
                count_to_keep = min(top_k, next_logits.size(-1))
                threshold = torch.topk(next_logits, count_to_keep).values[:, -1, None]
                next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
            next_token = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
            tokens = torch.cat((tokens, next_token), dim=1)
        return tokens


def read_corpus(path: Path) -> tuple[str, list[str], dict[str, int]]:
    text = path.read_text(encoding="utf-8")
    vocabulary = sorted(set(text))
    if len(vocabulary) < 2:
        raise ValueError("the corpus must contain at least two distinct characters")
    return text, vocabulary, {character: index for index, character in enumerate(vocabulary)}


def make_batch(data: torch.Tensor, batch_size: int, block_size: int, device: torch.device):
    starts = torch.randint(data.numel() - block_size, (batch_size,))
    inputs = torch.stack([data[start : start + block_size] for start in starts])
    targets = torch.stack([data[start + 1 : start + block_size + 1] for start in starts])
    return inputs.to(device), targets.to(device)


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    text, vocabulary, char_to_id = read_corpus(args.input)
    encoded = torch.tensor([char_to_id[character] for character in text], dtype=torch.long)
    split = int(encoded.numel() * 0.9)
    train_data, validation_data = encoded[:split], encoded[split:]
    if train_data.numel() <= args.block_size or validation_data.numel() <= args.block_size:
        raise ValueError("corpus is too short for the selected block size; provide more text")

    config = {
        "vocab_size": len(vocabulary),
        "width": args.width,
        "heads": args.heads,
        "layers": args.layers,
        "block_size": args.block_size,
        "dropout": args.dropout,
    }
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CharacterTransformer(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    for step in range(1, args.steps + 1):
        model.train()
        inputs, targets = make_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(inputs, targets)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % args.log_interval == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                val_inputs, val_targets = make_batch(
                    validation_data, args.batch_size, args.block_size, device
                )
                _, val_loss = model(val_inputs, val_targets)
            print(
                f"step {step:>5}/{args.steps} "
                f"train_loss={loss.item():.4f} val_loss={val_loss.item():.4f}"
            )

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"config": config, "vocabulary": vocabulary, "model_state": model.state_dict()},
        args.checkpoint,
    )
    print(f"Saved checkpoint to {args.checkpoint}")


def sample(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    vocabulary = checkpoint["vocabulary"]
    char_to_id = {character: index for index, character in enumerate(vocabulary)}
    unknown = sorted(set(args.prompt) - set(char_to_id))
    if unknown:
        raise ValueError(f"prompt contains characters absent from the training corpus: {unknown!r}")

    model = CharacterTransformer(**checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    start = args.prompt or vocabulary[0]
    tokens = torch.tensor([[char_to_id[character] for character in start]], device=device)
    output = model.generate(tokens, args.tokens, args.temperature, args.top_k)[0].tolist()
    print("".join(vocabulary[index] for index in output))


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or sample a character-level Transformer.")
    commands = parser.add_subparsers(dest="command", required=True)

    training = commands.add_parser("train", help="train on a UTF-8 text file")
    training.add_argument("--input", type=Path, required=True, help="plain-text training corpus")
    training.add_argument("--checkpoint", type=Path, default=Path("transformer.pt"))
    training.add_argument("--steps", type=positive_int, default=1000)
    training.add_argument("--batch-size", type=positive_int, default=32)
    training.add_argument("--block-size", type=positive_int, default=128)
    training.add_argument("--width", type=positive_int, default=128)
    training.add_argument("--heads", type=positive_int, default=4)
    training.add_argument("--layers", type=positive_int, default=4)
    training.add_argument("--dropout", type=float, default=0.1)
    training.add_argument("--learning-rate", type=float, default=3e-4)
    training.add_argument("--log-interval", type=positive_int, default=100)
    training.add_argument("--seed", type=int, default=1337)
    training.set_defaults(run=train)

    sampling = commands.add_parser("sample", help="generate text from a saved checkpoint")
    sampling.add_argument("--checkpoint", type=Path, default=Path("transformer.pt"))
    sampling.add_argument("--prompt", default="", help="prompt characters from the training corpus")
    sampling.add_argument("--tokens", type=positive_int, default=300)
    sampling.add_argument("--temperature", type=float, default=0.8)
    sampling.add_argument("--top-k", type=int, default=40)
    sampling.set_defaults(run=sample)

    args = parser.parse_args()
    if args.command == "train":
        if args.width % args.heads:
            parser.error("--width must be divisible by --heads")
        if not 0 <= args.dropout < 1:
            parser.error("--dropout must be in the range [0, 1)")
        if args.learning_rate <= 0:
            parser.error("--learning-rate must be greater than zero")
    elif args.temperature <= 0:
        parser.error("--temperature must be greater than zero")
    elif args.top_k < 0:
        parser.error("--top-k cannot be negative")
    args.run(args)


if __name__ == "__main__":
    main()
