"""Shared-head CTC acoustic model.

Both stages build from this class with the same vocabulary, so the output layer
is byte-identical between pretraining and fine-tuning.  That is why the
vocabulary had to be fixed by the *fine-tune* domain: changing it later means a
new head and a pretrain stage that has to be thrown away.

The graph ends at logits.  log_softmax and the CTC loss live outside the
exported model, so quantisation never touches the log-probabilities -- int8
rounding of log-softmax outputs flattens exactly the small differences CTC
depends on.

The recurrent layer is unidirectional by design: the assistant streams, so a
bidirectional GRU would need the whole utterance before emitting anything.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(
        self,
        channels_in: int,
        channels_out: int,
        kernel: int = 5,
        stride: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # bias=False: BatchNorm supplies the shift, and it folds cleanly into
        # the conv weight when the encoder is set to eval before export.
        self.conv = nn.Conv1d(
            channels_in,
            channels_out,
            kernel,
            stride=stride,
            padding=kernel // 2,
            bias=False,
        )
        self.bn = nn.BatchNorm1d(channels_out)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.act(self.bn(self.conv(x))))


class ConvCTCModel(nn.Module):
    def __init__(
        self,
        n_mels: int,
        vocab_size: int,
        channels: tuple[int, ...] = (128, 160),
        gru_hidden: int = 0,
        gru_layers: int = 1,
        dropout: float = 0.1,
        kernel: int = 5,
    ) -> None:
        super().__init__()
        blocks: list[nn.Module] = []
        channels_in = n_mels
        for channels_out in channels:
            blocks.append(ConvBlock(channels_in, channels_out, kernel=kernel, dropout=dropout))
            channels_in = channels_out

        self.encoder = nn.Sequential(*blocks)
        self.subsampling = 2 ** len(channels)
        self.gru = (
            nn.GRU(channels_in, gru_hidden, num_layers=gru_layers, batch_first=True)
            if gru_hidden
            else None
        )
        self.head = nn.Linear(gru_hidden or channels_in, vocab_size)
        self.vocab_size = vocab_size

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """features: [batch, time, n_mels] -> logits [batch, time/sub, vocab]."""
        x = features.transpose(1, 2)
        x = self.encoder(x)
        x = x.transpose(1, 2)
        if self.gru is not None:
            x, _ = self.gru(x)
        return self.head(x)


def build_model(model_cfg: dict, vocab_size: int) -> ConvCTCModel:
    """Build the model, refusing to run with a vocabulary of the wrong size."""
    declared = model_cfg.get("vocab_size", vocab_size)
    if declared != vocab_size:
        raise ValueError(
            f"config declares vocab_size={declared} but the frozen vocabulary has "
            f"{vocab_size} symbols; the output head would not match training targets"
        )
    return ConvCTCModel(
        n_mels=model_cfg["n_mels"],
        vocab_size=vocab_size,
        channels=tuple(model_cfg.get("channels", (128, 160))),
        gru_hidden=model_cfg.get("gru_hidden", 0),
        gru_layers=model_cfg.get("gru_layers", 1),
        dropout=model_cfg.get("dropout", 0.1),
        kernel=model_cfg.get("kernel", 5),
    )
